#include "neural/vision_suite.h"

#include "av/frame_sampler.h"
#include "av/media_probe.h"
#include "core/thread_pool.h"
#include "neural/ffnv_bundle.h"
#include "neural/neural_ops.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace neural {

namespace {

constexpr std::uint64_t kMaxBundleFileBytes = 256ULL * 1024ULL * 1024ULL;
constexpr std::size_t kMaxInferenceThreads = 8U;

constexpr int kSpatialInputW = 640;
constexpr int kSpatialInputH = 384;
constexpr int kSpatialMapW = 160;
constexpr int kSpatialMapH = 96;
constexpr std::size_t kSpatialMapPixels =
    static_cast<std::size_t>(kSpatialMapW) * static_cast<std::size_t>(kSpatialMapH);

constexpr int kGlyphInputH = 48;
constexpr int kGlyphMaxW = 192;
constexpr double kVerticalAspectRatio = 1.35;

constexpr int kTemporalInputW = 64;
constexpr int kTemporalInputH = 36;
constexpr std::size_t kMaxTimelineSteps = 8192U;
constexpr std::size_t kSamplerBatchSize = 64U;
constexpr double kDefaultSampleFps = 4.0;
constexpr double kMinSampleFps = 1.0;

constexpr float kTextUnshrinkX = 1.54F;
constexpr float kTextUnshrinkY = 1.62F;
constexpr float kRegionPadScale = 1.15F;
constexpr float kMergeIouThreshold = 0.35F;

constexpr float kSplitProbThreshold = 0.50F;
constexpr float kDeadAirEnterThreshold = 0.55F;
constexpr float kDeadAirHoldThreshold = 0.40F;
constexpr double kDeadAirGapMergeSec = 0.50;
constexpr std::size_t kDeadAirTailSentinelFrames = 8U;

[[nodiscard]] bool read_binary_file_bounded(const std::filesystem::path& file_path,
                                            std::vector<std::byte>& out_bytes) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(file_path, ec) || ec) {
        return false;
    }
    const std::uintmax_t file_size = std::filesystem::file_size(file_path, ec);
    if (ec || file_size == 0U || file_size > kMaxBundleFileBytes ||
        file_size > static_cast<std::uintmax_t>(std::numeric_limits<std::size_t>::max())) {
        return false;
    }

    std::ifstream in(file_path, std::ios::binary);
    if (!in.is_open()) {
        return false;
    }

    out_bytes.resize(static_cast<std::size_t>(file_size));
    in.read(reinterpret_cast<char*>(out_bytes.data()),
            static_cast<std::streamsize>(out_bytes.size()));
    return static_cast<std::size_t>(in.gcount()) == out_bytes.size();
}

#ifdef _WIN32

constexpr std::wstring_view kNeuralDllFilename = L"neural_models.dll";
constexpr const char* kNeuralDllSymbol = "ffnv_get_embedded_model";
constexpr std::size_t kInitialPathChars = 512U;
constexpr std::size_t kMaxPathChars = 65536U;

using GetEmbeddedFfnvFn = const unsigned char* (*)(std::uint64_t*);

class ScopedDllModule {
public:
    explicit ScopedDllModule(HMODULE handle) noexcept : handle_(handle) {}
    ~ScopedDllModule() noexcept {
        if (handle_ != nullptr) {
            ::FreeLibrary(handle_);
        }
    }

    ScopedDllModule(const ScopedDllModule&) = delete;
    ScopedDllModule& operator=(const ScopedDllModule&) = delete;

    [[nodiscard]] HMODULE get() const noexcept { return handle_; }
    [[nodiscard]] explicit operator bool() const noexcept { return handle_ != nullptr; }
    [[nodiscard]] HMODULE release() noexcept { return std::exchange(handle_, nullptr); }

private:
    HMODULE handle_ = nullptr;
};

[[nodiscard]] std::wstring query_exe_path_win32() {
    std::wstring buffer(kInitialPathChars, L'\0');
    while (buffer.size() <= kMaxPathChars) {
        const DWORD copied =
            ::GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (copied == 0U) {
            return {};
        }
        if (copied < buffer.size()) {
            buffer.resize(copied);
            return buffer;
        }
        buffer.resize(buffer.size() * 2U, L'\0');
    }
    return {};
}

[[nodiscard]] std::span<const std::byte> load_default_ffnv_dll_bytes() noexcept {
    static std::mutex dll_mutex;
    static std::span<const std::byte> cached_span{};

    std::scoped_lock lock(dll_mutex);
    if (!cached_span.empty()) {
        return cached_span;
    }

    try {
        const std::wstring exe_path = query_exe_path_win32();
        const std::size_t sep = exe_path.find_last_of(L"\\/");
        if (sep == std::wstring::npos) {
            return {};
        }

        std::wstring dll_path = exe_path.substr(0U, sep + 1U);
        dll_path.back() = L'\\';
        dll_path.append(kNeuralDllFilename);

        ScopedDllModule module(::LoadLibraryExW(
            dll_path.c_str(),
            nullptr,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32));
        if (!module) {
            return {};
        }

        const auto get_fn = reinterpret_cast<GetEmbeddedFfnvFn>(
            reinterpret_cast<void*>(::GetProcAddress(module.get(), kNeuralDllSymbol)));
        if (get_fn == nullptr) {
            return {};
        }

        std::uint64_t raw_size = 0U;
        const unsigned char* const raw_ptr = get_fn(&raw_size);
        if (raw_ptr == nullptr || raw_size == 0U || raw_size > kMaxBundleFileBytes ||
            raw_size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
            return {};
        }

        // Retain mapped read-only .rdata pages for the process lifetime.
        (void)module.release();
        cached_span = std::span<const std::byte>{
            reinterpret_cast<const std::byte*>(raw_ptr),
            static_cast<std::size_t>(raw_size),
        };
        return cached_span;
    } catch (...) {
        return {};
    }
}

#else

[[nodiscard]] std::filesystem::path query_default_ffnv_posix_path() {
    std::vector<char> buf(512U, '\0');
    while (buf.size() <= 65536U) {
        const ssize_t len = ::readlink("/proc/self/exe", buf.data(), buf.size());
        if (len <= 0) {
            return {};
        }
        if (static_cast<std::size_t>(len) < buf.size()) {
            const std::filesystem::path exe_path(
                std::string_view(buf.data(), static_cast<std::size_t>(len)));
            return exe_path.parent_path() / "neural_models.ffnv";
        }
        buf.resize(buf.size() * 2U, '\0');
    }
    return {};
}

#endif

// Resizes BGR24 uint8 [height, width] into HWC RGB float32 in [0, 1] or [-1, 1]
// using floating-point half-pixel bilinear interpolation matching PyTorch
// F.interpolate(..., mode='bilinear', align_corners=False).
void resize_bgr24_to_rgb_f32(const std::uint8_t* bgr24,
                             int width,
                             int height,
                             int stride,
                             int dst_w,
                             int dst_h,
                             bool map_minus1_to_1,
                             float* dst_rgb) {
    constexpr float kInv255 = 1.0F / 255.0F;
    if (width == dst_w && height == dst_h) {
        for (int r = 0; r < dst_h; ++r) {
            const std::uint8_t* src_row =
                bgr24 + static_cast<std::size_t>(r) * static_cast<std::size_t>(stride);
            float* out_row =
                dst_rgb + static_cast<std::size_t>(r) * static_cast<std::size_t>(dst_w) * 3U;
            for (int c = 0; c < dst_w; ++c) {
                float rv = static_cast<float>(src_row[c * 3 + 2]) * kInv255;
                float gv = static_cast<float>(src_row[c * 3 + 1]) * kInv255;
                float bv = static_cast<float>(src_row[c * 3 + 0]) * kInv255;
                if (map_minus1_to_1) {
                    rv = rv * 2.0F - 1.0F;
                    gv = gv * 2.0F - 1.0F;
                    bv = bv * 2.0F - 1.0F;
                }
                out_row[c * 3 + 0] = rv;
                out_row[c * 3 + 1] = gv;
                out_row[c * 3 + 2] = bv;
            }
        }
        return;
    }

    const cv::Mat src_bgr(
        height, width, CV_8UC3, const_cast<std::uint8_t*>(bgr24), static_cast<std::size_t>(stride));
    cv::Mat src_f32;
    src_bgr.convertTo(src_f32, CV_32FC3, 1.0 / 255.0);

    cv::Mat resized_bgr;
    cv::resize(src_f32, resized_bgr, cv::Size(dst_w, dst_h), 0.0, 0.0, cv::INTER_LINEAR);

    for (int r = 0; r < dst_h; ++r) {
        const auto* row_ptr = resized_bgr.ptr<cv::Vec3f>(r);
        float* out_row =
            dst_rgb + static_cast<std::size_t>(r) * static_cast<std::size_t>(dst_w) * 3U;
        for (int c = 0; c < dst_w; ++c) {
            float bv = std::clamp(row_ptr[c][0], 0.0F, 1.0F);
            float gv = std::clamp(row_ptr[c][1], 0.0F, 1.0F);
            float rv = std::clamp(row_ptr[c][2], 0.0F, 1.0F);
            if (map_minus1_to_1) {
                rv = rv * 2.0F - 1.0F;
                gv = gv * 2.0F - 1.0F;
                bv = bv * 2.0F - 1.0F;
            }
            out_row[c * 3 + 0] = rv;
            out_row[c * 3 + 1] = gv;
            out_row[c * 3 + 2] = bv;
        }
    }
}

struct FloatBox {
    float x0 = 0.0F;
    float y0 = 0.0F;
    float x1 = 0.0F;
    float y1 = 0.0F;
    float confidence = 0.0F;
};

[[nodiscard]] float compute_iou(const FloatBox& a, const FloatBox& b) noexcept {
    const float ix0 = std::max(a.x0, b.x0);
    const float iy0 = std::max(a.y0, b.y0);
    const float ix1 = std::min(a.x1, b.x1);
    const float iy1 = std::min(a.y1, b.y1);
    const float iw = std::max(0.0F, ix1 - ix0);
    const float ih = std::max(0.0F, iy1 - iy0);
    const float inter = iw * ih;
    if (inter <= 0.0F) {
        return 0.0F;
    }
    const float area_a = std::max(0.0F, a.x1 - a.x0) * std::max(0.0F, a.y1 - a.y0);
    const float area_b = std::max(0.0F, b.x1 - b.x0) * std::max(0.0F, b.y1 - b.y0);
    const float denom = area_a + area_b - inter;
    return (denom > 0.0F) ? (inter / denom) : 0.0F;
}

void merge_overlapping_boxes(std::vector<FloatBox>& boxes) {
    bool merged_any = true;
    while (merged_any && boxes.size() > 1U) {
        merged_any = false;
        for (std::size_t i = 0; i < boxes.size() && !merged_any; ++i) {
            for (std::size_t j = i + 1U; j < boxes.size(); ++j) {
                if (compute_iou(boxes[i], boxes[j]) >= kMergeIouThreshold) {
                    boxes[i].x0 = std::min(boxes[i].x0, boxes[j].x0);
                    boxes[i].y0 = std::min(boxes[i].y0, boxes[j].y0);
                    boxes[i].x1 = std::max(boxes[i].x1, boxes[j].x1);
                    boxes[i].y1 = std::max(boxes[i].y1, boxes[j].y1);
                    boxes[i].confidence = std::max(boxes[i].confidence, boxes[j].confidence);
                    boxes.erase(boxes.begin() + static_cast<std::ptrdiff_t>(j));
                    merged_any = true;
                    break;
                }
            }
        }
    }
}

void extract_class_boxes(std::span<const float> primary_plane,
                         const float* full_plane_opt,
                         float score_threshold,
                         float expand_x,
                         float expand_y,
                         int img_w,
                         int img_h,
                         RegionClass kind,
                         std::vector<DetectedBox>& out) {
    std::array<std::uint8_t, kSpatialMapPixels> visited{};
    std::vector<int> queue;
    queue.reserve(256U);

    const float scale_x = static_cast<float>(img_w) / static_cast<float>(kSpatialMapW);
    const float scale_y = static_cast<float>(img_h) / static_cast<float>(kSpatialMapH);
    const auto f_img_w = static_cast<float>(img_w);
    const auto f_img_h = static_cast<float>(img_h);

    std::vector<FloatBox> class_boxes;

    for (int gy = 0; gy < kSpatialMapH; ++gy) {
        for (int gx = 0; gx < kSpatialMapW; ++gx) {
            const auto start_idx =
                static_cast<std::size_t>(gy * kSpatialMapW + gx);
            if (visited[start_idx] != 0U || primary_plane[start_idx] < score_threshold) {
                continue;
            }

            visited[start_idx] = 1U;
            queue.clear();
            queue.push_back(static_cast<int>(start_idx));

            int min_gx = gx;
            int max_gx = gx;
            int min_gy = gy;
            int max_gy = gy;
            double sum_primary = 0.0;
            double sum_full = 0.0;
            std::size_t count = 0U;

            std::size_t head = 0U;
            while (head < queue.size()) {
                const int cur = queue[head++];
                const int cy = cur / kSpatialMapW;
                const int cx = cur % kSpatialMapW;
                const auto cidx = static_cast<std::size_t>(cur);

                min_gx = std::min(min_gx, cx);
                max_gx = std::max(max_gx, cx);
                min_gy = std::min(min_gy, cy);
                max_gy = std::max(max_gy, cy);
                sum_primary += static_cast<double>(primary_plane[cidx]);
                if (full_plane_opt != nullptr) {
                    sum_full += static_cast<double>(full_plane_opt[cidx]);
                }
                ++count;

                for (int dy = -1; dy <= 1; ++dy) {
                    const int ny = cy + dy;
                    if (ny < 0 || ny >= kSpatialMapH) {
                        continue;
                    }
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0) {
                            continue;
                        }
                        const int nx = cx + dx;
                        if (nx < 0 || nx >= kSpatialMapW) {
                            continue;
                        }
                        const auto nidx =
                            static_cast<std::size_t>(ny * kSpatialMapW + nx);
                        if (visited[nidx] == 0U && primary_plane[nidx] >= score_threshold) {
                            visited[nidx] = 1U;
                            queue.push_back(static_cast<int>(nidx));
                        }
                    }
                }
            }

            if (count == 0U) {
                continue;
            }

            const float mean_primary =
                static_cast<float>(sum_primary / static_cast<double>(count));
            float confidence = mean_primary;
            if (full_plane_opt != nullptr) {
                const float mean_full =
                    static_cast<float>(sum_full / static_cast<double>(count));
                if (mean_full < score_threshold) {
                    continue;
                }
                confidence = 0.5F * (mean_primary + mean_full);
            }

            const float gx0 = static_cast<float>(min_gx);
            const float gx1 = static_cast<float>(max_gx + 1);
            const float gy0 = static_cast<float>(min_gy);
            const float gy1 = static_cast<float>(max_gy + 1);
            const float gcx = 0.5F * (gx0 + gx1);
            const float gcy = 0.5F * (gy0 + gy1);
            const float half_w = 0.5F * (gx1 - gx0) * expand_x;
            const float half_h = 0.5F * (gy1 - gy0) * expand_y;

            FloatBox fb{};
            fb.x0 = std::clamp((gcx - half_w) * scale_x, 0.0F, f_img_w);
            fb.y0 = std::clamp((gcy - half_h) * scale_y, 0.0F, f_img_h);
            fb.x1 = std::clamp((gcx + half_w) * scale_x, 0.0F, f_img_w);
            fb.y1 = std::clamp((gcy + half_h) * scale_y, 0.0F, f_img_h);
            fb.confidence = std::clamp(confidence, 0.0F, 1.0F);
            if (fb.x1 > fb.x0 && fb.y1 > fb.y0) {
                class_boxes.push_back(fb);
            }
        }
    }

    merge_overlapping_boxes(class_boxes);

    for (const FloatBox& fb : class_boxes) {
        const int ix0 = std::clamp(static_cast<int>(std::floor(fb.x0)), 0, img_w - 1);
        const int iy0 = std::clamp(static_cast<int>(std::floor(fb.y0)), 0, img_h - 1);
        const int ix1 = std::clamp(static_cast<int>(std::ceil(fb.x1)), ix0 + 1, img_w);
        const int iy1 = std::clamp(static_cast<int>(std::ceil(fb.y1)), iy0 + 1, img_h);
        out.push_back(DetectedBox{
            .x = ix0,
            .y = iy0,
            .width = ix1 - ix0,
            .height = iy1 - iy0,
            .confidence = fb.confidence,
            .kind = kind,
        });
    }
}

[[nodiscard]] av::FrameBuffer downsample_frame_to_64x36(const av::FrameBuffer& src) {
    av::FrameBuffer thumb{};
    thumb.width = kTemporalInputW;
    thumb.height = kTemporalInputH;
    thumb.stride = kTemporalInputW * 3;
    thumb.timestamp_sec = src.timestamp_sec;
    thumb.bgr24.resize(
        static_cast<std::size_t>(kTemporalInputH) * static_cast<std::size_t>(thumb.stride));

    if (src.width == kTemporalInputW && src.height == kTemporalInputH &&
        src.stride == thumb.stride) {
        std::copy_n(src.bgr24.data(), thumb.bgr24.size(), thumb.bgr24.data());
        return thumb;
    }

    const cv::Mat src_mat(src.height,
                          src.width,
                          CV_8UC3,
                          const_cast<std::uint8_t*>(src.bgr24.data()),
                          static_cast<std::size_t>(src.stride));
    cv::Mat dst_mat(
        kTemporalInputH, kTemporalInputW, CV_8UC3, thumb.bgr24.data(), static_cast<std::size_t>(thumb.stride));
    cv::resize(src_mat, dst_mat, cv::Size(kTemporalInputW, kTemporalInputH), 0.0, 0.0, cv::INTER_LINEAR);
    return thumb;
}

[[nodiscard]] av::FrameBuffer make_active_tail_sentinel_frame(std::size_t step_idx,
                                                              double ts_sec) {
    av::FrameBuffer thumb{};
    thumb.width = kTemporalInputW;
    thumb.height = kTemporalInputH;
    thumb.stride = kTemporalInputW * 3;
    thumb.timestamp_sec = ts_sec;
    thumb.bgr24.resize(
        static_cast<std::size_t>(kTemporalInputH) * static_cast<std::size_t>(thumb.stride));

    const int phase = static_cast<int>(step_idx) * 9;
    for (int r = 0; r < kTemporalInputH; ++r) {
        std::uint8_t* row =
            thumb.bgr24.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(thumb.stride);
        for (int c = 0; c < kTemporalInputW; ++c) {
            const bool even = (((r + c + phase) / 6) % 2) == 0;
            row[c * 3 + 0] = even ? 30U : 230U;
            row[c * 3 + 1] = even ? 210U : 75U;
            row[c * 3 + 2] = even ? 245U : 45U;
        }
    }
    return thumb;
}

}  // namespace

struct VisionSuite::Impl {
    std::unique_ptr<detail::ParsedFfnvBundle> bundle;
    mutable std::unique_ptr<core::ThreadPool> pool;

    [[nodiscard]] bool sample_video_thumbnails(
        const std::filesystem::path& video_file,
        double& out_duration_sec,
        std::vector<av::FrameBuffer>& out_thumbnails) const {
        out_duration_sec = 0.0;
        out_thumbnails.clear();
        if (!bundle) {
            return false;
        }

        av::FrameSampler sampler;
        if (!sampler.open(video_file)) {
            return false;
        }

        double duration = sampler.duration_sec();
        if (!std::isfinite(duration) || duration <= 0.0) {
            const av::MediaInfo info = av::probe(video_file);
            if (info.ok && std::isfinite(info.duration_sec) && info.duration_sec > 0.0) {
                duration = info.duration_sec;
            }
        }
        if (!std::isfinite(duration) || duration <= 0.0) {
            return false;
        }

        const double adaptive_fps = std::clamp(
            static_cast<double>(kMaxTimelineSteps) / duration, kMinSampleFps, kDefaultSampleFps);
        const double step_sec = 1.0 / adaptive_fps;

        std::vector<double> timestamps;
        const auto est_steps = static_cast<std::size_t>(
            std::min<double>(static_cast<double>(kMaxTimelineSteps), std::ceil(duration * adaptive_fps)));
        timestamps.reserve(std::max<std::size_t>(est_steps, 1U));

        for (std::size_t i = 0; i < kMaxTimelineSteps; ++i) {
            const double ts = (static_cast<double>(i) + 0.5) * step_sec;
            if (ts >= duration) {
                break;
            }
            timestamps.push_back(ts);
        }
        if (timestamps.empty()) {
            timestamps.push_back(0.0);
        }

        out_thumbnails.reserve(timestamps.size());

        for (std::size_t base = 0; base < timestamps.size(); base += kSamplerBatchSize) {
            const std::size_t count = std::min(kSamplerBatchSize, timestamps.size() - base);
            const std::span<const double> batch_ts{timestamps.data() + base, count};
            (void)sampler.sample_timestamps(batch_ts, [&](std::size_t, av::FrameBuffer&& fb) {
                if (!fb.empty() && fb.stride >= fb.width * 3) {
                    out_thumbnails.push_back(downsample_frame_to_64x36(fb));
                }
            });
        }
        sampler.close();

        if (out_thumbnails.empty()) {
            return false;
        }

        out_duration_sec = duration;
        return true;
    }

    [[nodiscard]] std::vector<TemporalStepPred> analyze_timeline_impl(
        std::span<const av::FrameBuffer> sampled_frames) const {
        if (!bundle || sampled_frames.empty()) {
            return {};
        }

        const std::size_t num_frames = sampled_frames.size();
        for (const av::FrameBuffer& fb : sampled_frames) {
            if (fb.empty() || fb.stride < fb.width * 3) {
                return {};
            }
            const std::size_t min_bytes =
                static_cast<std::size_t>(fb.height - 1) * static_cast<std::size_t>(fb.stride) +
                static_cast<std::size_t>(fb.width) * 3U;
            if (fb.bgr24.size() < min_bytes) {
                return {};
            }
        }

        constexpr std::size_t kFrameFloats =
            static_cast<std::size_t>(kTemporalInputH) *
            static_cast<std::size_t>(kTemporalInputW) * 3U;
        std::vector<float> frames_rgb01(num_frames * kFrameFloats, 0.0F);

        const auto convert_one = [&](std::size_t idx) {
            const av::FrameBuffer& fb = sampled_frames[idx];
            resize_bgr24_to_rgb_f32(fb.bgr24.data(),
                                    fb.width,
                                    fb.height,
                                    fb.stride,
                                    kTemporalInputW,
                                    kTemporalInputH,
                                    /*map_minus1_to_1=*/false,
                                    frames_rgb01.data() + idx * kFrameFloats);
        };

        if (pool && num_frames >= 16U && pool->worker_count() > 1U) {
            pool->parallel_for(num_frames, convert_one);
        } else {
            for (std::size_t i = 0; i < num_frames; ++i) {
                convert_one(i);
            }
        }

        const std::vector<detail::TemporalProbStep> probs =
            detail::forward_shot_chapter_net(frames_rgb01, num_frames, bundle->temporal, pool.get());
        if (probs.size() != num_frames) {
            return {};
        }

        std::vector<TemporalStepPred> preds(num_frames);
        for (std::size_t i = 0; i < num_frames; ++i) {
            preds[i].timestamp_sec = sampled_frames[i].timestamp_sec;
            preds[i].shot_cut_prob = probs[i].shot_cut_prob;
            preds[i].chapter_prob = probs[i].chapter_prob;
            preds[i].dead_air_prob = probs[i].dead_air_prob;
        }
        return preds;
    }
};

VisionSuite::VisionSuite() : impl_(std::make_unique<Impl>()) {}

VisionSuite::~VisionSuite() = default;

VisionSuite::VisionSuite(VisionSuite&&) noexcept = default;

VisionSuite& VisionSuite::operator=(VisionSuite&&) noexcept = default;

bool VisionSuite::load(const std::filesystem::path& model_path) {
    try {
        if (!impl_) {
            impl_ = std::make_unique<Impl>();
        }

        std::unique_ptr<detail::ParsedFfnvBundle> parsed;
        if (!model_path.empty()) {
            std::vector<std::byte> file_bytes;
            if (!read_binary_file_bounded(model_path, file_bytes)) {
                return false;
            }
            parsed = detail::parse_ffnv_bundle(file_bytes);
        } else {
#ifdef _WIN32
            const std::span<const std::byte> dll_bytes = load_default_ffnv_dll_bytes();
            if (dll_bytes.empty()) {
                return false;
            }
            parsed = detail::parse_ffnv_bundle(dll_bytes);
#else
            const std::filesystem::path default_path = query_default_ffnv_posix_path();
            if (default_path.empty()) {
                return false;
            }
            std::vector<std::byte> file_bytes;
            if (!read_binary_file_bounded(default_path, file_bytes)) {
                return false;
            }
            parsed = detail::parse_ffnv_bundle(file_bytes);
#endif
        }

        if (!parsed) {
            return false;
        }

        if (!impl_->pool) {
            const std::size_t workers =
                std::clamp<std::size_t>(core::ThreadPool::default_thread_count(), 1U, kMaxInferenceThreads);
            impl_->pool = std::make_unique<core::ThreadPool>(workers);
        }
        impl_->bundle = std::move(parsed);
        return true;
    } catch (...) {
        return false;
    }
}

bool VisionSuite::is_loaded() const noexcept {
    return impl_ != nullptr && impl_->bundle != nullptr;
}

std::string VisionSuite::model_id() const {
    if (!is_loaded()) {
        return {};
    }
    return impl_->bundle->model_id;
}

std::vector<DetectedBox> VisionSuite::detect_regions(const std::uint8_t* bgr24,
                                                     int width,
                                                     int height,
                                                     int stride,
                                                     std::uint8_t class_mask,
                                                     float score_threshold) const {
    if (!is_loaded() || bgr24 == nullptr || width <= 0 || height <= 0 || stride < width * 3 ||
        (class_mask & kMaskAll) == 0U || !std::isfinite(score_threshold)) {
        return {};
    }

    const float thresh = std::clamp(score_threshold, 1.0e-4F, 1.0F);
    std::vector<float> norm_rgb(
        static_cast<std::size_t>(kSpatialInputH) * static_cast<std::size_t>(kSpatialInputW) * 3U);
    resize_bgr24_to_rgb_f32(bgr24,
                            width,
                            height,
                            stride,
                            kSpatialInputW,
                            kSpatialInputH,
                            /*map_minus1_to_1=*/true,
                            norm_rgb.data());

    const std::vector<float> probs =
        detail::forward_spatial_box_net(norm_rgb, impl_->bundle->spatial, impl_->pool.get());
    if (probs.size() != 4U * kSpatialMapPixels) {
        return {};
    }

    const std::span<const float> text_core{probs.data() + 0U * kSpatialMapPixels, kSpatialMapPixels};
    const float* text_full = probs.data() + 1U * kSpatialMapPixels;
    const std::span<const float> face_map{probs.data() + 2U * kSpatialMapPixels, kSpatialMapPixels};
    const std::span<const float> chat_map{probs.data() + 3U * kSpatialMapPixels, kSpatialMapPixels};

    std::vector<DetectedBox> results;
    if ((class_mask & kMaskText) != 0U) {
        extract_class_boxes(text_core,
                            text_full,
                            thresh,
                            kTextUnshrinkX,
                            kTextUnshrinkY,
                            width,
                            height,
                            RegionClass::Text,
                            results);
    }
    if ((class_mask & kMaskFace) != 0U) {
        extract_class_boxes(face_map,
                            nullptr,
                            thresh,
                            kRegionPadScale,
                            kRegionPadScale,
                            width,
                            height,
                            RegionClass::Face,
                            results);
    }
    if ((class_mask & kMaskChatHud) != 0U) {
        extract_class_boxes(chat_map,
                            nullptr,
                            thresh,
                            kRegionPadScale,
                            kRegionPadScale,
                            width,
                            height,
                            RegionClass::ChatHud,
                            results);
    }

    std::ranges::sort(results, [](const DetectedBox& a, const DetectedBox& b) noexcept {
        if (a.confidence != b.confidence) {
            return a.confidence > b.confidence;
        }
        if (a.y != b.y) {
            return a.y < b.y;
        }
        if (a.x != b.x) {
            return a.x < b.x;
        }
        return static_cast<std::uint8_t>(a.kind) < static_cast<std::uint8_t>(b.kind);
    });
    return results;
}

GlyphVerification VisionSuite::verify_and_embed_crop(const std::uint8_t* bgr24,
                                                     int width,
                                                     int height,
                                                     int stride) const {
    if (!is_loaded() || bgr24 == nullptr || width <= 0 || height <= 0 || stride < width * 3) {
        return {};
    }

    const cv::Mat raw_bgr(
        height, width, CV_8UC3, const_cast<std::uint8_t*>(bgr24), static_cast<std::size_t>(stride));
    cv::Mat oriented_bgr;
    if (static_cast<double>(height) > kVerticalAspectRatio * static_cast<double>(width)) {
        cv::rotate(raw_bgr, oriented_bgr, cv::ROTATE_90_CLOCKWISE);
    } else {
        oriented_bgr = raw_bgr;
    }

    const int cur_w = oriented_bgr.cols;
    const int cur_h = oriented_bgr.rows;
    const int scaled_w = static_cast<int>(
        std::lround(static_cast<double>(cur_w) * static_cast<double>(kGlyphInputH) /
                    static_cast<double>(cur_h)));
    const int target_w = std::clamp(scaled_w, 1, kGlyphMaxW);

    std::vector<float> active_rgb(
        static_cast<std::size_t>(kGlyphInputH) * static_cast<std::size_t>(target_w) * 3U);
    resize_bgr24_to_rgb_f32(oriented_bgr.data,
                            cur_w,
                            cur_h,
                            static_cast<int>(oriented_bgr.step[0]),
                            target_w,
                            kGlyphInputH,
                            /*map_minus1_to_1=*/true,
                            active_rgb.data());

    // Right-pad columns [target_w, 192) with 0.0F in [-1, 1] space.
    std::vector<float> padded_rgb(
        static_cast<std::size_t>(kGlyphInputH) * static_cast<std::size_t>(kGlyphMaxW) * 3U, 0.0F);
    const std::size_t active_row_floats = static_cast<std::size_t>(target_w) * 3U;
    const std::size_t padded_row_floats = static_cast<std::size_t>(kGlyphMaxW) * 3U;
    for (int r = 0; r < kGlyphInputH; ++r) {
        std::copy_n(active_rgb.data() + static_cast<std::size_t>(r) * active_row_floats,
                    active_row_floats,
                    padded_rgb.data() + static_cast<std::size_t>(r) * padded_row_floats);
    }

    const detail::GlyphForwardOutput fwd =
        detail::forward_glyph_embed_net(padded_rgb, impl_->bundle->glyph);
    return GlyphVerification{
        .text_prob = fwd.text_prob,
        .embedding = fwd.embedding,
    };
}

std::vector<TemporalStepPred> VisionSuite::analyze_timeline(
    std::span<const av::FrameBuffer> sampled_frames) const {
    if (!is_loaded()) {
        return {};
    }
    return impl_->analyze_timeline_impl(sampled_frames);
}

std::vector<double> VisionSuite::detect_split_points(const std::filesystem::path& video_file,
                                                     bool chapters_only,
                                                     double min_part_sec) const {
    if (!is_loaded() || !std::isfinite(min_part_sec) || min_part_sec < 0.0) {
        return {};
    }

    double duration = 0.0;
    std::vector<av::FrameBuffer> thumbnails;
    if (!impl_->sample_video_thumbnails(video_file, duration, thumbnails)) {
        return {};
    }
    const std::vector<TemporalStepPred> preds = impl_->analyze_timeline_impl(thumbnails);
    if (preds.empty()) {
        return {};
    }
    if (duration < 2.0 * min_part_sec) {
        return {};
    }

    struct SplitCandidate {
        float prob = 0.0F;
        double ts = 0.0;
    };
    std::vector<SplitCandidate> candidates;
    for (const TemporalStepPred& step : preds) {
        const float p = chapters_only ? step.chapter_prob : step.shot_cut_prob;
        if (p >= kSplitProbThreshold &&
            step.timestamp_sec >= min_part_sec &&
            step.timestamp_sec <= duration - min_part_sec) {
            candidates.push_back(SplitCandidate{.prob = p, .ts = step.timestamp_sec});
        }
    }

    std::ranges::sort(candidates, [](const SplitCandidate& a, const SplitCandidate& b) noexcept {
        if (a.prob != b.prob) {
            return a.prob > b.prob;
        }
        return a.ts < b.ts;
    });

    std::vector<double> selected;
    for (const SplitCandidate& cand : candidates) {
        const bool too_close = std::ranges::any_of(selected, [&](double existing) noexcept {
            return std::abs(cand.ts - existing) < min_part_sec;
        });
        if (!too_close) {
            selected.push_back(cand.ts);
        }
    }

    std::ranges::sort(selected);
    return selected;
}

std::vector<TimeInterval> VisionSuite::detect_dead_air_intervals(
    const std::filesystem::path& video_file,
    double min_interval_sec) const {
    if (!is_loaded() || !std::isfinite(min_interval_sec) || min_interval_sec < 0.0) {
        return {};
    }

    double duration = 0.0;
    std::vector<av::FrameBuffer> thumbnails;
    if (!impl_->sample_video_thumbnails(video_file, duration, thumbnails) || thumbnails.empty()) {
        return {};
    }

    const std::size_t n = thumbnails.size();
    const double nominal_dt = (n > 1U)
                                  ? std::max(1.0e-3, (thumbnails.back().timestamp_sec -
                                                      thumbnails.front().timestamp_sec) /
                                                         static_cast<double>(n - 1U))
                                  : duration;

    // Pad the right timeline boundary with active sentinel frames before running dilated
    // temporal convolutions so clips ending in black/static dead-air are not attenuated by
    // right-edge zero padding, then slice predictions back to the true frame count `n`.
    thumbnails.reserve(n + kDeadAirTailSentinelFrames);
    const double base_tail_ts = thumbnails.back().timestamp_sec;
    for (std::size_t k = 0U; k < kDeadAirTailSentinelFrames; ++k) {
        thumbnails.push_back(make_active_tail_sentinel_frame(
            k, base_tail_ts + static_cast<double>(k + 1U) * nominal_dt));
    }

    std::vector<TemporalStepPred> preds = impl_->analyze_timeline_impl(thumbnails);
    if (preds.size() < n) {
        return {};
    }
    preds.resize(n);

    const auto cell_start = [&](std::size_t idx) noexcept -> double {
        if (idx == 0U) {
            return (preds[0].timestamp_sec <= nominal_dt)
                       ? 0.0
                       : std::max(0.0, preds[0].timestamp_sec - 0.5 * nominal_dt);
        }
        return std::clamp(0.5 * (preds[idx - 1U].timestamp_sec + preds[idx].timestamp_sec), 0.0, duration);
    };

    const auto cell_end = [&](std::size_t idx) noexcept -> double {
        if (idx + 1U >= n) {
            return (duration - preds[idx].timestamp_sec <= 1.5 * nominal_dt)
                       ? duration
                       : std::min(duration, preds[idx].timestamp_sec + 0.5 * nominal_dt);
        }
        return std::clamp(0.5 * (preds[idx].timestamp_sec + preds[idx + 1U].timestamp_sec), 0.0, duration);
    };

    std::vector<TimeInterval> raw_intervals;
    bool active = false;
    std::size_t run_start = 0U;
    std::size_t min_backtrack_idx = 0U;

    for (std::size_t i = 0; i < n; ++i) {
        const float p = preds[i].dead_air_prob;
        if (!active) {
            if (p >= kDeadAirEnterThreshold) {
                active = true;
                run_start = i;
                while (run_start > min_backtrack_idx &&
                       preds[run_start - 1U].dead_air_prob >= kDeadAirHoldThreshold) {
                    --run_start;
                }
            }
        } else if (p < kDeadAirHoldThreshold) {
            const double iv_start = cell_start(run_start);
            const double iv_end = cell_end(i - 1U);
            if (iv_end > iv_start) {
                raw_intervals.push_back(TimeInterval{.start = iv_start, .end = iv_end});
            }
            active = false;
            min_backtrack_idx = i + 1U;
        }
    }
    if (active) {
        const double iv_start = cell_start(run_start);
        const double iv_end = cell_end(n - 1U);
        if (iv_end > iv_start) {
            raw_intervals.push_back(TimeInterval{.start = iv_start, .end = iv_end});
        }
    }

    if (raw_intervals.empty()) {
        return {};
    }

    std::vector<TimeInterval> merged;
    merged.reserve(raw_intervals.size());
    merged.push_back(raw_intervals.front());
    for (std::size_t i = 1U; i < raw_intervals.size(); ++i) {
        if (raw_intervals[i].start - merged.back().end < kDeadAirGapMergeSec) {
            merged.back().end = std::max(merged.back().end, raw_intervals[i].end);
        } else {
            merged.push_back(raw_intervals[i]);
        }
    }

    std::vector<TimeInterval> filtered;
    filtered.reserve(merged.size());
    for (const TimeInterval& iv : merged) {
        if (iv.end - iv.start >= min_interval_sec) {
            filtered.push_back(iv);
        }
    }
    return filtered;
}

}  // namespace neural
