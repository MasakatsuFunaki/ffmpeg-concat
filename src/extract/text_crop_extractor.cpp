#include "extract/text_crop_extractor.h"

#include "av/frame_sampler.h"
#include "core/format_util.h"
#include "core/path_util.h"
#include "core/profiler.h"
#include "core/thread_pool.h"
#include "extract/crop_deduplicator.h"
#include "extract/crop_filter.h"
#include "extract/image_io.h"
#include "extract/text_region_detector.h"
#include "ffmpeg/ffmpeg.h"
#include "neural/vision_suite.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include <boost/log/trivial.hpp>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace {

constexpr double kSampleIntervalSec = 1.0;
constexpr double kIntervalCenterOffset = 0.5;
constexpr double kClassicalDedupThreshold = 0.92;
constexpr double kCandidateUnionMaxIou = 0.30;
constexpr double kNeuralMserCoverContainment = 0.25;
constexpr double kNeuralMserCoverIou = 0.10;
constexpr float kMinNeuralTextProb = 0.50F;
constexpr float kMinMserFallbackTextProb = 0.75F;
constexpr double kNeuralDedupCosineThreshold = 0.72;
constexpr double kMinEmbeddingNormSq = 1.0e-12;

constexpr int kMinCropLongSide = 20;
constexpr int kMinCropShortSide = 10;
constexpr int kIndexWidth = 4;
constexpr std::size_t kFilterChainCount = 3;
constexpr std::size_t kMinBatchSize = 4;
constexpr std::size_t kBatchWorkerMultiplier = 2;
constexpr std::size_t kMaxNeuralParallelFrames = 4;
constexpr std::string_view kTextPrefix = "text_";
constexpr std::string_view kJpgExtension = ".jpg";

struct PendingCrop {
    fs::path dest;
    cv::Mat crop;
};

struct VerifiedCandidate {
    cv::Rect rect;
    cv::Mat crop;
    std::array<float, neural::kGlyphEmbedDim> unit_embedding{};
};

[[nodiscard]] bool normalize_glyph_embedding(
    const std::array<float, neural::kGlyphEmbedDim>& raw,
    std::array<float, neural::kGlyphEmbedDim>& out) noexcept {
    double sum_sq = 0.0;
    for (const float v : raw) {
        if (!std::isfinite(v)) {
            return false;
        }
        sum_sq += static_cast<double>(v) * static_cast<double>(v);
    }
    if (!std::isfinite(sum_sq) || sum_sq <= kMinEmbeddingNormSq) {
        return false;
    }
    const double inv_norm = 1.0 / std::sqrt(sum_sq);
    for (std::size_t i = 0; i < neural::kGlyphEmbedDim; ++i) {
        out[i] = static_cast<float>(static_cast<double>(raw[i]) * inv_norm);
    }
    return true;
}

[[nodiscard]] double cosine_dot_128(
    const std::array<float, neural::kGlyphEmbedDim>& a,
    const std::array<float, neural::kGlyphEmbedDim>& b) noexcept {
    double dot = 0.0;
    for (std::size_t i = 0; i < neural::kGlyphEmbedDim; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return dot;
}

[[nodiscard]] bool crop_has_nonzero_contrast(const cv::Mat& bgr_crop) {
    if (bgr_crop.empty()) {
        return false;
    }
    cv::Scalar mean_val{};
    cv::Scalar std_val{};
    cv::meanStdDev(bgr_crop, mean_val, std_val);
    return std::max({std_val[0], std_val[1], std_val[2]}) > 0.0;
}

[[nodiscard]] double rect_containment_ratio(const cv::Rect& inner, const cv::Rect& outer) noexcept {
    if (inner.width <= 0 || inner.height <= 0 || outer.width <= 0 || outer.height <= 0) {
        return 0.0;
    }
    const cv::Rect inter = inner & outer;
    if (inter.width <= 0 || inter.height <= 0) {
        return 0.0;
    }
    const double inter_area = static_cast<double>(inter.width) * static_cast<double>(inter.height);
    const double inner_area = static_cast<double>(inner.width) * static_cast<double>(inner.height);
    return inter_area / inner_area;
}

[[nodiscard]] std::vector<cv::Rect> coalesce_horizontal_line_boxes(
    std::span<const cv::Rect> raw_boxes, cv::Size frame_size) {
    const cv::Rect bounds(0, 0, frame_size.width, frame_size.height);
    std::vector<cv::Rect> boxes;
    boxes.reserve(raw_boxes.size());
    for (const auto& r : raw_boxes) {
        const cv::Rect c = r & bounds;
        if (c.width > 0 && c.height > 0) {
            boxes.push_back(c);
        }
    }
    if (boxes.size() <= 1U) {
        return boxes;
    }

    std::ranges::sort(boxes, [](const cv::Rect& a, const cv::Rect& b) noexcept {
        return std::tie(a.y, a.x) < std::tie(b.y, b.x);
    });

    const auto is_tall_vertical = [](const cv::Rect& r) noexcept {
        return static_cast<double>(r.height) > static_cast<double>(r.width) * 2.5;
    };
    const auto is_wide_horizontal = [](const cv::Rect& r) noexcept {
        return static_cast<double>(r.width) > static_cast<double>(r.height) * 1.8;
    };

    std::vector<cv::Rect> merged;
    merged.reserve(boxes.size());
    std::vector<std::uint8_t> used(boxes.size(), 0U);
    for (std::size_t i = 0; i < boxes.size(); ++i) {
        if (used[i] != 0U) {
            continue;
        }
        cv::Rect cur = boxes[i];
        used[i] = 1U;

        bool changed = true;
        while (changed) {
            changed = false;
            for (std::size_t j = i + 1U; j < boxes.size(); ++j) {
                if (used[j] != 0U) {
                    continue;
                }
                const cv::Rect& cand = boxes[j];
                const bool cross_axes =
                    (is_tall_vertical(cur) && is_wide_horizontal(cand)) ||
                    (is_wide_horizontal(cur) && is_tall_vertical(cand));
                const bool contained = (rect_containment_ratio(cand, cur) >= 0.60) ||
                                       (rect_containment_ratio(cur, cand) >= 0.60);
                bool can_merge = contained && !cross_axes;

                if (!can_merge && !is_tall_vertical(cur) && !is_tall_vertical(cand)) {
                    const double max_h = static_cast<double>(std::max(cur.height, cand.height));
                    const double min_h = static_cast<double>(std::min(cur.height, cand.height));
                    const double cur_cy =
                        static_cast<double>(cur.y) + 0.5 * static_cast<double>(cur.height);
                    const double cand_cy =
                        static_cast<double>(cand.y) + 0.5 * static_cast<double>(cand.height);
                    const bool same_baseline =
                        (min_h >= 0.45 * max_h) && (std::abs(cur_cy - cand_cy) <= 0.50 * max_h);
                    const int max_h_gap = static_cast<int>(std::lround(3.00 * max_h));
                    const bool horiz_adj = (cand.x <= cur.x + cur.width + max_h_gap) &&
                                           (cur.x <= cand.x + cand.width + max_h_gap);
                    can_merge = same_baseline && horiz_adj;
                }

                if (!can_merge && !is_wide_horizontal(cur) && !is_wide_horizontal(cand)) {
                    const double max_w = static_cast<double>(std::max(cur.width, cand.width));
                    const double min_w = static_cast<double>(std::min(cur.width, cand.width));
                    const double cur_cx =
                        static_cast<double>(cur.x) + 0.5 * static_cast<double>(cur.width);
                    const double cand_cx =
                        static_cast<double>(cand.x) + 0.5 * static_cast<double>(cand.width);
                    const bool same_col =
                        (min_w >= 0.40 * max_w) && (std::abs(cur_cx - cand_cx) <= 0.60 * max_w);
                    const int max_v_gap = static_cast<int>(std::lround(2.00 * max_w));
                    const bool vert_adj = (cand.y <= cur.y + cur.height + max_v_gap) &&
                                          (cur.y <= cand.y + cand.height + max_v_gap);
                    can_merge = same_col && vert_adj;
                }

                if (can_merge) {
                    cur |= cand;
                    used[j] = 1U;
                    changed = true;
                }
            }
        }
        merged.push_back(cur);
    }
    return merged;
}

}  // namespace

struct TextCropExtractor::Impl {
    std::vector<std::unique_ptr<CropFilter>> filters;
    TextRegionDetector classical_detector;
    TextRegionDetector bilingual_detector;
    neural::VisionSuite vision;
    bool explicit_model_requested = false;
    bool neural_loaded = false;

    explicit Impl(const fs::path& neural_model_path)
        : classical_detector(),
          bilingual_detector(TextDetectOptions{
              .min_block_aspect = TextDetectOptions::kBilingualMinBlockAspect,
              .allow_vertical_columns = true,
          }),
          explicit_model_requested(!neural_model_path.empty()) {
        filters.reserve(kFilterChainCount);
        filters.push_back(std::make_unique<ContrastFilter>());
        filters.push_back(std::make_unique<EdgeDensityFilter>());
        filters.push_back(std::make_unique<ComponentCountFilter>());

        if (explicit_model_requested) {
            std::error_code ec;
            if (fs::is_regular_file(neural_model_path, ec) && !ec) {
                neural_loaded = vision.load(neural_model_path) && vision.is_loaded();
            }
        } else {
            neural_loaded = vision.load() && vision.is_loaded();
        }
    }

    [[nodiscard]] bool is_valid() const noexcept {
        return !explicit_model_requested || neural_loaded;
    }

    [[nodiscard]] std::vector<VerifiedCandidate> detect_and_verify_neural(
        const av::FrameBuffer& fb) const {
        const cv::Mat frame = extract_io::as_mat_view(fb);
        if (frame.empty()) {
            return {};
        }

        const auto detected_boxes = vision.detect_regions(
            fb.bgr24.data(), fb.width, fb.height, fb.stride, neural::kMaskText);

        std::vector<cv::Rect> neural_rects;
        neural_rects.reserve(detected_boxes.size());
        for (const auto& box : detected_boxes) {
            if (box.width > 0 && box.height > 0) {
                neural_rects.emplace_back(box.x, box.y, box.width, box.height);
            }
        }

        const cv::Rect frame_bounds(0, 0, frame.cols, frame.rows);
        const std::vector<cv::Rect> coalesced_neural =
            coalesce_horizontal_line_boxes(neural_rects, frame.size());
        const std::vector<cv::Rect> primary_neural =
            extract_detail::merge_non_overlapping_candidates(
                coalesced_neural, {}, frame.size(), kCandidateUnionMaxIou);

        const std::vector<cv::Rect> coalesced_mser =
            coalesce_horizontal_line_boxes(bilingual_detector.detect(frame), frame.size());
        std::vector<cv::Rect> uncontained_mser;
        uncontained_mser.reserve(coalesced_mser.size());
        for (const auto& mr : coalesced_mser) {
            const bool overlaps_neural =
                std::ranges::any_of(primary_neural, [&](const cv::Rect& nr) noexcept {
                    return rect_containment_ratio(mr, nr) >= kNeuralMserCoverContainment ||
                           rect_containment_ratio(nr, mr) >= kNeuralMserCoverContainment ||
                           extract_detail::compute_rect_iou(mr, nr) >= kNeuralMserCoverIou;
                });
            if (!overlaps_neural) {
                uncontained_mser.push_back(mr);
            }
        }
        const std::vector<cv::Rect> fallback_mser =
            extract_detail::merge_non_overlapping_candidates(
                {}, uncontained_mser, frame.size(), kCandidateUnionMaxIou);

        const auto passes_mser_fallback_quality = [](const cv::Mat& bgr_crop) -> bool {
            cv::Mat crop_gray;
            cv::cvtColor(bgr_crop, crop_gray, cv::COLOR_BGR2GRAY);
            const ContrastFilter contrast;
            const EdgeDensityFilter edge;
            if (!contrast.accept(crop_gray) || !edge.accept(crop_gray)) {
                return false;
            }
            cv::Mat binary;
            cv::threshold(crop_gray, binary, 0.0, 255.0, cv::THRESH_BINARY | cv::THRESH_OTSU);
            cv::Mat inv_binary;
            cv::bitwise_not(binary, inv_binary);
            cv::Mat labels;
            const int fg_cc = std::max(0, cv::connectedComponents(binary, labels) - 1);
            const int bg_cc = std::max(0, cv::connectedComponents(inv_binary, labels) - 1);
            const int best_cc = std::max(fg_cc, bg_cc);
            const double long_px =
                static_cast<double>(std::max(crop_gray.cols, crop_gray.rows));
            return best_cc >= 2 && (static_cast<double>(best_cc) * 100.0 / long_px) >= 1.0;
        };

        std::vector<VerifiedCandidate> verified;
        verified.reserve(primary_neural.size() + fallback_mser.size());

        const auto verify_rect = [&](const cv::Rect& raw_rect,
                                     bool is_mser_fallback,
                                     VerifiedCandidate& out_cand) -> bool {
            const cv::Rect safe_rect = raw_rect & frame_bounds;
            const int long_side = std::max(safe_rect.width, safe_rect.height);
            const int short_side = std::min(safe_rect.width, safe_rect.height);
            if (long_side < kMinCropLongSide || short_side < kMinCropShortSide) {
                return false;
            }
            cv::Mat crop = frame(safe_rect).clone();
            if (!crop_has_nonzero_contrast(crop)) {
                return false;
            }
            if (is_mser_fallback && !passes_mser_fallback_quality(crop)) {
                return false;
            }
            const neural::GlyphVerification gv = vision.verify_and_embed_crop(
                crop.data, crop.cols, crop.rows, static_cast<int>(crop.step[0]));
            const float min_prob =
                is_mser_fallback ? kMinMserFallbackTextProb : kMinNeuralTextProb;
            if (!std::isfinite(gv.text_prob) || gv.text_prob < min_prob) {
                return false;
            }
            if (!normalize_glyph_embedding(gv.embedding, out_cand.unit_embedding)) {
                return false;
            }
            out_cand.rect = safe_rect;
            out_cand.crop = std::move(crop);
            return true;
        };

        for (const auto& rect : primary_neural) {
            VerifiedCandidate accepted;
            if (verify_rect(rect, /*is_mser_fallback=*/false, accepted)) {
                verified.push_back(std::move(accepted));
            }
        }
        for (const auto& rect : fallback_mser) {
            VerifiedCandidate accepted;
            if (verify_rect(rect, /*is_mser_fallback=*/true, accepted)) {
                verified.push_back(std::move(accepted));
            }
        }

        if (verified.size() > 1U) {
            std::vector<cv::Rect> v_rects;
            v_rects.reserve(verified.size());
            for (const auto& v : verified) {
                v_rects.push_back(v.rect);
            }
            std::vector<cv::Rect> merged_v = coalesce_horizontal_line_boxes(v_rects, frame.size());
            std::vector<cv::Rect> dedup_v;
            dedup_v.reserve(merged_v.size());
            for (std::size_t i = 0; i < merged_v.size(); ++i) {
                bool inside_larger = false;
                for (std::size_t j = 0; j < merged_v.size(); ++j) {
                    if (i == j) {
                        continue;
                    }
                    const double area_i =
                        static_cast<double>(merged_v[i].width) * static_cast<double>(merged_v[i].height);
                    const double area_j =
                        static_cast<double>(merged_v[j].width) * static_cast<double>(merged_v[j].height);
                    if (rect_containment_ratio(merged_v[i], merged_v[j]) >= 0.50 &&
                        (area_j > area_i || (area_j == area_i && j < i))) {
                        inside_larger = true;
                        break;
                    }
                }
                if (!inside_larger) {
                    dedup_v.push_back(merged_v[i]);
                }
            }
            if (dedup_v.size() < verified.size()) {
                std::vector<VerifiedCandidate> re_verified;
                re_verified.reserve(dedup_v.size());
                for (const auto& r : dedup_v) {
                    VerifiedCandidate cand;
                    if (verify_rect(r, /*is_mser_fallback=*/false, cand)) {
                        re_verified.push_back(std::move(cand));
                    }
                }
                if (!re_verified.empty()) {
                    verified = std::move(re_verified);
                }
            }
            std::ranges::sort(
                verified, [](const VerifiedCandidate& a, const VerifiedCandidate& b) noexcept {
                    return std::tie(a.rect.y, a.rect.x, a.rect.width, a.rect.height) <
                           std::tie(b.rect.y, b.rect.x, b.rect.width, b.rect.height);
                });
        }

        return verified;
    }

    [[nodiscard]] std::vector<cv::Mat> detect_and_filter_classical(
        const av::FrameBuffer& fb) const {
        const cv::Mat frame = extract_io::as_mat_view(fb);
        if (frame.empty()) {
            return {};
        }

        const std::vector<cv::Rect> text_rects = classical_detector.detect(frame);
        const cv::Rect frame_bounds(0, 0, frame.cols, frame.rows);

        std::vector<cv::Mat> passing;
        passing.reserve(text_rects.size());
        for (const auto& rect : text_rects) {
            const cv::Rect safe_rect = rect & frame_bounds;
            if (safe_rect.width < kMinCropLongSide || safe_rect.height < kMinCropShortSide) {
                continue;
            }

            cv::Mat crop = frame(safe_rect).clone();
            cv::Mat crop_gray;
            cv::cvtColor(crop, crop_gray, cv::COLOR_BGR2GRAY);

            const bool passed = std::ranges::all_of(
                filters, [&crop_gray](const std::unique_ptr<CropFilter>& filter) {
                    return filter->accept(crop_gray);
                });
            if (!passed) {
                continue;
            }

            passing.push_back(std::move(crop));
        }
        return passing;
    }

    [[nodiscard]] bool extract(const Ffmpeg& ff,
                               const fs::path& video_file,
                               const fs::path& output_dir) const {
        core::ScopedProfile total_prof("extract.text.total");

        av::FrameSampler sampler;
        if (!sampler.open(video_file)) {
            BOOST_LOG_TRIVIAL(error)
                << "Error: Could not open video " << core::to_utf8(video_file);
            return false;
        }

        double duration = sampler.duration_sec();
        if (duration <= 0.0) {
            duration = ff.duration(video_file);
        }
        if (duration <= 0.0) {
            BOOST_LOG_TRIVIAL(error)
                << "Error: Could not determine duration of " << core::to_utf8(video_file);
            return false;
        }

        const int num_candidates =
            std::max(1, static_cast<int>(duration / kSampleIntervalSec));

        BOOST_LOG_TRIVIAL(info) << std::format(
            "  [text] Duration: {:.2f} s, sampling {} frames for {} text detection",
            duration,
            num_candidates,
            neural_loaded ? "neural EN+JP" : "classical MSER");

        std::vector<double> timestamps;
        timestamps.reserve(static_cast<std::size_t>(num_candidates));
        for (const int i : std::views::iota(0, num_candidates)) {
            const double timestamp =
                (static_cast<double>(i) + kIntervalCenterOffset) * kSampleIntervalSec;
            if (timestamp >= duration) {
                break;
            }
            timestamps.push_back(timestamp);
        }

        if (timestamps.empty()) {
            BOOST_LOG_TRIVIAL(info)
                << "  [text] Extracted 0 unique text crops to " << core::to_utf8(output_dir);
            return false;
        }

        const std::size_t hw_threads = core::ThreadPool::default_thread_count();
        const std::size_t max_workers = neural_loaded
            ? std::clamp<std::size_t>(hw_threads / 2U, 1U, kMaxNeuralParallelFrames)
            : hw_threads;
        const std::size_t worker_count = std::min(timestamps.size(), max_workers);
        core::ThreadPool pool(worker_count);
        const std::size_t batch_size =
            std::max(kMinBatchSize, pool.worker_count() * kBatchWorkerMultiplier);

        CropDeduplicator classical_dedup(kClassicalDedupThreshold);
        std::vector<std::array<float, neural::kGlyphEmbedDim>> saved_embeddings;
        int text_count = 0;
        int written_count = 0;

        for (std::size_t offset = 0; offset < timestamps.size(); offset += batch_size) {
            const std::size_t count = std::min(batch_size, timestamps.size() - offset);
            const std::span<const double> batch_ts{timestamps.data() + offset, count};

            std::vector<av::FrameBuffer> decoded(count);
            {
                core::ScopedProfile decode_prof("extract.text.decode");
                [[maybe_unused]] const std::size_t got = sampler.sample_timestamps(
                    batch_ts, [&decoded](std::size_t local_idx, av::FrameBuffer&& fb) {
                        if (local_idx < decoded.size()) {
                            decoded[local_idx] = std::move(fb);
                        }
                    });
            }

            std::vector<PendingCrop> accepted;
            if (neural_loaded) {
                std::vector<std::vector<VerifiedCandidate>> batch_verified(decoded.size());
                {
                    core::ScopedProfile detect_prof("extract.text.detect_filter");
                    pool.parallel_for(
                        decoded.size(), [this, &decoded, &batch_verified](std::size_t local_idx) {
                            batch_verified[local_idx] = detect_and_verify_neural(decoded[local_idx]);
                        });
                }
                {
                    core::ScopedProfile dedup_prof("extract.text.dedup");
                    for (auto& frame_cands : batch_verified) {
                        for (auto& cand : frame_cands) {
                            const bool is_dup = std::ranges::any_of(
                                saved_embeddings,
                                [&cand](const auto& prev) noexcept {
                                    return cosine_dot_128(cand.unit_embedding, prev) >=
                                           kNeuralDedupCosineThreshold;
                                });
                            if (is_dup) {
                                continue;
                            }
                            saved_embeddings.push_back(cand.unit_embedding);
                            ++text_count;
                            fs::path dest = output_dir / core::format_zero_padded(
                                                             kTextPrefix,
                                                             text_count,
                                                             kIndexWidth,
                                                             kJpgExtension);
                            accepted.push_back(PendingCrop{std::move(dest), std::move(cand.crop)});
                        }
                    }
                }
            } else {
                std::vector<std::vector<cv::Mat>> batch_crops(decoded.size());
                {
                    core::ScopedProfile detect_prof("extract.text.detect_filter");
                    pool.parallel_for(
                        decoded.size(), [this, &decoded, &batch_crops](std::size_t local_idx) {
                            batch_crops[local_idx] = detect_and_filter_classical(decoded[local_idx]);
                        });
                }
                {
                    core::ScopedProfile dedup_prof("extract.text.dedup");
                    for (auto& frame_crops : batch_crops) {
                        for (auto& crop : frame_crops) {
                            if (!classical_dedup.try_add(crop)) {
                                continue;
                            }
                            ++text_count;
                            fs::path dest = output_dir / core::format_zero_padded(
                                                             kTextPrefix,
                                                             text_count,
                                                             kIndexWidth,
                                                             kJpgExtension);
                            accepted.push_back(PendingCrop{std::move(dest), std::move(crop)});
                        }
                    }
                }
            }

            if (accepted.empty()) {
                continue;
            }

            std::vector<std::uint8_t> write_ok(accepted.size(), 0U);
            {
                core::ScopedProfile write_prof("extract.text.write");
                pool.parallel_for(accepted.size(), [&accepted, &write_ok](std::size_t i) {
                    write_ok[i] =
                        extract_io::write_jpeg(accepted[i].dest, accepted[i].crop) ? 1U : 0U;
                });
            }

            for (const std::size_t i : std::views::iota(std::size_t{0}, write_ok.size())) {
                if (write_ok[i] != 0U) {
                    ++written_count;
                } else {
                    BOOST_LOG_TRIVIAL(warning)
                        << "  [text] Warning: Failed to write crop "
                        << core::to_utf8(accepted[i].dest);
                }
            }
        }

        BOOST_LOG_TRIVIAL(info) << "  [text] Extracted " << written_count
                                << " unique text crops to " << core::to_utf8(output_dir);
        return written_count > 0;
    }
};

TextCropExtractor::TextCropExtractor() : impl_(std::make_unique<Impl>(fs::path{})) {}

TextCropExtractor::TextCropExtractor(const fs::path& neural_model_path)
    : impl_(std::make_unique<Impl>(neural_model_path)) {}

TextCropExtractor::~TextCropExtractor() = default;
TextCropExtractor::TextCropExtractor(TextCropExtractor&&) noexcept = default;
TextCropExtractor& TextCropExtractor::operator=(TextCropExtractor&&) noexcept = default;

bool TextCropExtractor::is_neural_loaded() const noexcept {
    return impl_ && impl_->neural_loaded;
}

bool TextCropExtractor::is_valid() const noexcept {
    return impl_ && impl_->is_valid();
}

bool TextCropExtractor::run(const Ffmpeg& ff,
                            const fs::path& video,
                            const fs::path& video_out_dir) {
    if (!impl_ || !impl_->is_valid()) {
        BOOST_LOG_TRIVIAL(error)
            << "Error: Invalid or unreadable neural vision model for text extraction.";
        return false;
    }

    const fs::path output_dir = video_out_dir / "text";
    fs::create_directories(output_dir);

    if (!impl_->extract(ff, video, output_dir)) {
        BOOST_LOG_TRIVIAL(warning)
            << "Warning: Failed to extract text frames from "
            << core::to_utf8(video.filename());
        return false;
    }
    return true;
}
