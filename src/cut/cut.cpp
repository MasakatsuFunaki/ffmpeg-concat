#include "cut.h"

#include "av/frame_sampler.h"
#include "av/media_probe.h"
#include "av/transcoder.h"
#include "core/format_util.h"
#include "core/path_util.h"
#include "core/scoped_handle.h"
#include "core/thread_pool.h"
#include "ffmpeg/progress_reporter.h"
#include "neural/vision_suite.h"

#include <boost/program_options.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <iterator>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

namespace po = boost::program_options;

namespace {

constexpr double kMinGapSec = 0.01;
constexpr double kDefaultMinDeadAirSec = 0.75;
constexpr double kIntervalMergeEpsSec = 1.0e-4;
constexpr int kMinBlurBlock = 2;
constexpr int kDefaultBlurStrength = 30;
constexpr int kMinEvenBoxSide = 4;

constexpr double kRegionSampleStepSec = 0.25;  // ~4 fps spatial region tracking
constexpr double kTemporalPadSec = 0.12;
constexpr double kTrackMaxTimeGapSec = 0.55;
constexpr double kSpatialPadFraction = 0.08;
constexpr int kMinSpatialPadPx = 4;
constexpr double kIntraFrameMergeIou = 0.20;
constexpr double kTrackMergeIou = 0.25;
constexpr double kTrackMaxCenterShiftFrac = 0.45;
constexpr double kTrackMaxAreaGrowth = 1.85;
constexpr double kGroupCoalesceIou = 0.72;
constexpr std::size_t kMaxBlurFilterGroups = 48;
constexpr std::size_t kMaxNeuralParallelFrames = 4;
constexpr std::size_t kSampleBatchSize = 16;

[[nodiscard]] constexpr bool is_ascii_space(unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}

[[nodiscard]] std::string trim_and_lower_ascii(std::string_view sv) {
    std::size_t first = 0;
    while (first < sv.size() && is_ascii_space(static_cast<unsigned char>(sv[first]))) {
        ++first;
    }
    std::size_t last = sv.size();
    while (last > first && is_ascii_space(static_cast<unsigned char>(sv[last - 1]))) {
        --last;
    }
    std::string out;
    out.reserve(last - first);
    for (std::size_t i = first; i < last; ++i) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(sv[i]))));
    }
    return out;
}

[[nodiscard]] bool is_whitespace_only(std::string_view sv) noexcept {
    return sv.empty() || std::ranges::all_of(sv, [](char ch) noexcept {
               return is_ascii_space(static_cast<unsigned char>(ch));
           });
}

[[nodiscard]] std::optional<std::uint8_t> parse_blur_region_mask(std::string_view target) noexcept {
    if (target == "faces") {
        return neural::kMaskFace;
    }
    if (target == "text") {
        return neural::kMaskText;
    }
    if (target == "chat") {
        return neural::kMaskChatHud;
    }
    if (target == "all") {
        return neural::kMaskAll;
    }
    return std::nullopt;
}

struct Box2D {
    int x1 = 0;
    int y1 = 0;
    int x2 = 0;
    int y2 = 0;

    [[nodiscard]] constexpr int width() const noexcept { return std::max(0, x2 - x1); }
    [[nodiscard]] constexpr int height() const noexcept { return std::max(0, y2 - y1); }
    [[nodiscard]] constexpr double area() const noexcept {
        return static_cast<double>(width()) * static_cast<double>(height());
    }
};

[[nodiscard]] Box2D union_box(const Box2D& a, const Box2D& b) noexcept {
    return Box2D{
        .x1 = std::min(a.x1, b.x1),
        .y1 = std::min(a.y1, b.y1),
        .x2 = std::max(a.x2, b.x2),
        .y2 = std::max(a.y2, b.y2),
    };
}

[[nodiscard]] double box_iou(const Box2D& a, const Box2D& b) noexcept {
    const int ix1 = std::max(a.x1, b.x1);
    const int iy1 = std::max(a.y1, b.y1);
    const int ix2 = std::min(a.x2, b.x2);
    const int iy2 = std::min(a.y2, b.y2);
    if (ix2 <= ix1 || iy2 <= iy1) {
        return 0.0;
    }
    const double inter = static_cast<double>(ix2 - ix1) * static_cast<double>(iy2 - iy1);
    const double uni = a.area() + b.area() - inter;
    return (uni > 0.0) ? (inter / uni) : 0.0;
}

[[nodiscard]] double box_containment(const Box2D& a, const Box2D& b) noexcept {
    const int ix1 = std::max(a.x1, b.x1);
    const int iy1 = std::max(a.y1, b.y1);
    const int ix2 = std::min(a.x2, b.x2);
    const int iy2 = std::min(a.y2, b.y2);
    if (ix2 <= ix1 || iy2 <= iy1) {
        return 0.0;
    }
    const double inter = static_cast<double>(ix2 - ix1) * static_cast<double>(iy2 - iy1);
    const double min_area = std::min(a.area(), b.area());
    return (min_area > 0.0) ? (inter / min_area) : 0.0;
}

[[nodiscard]] std::optional<Box2D> clamp_even_box(
    const Box2D& raw, int frame_w, int frame_h) noexcept {
    const int even_fw = frame_w & ~1;
    const int even_fh = frame_h & ~1;
    if (even_fw < kMinEvenBoxSide || even_fh < kMinEvenBoxSide) {
        return std::nullopt;
    }

    int x1 = std::clamp(raw.x1, 0, even_fw - kMinEvenBoxSide) & ~1;
    int y1 = std::clamp(raw.y1, 0, even_fh - kMinEvenBoxSide) & ~1;
    int x2 = (std::clamp(raw.x2, x1 + kMinEvenBoxSide, even_fw) + 1) & ~1;
    int y2 = (std::clamp(raw.y2, y1 + kMinEvenBoxSide, even_fh) + 1) & ~1;
    x2 = std::min(x2, even_fw);
    y2 = std::min(y2, even_fh);

    if (x2 - x1 < kMinEvenBoxSide) {
        x1 = std::max(0, x2 - kMinEvenBoxSide) & ~1;
    }
    if (y2 - y1 < kMinEvenBoxSide) {
        y1 = std::max(0, y2 - kMinEvenBoxSide) & ~1;
    }
    if (x2 - x1 < kMinEvenBoxSide || y2 - y1 < kMinEvenBoxSide) {
        return std::nullopt;
    }
    return Box2D{x1, y1, x2, y2};
}

[[nodiscard]] std::vector<Box2D> pad_and_merge_frame_boxes(
    std::span<const neural::DetectedBox> detections, int frame_w, int frame_h) {
    std::vector<Box2D> padded;
    padded.reserve(detections.size());
    for (const auto& det : detections) {
        if (det.width <= 0 || det.height <= 0) {
            continue;
        }
        const int pad_x = std::max(
            kMinSpatialPadPx,
            static_cast<int>(std::lround(static_cast<double>(det.width) * kSpatialPadFraction)));
        const int pad_y = std::max(
            kMinSpatialPadPx,
            static_cast<int>(std::lround(static_cast<double>(det.height) * kSpatialPadFraction)));
        const Box2D candidate{
            .x1 = det.x - pad_x,
            .y1 = det.y - pad_y,
            .x2 = det.x + det.width + pad_x,
            .y2 = det.y + det.height + pad_y,
        };
        if (const auto even = clamp_even_box(candidate, frame_w, frame_h)) {
            padded.push_back(*even);
        }
    }

    std::vector<Box2D> merged;
    std::vector<std::uint8_t> used(padded.size(), 0U);
    for (std::size_t i = 0; i < padded.size(); ++i) {
        if (used[i] != 0U) {
            continue;
        }
        Box2D cur = padded[i];
        used[i] = 1U;
        bool changed = true;
        while (changed) {
            changed = false;
            for (std::size_t j = i + 1; j < padded.size(); ++j) {
                if (used[j] != 0U) {
                    continue;
                }
                if (box_iou(cur, padded[j]) >= kIntraFrameMergeIou ||
                    box_containment(cur, padded[j]) >= 0.60) {
                    if (const auto even = clamp_even_box(union_box(cur, padded[j]), frame_w, frame_h)) {
                        cur = *even;
                        used[j] = 1U;
                        changed = true;
                    }
                }
            }
        }
        merged.push_back(cur);
    }
    return merged;
}

struct TimeSpan {
    double start = 0.0;
    double end = 0.0;
};

[[nodiscard]] std::vector<TimeSpan> merge_time_spans(std::vector<TimeSpan> spans) {
    spans.erase(
        std::remove_if(spans.begin(), spans.end(), [](const TimeSpan& s) noexcept {
            return !std::isfinite(s.start) || !std::isfinite(s.end) || s.end <= s.start;
        }),
        spans.end());
    if (spans.empty()) {
        return {};
    }

    std::ranges::sort(spans, [](const TimeSpan& a, const TimeSpan& b) noexcept {
        return std::tie(a.start, a.end) < std::tie(b.start, b.end);
    });

    std::vector<TimeSpan> merged;
    merged.reserve(spans.size());
    merged.push_back(spans.front());
    for (std::size_t i = 1; i < spans.size(); ++i) {
        TimeSpan& back = merged.back();
        if (spans[i].start <= back.end + kIntervalMergeEpsSec) {
            back.end = std::max(back.end, spans[i].end);
        } else {
            merged.push_back(spans[i]);
        }
    }
    return merged;
}

struct SampleSlice {
    std::size_t window_idx = 0;
    double sample_ts = 0.0;
    double t0 = 0.0;
    double t1 = 0.0;
};

struct RegionTrack {
    std::size_t window_idx = 0;
    double t0 = 0.0;
    double t1 = 0.0;
    Box2D box;
    double anchor_area = 0.0;
};

struct SpatialBlurGroup {
    Box2D box;
    std::vector<TimeSpan> spans;
};

[[nodiscard]] std::vector<SpatialBlurGroup> coalesce_tracks_into_groups(
    std::span<const RegionTrack> tracks, int frame_w, int frame_h) {
    std::vector<SpatialBlurGroup> groups;
    for (const auto& tr : tracks) {
        bool attached = false;
        for (auto& grp : groups) {
            if (box_iou(grp.box, tr.box) >= kGroupCoalesceIou) {
                if (const auto even = clamp_even_box(union_box(grp.box, tr.box), frame_w, frame_h)) {
                    grp.box = *even;
                    grp.spans.push_back(TimeSpan{tr.t0, tr.t1});
                    attached = true;
                    break;
                }
            }
        }
        if (!attached) {
            groups.push_back(SpatialBlurGroup{
                .box = tr.box,
                .spans = {TimeSpan{tr.t0, tr.t1}},
            });
        }
    }

    // Keep the libavfilter graph compact even on long multi-target clips.
    while (groups.size() > kMaxBlurFilterGroups) {
        std::size_t best_i = 0;
        std::size_t best_j = 1;
        double best_cost = 1.0e30;
        for (std::size_t i = 0; i < groups.size(); ++i) {
            for (std::size_t j = i + 1; j < groups.size(); ++j) {
                const Box2D u = union_box(groups[i].box, groups[j].box);
                const double cost = u.area() - std::max(groups[i].box.area(), groups[j].box.area());
                if (cost < best_cost) {
                    best_cost = cost;
                    best_i = i;
                    best_j = j;
                }
            }
        }
        if (const auto even = clamp_even_box(
                union_box(groups[best_i].box, groups[best_j].box), frame_w, frame_h)) {
            groups[best_i].box = *even;
        }
        groups[best_i].spans.insert(groups[best_i].spans.end(),
                                    groups[best_j].spans.begin(),
                                    groups[best_j].spans.end());
        groups.erase(groups.begin() + static_cast<std::ptrdiff_t>(best_j));
    }

    for (auto& grp : groups) {
        grp.spans = merge_time_spans(std::move(grp.spans));
    }
    groups.erase(
        std::remove_if(groups.begin(), groups.end(), [](const SpatialBlurGroup& g) noexcept {
            return g.spans.empty() || g.box.width() < kMinEvenBoxSide ||
                   g.box.height() < kMinEvenBoxSide;
        }),
        groups.end());
    return groups;
}

[[nodiscard]] std::string format_enable_spans(std::span<const TimeSpan> spans) {
    return core::join(
        spans | std::views::transform([](const TimeSpan& sp) {
            return std::format("between(t,{},{})",
                               core::format_fixed(sp.start),
                               core::format_fixed(sp.end));
        }),
        "+");
}

}  // namespace

std::string CutApp::name() const { return "Cut Video"; }

void CutApp::define_options(po::options_description& desc) {
    desc.add_options()
        ("input,i",       po::value<std::string>()->required(),                         "Input video file (relative or absolute path)")
        ("start,s",       po::value<std::vector<double>>()->multitoken(),               "Start(s) of interval(s) to process (seconds, space-separated)")
        ("end,e",         po::value<std::vector<double>>()->multitoken(),               "End(s) of interval(s) to process (seconds, space-separated)")
        ("output,o",      po::value<std::string>()->default_value(""),                  "Output file path (default: input directory)")
        ("blur,b",        "Apply pixelized blur instead of cutting (keeps the intervals, pixelizes them)")
        ("blur-region",   po::value<std::string>(),                                     "Pixelize only detected neural regions: faces, text, chat, or all (implies blur mode)")
        ("blur-strength", po::value<int>()->default_value(kDefaultBlurStrength),        "Pixelization block size (higher = more pixelated)")
        ("sound-off",     "Mute audio during blurred intervals (only with --blur or --blur-region)")
        ("auto-dead-air", "Auto-detect dead-air intervals (black screens, loading bars, static freezes) via neural vision")
        ("min-dead-air",  po::value<double>()->default_value(kDefaultMinDeadAirSec),    "Minimum dead-air interval duration in seconds for --auto-dead-air (default: 0.75)")
        ("neural-model",  po::value<std::string>(),                                     "Path to custom FFNZ/FFNV v1 (.ffnv) vision model bundle")
    ;
}

std::string CutApp::extra_help() const {
    return "\nModes:\n"
           "  Default:               Cuts out the intervals and reassembles the remaining parts (stream copy).\n"
           "  --auto-dead-air:       Auto-detects black fades, loading screens, and static freezes to cut (or --blur).\n"
           "  --blur:                Pixelizes the intervals instead of removing them.\n"
           "  --blur-region <type>:  Pixelizes only detected regions (faces, text, chat, all) while keeping the rest crisp.\n"
           "\nMultiple intervals: use space-separated values\n"
           "  -s 4 15 30 -e 8 20 35   (three intervals: [4,8], [15,20], [30,35])";
}

int CutApp::execute(const po::variables_map& vm) {
    const fs::path input_file = fs::absolute(core::from_utf8(vm["input"].as<std::string>()));
    const bool has_start = vm.count("start") > 0;
    const bool has_end = vm.count("end") > 0;
    const bool auto_dead_air = vm.count("auto-dead-air") > 0;
    const bool has_blur_region = vm.count("blur-region") > 0;
    const bool has_min_dead_air = !vm["min-dead-air"].defaulted();
    const bool has_neural_model = vm.count("neural-model") > 0;
    const bool use_blur_flag = vm.count("blur") > 0;
    const bool use_blur = use_blur_flag || has_blur_region;
    const int blur_strength = vm["blur-strength"].as<int>();
    const double min_dead_air = vm["min-dead-air"].as<double>();
    const bool sound_off = vm.count("sound-off") > 0;
    const std::string out_str = vm["output"].as<std::string>();

    if (has_start != has_end) {
        BOOST_LOG_TRIVIAL(error)
            << "Error: Both --start (-s) and --end (-e) must be specified together.";
        return 1;
    }

    if (!has_start && !auto_dead_air && !has_blur_region) {
        BOOST_LOG_TRIVIAL(error)
            << "Error: Specify --start/-s and --end/-e, --auto-dead-air, or --blur-region.";
        return 1;
    }

    if (auto_dead_air && has_start) {
        BOOST_LOG_TRIVIAL(error)
            << "Error: --auto-dead-air cannot be combined with manual --start/-s or --end/-e.";
        return 1;
    }

    if (has_min_dead_air && !auto_dead_air) {
        BOOST_LOG_TRIVIAL(error) << "Error: --min-dead-air requires --auto-dead-air.";
        return 1;
    }

    if (!std::isfinite(min_dead_air) || min_dead_air <= 0.0) {
        BOOST_LOG_TRIVIAL(error) << std::format(
            "Error: --min-dead-air must be positive (got {}).", min_dead_air);
        return 1;
    }

    std::string blur_region_label;
    std::uint8_t blur_region_mask = 0U;
    if (has_blur_region) {
        blur_region_label = trim_and_lower_ascii(vm["blur-region"].as<std::string>());
        const auto parsed_mask = parse_blur_region_mask(blur_region_label);
        if (!parsed_mask) {
            BOOST_LOG_TRIVIAL(error) << std::format(
                "Error: Invalid --blur-region target '{}'. Expected faces, text, chat, or all.",
                vm["blur-region"].as<std::string>());
            return 1;
        }
        blur_region_mask = *parsed_mask;
    }

    const bool needs_neural = auto_dead_air || has_blur_region;
    if (has_neural_model && !needs_neural) {
        BOOST_LOG_TRIVIAL(error)
            << "Error: --neural-model requires --auto-dead-air or --blur-region.";
        return 1;
    }

    fs::path neural_model_path;
    if (has_neural_model) {
        const std::string raw_neural = vm["neural-model"].as<std::string>();
        if (is_whitespace_only(raw_neural)) {
            BOOST_LOG_TRIVIAL(error) << "Error: --neural-model requires a valid file path.";
            return 1;
        }
        neural_model_path = fs::absolute(core::from_utf8(raw_neural));
        std::error_code ec;
        if (!fs::is_regular_file(neural_model_path, ec) || ec) {
            BOOST_LOG_TRIVIAL(error)
                << "Error: Neural model file does not exist: "
                << core::to_utf8(neural_model_path);
            return 1;
        }
    }

    std::vector<Interval> intervals;
    if (has_start) {
        const auto starts = vm["start"].as<std::vector<double>>();
        const auto ends = vm["end"].as<std::vector<double>>();

        if (starts.size() != ends.size()) {
            BOOST_LOG_TRIVIAL(error) << std::format(
                "Error: Number of start times ({}) must match number of end times ({}).",
                starts.size(), ends.size());
            return 1;
        }

        intervals = parse_intervals(starts, ends);
        if (intervals.empty()) {
            return 1;
        }
    }

    if (!fs::exists(input_file) || !fs::is_regular_file(input_file)) {
        BOOST_LOG_TRIVIAL(error) << "Error: Input file does not exist: " << core::to_utf8(input_file);
        return 1;
    }

    Ffmpeg runner;
    BOOST_LOG_TRIVIAL(info) << "Probing video duration...";
    const double duration = runner.duration(input_file);
    if (duration < 0.0 || (needs_neural && duration <= 0.0)) {
        BOOST_LOG_TRIVIAL(error) << "Error: Could not determine video duration.";
        return 1;
    }

    BOOST_LOG_TRIVIAL(info) << std::format("Video duration: {:.2f} s", duration);

    for (auto& iv : intervals) {
        if (iv.start >= duration) {
            BOOST_LOG_TRIVIAL(error) << std::format(
                "Error: Start time ({} s) is beyond video duration ({} s).",
                iv.start, duration);
            return 1;
        }
        if (iv.end > duration) {
            BOOST_LOG_TRIVIAL(warning) << std::format(
                "Warning: End time ({} s) exceeds duration. Clamping to {} s.",
                iv.end, duration);
            iv.end = duration;
        }
    }

    neural::VisionSuite vision;
    if (needs_neural) {
        if (!vision.load(neural_model_path) || !vision.is_loaded()) {
            if (has_neural_model) {
                BOOST_LOG_TRIVIAL(error)
                    << "Error: Failed to load valid FFNV v1 neural vision model from: "
                    << core::to_utf8(neural_model_path);
            } else {
                BOOST_LOG_TRIVIAL(error)
                    << "Error: Failed to load companion neural vision model "
                       "(neural_models.dll / neural_models.ffnv).";
            }
            return 1;
        }
    }

    if (auto_dead_air) {
        BOOST_LOG_TRIVIAL(info) << std::format(
            "Scanning video for dead-air intervals (>= {:.2f} s)...", min_dead_air);
        const auto detected = vision.detect_dead_air_intervals(input_file, min_dead_air);

        std::vector<TimeSpan> raw_spans;
        raw_spans.reserve(detected.size());
        for (const auto& d : detected) {
            if (!std::isfinite(d.start) || !std::isfinite(d.end)) {
                continue;
            }
            const double s = std::max(0.0, d.start);
            const double e = std::min(duration, d.end);
            if (e > s) {
                raw_spans.push_back(TimeSpan{s, e});
            }
        }

        const auto merged_spans = merge_time_spans(std::move(raw_spans));
        intervals.clear();
        for (const auto& sp : merged_spans) {
            if ((sp.end - sp.start) + kIntervalMergeEpsSec >= std::min(min_dead_air, duration)) {
                intervals.push_back(Interval{sp.start, sp.end});
            }
        }

        if (intervals.empty()) {
            BOOST_LOG_TRIVIAL(error) << std::format(
                "Error: No dead-air intervals (>= {:.2f} s) detected in {}.",
                min_dead_air, core::to_utf8(input_file.filename()));
            return 1;
        }

        bool any_kept = false;
        double check_prev = 0.0;
        for (const auto& iv : intervals) {
            if (iv.start - check_prev > kMinGapSec) {
                any_kept = true;
                break;
            }
            check_prev = iv.end;
        }
        if (!any_kept && (duration - check_prev <= kMinGapSec)) {
            BOOST_LOG_TRIVIAL(error)
                << "Error: Detected dead-air intervals cover the entire video. Nothing left to keep.";
            return 1;
        }
    }

    fs::path output_file;
    if (out_str.empty()) {
        const fs::path parent = input_file.parent_path();
        const std::string stem = core::to_utf8(input_file.stem());
        const std::string ext = core::to_utf8(input_file.extension());
        const std::string_view tag = use_blur ? "_blur_" : "_cut_";
        const std::string timestamp = media::current_timestamp();
        output_file = parent / core::from_utf8(std::format("{}{}{}{}", stem, tag, timestamp, ext));
        for (std::size_t n = 1; fs::exists(output_file); ++n) {
            output_file =
                parent / core::from_utf8(std::format("{}{}{}_{}{}", stem, tag, timestamp, n, ext));
        }
    } else {
        output_file = fs::absolute(core::from_utf8(out_str));
    }

    if (has_blur_region) {
        const bool explicit_windows = !intervals.empty();
        std::vector<Interval> windows = intervals;
        if (windows.empty()) {
            windows.push_back(Interval{0.0, duration});
        }

        if (output_file.has_parent_path()) {
            fs::create_directories(output_file.parent_path());
        }
        const bool existed_before = fs::exists(output_file);
        auto remove_partial_output = core::make_scope_guard([&output_file, existed_before]() noexcept {
            if (!existed_before) {
                std::error_code ec;
                fs::remove(output_file, ec);
            }
        });

        const bool ok = run_region_blur(input_file,
                                        output_file,
                                        windows,
                                        explicit_windows,
                                        vision,
                                        blur_region_mask,
                                        blur_region_label,
                                        blur_strength,
                                        sound_off,
                                        duration);
        if (!ok) {
            BOOST_LOG_TRIVIAL(error) << "Error: Spatial region blur failed.";
            return 1;
        }
        remove_partial_output.dismiss();
        media::log_output_size(output_file);
        return 0;
    }

    const std::string interval_list = core::join(
        intervals | std::views::transform([](const Interval& iv) {
            return std::format("[{}, {}]", iv.start, iv.end);
        }),
        " ");

    if (use_blur) {
        BOOST_LOG_TRIVIAL(info) << std::format(
            "Pixelizing {} interval(s): {} s (block size: {}{})",
            intervals.size(), interval_list, blur_strength,
            sound_off ? ", sound off" : "");

        if (output_file.has_parent_path()) {
            fs::create_directories(output_file.parent_path());
        }
        const bool existed_before = fs::exists(output_file);
        auto remove_partial_output = core::make_scope_guard([&output_file, existed_before]() noexcept {
            if (!existed_before) {
                std::error_code ec;
                fs::remove(output_file, ec);
            }
        });

        BOOST_LOG_TRIVIAL(info) << "Applying pixelization filter...";
        const bool ok =
            run_blur(input_file, output_file, intervals, blur_strength, sound_off, duration);
        if (!ok) {
            BOOST_LOG_TRIVIAL(error) << "Error: Blur filter failed.";
            return 1;
        }
        remove_partial_output.dismiss();
        media::log_output_size(output_file);
        return 0;
    }

    BOOST_LOG_TRIVIAL(info) << std::format(
        "Cutting out {} interval(s): {} s", intervals.size(), interval_list);

    // Compute kept gaps between sorted intervals before creating directories or temp files.
    std::vector<Interval> kept_gaps;
    kept_gaps.reserve(intervals.size());
    double prev_end = 0.0;
    for (const auto& iv : intervals) {
        if (iv.start - prev_end > kMinGapSec) {
            kept_gaps.push_back(Interval{prev_end, iv.start});
        }
        prev_end = iv.end;
    }
    const bool has_tail = (duration - prev_end > kMinGapSec);

    if (kept_gaps.empty() && !has_tail) {
        BOOST_LOG_TRIVIAL(error) << "Error: The intervals cover the entire video. Nothing left to keep.";
        return 1;
    }

    const fs::path temp_dir = output_file.parent_path();
    if (!temp_dir.empty()) {
        fs::create_directories(temp_dir);
    }

    const bool existed_before = fs::exists(output_file);
    std::vector<fs::path> kept_parts;
    kept_parts.reserve(kept_gaps.size() + (has_tail ? 1 : 0));

    auto cleanup_parts = core::make_scope_guard([&kept_parts]() noexcept {
        std::error_code ec;
        for (const auto& part : kept_parts) {
            fs::remove(part, ec);
        }
    });

    for (std::size_t i = 0; i < kept_gaps.size(); ++i) {
        const auto& gap = kept_gaps[i];
        const fs::path part = temp_dir / std::format("_cut_part_{}.mp4", i);
        BOOST_LOG_TRIVIAL(info) << std::format(
            "Extracting segment [{}, {}] s ...", gap.start, gap.end);
        kept_parts.push_back(part);
        if (!runner.run_segment(input_file, part, gap.start, gap.end)) {
            BOOST_LOG_TRIVIAL(error) << std::format(
                "Error: Failed to extract segment [{}, {}].", gap.start, gap.end);
            return 1;
        }
    }

    if (has_tail) {
        const fs::path part = temp_dir / "_cut_part_last.mp4";
        BOOST_LOG_TRIVIAL(info) << std::format(
            "Extracting segment [{}, {}] s ...", prev_end, duration);
        kept_parts.push_back(part);
        if (!runner.run_segment(input_file, part, prev_end, -1.0)) {
            BOOST_LOG_TRIVIAL(error) << "Error: Failed to extract final segment.";
            return 1;
        }
    }

    auto remove_partial_output = core::make_scope_guard([&output_file, existed_before]() noexcept {
        if (!existed_before) {
            std::error_code ec;
            fs::remove(output_file, ec);
        }
    });

    bool ok = false;
    if (kept_parts.size() == 1) {
        std::error_code ec;
        fs::rename(kept_parts[0], output_file, ec);
        if (!ec) {
            cleanup_parts.dismiss();
            ok = true;
        } else {
            ec.clear();
            ok = fs::copy_file(kept_parts[0], output_file,
                               fs::copy_options::overwrite_existing, ec);
        }
    } else {
        BOOST_LOG_TRIVIAL(info) << std::format("Reassembling {} parts...", kept_parts.size());
        const double cut_duration = std::transform_reduce(
            intervals.begin(), intervals.end(), 0.0, std::plus<>{},
            [](const Interval& iv) noexcept { return iv.length(); });
        const double kept_duration = std::max(0.0, duration - cut_duration);
        IndicatorsProgressReporter rep;
        ok = runner.concat(kept_parts, output_file, kept_duration, rep);
    }

    if (!ok) {
        BOOST_LOG_TRIVIAL(error) << "Error: Failed to produce output file.";
        return 1;
    }

    remove_partial_output.dismiss();
    media::log_output_size(output_file);
    return 0;
}

std::vector<CutApp::Interval> CutApp::parse_intervals(std::span<const double> starts,
                                                      std::span<const double> ends) {
    if (starts.size() != ends.size() || starts.empty()) {
        return {};
    }

    std::vector<Interval> intervals;
    intervals.reserve(starts.size());

    for (std::size_t i = 0; i < starts.size(); ++i) {
        const double s = starts[i];
        const double e = ends[i];
        if (!std::isfinite(s) || !std::isfinite(e) || s < 0.0 || e < 0.0) {
            BOOST_LOG_TRIVIAL(error) << "Error: Start and end times must be non-negative.";
            return {};
        }
        if (s >= e) {
            BOOST_LOG_TRIVIAL(error) << std::format(
                "Error: Start time ({}) must be less than end time ({}) for interval {}.",
                s, e, i + 1);
            return {};
        }
        intervals.push_back(Interval{s, e});
    }

    std::ranges::sort(intervals);

    if (const auto overlap = std::ranges::adjacent_find(
            intervals,
            [](const Interval& lhs, const Interval& rhs) noexcept { return rhs.start < lhs.end; });
        overlap != intervals.end()) {
        const auto& next = *std::next(overlap);
        BOOST_LOG_TRIVIAL(error) << std::format(
            "Error: Intervals overlap: [{},{}] and [{},{}].",
            overlap->start, overlap->end, next.start, next.end);
        return {};
    }

    return intervals;
}

bool CutApp::run_blur(const fs::path& input_file,
                      const fs::path& output_file,
                      std::span<const Interval> intervals,
                      int blur_strength,
                      bool sound_off,
                      double duration_sec) {
    const int block = std::max(kMinBlurBlock, blur_strength);

    // Classic-locale decimals are required because libavfilter parses expressions under LC_NUMERIC="C".
    const std::string enable_expr = core::join(
        intervals | std::views::transform([](const Interval& iv) {
            return std::format("between(t,{},{})",
                               core::format_fixed(iv.start),
                               core::format_fixed(iv.end));
        }),
        "+");
    const std::string enable = std::format("enable='{}'", enable_expr);

    const std::string video_chain = std::format(
        "split[a][b];"
        "[b]gblur=sigma=1:{0},"
        "scale=iw/{1}:ih/{1},"
        "scale=iw*{1}:ih*{1}:flags=neighbor[px];"
        "[a][px]overlay=0:0:{0}",
        enable, block);

    const bool has_audio = av::probe(input_file).has_audio;
    const bool mute_audio = sound_off && has_audio;
    if (sound_off && !has_audio) {
        BOOST_LOG_TRIVIAL(info) << "Input has no audio stream; ignoring --sound-off.";
    }

    std::string filter_description = std::format("[in0v]{}[outv]", video_chain);
    if (mute_audio) {
        // Muting is a filter, so audio must be decoded and re-encoded.
        filter_description += std::format(";[in0a]volume=0:{}[outa]", enable);
    }

    const av::TranscodeRequest req{
        .inputs = {input_file},
        .output = output_file,
        .filter_description = std::move(filter_description),
        .video_encoder = "libx264",
        .video_options = {},
        .audio_copy = has_audio && !sound_off,
    };

    BOOST_LOG_TRIVIAL(info) << "Filter graph: " << req.filter_description;

    IndicatorsProgressReporter rep;
    return av::transcode(req, rep, duration_sec);
}

bool CutApp::run_region_blur(const fs::path& input_file,
                             const fs::path& output_file,
                             std::span<const Interval> active_windows,
                             bool explicit_windows,
                             const neural::VisionSuite& vision,
                             std::uint8_t class_mask,
                             std::string_view target_label,
                             int blur_strength,
                             bool sound_off,
                             double duration_sec) {
    av::FrameSampler sampler;
    if (!sampler.open(input_file)) {
        BOOST_LOG_TRIVIAL(error)
            << "Error: Could not open video for region detection: " << core::to_utf8(input_file);
        return false;
    }

    const int frame_w = sampler.width();
    const int frame_h = sampler.height();
    if (frame_w < kMinEvenBoxSide || frame_h < kMinEvenBoxSide) {
        BOOST_LOG_TRIVIAL(error) << "Error: Video dimensions too small for spatial blur.";
        return false;
    }

    std::vector<SampleSlice> slices;
    for (std::size_t w_idx = 0; w_idx < active_windows.size(); ++w_idx) {
        const Interval& win = active_windows[w_idx];
        if (win.length() <= 0.0) {
            continue;
        }
        const int steps = std::max(1, static_cast<int>(std::ceil(win.length() / kRegionSampleStepSec)));
        const double step_sec = win.length() / static_cast<double>(steps);
        for (int k = 0; k < steps; ++k) {
            const double raw_t0 = win.start + static_cast<double>(k) * step_sec;
            const double raw_t1 = win.start + static_cast<double>(k + 1) * step_sec;
            const double sample_ts = std::clamp(
                0.5 * (raw_t0 + raw_t1), 0.0, std::max(0.0, duration_sec - 1.0e-3));
            const double padded_t0 = std::max(win.start, raw_t0 - kTemporalPadSec);
            const double padded_t1 = std::min(win.end, raw_t1 + kTemporalPadSec);
            slices.push_back(SampleSlice{
                .window_idx = w_idx,
                .sample_ts = sample_ts,
                .t0 = padded_t0,
                .t1 = padded_t1,
            });
        }
    }

    BOOST_LOG_TRIVIAL(info) << std::format(
        "Scanning {} frame sample(s) for '{}' regions...", slices.size(), target_label);

    const std::size_t hw_threads = core::ThreadPool::default_thread_count();
    const std::size_t worker_count = std::min<std::size_t>(
        std::max<std::size_t>(1U, slices.size()),
        std::clamp<std::size_t>(hw_threads / 2U, 1U, kMaxNeuralParallelFrames));
    core::ThreadPool pool(worker_count);

    std::vector<std::vector<Box2D>> per_slice_boxes(slices.size());
    for (std::size_t offset = 0; offset < slices.size(); offset += kSampleBatchSize) {
        const std::size_t count = std::min(kSampleBatchSize, slices.size() - offset);
        std::vector<double> batch_ts(count);
        for (std::size_t i = 0; i < count; ++i) {
            batch_ts[i] = slices[offset + i].sample_ts;
        }

        std::vector<av::FrameBuffer> decoded(count);
        [[maybe_unused]] const std::size_t got = sampler.sample_timestamps(
            batch_ts, [&decoded](std::size_t local_idx, av::FrameBuffer&& fb) {
                if (local_idx < decoded.size()) {
                    decoded[local_idx] = std::move(fb);
                }
            });

        pool.parallel_for(count, [&](std::size_t local_idx) {
            const av::FrameBuffer& fb = decoded[local_idx];
            if (fb.empty()) {
                return;
            }
            const auto dets = vision.detect_regions(
                fb.bgr24.data(), fb.width, fb.height, fb.stride, class_mask);
            per_slice_boxes[offset + local_idx] =
                pad_and_merge_frame_boxes(dets, frame_w, frame_h);
        });
    }
    sampler.close();

    std::vector<RegionTrack> tracks;
    for (std::size_t s_idx = 0; s_idx < slices.size(); ++s_idx) {
        const SampleSlice& slice = slices[s_idx];
        for (const Box2D& box : per_slice_boxes[s_idx]) {
            bool merged_into_track = false;
            const double box_cx = 0.5 * static_cast<double>(box.x1 + box.x2);
            const double box_cy = 0.5 * static_cast<double>(box.y1 + box.y2);

            for (auto& tr : tracks) {
                if (tr.window_idx != slice.window_idx) {
                    continue;
                }
                if (slice.t0 > tr.t1 + kTrackMaxTimeGapSec) {
                    continue;
                }

                const double tr_cx = 0.5 * static_cast<double>(tr.box.x1 + tr.box.x2);
                const double tr_cy = 0.5 * static_cast<double>(tr.box.y1 + tr.box.y2);
                const double max_w = static_cast<double>(std::max(tr.box.width(), box.width()));
                const double max_h = static_cast<double>(std::max(tr.box.height(), box.height()));
                const bool center_close =
                    (std::abs(box_cx - tr_cx) <= kTrackMaxCenterShiftFrac * max_w) &&
                    (std::abs(box_cy - tr_cy) <= kTrackMaxCenterShiftFrac * max_h);
                const bool spatially_linked =
                    (box_iou(tr.box, box) >= kTrackMergeIou) || center_close;
                if (!spatially_linked) {
                    continue;
                }

                const Box2D cand_union = union_box(tr.box, box);
                const double ref_area = std::max(tr.anchor_area, box.area());
                if (cand_union.area() > kTrackMaxAreaGrowth * ref_area) {
                    continue;
                }
                if (const auto even = clamp_even_box(cand_union, frame_w, frame_h)) {
                    tr.box = *even;
                    tr.t0 = std::min(tr.t0, slice.t0);
                    tr.t1 = std::max(tr.t1, slice.t1);
                    merged_into_track = true;
                    break;
                }
            }

            if (!merged_into_track) {
                tracks.push_back(RegionTrack{
                    .window_idx = slice.window_idx,
                    .t0 = slice.t0,
                    .t1 = slice.t1,
                    .box = box,
                    .anchor_area = box.area(),
                });
            }
        }
    }

    const std::vector<SpatialBlurGroup> groups =
        coalesce_tracks_into_groups(tracks, frame_w, frame_h);

    const int block = std::max(kMinBlurBlock, blur_strength);
    const bool has_audio = av::probe(input_file).has_audio;
    if (sound_off && !has_audio) {
        BOOST_LOG_TRIVIAL(info) << "Input has no audio stream; ignoring --sound-off.";
    }

    std::string filter_description;
    if (groups.empty()) {
        BOOST_LOG_TRIVIAL(info) << std::format(
            "No '{}' regions detected; preserving crisp video frames.", target_label);
        filter_description = "[in0v]null[outv]";
    } else {
        BOOST_LOG_TRIVIAL(info) << std::format(
            "Pixelizing {} coalesced '{}' region group(s) from {} track(s) (block size: {}{})",
            groups.size(),
            target_label,
            tracks.size(),
            block,
            sound_off ? ", sound off" : "");

        const std::size_t k = groups.size();
        const int even_w = std::max(kMinEvenBoxSide, frame_w & ~1);
        const int even_h = std::max(kMinEvenBoxSide, frame_h & ~1);
        const int full_down_w = std::clamp((even_w / block) & ~1, 2, even_w);
        const int full_down_h = std::clamp((even_h / block) & ~1, 2, even_h);

        std::string split_pads = "[base0][blur_in]";
        for (std::size_t g = 0; g < k; ++g) {
            split_pads += std::format("[cv{}]", g);
        }

        std::string chains = std::format(
            "[in0v]split={}{};[blur_in]gblur=sigma=2,scale={}:{},scale={}:{}:flags=neighbor",
            k + 2U, split_pads, full_down_w, full_down_h, frame_w, frame_h);
        if (k == 1U) {
            chains += "[pxsrc0]";
        } else {
            chains += std::format(",split={}", k);
            for (std::size_t g = 0; g < k; ++g) {
                chains += std::format("[pxsrc{}]", g);
            }
        }

        for (std::size_t g = 0; g < k; ++g) {
            const Box2D& b = groups[g].box;
            const int w = b.width();
            const int h = b.height();
            const std::string enable_expr = format_enable_spans(groups[g].spans);
            const std::string out_pad = (g + 1U == k) ? "[outv]" : std::format("[base{}]", g + 1U);

            chains += std::format(
                ";[cv{0}]scale={1}:{2}[canvas{0}];"
                "[canvas{0}][pxsrc{0}]overlay=x=-{3}:y=-{4}[px{0}];"
                "[base{0}][px{0}]overlay=x={3}:y={4}:enable='{5}'{6}",
                g, w, h, b.x1, b.y1, enable_expr, out_pad);
        }
        filter_description = std::move(chains);
    }

    std::vector<TimeSpan> mute_spans;
    if (sound_off && has_audio) {
        if (explicit_windows) {
            mute_spans.reserve(active_windows.size());
            for (const auto& win : active_windows) {
                mute_spans.push_back(TimeSpan{win.start, win.end});
            }
        } else {
            for (const auto& grp : groups) {
                mute_spans.insert(mute_spans.end(), grp.spans.begin(), grp.spans.end());
            }
        }
        mute_spans = merge_time_spans(std::move(mute_spans));
    }

    const bool mute_audio = !mute_spans.empty();
    if (mute_audio) {
        filter_description += std::format(
            ";[in0a]volume=0:enable='{}'[outa]", format_enable_spans(mute_spans));
    }

    const av::TranscodeRequest req{
        .inputs = {input_file},
        .output = output_file,
        .filter_description = std::move(filter_description),
        .video_encoder = "libx264",
        .video_options = {},
        .audio_copy = has_audio && !mute_audio,
    };

    BOOST_LOG_TRIVIAL(info) << "Filter graph: " << req.filter_description;

    IndicatorsProgressReporter rep;
    return av::transcode(req, rep, duration_sec);
}

#ifndef TESTING_NO_MAIN
int main(int argc, char* argv[]) {
    CutApp app;
    return app.run_cli(argc, argv);
}
#endif
