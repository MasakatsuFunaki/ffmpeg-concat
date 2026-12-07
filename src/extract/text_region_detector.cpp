#include "extract/text_region_detector.h"

#include "core/profiler.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <ranges>
#include <tuple>
#include <utility>
#include <vector>

#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>

namespace {

constexpr int kChannelsGray = 1;
constexpr int kChannelsBgr = 3;
constexpr int kChannelsBgra = 4;

constexpr int kMaxDetectWidth = 1280;
constexpr int kMinScaledMserArea = 10;
constexpr int kMinScaledCharWidth = 3;
constexpr int kMinScaledCharHeight = 5;
constexpr int kMinScaledBlockWidth = 20;
constexpr int kMinScaledBlockHeight = 8;

constexpr int kMserDelta = 5;
constexpr int kMserMinArea = 60;
constexpr int kMserMaxArea = 14400;
constexpr double kMserMaxVariation = 0.25;
constexpr double kMserMinDiversity = 0.2;

constexpr int kMinCharWidth = 5;
constexpr int kMinCharHeight = 8;
constexpr double kMaxCharRelativeSpan = 0.9;
constexpr double kMinCharAspect = 0.1;
constexpr double kMaxCharAspect = 10.0;
constexpr double kMaxCharRelArea = 0.5;
constexpr double kMinCharFillRatio = 0.1;
constexpr double kMaxCharFillRatio = 0.95;

constexpr int kVerticalGapDivisor = 2;
constexpr int kCenterDivisor = 2;
constexpr double kMaxVerticalColumnGlyphAspect = 1.8;
constexpr double kMaxColumnGapMultiplier = 1.25;

constexpr int kMinBlockWidth = 40;
constexpr int kMinBlockHeight = 12;
constexpr double kMaxBlockRelArea = 0.4;
constexpr double kPadXFraction = 0.05;
constexpr double kPadYFraction = 0.1;

[[nodiscard]] cv::Mat to_grayscale(const cv::Mat& image) {
    if (image.depth() != CV_8U) {
        return {};
    }
    if (image.channels() == kChannelsGray) {
        return image;
    }

    cv::Mat gray;
    if (image.channels() == kChannelsBgr) {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
        return gray;
    }
    if (image.channels() == kChannelsBgra) {
        cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
        return gray;
    }
    return {};
}

[[nodiscard]] cv::Rect clamp_rect_to_frame(const cv::Rect& r, cv::Size frame_size) noexcept {
    if (r.width <= 0 || r.height <= 0 || frame_size.width <= 0 || frame_size.height <= 0) {
        return {};
    }
    const std::int64_t x1 = std::max<std::int64_t>(0, r.x);
    const std::int64_t y1 = std::max<std::int64_t>(0, r.y);
    const std::int64_t x2 = std::min<std::int64_t>(
        frame_size.width, static_cast<std::int64_t>(r.x) + static_cast<std::int64_t>(r.width));
    const std::int64_t y2 = std::min<std::int64_t>(
        frame_size.height, static_cast<std::int64_t>(r.y) + static_cast<std::int64_t>(r.height));
    if (x2 <= x1 || y2 <= y1) {
        return {};
    }
    return cv::Rect(static_cast<int>(x1),
                    static_cast<int>(y1),
                    static_cast<int>(x2 - x1),
                    static_cast<int>(y2 - y1));
}

[[nodiscard]] cv::Rect union_rect(const cv::Rect& a, const cv::Rect& b) noexcept {
    const int x1 = std::min(a.x, b.x);
    const int y1 = std::min(a.y, b.y);
    const int x2 = std::max(a.x + a.width, b.x + b.width);
    const int y2 = std::max(a.y + a.height, b.y + b.height);
    return cv::Rect(x1, y1, x2 - x1, y2 - y1);
}

[[nodiscard]] std::vector<cv::Rect> merge_vertical_columns(
    std::span<const cv::Rect> blocks, int max_cand_height) {
    if (blocks.size() <= 1) {
        return {blocks.begin(), blocks.end()};
    }

    std::vector<cv::Rect> sorted(blocks.begin(), blocks.end());
    std::ranges::sort(sorted, [](const cv::Rect& a, const cv::Rect& b) noexcept {
        return std::tie(a.x, a.y) < std::tie(b.x, b.y);
    });

    const int max_v_gap = std::max(
        1, static_cast<int>(std::lround(static_cast<double>(max_cand_height) * kMaxColumnGapMultiplier)));

    std::vector<cv::Rect> out;
    out.reserve(sorted.size());
    std::vector<std::uint8_t> used(sorted.size(), 0U);

    for (const std::size_t i : std::views::iota(std::size_t{0}, sorted.size())) {
        if (used[i] != 0U) {
            continue;
        }

        cv::Rect col = sorted[i];
        used[i] = 1U;
        const double init_aspect =
            static_cast<double>(col.width) / static_cast<double>(std::max(1, col.height));
        if (init_aspect > kMaxVerticalColumnGlyphAspect) {
            out.push_back(col);
            continue;
        }

        bool changed = true;
        while (changed) {
            changed = false;
            for (const std::size_t j : std::views::iota(i + 1, sorted.size())) {
                if (used[j] != 0U) {
                    continue;
                }
                const cv::Rect& cand = sorted[j];
                if (cand.x > col.x + col.width + max_v_gap) {
                    break;
                }
                const double cand_aspect =
                    static_cast<double>(cand.width) / static_cast<double>(std::max(1, cand.height));
                if (cand_aspect > kMaxVerticalColumnGlyphAspect) {
                    continue;
                }

                const int x_tol = std::max(col.width, cand.width) / kCenterDivisor + 2;
                const int col_cx = col.x + col.width / kCenterDivisor;
                const int cand_cx = cand.x + cand.width / kCenterDivisor;
                const bool x_aligned = std::abs(cand_cx - col_cx) <= x_tol;

                const int v_gap = std::min(max_v_gap, std::max(col.width, cand.height));
                const bool y_close = (cand.y <= col.y + col.height + v_gap) &&
                                     (col.y <= cand.y + cand.height + v_gap);

                if (x_aligned && y_close) {
                    col = union_rect(col, cand);
                    used[j] = 1U;
                    changed = true;
                }
            }
        }

        out.push_back(col);
    }

    return out;
}

}  // namespace

namespace extract_detail {

double compute_rect_iou(const cv::Rect& a, const cv::Rect& b) noexcept {
    if (a.width <= 0 || a.height <= 0 || b.width <= 0 || b.height <= 0) {
        return 0.0;
    }

    const std::int64_t a_x1 = a.x;
    const std::int64_t a_y1 = a.y;
    const std::int64_t a_x2 = a_x1 + a.width;
    const std::int64_t a_y2 = a_y1 + a.height;

    const std::int64_t b_x1 = b.x;
    const std::int64_t b_y1 = b.y;
    const std::int64_t b_x2 = b_x1 + b.width;
    const std::int64_t b_y2 = b_y1 + b.height;

    const std::int64_t ix1 = std::max(a_x1, b_x1);
    const std::int64_t iy1 = std::max(a_y1, b_y1);
    const std::int64_t ix2 = std::min(a_x2, b_x2);
    const std::int64_t iy2 = std::min(a_y2, b_y2);

    if (ix2 <= ix1 || iy2 <= iy1) {
        return 0.0;
    }

    const double inter_area =
        static_cast<double>(ix2 - ix1) * static_cast<double>(iy2 - iy1);
    const double area_a =
        static_cast<double>(a.width) * static_cast<double>(a.height);
    const double area_b =
        static_cast<double>(b.width) * static_cast<double>(b.height);
    const double union_area = area_a + area_b - inter_area;
    if (union_area <= 0.0) {
        return 0.0;
    }
    return std::clamp(inter_area / union_area, 0.0, 1.0);
}

std::vector<cv::Rect> merge_non_overlapping_candidates(
    std::span<const cv::Rect> primary,
    std::span<const cv::Rect> secondary,
    cv::Size frame_size,
    double max_iou) {
    if (frame_size.width <= 0 || frame_size.height <= 0 ||
        !std::isfinite(max_iou) || max_iou < 0.0 || max_iou > 1.0) {
        return {};
    }

    std::vector<cv::Rect> retained;
    retained.reserve(primary.size() + secondary.size());

    const auto try_append = [&](const cv::Rect& raw) {
        const cv::Rect clamped = clamp_rect_to_frame(raw, frame_size);
        if (clamped.width <= 0 || clamped.height <= 0) {
            return;
        }
        const bool overlaps = std::ranges::any_of(retained, [&](const cv::Rect& kept) noexcept {
            return compute_rect_iou(clamped, kept) >= max_iou;
        });
        if (!overlaps) {
            retained.push_back(clamped);
        }
    };

    for (const auto& r : primary) {
        try_append(r);
    }
    for (const auto& r : secondary) {
        try_append(r);
    }

    std::ranges::sort(retained, [](const cv::Rect& a, const cv::Rect& b) noexcept {
        return std::tie(a.y, a.x, a.width, a.height) <
               std::tie(b.y, b.x, b.width, b.height);
    });
    return retained;
}

}  // namespace extract_detail

struct TextRegionDetector::Impl {
    double min_block_aspect = TextDetectOptions::kDefaultMinBlockAspect;
    bool allow_vertical_columns = false;

    explicit Impl(TextDetectOptions opts) noexcept
        : min_block_aspect((std::isfinite(opts.min_block_aspect) && opts.min_block_aspect > 0.0)
                               ? opts.min_block_aspect
                               : TextDetectOptions::kDefaultMinBlockAspect),
          allow_vertical_columns(opts.allow_vertical_columns) {}

    [[nodiscard]] std::vector<cv::Rect> detect_regions(const cv::Mat& image) const {
        core::ScopedProfile prof("extract.text.mser_detect");

        std::vector<cv::Rect> result;
        if (image.empty() || image.cols <= 0 || image.rows <= 0) {
            return result;
        }

        const cv::Mat gray = to_grayscale(image);
        if (gray.empty()) {
            return result;
        }

        // Downscale wide HD/4K frames to 1280px width for MSER detection (2.25x+ fewer
        // pixels) and scale geometric thresholds and detected bounding boxes proportionally.
        cv::Mat work_gray = gray;
        double scale = 1.0;
        if (gray.cols > kMaxDetectWidth) {
            scale = static_cast<double>(kMaxDetectWidth) / static_cast<double>(gray.cols);
            const int scaled_h =
                std::max(1, static_cast<int>(std::lround(static_cast<double>(gray.rows) * scale)));
            cv::resize(gray, work_gray, cv::Size(kMaxDetectWidth, scaled_h), 0.0, 0.0, cv::INTER_AREA);
        }

        const double area_scale = scale * scale;
        const int min_area = (scale < 1.0)
                                 ? std::max(kMinScaledMserArea,
                                            static_cast<int>(std::lround(
                                                static_cast<double>(kMserMinArea) * area_scale)))
                                 : kMserMinArea;
        const int max_area = (scale < 1.0)
                                 ? std::max(min_area + 1,
                                            static_cast<int>(std::lround(
                                                static_cast<double>(kMserMaxArea) * area_scale)))
                                 : kMserMaxArea;
        const int min_char_w = (scale < 1.0)
                                   ? std::max(kMinScaledCharWidth,
                                              static_cast<int>(std::lround(
                                                  static_cast<double>(kMinCharWidth) * scale)))
                                   : kMinCharWidth;
        const int min_char_h = (scale < 1.0)
                                   ? std::max(kMinScaledCharHeight,
                                              static_cast<int>(std::lround(
                                                  static_cast<double>(kMinCharHeight) * scale)))
                                   : kMinCharHeight;
        const int min_block_w = (scale < 1.0)
                                    ? std::max(kMinScaledBlockWidth,
                                               static_cast<int>(std::lround(
                                                   static_cast<double>(kMinBlockWidth) * scale)))
                                    : kMinBlockWidth;
        const int min_block_h = (scale < 1.0)
                                    ? std::max(kMinScaledBlockHeight,
                                               static_cast<int>(std::lround(
                                                   static_cast<double>(kMinBlockHeight) * scale)))
                                    : kMinBlockHeight;

        auto mser = cv::MSER::create(kMserDelta, min_area, max_area,
                                     kMserMaxVariation, kMserMinDiversity);

        std::vector<std::vector<cv::Point>> regions;
        std::vector<cv::Rect> bboxes;
        mser->detectRegions(work_gray, regions, bboxes);
        if (bboxes.empty()) {
            return result;
        }

        const double img_area =
            static_cast<double>(work_gray.cols) * static_cast<double>(work_gray.rows);
        const std::size_t region_count = std::min(bboxes.size(), regions.size());
        std::vector<cv::Rect> text_candidates;
        text_candidates.reserve(region_count);

        for (const std::size_t i : std::views::iota(std::size_t{0}, region_count)) {
            const cv::Rect& bb = bboxes[i];
            if (bb.width < min_char_w || bb.height < min_char_h) {
                continue;
            }
            if (static_cast<double>(bb.width) >
                    static_cast<double>(work_gray.cols) * kMaxCharRelativeSpan &&
                static_cast<double>(bb.height) >
                    static_cast<double>(work_gray.rows) * kMaxCharRelativeSpan) {
                continue;
            }

            const double aspect = static_cast<double>(bb.width) / static_cast<double>(bb.height);
            if (aspect < kMinCharAspect || aspect > kMaxCharAspect) {
                continue;
            }

            const double bb_area = static_cast<double>(bb.width) * static_cast<double>(bb.height);
            if (bb_area / img_area > kMaxCharRelArea) {
                continue;
            }

            const double fill_ratio = static_cast<double>(regions[i].size()) / bb_area;
            if (fill_ratio < kMinCharFillRatio || fill_ratio > kMaxCharFillRatio) {
                continue;
            }

            text_candidates.push_back(bb);
        }

        if (text_candidates.empty()) {
            return result;
        }

        std::ranges::sort(text_candidates, [](const cv::Rect& a, const cv::Rect& b) noexcept {
            return std::tie(a.y, a.x) < std::tie(b.y, b.x);
        });

        int max_cand_height = 0;
        for (const auto& cand : text_candidates) {
            max_cand_height = std::max(max_cand_height, cand.height);
        }

        std::vector<cv::Rect> merged;
        std::vector<std::uint8_t> used(text_candidates.size(), 0U);

        for (const std::size_t i : std::views::iota(std::size_t{0}, text_candidates.size())) {
            if (used[i] != 0U) {
                continue;
            }

            cv::Rect block = text_candidates[i];
            used[i] = 1U;
            bool changed = true;

            while (changed) {
                changed = false;
                int max_y_limit = block.y + block.height + max_cand_height;
                for (const std::size_t j : std::views::iota(i + 1, text_candidates.size())) {
                    const cv::Rect& cand = text_candidates[j];
                    if (cand.y > max_y_limit) {
                        break;
                    }
                    if (used[j] != 0U) {
                        continue;
                    }

                    const int h_gap = std::max(block.height, cand.height);
                    const int v_gap = std::max(block.height, cand.height) / kVerticalGapDivisor;

                    const bool h_close = (cand.x <= block.x + block.width + h_gap) &&
                                         (block.x <= cand.x + cand.width + h_gap);
                    const bool v_close =
                        std::abs((cand.y + cand.height / kCenterDivisor) -
                                 (block.y + block.height / kCenterDivisor)) < v_gap;

                    if (h_close && v_close) {
                        block = union_rect(block, cand);
                        max_y_limit = block.y + block.height + max_cand_height;
                        used[j] = 1U;
                        changed = true;
                    }
                }
            }

            merged.push_back(block);
        }

        if (allow_vertical_columns) {
            merged = merge_vertical_columns(merged, max_cand_height);
        }

        const double inv_x = static_cast<double>(image.cols) / static_cast<double>(work_gray.cols);
        const double inv_y = static_cast<double>(image.rows) / static_cast<double>(work_gray.rows);

        for (const auto& block : merged) {
            const bool horizontal_size_ok =
                (block.width >= min_block_w && block.height >= min_block_h);
            const bool vertical_size_ok =
                allow_vertical_columns &&
                (block.height >= min_block_w && block.width >= min_block_h);
            if (!horizontal_size_ok && !vertical_size_ok) {
                continue;
            }

            const double aspect =
                static_cast<double>(block.width) / static_cast<double>(block.height);
            if (aspect < min_block_aspect) {
                continue;
            }
            if (allow_vertical_columns) {
                const double inv_aspect =
                    static_cast<double>(block.height) / static_cast<double>(block.width);
                if (aspect < TextDetectOptions::kDefaultMinBlockAspect &&
                    inv_aspect < TextDetectOptions::kDefaultMinBlockAspect) {
                    continue;
                }
            }

            const double block_area =
                static_cast<double>(block.width) * static_cast<double>(block.height);
            if (block_area / img_area > kMaxBlockRelArea) {
                continue;
            }

            const int full_x = (scale < 1.0)
                                   ? static_cast<int>(std::floor(static_cast<double>(block.x) * inv_x))
                                   : block.x;
            const int full_y = (scale < 1.0)
                                   ? static_cast<int>(std::floor(static_cast<double>(block.y) * inv_y))
                                   : block.y;
            const int full_w =
                (scale < 1.0)
                    ? static_cast<int>(std::ceil(static_cast<double>(block.width) * inv_x))
                    : block.width;
            const int full_h =
                (scale < 1.0)
                    ? static_cast<int>(std::ceil(static_cast<double>(block.height) * inv_y))
                    : block.height;

            const int pad_x = static_cast<int>(static_cast<double>(full_w) * kPadXFraction);
            const int pad_y = static_cast<int>(static_cast<double>(full_h) * kPadYFraction);
            const int x = std::max(0, full_x - pad_x);
            const int y = std::max(0, full_y - pad_y);
            const int w = std::min(full_w + pad_x + pad_x, image.cols - x);
            const int h = std::min(full_h + pad_y + pad_y, image.rows - y);
            if (w > 0 && h > 0) {
                result.emplace_back(x, y, w, h);
            }
        }

        return result;
    }
};

TextRegionDetector::TextRegionDetector()
    : impl_(std::make_unique<Impl>(TextDetectOptions{})) {}

TextRegionDetector::TextRegionDetector(TextDetectOptions options)
    : impl_(std::make_unique<Impl>(options)) {}

TextRegionDetector::~TextRegionDetector() = default;
TextRegionDetector::TextRegionDetector(TextRegionDetector&&) noexcept = default;
TextRegionDetector& TextRegionDetector::operator=(TextRegionDetector&&) noexcept = default;

std::vector<cv::Rect> TextRegionDetector::detect(const cv::Mat& image) const {
    if (!impl_) {
        return {};
    }
    return impl_->detect_regions(image);
}
