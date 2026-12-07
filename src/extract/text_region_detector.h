#pragma once

// TextRegionDetector -- locates text-like bounding blocks in an image via MSER
// region detection, geometric filtering, iterative spatial merging (horizontal
// lines and optional vertical Japanese tategaki columns), and padding.

#include <memory>
#include <span>
#include <vector>

#include <opencv2/core.hpp>

struct TextDetectOptions {
    static constexpr double kDefaultMinBlockAspect = 1.2;
    static constexpr double kBilingualMinBlockAspect = 0.05;

    double min_block_aspect = kDefaultMinBlockAspect;
    bool allow_vertical_columns = false;
};

namespace extract_detail {

// Computes exact intersection-over-union in [0.0, 1.0] for two axis-aligned
// rectangles using 64-bit coordinate arithmetic (overflow-safe).
// Returns 0.0 when either rectangle has width <= 0 or height <= 0, or is disjoint.
[[nodiscard]] double compute_rect_iou(const cv::Rect& a, const cv::Rect& b) noexcept;

// Clamps `primary` boxes to [0, frame_size.width) x [0, frame_size.height), retains
// non-empty boxes deduplicated at `max_iou`, then appends any clamped `secondary` box
// whose IoU with every already-retained box is strictly less than `max_iou`.
// Returns an empty vector when `frame_size` is non-positive or `max_iou` is outside [0.0, 1.0]
// or non-finite. Output is deterministically sorted by (y, x, width, height).
[[nodiscard]] std::vector<cv::Rect> merge_non_overlapping_candidates(
    std::span<const cv::Rect> primary,
    std::span<const cv::Rect> secondary,
    cv::Size frame_size,
    double max_iou = 0.30);

}  // namespace extract_detail

class TextRegionDetector {
public:
    // Classical horizontal detector (min_block_aspect = 1.2, allow_vertical_columns = false).
    TextRegionDetector();

    // Custom geometric configuration. Non-finite or non-positive min_block_aspect
    // values normalize to TextDetectOptions::kDefaultMinBlockAspect.
    explicit TextRegionDetector(TextDetectOptions options);
    ~TextRegionDetector();

    TextRegionDetector(const TextRegionDetector&) = delete;
    TextRegionDetector& operator=(const TextRegionDetector&) = delete;
    TextRegionDetector(TextRegionDetector&&) noexcept;
    TextRegionDetector& operator=(TextRegionDetector&&) noexcept;

    // Detects candidate text rectangles in `image` (CV_8U with 1, 3, or 4 channels).
    // Returns empty on empty, non-CV_8U, unsupported-channel, or moved-from state.
    [[nodiscard]] std::vector<cv::Rect> detect(const cv::Mat& image) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
