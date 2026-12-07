#pragma once

// TextCropExtractor -- FrameExtractor Strategy that samples frames into the
// "text" subdir, detects bilingual (English + horizontal/vertical Japanese) text
// regions via neural VisionSuite + MSER candidate union when available (gracefully
// falling back to classical MSER + CropFilter + CropDeduplicator when no default
// companion model is present), and writes text_%04d.jpg. Uses PIMPL to insulate
// callers from OpenCV and neural runtime headers.

#include "extract/frame_extractor.h"

#include <memory>

class TextCropExtractor final : public FrameExtractor {
public:
    // Loads the default companion neural vision model when present alongside the
    // executable; otherwise falls back to classical MSER + CropFilter + CropDeduplicator.
    TextCropExtractor();

    // Loads `neural_model_path` when non-empty (requiring a valid regular file;
    // never falls back to classical MSER if an explicit path fails to load).
    // An empty `neural_model_path` behaves identically to TextCropExtractor().
    explicit TextCropExtractor(const fs::path& neural_model_path);

    ~TextCropExtractor() override;

    TextCropExtractor(const TextCropExtractor&) = delete;
    TextCropExtractor& operator=(const TextCropExtractor&) = delete;
    TextCropExtractor(TextCropExtractor&&) noexcept;
    TextCropExtractor& operator=(TextCropExtractor&&) noexcept;

    // True iff the neural VisionSuite (default companion or explicit path) is loaded.
    [[nodiscard]] bool is_neural_loaded() const noexcept;

    // True iff either no explicit model path was requested, or the explicit model loaded.
    [[nodiscard]] bool is_valid() const noexcept;

    [[nodiscard]] bool run(const Ffmpeg& ff,
                           const fs::path& video,
                           const fs::path& video_out_dir) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
