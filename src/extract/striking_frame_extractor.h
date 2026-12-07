#pragma once

// StrikingFrameExtractor -- FrameExtractor Strategy that auto-detects visually
// striking or prompt-matched frames (striking_%04d.jpg) on NVIDIA GPUs via
// adaptive coarse-to-fine NVDEC scanning, +-0.20s apex micro-bursts, and exact
// greedy Cholesky MAP-DPP diversity selection, optionally composing a mosaic
// into the "mosaics" subdir after a successful detect pass.

#include "extract/frame_extractor.h"
#include "extract/frame_scorer.h"

#include <optional>

struct MosaicSpec {
    int count = 0;
    int start = 1;

    [[nodiscard]] constexpr bool operator==(const MosaicSpec&) const noexcept = default;
};

struct StrikingDetectOptions {
    std::optional<MosaicSpec> mosaic;
    ScoringQuery query;
    fs::path model_path;
};

class StrikingFrameExtractor final : public FrameExtractor {
public:
    explicit StrikingFrameExtractor(StrikingDetectOptions options = {});
    explicit StrikingFrameExtractor(std::optional<MosaicSpec> mosaic) noexcept;

    [[nodiscard]] bool run(const Ffmpeg& ff,
                           const fs::path& video,
                           const fs::path& video_out_dir) override;

private:
    StrikingDetectOptions options_;
};
