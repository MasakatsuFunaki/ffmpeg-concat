#pragma once

// MosaicBuilder -- composes striking frames from a detect directory into an
// HD mosaic image, using FingerprintCache to skip regeneration when unchanged.

#include <filesystem>

namespace fs = std::filesystem;

enum class MosaicSelectionMode {
    UniformSpread,
    TopRanked,
};

class MosaicBuilder {
public:
    // Creates a mosaic image from striking frames in detect_dir.
    // mosaic_start is 1-indexed: only frames from position mosaic_start onward
    // are considered. UniformSpread samples evenly across [mosaic_start..total];
    // TopRanked slices the contiguous top-ranked prefix subset[0..mosaic_count-1].
    [[nodiscard]] bool build(
        const fs::path& detect_dir,
        const fs::path& mosaic_dir,
        int mosaic_count,
        int mosaic_start,
        MosaicSelectionMode selection_mode = MosaicSelectionMode::UniformSpread) const;
};
