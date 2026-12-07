#pragma once

// Pure deterministic candidate selection for StrikingFrameExtractor:
//   - select_apex_burst_centers: two-pass embedding- and layout-diverse coarse peak
//     picker (Pass 1: |dt| >= 0.45s, semantic cosine < 0.91, and upper-2/3 luma
//     ZNCC < 0.94 when present; Pass 2: |dt| >= 2.0s temporal backfill up to 24
//     centers), returned in ascending timestamp order.
//   - select_striking_frames: 1ms timestamp deduplication (retaining max score),
//     two-pass DPP pool construction (<= 600; Pass 1 distinct visual scenes with
//     semantic cos < ceiling and upper-2/3 luma ZNCC < 0.94; Pass 2 reachable
//     temporal backfill with |dt| >= 2.0s filling remaining slots only after all
//     Pass-1 peaks are selected), and exact Incremental Cholesky Greedy MAP-DPP:
//       * prompt_active == false: max 100, T = 3.0, cos < 0.88, ascending timestamp order.
//       * prompt_active == true:  max 32,  T = 8.5, cos < 0.91, primary Pass-1 scenes
//                                 ahead of Pass-2 backfill in descending score order.

#include "extract/frame_scorer.h"

#include <array>
#include <cstddef>
#include <span>
#include <vector>

namespace extract_detail {

inline constexpr std::size_t kUpperFrameSigDim = 96;

struct ScoredCandidate {
    double timestamp = 0.0;
    double score = 0.0;
    double junk_prob = 0.0;
    std::array<float, kSemanticEmbedDim> embedding{};
    bool valid = false;
    std::array<float, kUpperFrameSigDim> upper_zncc{};
    bool has_upper_zncc = false;
};

[[nodiscard]] std::vector<double> select_apex_burst_centers(
    std::span<const ScoredCandidate> coarse);

[[nodiscard]] std::vector<double> select_striking_frames(
    std::span<const ScoredCandidate> candidates,
    bool prompt_active);

}  // namespace extract_detail
