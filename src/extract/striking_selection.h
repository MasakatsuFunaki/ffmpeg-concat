#pragma once

// Pure deterministic candidate selection for StrikingFrameExtractor:
//   - select_apex_burst_centers: two-pass embedding-diverse coarse peak picker
//     (Pass 1: |dt| >= 0.45s and cosine < 0.94; Pass 2: |dt| >= 2.0s temporal
//     backfill up to 24 centers), returned in ascending timestamp order.
//   - select_striking_frames: 1ms timestamp deduplication (retaining max score),
//     two-pass cosine-diverse DPP pool construction (<= 600; Pass 1 < ceiling,
//     Pass 2 < 0.995), and exact Incremental Cholesky Greedy MAP-DPP:
//       * prompt_active == false: max 100, T = 3.0, cos < 0.88, ascending timestamp order.
//       * prompt_active == true:  max 32,  T = 10.0, cos < 0.94, descending score order.

#include "extract/frame_scorer.h"

#include <array>
#include <span>
#include <vector>

namespace extract_detail {

struct ScoredCandidate {
    double timestamp = 0.0;
    double score = 0.0;
    double junk_prob = 0.0;
    std::array<float, kSemanticEmbedDim> embedding{};
    bool valid = false;
};

[[nodiscard]] std::vector<double> select_apex_burst_centers(
    std::span<const ScoredCandidate> coarse);

[[nodiscard]] std::vector<double> select_striking_frames(
    std::span<const ScoredCandidate> candidates,
    bool prompt_active);

}  // namespace extract_detail
