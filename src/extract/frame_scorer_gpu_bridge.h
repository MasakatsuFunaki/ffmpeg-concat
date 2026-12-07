#pragma once

// Package-internal GPU scoring context enabling StrikingFrameExtractor to drive
// zero-copy NVDEC + StrikeMambaEngine temporal sessions without exposing gpu/*.h
// in any public header.

#include "extract/ffms_bundle.h"
#include "extract/frame_scorer.h"
#include "extract/gpu/nvdec_scanner.h"
#include "extract/gpu/strikemamba_cuda.h"

#include <memory>
#include <string>

namespace extract_detail {

struct GpuScoringContext {
    std::string model_id;
    std::unique_ptr<ParsedFfmsBundle> bundle;
    std::unique_ptr<extract::gpu::StrikeMambaEngine> engine;
    extract::gpu::PreparedQueryGpu prepared_query;
};

// Loads either model_path (when non-empty) or the embedded default FFMS v2
// bundle onto the NVIDIA GPU and pre-encodes query.{prompt, negative_prompt}.
// Returns nullptr on missing GPU, invalid model, or GPU initialization error.
[[nodiscard]] std::unique_ptr<GpuScoringContext> create_gpu_scoring_context(
    const fs::path& model_path,
    const ScoringQuery& query);

}  // namespace extract_detail
