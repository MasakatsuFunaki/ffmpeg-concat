#pragma once

// Pure float32 forward-pass operators for SpatialBoxNet, GlyphEmbedNet, and
// ShotChapterNet, matching the FFNV v1 PyTorch specification to < 2e-3.

#include "core/thread_pool.h"
#include "neural/ffnv_bundle.h"

#include <array>
#include <cstddef>
#include <span>
#include <vector>

namespace neural::detail {

struct GlyphForwardOutput {
    float text_prob = 0.0F;
    std::array<float, kGlyphEmbedDim> embedding{};
};

struct TemporalProbStep {
    float shot_cut_prob = 0.0F;
    float chapter_prob = 0.0F;
    float dead_air_prob = 0.0F;
};

// Runs SpatialBoxNet on an already-normalized [-1, 1] RGB tensor [384, 640, 3],
// returning sigmoid probabilities shaped [4, 96, 160] (4 * 96 * 160 = 61,440 floats).
[[nodiscard]] std::vector<float> forward_spatial_box_net(
    std::span<const float> norm_rgb_hwc,
    const SpatialBoxNetWeights& weights,
    core::ThreadPool* pool = nullptr);

// Runs GlyphEmbedNet on an already-normalized [-1, 1] (and 0.0 right-padded) RGB
// tensor [48, 192, 3], returning {text_prob, 128-D L2-normalized embedding}.
[[nodiscard]] GlyphForwardOutput forward_glyph_embed_net(
    std::span<const float> padded_norm_rgb_hwc,
    const GlyphEmbedNetWeights& weights);

// Runs ShotChapterNet on a sequence of T RGB frames in [0, 1] shaped [T, 36, 64, 3],
// returning T sigmoid probability triples (shot_cut_prob, chapter_prob, dead_air_prob).
[[nodiscard]] std::vector<TemporalProbStep> forward_shot_chapter_net(
    std::span<const float> frames_rgb01_thwc,
    std::size_t num_frames,
    const ShotChapterNetWeights& weights,
    core::ThreadPool* pool = nullptr);

}  // namespace neural::detail
