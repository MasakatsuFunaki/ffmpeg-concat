#pragma once

// Validated FFNZ (zlib + SHA-256) / FFNV v1 (16-byte-aligned IEEE-754 float16
// named tensor directory) parser and typed weight layout for SpatialBoxNet,
// GlyphEmbedNet, and ShotChapterNet.

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace neural::detail {

inline constexpr std::size_t kSpatialChannels = 128;
inline constexpr std::size_t kSpatialMlpDim = 384;
inline constexpr std::size_t kSpatialPatchDim = 192;   // 3 * 8 * 8
inline constexpr std::size_t kSpatialGridH = 48;       // 384 / 8
inline constexpr std::size_t kSpatialGridW = 80;       // 640 / 8
inline constexpr std::size_t kSpatialTokens = kSpatialGridH * kSpatialGridW;  // 3840
inline constexpr std::size_t kSpatialOutDim = 16;      // 4 * 2 * 2
inline constexpr std::size_t kSpatialNumBlocks = 6;

inline constexpr std::size_t kGlyphGridH = 6;          // 48 / 8
inline constexpr std::size_t kGlyphGridW = 24;         // 192 / 8
inline constexpr std::size_t kGlyphTokens = kGlyphGridH * kGlyphGridW;  // 144
inline constexpr std::size_t kGlyphEmbedDim = 128;
inline constexpr std::size_t kGlyphNumBlocks = 4;

inline constexpr std::size_t kTemporalPatchH = 6;
inline constexpr std::size_t kTemporalPatchW = 8;
inline constexpr std::size_t kTemporalGridH = 6;       // 36 / 6
inline constexpr std::size_t kTemporalGridW = 8;       // 64 / 8
inline constexpr std::size_t kTemporalPatches = kTemporalGridH * kTemporalGridW;  // 48
inline constexpr std::size_t kTemporalPatchDim = 144;  // 3 * 6 * 8
inline constexpr std::size_t kTemporalVisDim = 96;
inline constexpr std::size_t kTemporalStatsDim = 16;
inline constexpr std::size_t kTemporalFrameInDim = kTemporalVisDim + kTemporalStatsDim;  // 112
inline constexpr std::size_t kTemporalChannels = 128;
inline constexpr std::size_t kTemporalMlpDim = 256;
inline constexpr std::size_t kTemporalKernel = 5;
inline constexpr std::size_t kTemporalNumBlocks = 4;
inline constexpr std::size_t kTemporalOutDim = 3;

struct ConvNeXtGlobalBlockWeights {
    // Stored transposed to [49, 128] ((kr * 7 + kc) * 128 + ch) for stride-1 SIMD FMA.
    std::vector<float> dwconv_w_k_c;
    std::vector<float> dwconv_b;        // [128]
    std::vector<float> row_proj_w;      // [128, 128]
    std::vector<float> col_proj_w;      // [128, 128]
    std::vector<float> norm_w;          // [128]
    std::vector<float> norm_b;          // [128]
    std::vector<float> fc1_w;           // [384, 128]
    std::vector<float> fc1_b;           // [384]
    std::vector<float> fc2_w;           // [128, 384]
    std::vector<float> fc2_b;           // [128]
    std::vector<float> gamma;           // [128]
};

struct SpatialBoxNetWeights {
    std::vector<float> stem_w;          // [128, 192]
    std::vector<float> stem_b;          // [128]
    std::vector<float> pos_embed;       // [3840, 128]
    std::array<ConvNeXtGlobalBlockWeights, kSpatialNumBlocks> blocks;
    std::vector<float> head_norm_w;     // [128]
    std::vector<float> head_norm_b;     // [128]
    std::vector<float> head_w;          // [16, 128]
    std::vector<float> head_b;          // [16]
};

struct GlyphEmbedNetWeights {
    std::vector<float> stem_w;          // [128, 192]
    std::vector<float> stem_b;          // [128]
    std::vector<float> pos_embed;       // [144, 128]
    std::array<ConvNeXtGlobalBlockWeights, kGlyphNumBlocks> blocks;
    std::vector<float> head_norm_w;     // [128]
    std::vector<float> head_norm_b;     // [128]
    std::vector<float> attn_pool_w;     // [128]
    float attn_pool_b = 0.0F;
    std::vector<float> cls_head_w;      // [128]
    float cls_head_b = 0.0F;
    std::vector<float> emb_head_w;      // [128, 128]
    std::vector<float> emb_head_b;      // [128]
};

struct TemporalConvBlockWeights {
    std::vector<float> conv_w;          // [5, 128, 128]
    std::vector<float> conv_b;          // [128]
    std::vector<float> norm_w;          // [128]
    std::vector<float> norm_b;          // [128]
    std::vector<float> fc1_w;           // [256, 128]
    std::vector<float> fc1_b;           // [256]
    std::vector<float> fc2_w;           // [128, 256]
    std::vector<float> fc2_b;           // [128]
    std::vector<float> gamma;           // [128]
};

struct ShotChapterNetWeights {
    std::vector<float> patch_proj_w;    // [96, 144]
    std::vector<float> patch_proj_b;    // [96]
    std::vector<float> patch_attn_w;    // [96]
    float patch_attn_b = 0.0F;
    std::vector<float> frame_proj_w;    // [128, 112]
    std::vector<float> frame_proj_b;    // [128]
    std::vector<float> frame_norm_w;    // [128]
    std::vector<float> frame_norm_b;    // [128]
    std::array<TemporalConvBlockWeights, kTemporalNumBlocks> blocks;
    std::vector<float> head_norm_w;     // [128]
    std::vector<float> head_norm_b;     // [128]
    std::vector<float> head_w;          // [3, 128]
    std::vector<float> head_b;          // [3]
};

struct ParsedFfnvBundle {
    std::string model_id;  // 64-char lowercase hex SHA-256 of uncompressed FFNV stream.
    SpatialBoxNetWeights spatial;
    GlyphEmbedNetWeights glyph;
    ShotChapterNetWeights temporal;
};

// Validates outer FFNZ header + zlib stream + SHA-256 digest and inner FFNV v1
// tensor directory, shapes, alignment, non-overlapping spans, and finite FP16 values.
// Returns nullptr on any format, checksum, bounds, or schema violation.
[[nodiscard]] std::unique_ptr<ParsedFfnvBundle> parse_ffnv_bundle(
    std::span<const std::byte> bundle_bytes);

}  // namespace neural::detail
