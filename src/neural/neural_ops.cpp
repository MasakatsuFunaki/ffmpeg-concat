#include "neural/neural_ops.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

namespace neural::detail {

namespace {

constexpr float kLayerNormEps = 1.0e-5F;
constexpr float kInvSqrt2 = 0.7071067811865475244F;
constexpr float kNormalizeEps = 1.0e-6F;
constexpr float kLumaBlackThresh = 0.06F;
constexpr float kLumaWhiteThresh = 0.94F;
constexpr float kLumaR = 0.299F;
constexpr float kLumaG = 0.587F;
constexpr float kLumaB = 0.114F;
constexpr std::size_t kMinParallelRows = 256;
constexpr std::size_t kParallelChunkRows = 64;

[[nodiscard]] inline float exact_gelu(float x) noexcept {
    return 0.5F * x * (1.0F + std::erf(x * kInvSqrt2));
}

[[nodiscard]] inline float sigmoid_f32(float x) noexcept {
    if (x >= 0.0F) {
        const float z = std::exp(-x);
        return 1.0F / (1.0F + z);
    }
    const float z = std::exp(x);
    return z / (1.0F + z);
}

[[nodiscard]] inline float dot_contiguous(const float* a,
                                          const float* b,
                                          std::size_t len) noexcept {
    float s0 = 0.0F;
    float s1 = 0.0F;
    float s2 = 0.0F;
    float s3 = 0.0F;
    std::size_t i = 0;
    for (; i + 4U <= len; i += 4U) {
        s0 += a[i] * b[i];
        s1 += a[i + 1U] * b[i + 1U];
        s2 += a[i + 2U] * b[i + 2U];
        s3 += a[i + 3U] * b[i + 3U];
    }
    float tail = 0.0F;
    for (; i < len; ++i) {
        tail += a[i] * b[i];
    }
    return ((s0 + s1) + (s2 + s3)) + tail;
}

void linear_nt_range(const float* x,
                     std::size_t row_begin,
                     std::size_t row_end,
                     std::size_t in_dim,
                     const float* weight,
                     const float* bias,
                     std::size_t out_dim,
                     bool apply_gelu,
                     float* out) noexcept {
    for (std::size_t r = row_begin; r < row_end; ++r) {
        const float* x_row = x + r * in_dim;
        float* o_row = out + r * out_dim;

        std::size_t o = 0;
        for (; o + 4U <= out_dim; o += 4U) {
            const float* w0 = weight + (o + 0U) * in_dim;
            const float* w1 = weight + (o + 1U) * in_dim;
            const float* w2 = weight + (o + 2U) * in_dim;
            const float* w3 = weight + (o + 3U) * in_dim;

            float acc0 = (bias != nullptr) ? bias[o + 0U] : 0.0F;
            float acc1 = (bias != nullptr) ? bias[o + 1U] : 0.0F;
            float acc2 = (bias != nullptr) ? bias[o + 2U] : 0.0F;
            float acc3 = (bias != nullptr) ? bias[o + 3U] : 0.0F;

            for (std::size_t k = 0; k < in_dim; ++k) {
                const float xv = x_row[k];
                acc0 += xv * w0[k];
                acc1 += xv * w1[k];
                acc2 += xv * w2[k];
                acc3 += xv * w3[k];
            }

            if (apply_gelu) {
                acc0 = exact_gelu(acc0);
                acc1 = exact_gelu(acc1);
                acc2 = exact_gelu(acc2);
                acc3 = exact_gelu(acc3);
            }
            o_row[o + 0U] = acc0;
            o_row[o + 1U] = acc1;
            o_row[o + 2U] = acc2;
            o_row[o + 3U] = acc3;
        }

        for (; o < out_dim; ++o) {
            float acc = (bias != nullptr) ? bias[o] : 0.0F;
            acc += dot_contiguous(x_row, weight + o * in_dim, in_dim);
            o_row[o] = apply_gelu ? exact_gelu(acc) : acc;
        }
    }
}

void linear_nt(std::span<const float> x,
               std::size_t rows,
               std::size_t in_dim,
               std::span<const float> weight,
               const float* bias,
               std::size_t out_dim,
               bool apply_gelu,
               std::vector<float>& out,
               core::ThreadPool* pool) {
    out.resize(rows * out_dim);
    if (rows == 0U) {
        return;
    }

    if (pool != nullptr && rows >= kMinParallelRows && pool->worker_count() > 1U) {
        const std::size_t num_chunks =
            (rows + kParallelChunkRows - 1U) / kParallelChunkRows;
        pool->parallel_for(num_chunks, [&](std::size_t chunk_idx) {
            const std::size_t begin = chunk_idx * kParallelChunkRows;
            const std::size_t end = std::min(rows, begin + kParallelChunkRows);
            linear_nt_range(
                x.data(), begin, end, in_dim, weight.data(), bias, out_dim, apply_gelu, out.data());
        });
        return;
    }

    linear_nt_range(
        x.data(), 0U, rows, in_dim, weight.data(), bias, out_dim, apply_gelu, out.data());
}

void layernorm_rows(std::span<const float> x,
                    std::size_t rows,
                    std::size_t dim,
                    std::span<const float> weight,
                    std::span<const float> bias,
                    std::vector<float>& out) noexcept {
    out.resize(rows * dim);
    const float inv_dim = 1.0F / static_cast<float>(dim);
    for (std::size_t r = 0; r < rows; ++r) {
        const float* src = x.data() + r * dim;
        float* dst = out.data() + r * dim;

        double sum = 0.0;
        for (std::size_t c = 0; c < dim; ++c) {
            sum += static_cast<double>(src[c]);
        }
        const float mean = static_cast<float>(sum) * inv_dim;

        double var_sum = 0.0;
        for (std::size_t c = 0; c < dim; ++c) {
            const double diff = static_cast<double>(src[c] - mean);
            var_sum += diff * diff;
        }
        const float inv_std =
            1.0F / std::sqrt(static_cast<float>(var_sum) * inv_dim + kLayerNormEps);

        for (std::size_t c = 0; c < dim; ++c) {
            dst[c] = (src[c] - mean) * inv_std * weight[c] + bias[c];
        }
    }
}

// Extracts non-overlapping [3, patch_h, patch_w] patches from HWC float tensor [H, W, 3].
void extract_chw_patches(std::span<const float> img_hwc,
                         std::size_t grid_h,
                         std::size_t grid_w,
                         std::size_t patch_h,
                         std::size_t patch_w,
                         std::vector<float>& patches_out) noexcept {
    const std::size_t img_w = grid_w * patch_w;
    const std::size_t patch_area = patch_h * patch_w;
    const std::size_t patch_dim = 3U * patch_area;
    patches_out.resize(grid_h * grid_w * patch_dim);

    for (std::size_t pr = 0; pr < grid_h; ++pr) {
        for (std::size_t pc = 0; pc < grid_w; ++pc) {
            float* dst = patches_out.data() + (pr * grid_w + pc) * patch_dim;
            float* dst_r = dst;
            float* dst_g = dst + patch_area;
            float* dst_b = dst + 2U * patch_area;

            for (std::size_t dy = 0; dy < patch_h; ++dy) {
                const std::size_t y = pr * patch_h + dy;
                const float* row_ptr = img_hwc.data() + (y * img_w + pc * patch_w) * 3U;
                for (std::size_t dx = 0; dx < patch_w; ++dx) {
                    const std::size_t p_off = dy * patch_w + dx;
                    dst_r[p_off] = row_ptr[dx * 3U + 0U];
                    dst_g[p_off] = row_ptr[dx * 3U + 1U];
                    dst_b[p_off] = row_ptr[dx * 3U + 2U];
                }
            }
        }
    }
}

struct ConvNeXtScratch {
    std::vector<float> dw;
    std::vector<float> row_mean;
    std::vector<float> row_ctx;
    std::vector<float> col_mean;
    std::vector<float> col_ctx;
    std::vector<float> norm_buf;
    std::vector<float> mlp_mid;
    std::vector<float> mlp_out;
};

void run_convnext_global_block(std::vector<float>& x,
                               std::size_t grid_h,
                               std::size_t grid_w,
                               const ConvNeXtGlobalBlockWeights& blk,
                               ConvNeXtScratch& scratch,
                               core::ThreadPool* pool) {
    constexpr std::size_t kC = kSpatialChannels;
    constexpr std::size_t kM = kSpatialMlpDim;
    const std::size_t tokens = grid_h * grid_w;

    // 1. 7x7 depthwise conv (pad = 3, groups = 128).
    scratch.dw.resize(tokens * kC);
    const auto compute_dw_row = [&](std::size_t r) noexcept {
        for (std::size_t c = 0; c < grid_w; ++c) {
            float* dst = scratch.dw.data() + (r * grid_w + c) * kC;
            std::copy_n(blk.dwconv_b.data(), kC, dst);

            for (int kr = 0; kr < 7; ++kr) {
                const int ir = static_cast<int>(r) + kr - 3;
                if (ir < 0 || ir >= static_cast<int>(grid_h)) {
                    continue;
                }
                for (int kc = 0; kc < 7; ++kc) {
                    const int ic = static_cast<int>(c) + kc - 3;
                    if (ic < 0 || ic >= static_cast<int>(grid_w)) {
                        continue;
                    }
                    const float* w_kc =
                        blk.dwconv_w_k_c.data() +
                        static_cast<std::size_t>(kr * 7 + kc) * kC;
                    const float* src =
                        x.data() +
                        (static_cast<std::size_t>(ir) * grid_w +
                         static_cast<std::size_t>(ic)) *
                            kC;
                    for (std::size_t ch = 0; ch < kC; ++ch) {
                        dst[ch] += w_kc[ch] * src[ch];
                    }
                }
            }
        }
    };

    if (pool != nullptr && tokens >= kMinParallelRows && pool->worker_count() > 1U) {
        pool->parallel_for(grid_h, compute_dw_row);
    } else {
        for (std::size_t r = 0; r < grid_h; ++r) {
            compute_dw_row(r);
        }
    }

    // 2. Axial global context: h = dw + mean_W(dw) @ row_proj.T + mean_H(dw) @ col_proj.T.
    scratch.row_mean.assign(grid_h * kC, 0.0F);
    scratch.col_mean.assign(grid_w * kC, 0.0F);
    const float inv_w = 1.0F / static_cast<float>(grid_w);
    const float inv_h = 1.0F / static_cast<float>(grid_h);

    for (std::size_t r = 0; r < grid_h; ++r) {
        float* rm = scratch.row_mean.data() + r * kC;
        for (std::size_t c = 0; c < grid_w; ++c) {
            const float* px = scratch.dw.data() + (r * grid_w + c) * kC;
            float* cm = scratch.col_mean.data() + c * kC;
            for (std::size_t ch = 0; ch < kC; ++ch) {
                rm[ch] += px[ch];
                cm[ch] += px[ch];
            }
        }
        for (std::size_t ch = 0; ch < kC; ++ch) {
            rm[ch] *= inv_w;
        }
    }
    for (std::size_t c = 0; c < grid_w; ++c) {
        float* cm = scratch.col_mean.data() + c * kC;
        for (std::size_t ch = 0; ch < kC; ++ch) {
            cm[ch] *= inv_h;
        }
    }

    linear_nt(scratch.row_mean, grid_h, kC, blk.row_proj_w, nullptr, kC, false, scratch.row_ctx, nullptr);
    linear_nt(scratch.col_mean, grid_w, kC, blk.col_proj_w, nullptr, kC, false, scratch.col_ctx, nullptr);

    for (std::size_t r = 0; r < grid_h; ++r) {
        const float* rc = scratch.row_ctx.data() + r * kC;
        for (std::size_t c = 0; c < grid_w; ++c) {
            const float* cc = scratch.col_ctx.data() + c * kC;
            float* h_px = scratch.dw.data() + (r * grid_w + c) * kC;
            for (std::size_t ch = 0; ch < kC; ++ch) {
                h_px[ch] += rc[ch] + cc[ch];
            }
        }
    }

    // 3. LayerNorm + GELU MLP + gamma residual.
    layernorm_rows(scratch.dw, tokens, kC, blk.norm_w, blk.norm_b, scratch.norm_buf);
    linear_nt(
        scratch.norm_buf, tokens, kC, blk.fc1_w, blk.fc1_b.data(), kM, /*apply_gelu=*/true, scratch.mlp_mid, pool);
    linear_nt(
        scratch.mlp_mid, tokens, kM, blk.fc2_w, blk.fc2_b.data(), kC, /*apply_gelu=*/false, scratch.mlp_out, pool);

    for (std::size_t t = 0; t < tokens; ++t) {
        float* x_tok = x.data() + t * kC;
        const float* m_tok = scratch.mlp_out.data() + t * kC;
        for (std::size_t ch = 0; ch < kC; ++ch) {
            x_tok[ch] += blk.gamma[ch] * m_tok[ch];
        }
    }
}

void softmax_inplace(std::span<float> logits) noexcept {
    if (logits.empty()) {
        return;
    }
    const float max_v = *std::ranges::max_element(logits);
    double sum = 0.0;
    for (float& v : logits) {
        v = std::exp(v - max_v);
        sum += static_cast<double>(v);
    }
    const float inv_sum = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0F;
    for (float& v : logits) {
        v *= inv_sum;
    }
}

[[nodiscard]] float cosine_distance_vec(std::span<const float> a,
                                        std::span<const float> b) noexcept {
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double av = static_cast<double>(a[i]);
        const double bv = static_cast<double>(b[i]);
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    const double inv_a = 1.0 / std::max(std::sqrt(na), 1.0e-6);
    const double inv_b = 1.0 / std::max(std::sqrt(nb), 1.0e-6);
    const double cos_ab = dot * inv_a * inv_b;
    return static_cast<float>(std::max(0.0, 1.0 - cos_ab));
}

}  // namespace

std::vector<float> forward_spatial_box_net(std::span<const float> norm_rgb_hwc,
                                           const SpatialBoxNetWeights& weights,
                                           core::ThreadPool* pool) {
    constexpr std::size_t kExpectedFloats = 384U * 640U * 3U;
    if (norm_rgb_hwc.size() != kExpectedFloats) {
        return {};
    }

    std::vector<float> patches;
    extract_chw_patches(norm_rgb_hwc, kSpatialGridH, kSpatialGridW, 8U, 8U, patches);

    std::vector<float> tok;
    linear_nt(patches,
              kSpatialTokens,
              kSpatialPatchDim,
              weights.stem_w,
              weights.stem_b.data(),
              kSpatialChannels,
              /*apply_gelu=*/false,
              tok,
              pool);
    for (std::size_t i = 0; i < tok.size(); ++i) {
        tok[i] += weights.pos_embed[i];
    }

    ConvNeXtScratch scratch;
    for (const auto& blk : weights.blocks) {
        run_convnext_global_block(tok, kSpatialGridH, kSpatialGridW, blk, scratch, pool);
    }

    std::vector<float> head_normed;
    layernorm_rows(
        tok, kSpatialTokens, kSpatialChannels, weights.head_norm_w, weights.head_norm_b, head_normed);

    std::vector<float> logits;
    linear_nt(head_normed,
              kSpatialTokens,
              kSpatialChannels,
              weights.head_w,
              weights.head_b.data(),
              kSpatialOutDim,
              /*apply_gelu=*/false,
              logits,
              pool);

    // Pixel-shuffle 2x: per (pr, pc), 16 logits reshape as [4, 2, 2] -> [4, 96, 160] + sigmoid.
    constexpr std::size_t kOutH = kSpatialGridH * 2U;  // 96
    constexpr std::size_t kOutW = kSpatialGridW * 2U;  // 160
    constexpr std::size_t kPlaneSize = kOutH * kOutW;
    std::vector<float> probs(4U * kPlaneSize, 0.0F);

    for (std::size_t pr = 0; pr < kSpatialGridH; ++pr) {
        for (std::size_t pc = 0; pc < kSpatialGridW; ++pc) {
            const float* lg = logits.data() + (pr * kSpatialGridW + pc) * kSpatialOutDim;
            for (std::size_t ch = 0; ch < 4U; ++ch) {
                float* plane = probs.data() + ch * kPlaneSize;
                for (std::size_t sr = 0; sr < 2U; ++sr) {
                    for (std::size_t sc = 0; sc < 2U; ++sc) {
                        const float z = lg[ch * 4U + sr * 2U + sc];
                        plane[(pr * 2U + sr) * kOutW + (pc * 2U + sc)] = sigmoid_f32(z);
                    }
                }
            }
        }
    }
    return probs;
}

GlyphForwardOutput forward_glyph_embed_net(std::span<const float> padded_norm_rgb_hwc,
                                           const GlyphEmbedNetWeights& weights) {
    constexpr std::size_t kExpectedFloats = 48U * 192U * 3U;
    if (padded_norm_rgb_hwc.size() != kExpectedFloats) {
        return {};
    }

    std::vector<float> patches;
    extract_chw_patches(padded_norm_rgb_hwc, kGlyphGridH, kGlyphGridW, 8U, 8U, patches);

    std::vector<float> tok;
    linear_nt(patches,
              kGlyphTokens,
              kSpatialPatchDim,
              weights.stem_w,
              weights.stem_b.data(),
              kSpatialChannels,
              /*apply_gelu=*/false,
              tok,
              nullptr);
    for (std::size_t i = 0; i < tok.size(); ++i) {
        tok[i] += weights.pos_embed[i];
    }

    ConvNeXtScratch scratch;
    for (const auto& blk : weights.blocks) {
        run_convnext_global_block(tok, kGlyphGridH, kGlyphGridW, blk, scratch, nullptr);
    }

    std::vector<float> u;
    layernorm_rows(
        tok, kGlyphTokens, kSpatialChannels, weights.head_norm_w, weights.head_norm_b, u);

    std::array<float, kGlyphTokens> attn_w{};
    for (std::size_t t = 0; t < kGlyphTokens; ++t) {
        attn_w[t] = dot_contiguous(
                        u.data() + t * kSpatialChannels,
                        weights.attn_pool_w.data(),
                        kSpatialChannels) +
                    weights.attn_pool_b;
    }
    softmax_inplace(attn_w);

    std::array<float, kSpatialChannels> pooled{};
    for (std::size_t t = 0; t < kGlyphTokens; ++t) {
        const float wt = attn_w[t];
        const float* u_tok = u.data() + t * kSpatialChannels;
        for (std::size_t c = 0; c < kSpatialChannels; ++c) {
            pooled[c] += wt * u_tok[c];
        }
    }

    const float cls_logit =
        dot_contiguous(pooled.data(), weights.cls_head_w.data(), kSpatialChannels) +
        weights.cls_head_b;

    GlyphForwardOutput out{};
    out.text_prob = sigmoid_f32(cls_logit);

    double norm_sq = 0.0;
    for (std::size_t d = 0; d < kGlyphEmbedDim; ++d) {
        const float raw =
            dot_contiguous(
                pooled.data(), weights.emb_head_w.data() + d * kSpatialChannels, kSpatialChannels) +
            weights.emb_head_b[d];
        out.embedding[d] = raw;
        norm_sq += static_cast<double>(raw) * static_cast<double>(raw);
    }

    const float inv_norm =
        1.0F / std::max(static_cast<float>(std::sqrt(norm_sq)), kNormalizeEps);
    for (float& v : out.embedding) {
        v *= inv_norm;
    }
    return out;
}

std::vector<TemporalProbStep> forward_shot_chapter_net(
    std::span<const float> frames_rgb01_thwc,
    std::size_t num_frames,
    const ShotChapterNetWeights& weights,
    core::ThreadPool* pool) {
    constexpr std::size_t kFrameH = 36U;
    constexpr std::size_t kFrameW = 64U;
    constexpr std::size_t kFramePx = kFrameH * kFrameW;
    constexpr std::size_t kFrameFloats = kFramePx * 3U;

    if (num_frames == 0U || frames_rgb01_thwc.size() != num_frames * kFrameFloats) {
        return {};
    }

    // 1. Per-frame visual patch embedding v_vis [T, 96] + per-frame luma/RGB stats.
    std::vector<float> v_vis_all(num_frames * kTemporalVisDim, 0.0F);
    std::vector<float> luma_all(num_frames * kFramePx, 0.0F);
    std::vector<std::array<float, 11>> base_stats(num_frames);

    const auto compute_frame_features = [&](std::size_t t) {
        const float* rgb = frames_rgb01_thwc.data() + t * kFrameFloats;
        float* luma = luma_all.data() + t * kFramePx;

        std::array<float, kFrameFloats> norm_rgb{};
        double sum_l = 0.0;
        double sum_r = 0.0;
        double sum_g = 0.0;
        double sum_b = 0.0;
        std::size_t dark_cnt = 0;
        std::size_t bright_cnt = 0;

        for (std::size_t px = 0; px < kFramePx; ++px) {
            const float r = rgb[px * 3U + 0U];
            const float g = rgb[px * 3U + 1U];
            const float b = rgb[px * 3U + 2U];
            const float lum = kLumaR * r + kLumaG * g + kLumaB * b;
            luma[px] = lum;
            sum_l += static_cast<double>(lum);
            sum_r += static_cast<double>(r);
            sum_g += static_cast<double>(g);
            sum_b += static_cast<double>(b);
            if (lum < kLumaBlackThresh) {
                ++dark_cnt;
            }
            if (lum > kLumaWhiteThresh) {
                ++bright_cnt;
            }

            norm_rgb[px * 3U + 0U] = r * 2.0F - 1.0F;
            norm_rgb[px * 3U + 1U] = g * 2.0F - 1.0F;
            norm_rgb[px * 3U + 2U] = b * 2.0F - 1.0F;
        }

        const float inv_px = 1.0F / static_cast<float>(kFramePx);
        const float mean_l = static_cast<float>(sum_l) * inv_px;
        const float mean_r = static_cast<float>(sum_r) * inv_px;
        const float mean_g = static_cast<float>(sum_g) * inv_px;
        const float mean_b = static_cast<float>(sum_b) * inv_px;

        double var_l = 0.0;
        double var_r = 0.0;
        double var_g = 0.0;
        double var_b = 0.0;
        for (std::size_t px = 0; px < kFramePx; ++px) {
            const double dl = static_cast<double>(luma[px] - mean_l);
            const double dr = static_cast<double>(rgb[px * 3U + 0U] - mean_r);
            const double dg = static_cast<double>(rgb[px * 3U + 1U] - mean_g);
            const double db = static_cast<double>(rgb[px * 3U + 2U] - mean_b);
            var_l += dl * dl;
            var_r += dr * dr;
            var_g += dg * dg;
            var_b += db * db;
        }

        double edge_dx = 0.0;
        for (std::size_t r = 0; r < kFrameH; ++r) {
            const float* row = luma + r * kFrameW;
            for (std::size_t c = 0; c + 1U < kFrameW; ++c) {
                edge_dx += std::abs(static_cast<double>(row[c + 1U] - row[c]));
            }
        }
        double edge_dy = 0.0;
        for (std::size_t r = 0; r + 1U < kFrameH; ++r) {
            const float* row0 = luma + r * kFrameW;
            const float* row1 = luma + (r + 1U) * kFrameW;
            for (std::size_t c = 0; c < kFrameW; ++c) {
                edge_dy += std::abs(static_cast<double>(row1[c] - row0[c]));
            }
        }
        const double mean_dx =
            edge_dx / static_cast<double>(kFrameH * (kFrameW - 1U));
        const double mean_dy =
            edge_dy / static_cast<double>((kFrameH - 1U) * kFrameW);
        const float edge_l1_xy = static_cast<float>(0.5 * (mean_dx + mean_dy));

        constexpr float kStdEps = 1.0e-8F;
        base_stats[t] = {
            mean_l,
            std::sqrt(static_cast<float>(var_l) * inv_px + kStdEps),
            static_cast<float>(dark_cnt) * inv_px,
            static_cast<float>(bright_cnt) * inv_px,
            edge_l1_xy,
            mean_r,
            mean_g,
            mean_b,
            std::sqrt(static_cast<float>(var_r) * inv_px + kStdEps),
            std::sqrt(static_cast<float>(var_g) * inv_px + kStdEps),
            std::sqrt(static_cast<float>(var_b) * inv_px + kStdEps),
        };

        std::vector<float> patches;
        extract_chw_patches(
            norm_rgb, kTemporalGridH, kTemporalGridW, kTemporalPatchH, kTemporalPatchW, patches);

        std::vector<float> h_p;
        linear_nt(patches,
                  kTemporalPatches,
                  kTemporalPatchDim,
                  weights.patch_proj_w,
                  weights.patch_proj_b.data(),
                  kTemporalVisDim,
                  /*apply_gelu=*/true,
                  h_p,
                  nullptr);

        std::array<float, kTemporalPatches> w_p{};
        for (std::size_t p = 0; p < kTemporalPatches; ++p) {
            w_p[p] = dot_contiguous(
                         h_p.data() + p * kTemporalVisDim,
                         weights.patch_attn_w.data(),
                         kTemporalVisDim) +
                     weights.patch_attn_b;
        }
        softmax_inplace(w_p);

        float* vis_out = v_vis_all.data() + t * kTemporalVisDim;
        for (std::size_t p = 0; p < kTemporalPatches; ++p) {
            const float wp = w_p[p];
            const float* hp = h_p.data() + p * kTemporalVisDim;
            for (std::size_t d = 0; d < kTemporalVisDim; ++d) {
                vis_out[d] += wp * hp[d];
            }
        }
    };

    if (pool != nullptr && num_frames >= 16U && pool->worker_count() > 1U) {
        pool->parallel_for(num_frames, compute_frame_features);
    } else {
        for (std::size_t t = 0; t < num_frames; ++t) {
            compute_frame_features(t);
        }
    }

    // 2. Assemble [T, 112] = concat(v_vis [96], exact 16-D stats).
    const auto frame_l1 = [&](std::size_t a, std::size_t b) noexcept -> float {
        if (a == b) {
            return 0.0F;
        }
        const float* fa = frames_rgb01_thwc.data() + a * kFrameFloats;
        const float* fb = frames_rgb01_thwc.data() + b * kFrameFloats;
        double sum = 0.0;
        for (std::size_t i = 0; i < kFrameFloats; ++i) {
            sum += std::abs(static_cast<double>(fa[i] - fb[i]));
        }
        return static_cast<float>(sum / static_cast<double>(kFrameFloats));
    };

    std::vector<float> v_112(num_frames * kTemporalFrameInDim, 0.0F);
    for (std::size_t t = 0; t < num_frames; ++t) {
        const std::size_t t_prev = (t > 0U) ? (t - 1U) : 0U;
        const std::size_t t_next = (t + 1U < num_frames) ? (t + 1U) : (num_frames - 1U);

        const float l1_prev1 = frame_l1(t, t_prev);
        const float l1_next1 = frame_l1(t_next, t);
        const float l1_span2 = frame_l1(t_next, t_prev);

        const std::span<const float> vis_cur{v_vis_all.data() + t * kTemporalVisDim, kTemporalVisDim};
        const std::span<const float> vis_prev{
            v_vis_all.data() + t_prev * kTemporalVisDim, kTemporalVisDim};
        const std::span<const float> vis_next{
            v_vis_all.data() + t_next * kTemporalVisDim, kTemporalVisDim};

        const float cos_dist_prev1 =
            (t == t_prev) ? 0.0F : cosine_distance_vec(vis_cur, vis_prev);
        const float cos_dist_next1 =
            (t == t_next) ? 0.0F : cosine_distance_vec(vis_cur, vis_next);

        float* row = v_112.data() + t * kTemporalFrameInDim;
        std::copy_n(vis_cur.data(), kTemporalVisDim, row);

        const auto& bs = base_stats[t];
        float* st = row + kTemporalVisDim;
        st[0] = bs[0];   // mean_luma
        st[1] = bs[1];   // std_luma
        st[2] = bs[2];   // mean(luma < 0.06)
        st[3] = bs[3];   // mean(luma > 0.94)
        st[4] = bs[4];   // edge_l1_xy
        st[5] = l1_prev1;
        st[6] = l1_next1;
        st[7] = l1_span2;
        st[8] = bs[5];   // mean_R
        st[9] = bs[6];   // mean_G
        st[10] = bs[7];  // mean_B
        st[11] = bs[8];  // std_R
        st[12] = bs[9];  // std_G
        st[13] = bs[10]; // std_B
        st[14] = cos_dist_prev1;
        st[15] = cos_dist_next1;
    }

    // 3. Frame projection + LayerNorm -> z [T, 128].
    std::vector<float> proj_gelu;
    linear_nt(v_112,
              num_frames,
              kTemporalFrameInDim,
              weights.frame_proj_w,
              weights.frame_proj_b.data(),
              kTemporalChannels,
              /*apply_gelu=*/true,
              proj_gelu,
              pool);

    std::vector<float> z;
    layernorm_rows(proj_gelu,
                   num_frames,
                   kTemporalChannels,
                   weights.frame_norm_w,
                   weights.frame_norm_b,
                   z);

    // 4. Four dilated K=5 1D-conv blocks (dilation = 1, 2, 4, 8, zero-padded).
    std::vector<float> conv_out(num_frames * kTemporalChannels, 0.0F);
    std::vector<float> tap_proj;
    std::vector<float> norm_buf;
    std::vector<float> mlp_mid;
    std::vector<float> mlp_out;

    for (std::size_t l = 0; l < kTemporalNumBlocks; ++l) {
        const auto& blk = weights.blocks[l];
        const int dilation = 1 << static_cast<int>(l);

        for (std::size_t t = 0; t < num_frames; ++t) {
            std::copy_n(blk.conv_b.data(), kTemporalChannels, conv_out.data() + t * kTemporalChannels);
        }

        for (std::size_t k = 0; k < kTemporalKernel; ++k) {
            const int shift = (static_cast<int>(k) - 2) * dilation;
            const std::span<const float> tap_w{
                blk.conv_w.data() + k * kTemporalChannels * kTemporalChannels,
                kTemporalChannels * kTemporalChannels};
            linear_nt(z,
                      num_frames,
                      kTemporalChannels,
                      tap_w,
                      nullptr,
                      kTemporalChannels,
                      /*apply_gelu=*/false,
                      tap_proj,
                      pool);

            for (std::size_t t = 0; t < num_frames; ++t) {
                const int src_t = static_cast<int>(t) + shift;
                if (src_t < 0 || src_t >= static_cast<int>(num_frames)) {
                    continue;
                }
                float* dst = conv_out.data() + t * kTemporalChannels;
                const float* src =
                    tap_proj.data() + static_cast<std::size_t>(src_t) * kTemporalChannels;
                for (std::size_t c = 0; c < kTemporalChannels; ++c) {
                    dst[c] += src[c];
                }
            }
        }

        layernorm_rows(conv_out, num_frames, kTemporalChannels, blk.norm_w, blk.norm_b, norm_buf);
        linear_nt(norm_buf,
                  num_frames,
                  kTemporalChannels,
                  blk.fc1_w,
                  blk.fc1_b.data(),
                  kTemporalMlpDim,
                  /*apply_gelu=*/true,
                  mlp_mid,
                  pool);
        linear_nt(mlp_mid,
                  num_frames,
                  kTemporalMlpDim,
                  blk.fc2_w,
                  blk.fc2_b.data(),
                  kTemporalChannels,
                  /*apply_gelu=*/false,
                  mlp_out,
                  pool);

        for (std::size_t t = 0; t < num_frames; ++t) {
            float* z_row = z.data() + t * kTemporalChannels;
            const float* m_row = mlp_out.data() + t * kTemporalChannels;
            for (std::size_t c = 0; c < kTemporalChannels; ++c) {
                z_row[c] += blk.gamma[c] * m_row[c];
            }
        }
    }

    // 5. Final LayerNorm + 3-way sigmoid head.
    std::vector<float> head_normed;
    layernorm_rows(
        z, num_frames, kTemporalChannels, weights.head_norm_w, weights.head_norm_b, head_normed);

    std::vector<float> logits;
    linear_nt(head_normed,
              num_frames,
              kTemporalChannels,
              weights.head_w,
              weights.head_b.data(),
              kTemporalOutDim,
              /*apply_gelu=*/false,
              logits,
              pool);

    std::vector<TemporalProbStep> steps(num_frames);
    for (std::size_t t = 0; t < num_frames; ++t) {
        const float* lg = logits.data() + t * kTemporalOutDim;
        steps[t].shot_cut_prob = sigmoid_f32(lg[0]);
        steps[t].chapter_prob = sigmoid_f32(lg[1]);
        steps[t].dead_air_prob = sigmoid_f32(lg[2]);
    }
    return steps;
}

}  // namespace neural::detail
