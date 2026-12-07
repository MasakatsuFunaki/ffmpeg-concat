#include "extract/gpu/strikemamba_cuda.h"

#ifdef _WIN32
#include "extract/gpu/strikemamba_ptx_embedded.h"
#include "core/profiler.h"

#include <boost/log/trivial.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <utility>
#include <vector>
#endif

namespace extract::gpu {

#ifdef _WIN32

namespace {

[[nodiscard]] constexpr unsigned int ceil_div_u32(std::size_t num, unsigned int den) noexcept {
    return static_cast<unsigned int>((num + den - 1U) / den);
}

// IEEE-754 float32 -> binary16 round-to-nearest-even (used only for tiny 2-float delta_tau host pack).
[[nodiscard]] std::uint16_t float_to_fp16_bits(float value) noexcept {
    std::uint32_t fbits = 0;
    std::memcpy(&fbits, &value, sizeof(float));
    const std::uint32_t sign = (fbits >> 16U) & 0x8000U;
    const std::int32_t exp = static_cast<std::int32_t>((fbits >> 23U) & 0xFFU) - 127 + 15;
    std::uint32_t mant = fbits & 0x007FFFFFU;

    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<std::uint16_t>(sign);
        }
        mant |= 0x00800000U;
        const auto shift = static_cast<std::uint32_t>(14 - exp);
        const std::uint32_t half_bit = 1U << (shift - 1U);
        const std::uint32_t sticky = (mant & (half_bit - 1U)) != 0U ? 1U : 0U;
        const std::uint32_t lsb = (mant >> shift) & 1U;
        mant = (mant + half_bit - 1U + (lsb | sticky)) >> shift;
        return static_cast<std::uint16_t>(sign | mant);
    }
    if (exp == 0xFF - 127 + 15) {
        if (mant == 0U) {
            return static_cast<std::uint16_t>(sign | 0x7C00U);
        }
        return static_cast<std::uint16_t>(sign | 0x7E00U);
    }
    const std::uint32_t round_bit = 0x00001000U;
    const std::uint32_t sticky = (mant & 0x00000FFFU) != 0U ? 1U : 0U;
    const std::uint32_t lsb = (mant >> 13U) & 1U;
    mant += round_bit - 1U + (lsb | sticky);
    std::int32_t out_exp = exp;
    if ((mant & 0x00800000U) != 0U) {
        mant = 0U;
        ++out_exp;
    }
    if (out_exp >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7C00U);
    }
    return static_cast<std::uint16_t>(
        sign | (static_cast<std::uint32_t>(out_exp) << 10U) | (mant >> 13U));
}

constexpr double kClipCosScale = 18.0;
constexpr double kNegCosMidpoint = 0.16;
constexpr double kNegCosScale = 18.0;
constexpr double kSigmoidClamp = 60.0;
constexpr double kJunkPenaltyWeight = 0.90;
constexpr double kAestheticWeight = 0.65;
constexpr double kClimaxWeight = 0.35;
constexpr double kPosCosWeight = 0.75;
constexpr double kPosPatchWeight = 0.25;
constexpr double kPromptAppealBase = 0.82;
constexpr double kPromptAppealWeight = 0.18;
constexpr double kNegCosBaseWeight = 0.75;
constexpr double kNegPatchBoostWeight = 0.25;
constexpr double kNegMaxPenalty = 0.85;

constexpr std::size_t kLumaCanvasWidth = 256;
constexpr std::size_t kLumaCellSize = 16;
constexpr std::size_t kUpperLumaRows = kStrikeUpperSigRows * kLumaCellSize;      // 96
constexpr std::size_t kUpperLumaFloats = kUpperLumaRows * kLumaCanvasWidth;       // 24,576
constexpr double kInvLumaCellPixels = 1.0 / static_cast<double>(kLumaCellSize * kLumaCellSize);
constexpr double kMinUpperZnccNorm = 1.0e-3;

[[nodiscard]] bool compute_upper_luma_zncc_96(
    std::span<const float> top_luma,
    std::array<float, kStrikeUpperSigDim>& out_sig) noexcept {
    out_sig.fill(0.0f);
    if (top_luma.size() < kUpperLumaFloats) {
        return false;
    }

    std::array<double, kStrikeUpperSigDim> cells{};
    double cell_sum = 0.0;
    for (std::size_t gr = 0; gr < kStrikeUpperSigRows; ++gr) {
        const std::size_t base_y = gr * kLumaCellSize;
        for (std::size_t gc = 0; gc < kStrikeUpperSigCols; ++gc) {
            const std::size_t base_x = gc * kLumaCellSize;
            double acc = 0.0;
            for (std::size_t dy = 0; dy < kLumaCellSize; ++dy) {
                const float* row = &top_luma[(base_y + dy) * kLumaCanvasWidth + base_x];
                for (std::size_t dx = 0; dx < kLumaCellSize; ++dx) {
                    const double px = static_cast<double>(row[dx]);
                    if (!std::isfinite(px)) {
                        return false;
                    }
                    acc += px;
                }
            }
            const double mean_px = acc * kInvLumaCellPixels;
            cells[gr * kStrikeUpperSigCols + gc] = mean_px;
            cell_sum += mean_px;
        }
    }

    const double mean_cell = cell_sum / static_cast<double>(kStrikeUpperSigDim);
    double sum_sq = 0.0;
    for (double& v : cells) {
        v -= mean_cell;
        sum_sq += v * v;
    }

    const double norm = std::sqrt(sum_sq);
    if (!std::isfinite(norm) || norm <= kMinUpperZnccNorm) {
        return false;
    }

    const double inv_norm = 1.0 / norm;
    for (std::size_t i = 0; i < kStrikeUpperSigDim; ++i) {
        out_sig[i] = static_cast<float>(cells[i] * inv_norm);
    }
    return true;
}

[[nodiscard]] double dot_product_512(const std::array<float, kStrikeEmbedDim>& a,
                                     const std::array<float, kStrikeEmbedDim>& b) noexcept {
    double sum = 0.0;
    for (std::size_t i = 0; i < kStrikeEmbedDim; ++i) {
        sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return sum;
}

[[nodiscard]] double calibrated_sigmoid(double value, double midpoint, double scale) noexcept {
    if (!std::isfinite(value)) {
        return 0.0;
    }
    const double z = std::clamp((value - midpoint) * scale, -kSigmoidClamp, kSigmoidClamp);
    return 1.0 / (1.0 + std::exp(-z));
}

[[nodiscard]] StrikeFrameOutput compute_final_score(
    double aesthetic,
    double climax,
    double junk_prob,
    const std::array<float, kStrikeEmbedDim>& v_sem,
    float pos_patch_score,
    float neg_patch_score,
    const PreparedQueryGpu& query,
    double pos_cos_midpoint = kDefaultClipCosMidpoint) noexcept {
    aesthetic = std::isfinite(aesthetic) ? std::clamp(aesthetic, 0.0, 1.0) : 0.0;
    climax = std::isfinite(climax) ? std::clamp(climax, 0.0, 1.0) : 0.0;
    junk_prob = std::isfinite(junk_prob) ? std::clamp(junk_prob, 0.0, 1.0) : 1.0;

    const double clean_gate = 1.0 - kJunkPenaltyWeight * junk_prob;
    const double visual_appeal = kAestheticWeight * aesthetic + kClimaxWeight * climax;

    double rel = visual_appeal;
    if (query.positive.active) {
        const double eff_midpoint = std::isfinite(pos_cos_midpoint)
                                        ? std::clamp(pos_cos_midpoint, -1.0, 1.0)
                                        : kDefaultClipCosMidpoint;
        const double dot_pos = dot_product_512(v_sem, query.positive.sem_embedding);
        const double s_cos = calibrated_sigmoid(dot_pos, eff_midpoint, kClipCosScale);
        const double raw_pos_patch = static_cast<double>(pos_patch_score);
        const double s_patch =
            std::isfinite(raw_pos_patch) ? std::clamp(raw_pos_patch, 0.0, 1.0) : 0.0;
        const double pos_match = kPosCosWeight * s_cos + kPosPatchWeight * s_patch;
        rel = pos_match * (kPromptAppealBase + kPromptAppealWeight * visual_appeal);
    }

    double neg_gate = 1.0;
    if (query.negative.active) {
        const double dot_neg = dot_product_512(v_sem, query.negative.sem_embedding);
        const double s_neg_cos = calibrated_sigmoid(dot_neg, kNegCosMidpoint, kNegCosScale);
        const double raw_neg_patch = static_cast<double>(neg_patch_score);
        const double s_neg_patch =
            std::isfinite(raw_neg_patch) ? std::clamp(raw_neg_patch, 0.0, 1.0) : 0.0;
        const double s_neg =
            s_neg_cos * (kNegCosBaseWeight + kNegPatchBoostWeight * s_neg_patch);
        neg_gate = 1.0 - kNegMaxPenalty * s_neg;
    }

    const double final_score = std::clamp(100.0 * clean_gate * rel * neg_gate, 0.0, 100.0);
    return StrikeFrameOutput{
        final_score,
        aesthetic,
        climax,
        junk_prob,
        v_sem,
        true,
    };
}

struct XfLayerWeights {
    DevicePtr ln1_w = 0;
    DevicePtr ln1_b = 0;
    DevicePtr qkv_w = 0;
    DevicePtr qkv_b = 0;
    DevicePtr out_w = 0;
    DevicePtr out_b = 0;
    DevicePtr ln2_w = 0;
    DevicePtr ln2_b = 0;
    DevicePtr fc1_w = 0;
    DevicePtr fc1_b = 0;
    DevicePtr fc2_w = 0;
    DevicePtr fc2_b = 0;
};

struct MambaDirWeights {
    DevicePtr in_proj_w = 0;
    DevicePtr in_proj_b = 0;
    DevicePtr conv1d_w = 0;
    DevicePtr conv1d_b = 0;
    DevicePtr ssm_proj_w = 0;
    DevicePtr ssm_proj_b = 0;
    DevicePtr A_log = 0;
    DevicePtr D_vec = 0;
};

struct MambaLayerWeights {
    DevicePtr ln_w = 0;
    DevicePtr ln_b = 0;
    MambaDirWeights fwd;
    MambaDirWeights bwd;
    DevicePtr out_proj_w = 0;
    DevicePtr out_proj_b = 0;
};

struct ModelWeightPointers {
    // Vision stem
    DevicePtr cls_strike = 0;
    DevicePtr cls_sem = 0;
    DevicePtr motion_proj_w = 0;
    DevicePtr motion_proj_b = 0;
    DevicePtr patch_proj_w = 0;
    DevicePtr patch_proj_b = 0;
    DevicePtr global_pos = 0;
    DevicePtr fov_proj_w = 0;
    DevicePtr fov_proj_b = 0;
    DevicePtr fov_pos = 0;

    std::vector<XfLayerWeights> vis_layers;
    DevicePtr vis_final_ln_w = 0;
    DevicePtr vis_final_ln_b = 0;
    DevicePtr vis_sem_proj_w = 0;

    // Text tower
    DevicePtr tok_embed = 0;
    DevicePtr txt_pos = 0;
    std::vector<XfLayerWeights> txt_layers;
    DevicePtr txt_final_ln_w = 0;
    DevicePtr txt_final_ln_b = 0;
    DevicePtr txt_sem_proj_w = 0;

    // Cross-attention
    DevicePtr cross_q_w = 0;
    DevicePtr cross_q_b = 0;
    DevicePtr cross_k_w = 0;
    DevicePtr cross_k_b = 0;
    DevicePtr cross_v_w = 0;
    DevicePtr cross_v_b = 0;
    DevicePtr cross_out_w = 0;
    DevicePtr cross_out_b = 0;
    DevicePtr cross_score_w = 0;
    DevicePtr cross_score_b = 0;

    // Bi-Mamba
    DevicePtr delta_tau_proj_w = 0;
    DevicePtr delta_tau_proj_b = 0;
    std::vector<MambaLayerWeights> mamba_layers;
    DevicePtr mamba_final_ln_w = 0;
    DevicePtr mamba_final_ln_b = 0;
    DevicePtr attr_head_w = 0;
    DevicePtr attr_head_b = 0;
};

struct KernelFunctions {
    OpaqueFunction anyres_resize_512 = nullptr;
    OpaqueFunction box2x2_global_patches_and_luma = nullptr;
    OpaqueFunction score_fovea_cells_576 = nullptr;
    OpaqueFunction select_top48_and_extract = nullptr;
    OpaqueFunction compute_motion_vec4 = nullptr;
    OpaqueFunction wmma_linear_f16 = nullptr;
    OpaqueFunction small_linear_f16 = nullptr;
    OpaqueFunction layernorm_f16 = nullptr;
    OpaqueFunction assemble_vis_tokens = nullptr;
    OpaqueFunction assemble_txt_tokens = nullptr;
    OpaqueFunction flash_attention_h64 = nullptr;
    OpaqueFunction l2_normalize_512_to_f32 = nullptr;
    OpaqueFunction f16_to_f32 = nullptr;
    OpaqueFunction f32_to_f16 = nullptr;
    OpaqueFunction add_inplace_f16 = nullptr;
    OpaqueFunction flip_seq_f16 = nullptr;
    OpaqueFunction mamba_conv1d_silu = nullptr;
    OpaqueFunction mamba_selective_scan = nullptr;

    [[nodiscard]] bool load_all(const CudaDriver& drv, OpaqueModule mod) noexcept {
        anyres_resize_512 = drv.get_function(mod, "sm_anyres_resize_512");
        box2x2_global_patches_and_luma = drv.get_function(mod, "sm_box2x2_global_patches_and_luma");
        score_fovea_cells_576 = drv.get_function(mod, "sm_score_fovea_cells_576");
        select_top48_and_extract = drv.get_function(mod, "sm_select_top48_and_extract");
        compute_motion_vec4 = drv.get_function(mod, "sm_compute_motion_vec4");
        wmma_linear_f16 = drv.get_function(mod, "sm_wmma_linear_f16");
        small_linear_f16 = drv.get_function(mod, "sm_small_linear_f16");
        layernorm_f16 = drv.get_function(mod, "sm_layernorm_f16");
        assemble_vis_tokens = drv.get_function(mod, "sm_assemble_vis_tokens");
        assemble_txt_tokens = drv.get_function(mod, "sm_assemble_txt_tokens");
        flash_attention_h64 = drv.get_function(mod, "sm_flash_attention_h64");
        l2_normalize_512_to_f32 = drv.get_function(mod, "sm_l2_normalize_512_to_f32");
        f16_to_f32 = drv.get_function(mod, "sm_f16_to_f32");
        f32_to_f16 = drv.get_function(mod, "sm_f32_to_f16");
        add_inplace_f16 = drv.get_function(mod, "sm_add_inplace_f16");
        flip_seq_f16 = drv.get_function(mod, "sm_flip_seq_f16");
        mamba_conv1d_silu = drv.get_function(mod, "sm_mamba_conv1d_silu");
        mamba_selective_scan = drv.get_function(mod, "sm_mamba_selective_scan");

        return anyres_resize_512 != nullptr &&
               box2x2_global_patches_and_luma != nullptr &&
               score_fovea_cells_576 != nullptr &&
               select_top48_and_extract != nullptr &&
               compute_motion_vec4 != nullptr &&
               wmma_linear_f16 != nullptr &&
               small_linear_f16 != nullptr &&
               layernorm_f16 != nullptr &&
               assemble_vis_tokens != nullptr &&
               assemble_txt_tokens != nullptr &&
               flash_attention_h64 != nullptr &&
               l2_normalize_512_to_f32 != nullptr &&
               f16_to_f32 != nullptr &&
               f32_to_f16 != nullptr &&
               add_inplace_f16 != nullptr &&
               flip_seq_f16 != nullptr &&
               mamba_conv1d_silu != nullptr &&
               mamba_selective_scan != nullptr;
    }
};

}  // namespace

struct StrikeMambaEngine::Impl {
    const CudaDriver* drv = nullptr;
    StrikeMambaConfig cfg{};
    OpaqueModule module = nullptr;
    OpaqueStream stream = nullptr;
    KernelFunctions fn{};

    ScopedDeviceBuffer weights_buf;
    ModelWeightPointers w{};

    mutable std::mutex mtx;

    // Reusable scratch buffers (protected by mtx).
    mutable ScopedDeviceBuffer host_img_stage;
    mutable ScopedDeviceBuffer canvas_512;       // [3 * 288 * 512] float32
    mutable ScopedDeviceBuffer single_luma_256;  // [256 * 144] float32
    mutable ScopedDeviceBuffer cell_scores_576;  // [576] float32
    mutable ScopedDeviceBuffer single_top48;     // [48] int32
    mutable ScopedDeviceBuffer single_gpatches;  // [144 * 768] fp16
    mutable ScopedDeviceBuffer single_fpatches;  // [48 * 768] fp16
    mutable ScopedDeviceBuffer motion_vec4;      // [4] fp16
    mutable ScopedDeviceBuffer motion_proj_out;  // [d] fp16
    mutable ScopedDeviceBuffer global_proj_out;  // [144 * d] fp16
    mutable ScopedDeviceBuffer fov_proj_out;     // [48 * d] fp16

    mutable ScopedDeviceBuffer vis_x;            // [194 * d] fp16
    mutable ScopedDeviceBuffer vis_ln;           // [194 * d] fp16
    mutable ScopedDeviceBuffer vis_qkv;          // [max(194, max_seq) * 3d] fp16
    mutable ScopedDeviceBuffer vis_attn;         // [max(194, max_seq) * d] fp16
    mutable ScopedDeviceBuffer vis_ff;           // [max(194, max_seq) * d_ff] fp16

    mutable ScopedDeviceBuffer sem_raw_f16;      // [512] fp16
    mutable ScopedDeviceBuffer sem_unit_f32;     // [512] float32
    mutable ScopedDeviceBuffer strike_tok_f32;   // [d] float32

    mutable ScopedDeviceBuffer txt_ids_gpu;      // [max_seq] int32
    mutable ScopedDeviceBuffer txt_x;            // [max_seq * d] fp16
    mutable ScopedDeviceBuffer txt_ln;           // [max_seq * d] fp16

    mutable ScopedDeviceBuffer cross_eos_f16;    // [d] fp16
    mutable ScopedDeviceBuffer cross_q;          // [d] fp16
    mutable ScopedDeviceBuffer cross_k;          // [192 * d] fp16
    mutable ScopedDeviceBuffer cross_v;          // [192 * d] fp16
    mutable ScopedDeviceBuffer cross_attn;       // [d] fp16
    mutable ScopedDeviceBuffer cross_ctx;        // [d] fp16
    mutable ScopedDeviceBuffer cross_score_f32;  // [1] float32
    mutable std::vector<float> host_upper_luma;  // [96 * 256] float32 readback scratch

    // Temporal Bi-Mamba scratch (dynamically sized to sequence length T).
    mutable ScopedDeviceBuffer mamba_u_f32;      // [T * d] float32 upload stage
    mutable ScopedDeviceBuffer mamba_u;          // [T * d] fp16
    mutable ScopedDeviceBuffer mamba_dtau_in;    // [T * 2] fp16
    mutable ScopedDeviceBuffer mamba_dtau_proj;  // [T * d] fp16
    mutable ScopedDeviceBuffer mamba_h;          // [T * d] fp16
    mutable ScopedDeviceBuffer mamba_h_rev;      // [T * d] fp16
    mutable ScopedDeviceBuffer mamba_xz;         // [T * 4d] fp16
    mutable ScopedDeviceBuffer mamba_xc;         // [T * 2d] fp16
    mutable ScopedDeviceBuffer mamba_ssm;        // [T * (2d + 32)] fp16
    mutable ScopedDeviceBuffer mamba_y;          // [T * 2d] fp16
    mutable ScopedDeviceBuffer mamba_attrs_f32;  // [T * 3] float32

    ~Impl() {
        if (drv != nullptr) {
            if (stream != nullptr) {
                drv->destroy_stream(stream);
                stream = nullptr;
            }
            if (module != nullptr) {
                drv->unload_module(module);
                module = nullptr;
            }
        }
    }

    [[nodiscard]] bool bind_weight_layout() noexcept {
        DevicePtr cursor = weights_buf.get();
        auto take = [&cursor](std::uint64_t elems) noexcept -> DevicePtr {
            const DevicePtr out = cursor;
            cursor += elems * sizeof(std::uint16_t);
            return out;
        };

        const auto d = static_cast<std::uint64_t>(cfg.d_model);
        const auto d_ff = static_cast<std::uint64_t>(cfg.d_ff);
        const auto d_emb = static_cast<std::uint64_t>(cfg.embed_dim);
        const auto vocab = static_cast<std::uint64_t>(cfg.vocab_size);
        const auto max_seq = static_cast<std::uint64_t>(cfg.max_seq_len);
        const auto d_in = 2ULL * d;

        w.cls_strike = take(d);
        w.cls_sem = take(d);
        w.motion_proj_w = take(4ULL * d);
        w.motion_proj_b = take(d);
        w.patch_proj_w = take(768ULL * d);
        w.patch_proj_b = take(d);
        w.global_pos = take(144ULL * d);
        w.fov_proj_w = take(768ULL * d);
        w.fov_proj_b = take(d);
        w.fov_pos = take(576ULL * d);

        auto take_xf_layer = [&]() -> XfLayerWeights {
            XfLayerWeights lw{};
            lw.ln1_w = take(d);
            lw.ln1_b = take(d);
            lw.qkv_w = take(3ULL * d * d);
            lw.qkv_b = take(3ULL * d);
            lw.out_w = take(d * d);
            lw.out_b = take(d);
            lw.ln2_w = take(d);
            lw.ln2_b = take(d);
            lw.fc1_w = take(d_ff * d);
            lw.fc1_b = take(d_ff);
            lw.fc2_w = take(d * d_ff);
            lw.fc2_b = take(d);
            return lw;
        };

        w.vis_layers.resize(cfg.n_vis_layers);
        for (std::uint32_t i = 0; i < cfg.n_vis_layers; ++i) {
            w.vis_layers[i] = take_xf_layer();
        }
        w.vis_final_ln_w = take(d);
        w.vis_final_ln_b = take(d);
        w.vis_sem_proj_w = take(d_emb * d);

        w.tok_embed = take(vocab * d);
        w.txt_pos = take(max_seq * d);
        w.txt_layers.resize(cfg.n_txt_layers);
        for (std::uint32_t i = 0; i < cfg.n_txt_layers; ++i) {
            w.txt_layers[i] = take_xf_layer();
        }
        w.txt_final_ln_w = take(d);
        w.txt_final_ln_b = take(d);
        w.txt_sem_proj_w = take(d_emb * d);

        w.cross_q_w = take(d * d);
        w.cross_q_b = take(d);
        w.cross_k_w = take(d * d);
        w.cross_k_b = take(d);
        w.cross_v_w = take(d * d);
        w.cross_v_b = take(d);
        w.cross_out_w = take(d * d);
        w.cross_out_b = take(d);
        w.cross_score_w = take(d);
        w.cross_score_b = take(1ULL);

        w.delta_tau_proj_w = take(2ULL * d);
        w.delta_tau_proj_b = take(d);

        auto take_mamba_dir = [&]() -> MambaDirWeights {
            MambaDirWeights md{};
            md.in_proj_w = take(2ULL * d_in * d);
            md.in_proj_b = take(2ULL * d_in);
            md.conv1d_w = take(3ULL * d_in);
            md.conv1d_b = take(d_in);
            md.ssm_proj_w = take((d_in + 32ULL) * d_in);
            md.ssm_proj_b = take(d_in + 32ULL);
            md.A_log = take(16ULL * d_in);
            md.D_vec = take(d_in);
            return md;
        };

        w.mamba_layers.resize(cfg.n_mamba_layers);
        for (std::uint32_t i = 0; i < cfg.n_mamba_layers; ++i) {
            MambaLayerWeights ml{};
            ml.ln_w = take(d);
            ml.ln_b = take(d);
            ml.fwd = take_mamba_dir();
            ml.bwd = take_mamba_dir();
            ml.out_proj_w = take(d * d_in);
            ml.out_proj_b = take(d);
            w.mamba_layers[i] = ml;
        }
        w.mamba_final_ln_w = take(d);
        w.mamba_final_ln_b = take(d);
        w.attr_head_w = take(3ULL * d);
        w.attr_head_b = take(3ULL);

        return (cursor - weights_buf.get()) ==
               cfg.expected_fp16_element_count() * sizeof(std::uint16_t);
    }

    [[nodiscard]] bool allocate_fixed_scratch() noexcept {
        const auto d = static_cast<std::size_t>(cfg.d_model);
        const auto d_ff = static_cast<std::size_t>(cfg.d_ff);
        const auto max_xf_seq = std::max<std::size_t>(kStrikeVisTotalTokens, cfg.max_seq_len);

        return canvas_512.resize(3ULL * 288ULL * 512ULL * sizeof(float)) &&
               single_luma_256.resize(256ULL * 144ULL * sizeof(float)) &&
               cell_scores_576.resize(576ULL * sizeof(float)) &&
               single_top48.resize(48ULL * sizeof(std::int32_t)) &&
               single_gpatches.resize(144ULL * 768ULL * sizeof(std::uint16_t)) &&
               single_fpatches.resize(48ULL * 768ULL * sizeof(std::uint16_t)) &&
               motion_vec4.resize(4ULL * sizeof(std::uint16_t)) &&
               motion_proj_out.resize(d * sizeof(std::uint16_t)) &&
               global_proj_out.resize(144ULL * d * sizeof(std::uint16_t)) &&
               fov_proj_out.resize(48ULL * d * sizeof(std::uint16_t)) &&
               vis_x.resize(kStrikeVisTotalTokens * d * sizeof(std::uint16_t)) &&
               vis_ln.resize(kStrikeVisTotalTokens * d * sizeof(std::uint16_t)) &&
               vis_qkv.resize(max_xf_seq * 3ULL * d * sizeof(std::uint16_t)) &&
               vis_attn.resize(max_xf_seq * d * sizeof(std::uint16_t)) &&
               vis_ff.resize(max_xf_seq * d_ff * sizeof(std::uint16_t)) &&
               sem_raw_f16.resize(kStrikeEmbedDim * sizeof(std::uint16_t)) &&
               sem_unit_f32.resize(kStrikeEmbedDim * sizeof(float)) &&
               strike_tok_f32.resize(d * sizeof(float)) &&
               txt_ids_gpu.resize(cfg.max_seq_len * sizeof(std::int32_t)) &&
               txt_x.resize(cfg.max_seq_len * d * sizeof(std::uint16_t)) &&
               txt_ln.resize(cfg.max_seq_len * d * sizeof(std::uint16_t)) &&
               cross_eos_f16.resize(d * sizeof(std::uint16_t)) &&
               cross_q.resize(d * sizeof(std::uint16_t)) &&
               cross_k.resize(kStrikeVisPatchTokens * d * sizeof(std::uint16_t)) &&
               cross_v.resize(kStrikeVisPatchTokens * d * sizeof(std::uint16_t)) &&
               cross_attn.resize(d * sizeof(std::uint16_t)) &&
               cross_ctx.resize(d * sizeof(std::uint16_t)) &&
               cross_score_f32.resize(sizeof(float));
    }

    // Kernel launch wrappers (caller holds CudaDriver::ScopedContext + mtx).
    [[nodiscard]] bool launch_wmma_linear(DevicePtr x,
                                          DevicePtr weight,
                                          DevicePtr bias,
                                          DevicePtr residual,
                                          DevicePtr y,
                                          int m,
                                          int n,
                                          int k,
                                          int epilogue_mode) const noexcept {
        void* args[] = {&x, &weight, &bias, &residual, &y, &m, &n, &k, &epilogue_mode};
        return drv->launch_kernel(
            fn.wmma_linear_f16,
            ceil_div_u32(static_cast<std::size_t>(n), 32U),
            ceil_div_u32(static_cast<std::size_t>(m), 32U),
            1U,
            128U, 1U, 1U,
            0U, stream, args);
    }

    [[nodiscard]] bool launch_small_linear(DevicePtr x,
                                           DevicePtr weight,
                                           DevicePtr bias,
                                           DevicePtr out_f16,
                                           DevicePtr out_f32,
                                           int m,
                                           int n,
                                           int k,
                                           int apply_sigmoid) const noexcept {
        void* args[] = {&x, &weight, &bias, &out_f16, &out_f32, &m, &n, &k, &apply_sigmoid};
        return drv->launch_kernel(
            fn.small_linear_f16,
            static_cast<unsigned int>(n),
            static_cast<unsigned int>(m),
            1U,
            32U, 1U, 1U,
            0U, stream, args);
    }

    [[nodiscard]] bool launch_layernorm(DevicePtr x,
                                        DevicePtr gamma,
                                        DevicePtr beta,
                                        DevicePtr y,
                                        int m,
                                        int d) const noexcept {
        void* args[] = {&x, &gamma, &beta, &y, &m, &d};
        return drv->launch_kernel(
            fn.layernorm_f16,
            static_cast<unsigned int>(m), 1U, 1U,
            256U, 1U, 1U,
            0U, stream, args);
    }

    [[nodiscard]] bool launch_transformer_stack(
        DevicePtr x_buf,
        DevicePtr ln_buf,
        const std::vector<XfLayerWeights>& layers,
        int seq_len,
        DevicePtr pad_token_ids) const noexcept {
        const int d = static_cast<int>(cfg.d_model);
        const int d_ff = static_cast<int>(cfg.d_ff);
        const int n_heads = static_cast<int>(cfg.n_heads);
        const DevicePtr zero_ptr = 0;
        const int is_cross = 0;

        for (const auto& lw : layers) {
            if (!launch_layernorm(x_buf, lw.ln1_w, lw.ln1_b, ln_buf, seq_len, d)) {
                return false;
            }
            if (!launch_wmma_linear(ln_buf, lw.qkv_w, lw.qkv_b, 0, vis_qkv.get(), seq_len, 3 * d, d, 0)) {
                return false;
            }

            DevicePtr qkv_ptr = vis_qkv.get();
            DevicePtr k_null = zero_ptr;
            DevicePtr v_null = zero_ptr;
            DevicePtr pad_ptr = pad_token_ids;
            DevicePtr attn_ptr = vis_attn.get();
            int s_q = seq_len;
            int s_kv = seq_len;
            int nh = n_heads;
            int cross_flag = is_cross;
            void* attn_args[] = {
                &qkv_ptr, &k_null, &v_null, &pad_ptr, &attn_ptr, &s_q, &s_kv, &nh, &cross_flag};
            if (!drv->launch_kernel(
                    fn.flash_attention_h64,
                    static_cast<unsigned int>(seq_len),
                    static_cast<unsigned int>(n_heads),
                    1U,
                    64U, 1U, 1U,
                    0U, stream, attn_args)) {
                return false;
            }

            // x = x + attn @ out.w^T + out.b
            if (!launch_wmma_linear(vis_attn.get(), lw.out_w, lw.out_b, x_buf, x_buf, seq_len, d, d, 2)) {
                return false;
            }
            // MLP: ln2 -> fc1 + GELU -> fc2 + residual
            if (!launch_layernorm(x_buf, lw.ln2_w, lw.ln2_b, ln_buf, seq_len, d)) {
                return false;
            }
            if (!launch_wmma_linear(ln_buf, lw.fc1_w, lw.fc1_b, 0, vis_ff.get(), seq_len, d_ff, d, 1)) {
                return false;
            }
            if (!launch_wmma_linear(vis_ff.get(), lw.fc2_w, lw.fc2_b, x_buf, x_buf, seq_len, d, d_ff, 2)) {
                return false;
            }
        }
        return true;
    }

    // Runs AnyRes + Top-48 Foveated patch extraction + 256x144 luma into caller-specified VRAM buffers.
    [[nodiscard]] bool extract_patches_and_luma_locked(
        const GpuFrameView& frame,
        DevicePtr out_luma_256,
        DevicePtr out_global_patches,
        DevicePtr out_fov_patches,
        DevicePtr out_top48_idx) const noexcept {
        if (!frame.valid()) {
            return false;
        }
        const double scale = std::min(512.0 / static_cast<double>(frame.width),
                                      288.0 / static_cast<double>(frame.height));
        const int new_w = std::clamp(static_cast<int>(std::llround(frame.width * scale)), 1, 512);
        const int new_h = std::clamp(static_cast<int>(std::llround(frame.height * scale)), 1, 288);
        const int pad_x = (512 - new_w) / 2;
        const int pad_y = (288 - new_h) / 2;

        DevicePtr p0 = frame.plane_y_or_packed;
        DevicePtr puv = frame.plane_uv;
        int sw = frame.width;
        int sh = frame.height;
        int py = frame.pitch_y;
        int puv_pitch = frame.pitch_uv;
        int pfmt = static_cast<int>(frame.format);
        int cs = static_cast<int>(frame.color_space);
        int fr = frame.full_range ? 1 : 0;
        int nw = new_w;
        int nh = new_h;
        int px = pad_x;
        int pad_y_v = pad_y;
        DevicePtr c512 = canvas_512.get();

        void* resize_args[] = {
            &p0, &puv, &sw, &sh, &py, &puv_pitch, &pfmt, &cs, &fr,
            &nw, &nh, &px, &pad_y_v, &c512};
        if (!drv->launch_kernel(
                fn.anyres_resize_512,
                512U / 16U, 288U / 16U, 1U,
                16U, 16U, 1U,
                0U, stream, resize_args)) {
            return false;
        }

        void* box_args[] = {&c512, &out_luma_256, &out_global_patches};
        if (!drv->launch_kernel(
                fn.box2x2_global_patches_and_luma,
                256U / 16U, 144U / 16U, 1U,
                16U, 16U, 1U,
                0U, stream, box_args)) {
            return false;
        }

        DevicePtr scores576 = cell_scores_576.get();
        void* fovea_score_args[] = {&c512, &scores576};
        if (!drv->launch_kernel(
                fn.score_fovea_cells_576,
                576U, 1U, 1U,
                16U, 16U, 1U,
                0U, stream, fovea_score_args)) {
            return false;
        }

        void* top48_args[] = {&c512, &scores576, &out_top48_idx, &out_fov_patches};
        return drv->launch_kernel(
            fn.select_top48_and_extract,
            48U, 1U, 1U,
            256U, 1U, 1U,
            0U, stream, top48_args);
    }

    // Runs Cross-Attention for one prompt eos_hidden [d_model] against vis_patches [192, d_model]
    // (already residing at vis_ln + 2 * d * sizeof(uint16_t), with cross_k & cross_v already computed!).
    [[nodiscard]] bool run_cross_score_locked(const EncodedTextPrompt& prompt,
                                              float& out_score) const noexcept {
        if (!prompt.active || prompt.eos_hidden.size() != cfg.d_model) {
            out_score = 0.0f;
            return true;
        }
        const int d = static_cast<int>(cfg.d_model);
        const int n_heads = static_cast<int>(cfg.n_heads);

        if (!mamba_u_f32.resize(static_cast<std::size_t>(d) * sizeof(float)) ||
            !drv->memcpy_htod(mamba_u_f32.get(),
                              prompt.eos_hidden.data(),
                              static_cast<std::size_t>(d) * sizeof(float),
                              stream)) {
            return false;
        }
        DevicePtr src_f32 = mamba_u_f32.get();
        DevicePtr dst_f16 = cross_eos_f16.get();
        int n_d = d;
        void* cvt_args[] = {&src_f32, &dst_f16, &n_d};
        if (!drv->launch_kernel(fn.f32_to_f16, ceil_div_u32(static_cast<std::size_t>(d), 256U), 1U, 1U,
                                256U, 1U, 1U, 0U, stream, cvt_args)) {
            return false;
        }

        // q = cross_q(t_eos) [1, d]
        if (!launch_wmma_linear(cross_eos_f16.get(), w.cross_q_w, w.cross_q_b, 0, cross_q.get(), 1, d, d, 0)) {
            return false;
        }

        DevicePtr q_ptr = cross_q.get();
        DevicePtr k_ptr = cross_k.get();
        DevicePtr v_ptr = cross_v.get();
        DevicePtr pad_null = 0;
        DevicePtr attn_ptr = cross_attn.get();
        int s_q = 1;
        int s_kv = static_cast<int>(kStrikeVisPatchTokens);
        int nh = n_heads;
        int is_cross = 1;
        void* attn_args[] = {
            &q_ptr, &k_ptr, &v_ptr, &pad_null, &attn_ptr, &s_q, &s_kv, &nh, &is_cross};
        if (!drv->launch_kernel(
                fn.flash_attention_h64,
                1U, static_cast<unsigned int>(n_heads), 1U,
                64U, 1U, 1U,
                0U, stream, attn_args)) {
            return false;
        }

        if (!launch_wmma_linear(cross_attn.get(), w.cross_out_w, w.cross_out_b, 0, cross_ctx.get(), 1, d, d, 0)) {
            return false;
        }
        if (!launch_small_linear(cross_ctx.get(), w.cross_score_w, w.cross_score_b, 0, cross_score_f32.get(), 1, 1, d, 1)) {
            return false;
        }
        return drv->memcpy_dtoh(&out_score, cross_score_f32.get(), sizeof(float), stream) &&
               drv->synchronize_stream(stream);
    }

    // Runs Vision ViT + semantic head + optional Cross-Attention from pre-extracted patches & 3 lumas.
    [[nodiscard]] bool run_vision_from_patches_locked(
        DevicePtr luma_prev,
        DevicePtr luma_curr,
        DevicePtr luma_next,
        DevicePtr global_patches,
        DevicePtr fov_patches,
        DevicePtr top48_idx,
        double timestamp_sec,
        const PreparedQueryGpu& query,
        FrameVisualToken& out_tok) const noexcept {
        const int d = static_cast<int>(cfg.d_model);

        DevicePtr m_vec = motion_vec4.get();
        void* mot_args[] = {&luma_prev, &luma_curr, &luma_next, &m_vec};
        if (!drv->launch_kernel(fn.compute_motion_vec4, 1U, 1U, 1U, 256U, 1U, 1U, 0U, stream, mot_args)) {
            return false;
        }

        // motion_proj [1, 4] -> [1, d]
        if (!launch_small_linear(motion_vec4.get(), w.motion_proj_w, w.motion_proj_b,
                                 motion_proj_out.get(), 0, 1, d, 4, 0)) {
            return false;
        }
        // patch_proj [144, 768] -> [144, d] & fov_proj [48, 768] -> [48, d]
        if (!launch_wmma_linear(global_patches, w.patch_proj_w, w.patch_proj_b, 0,
                                global_proj_out.get(), 144, d, 768, 0) ||
            !launch_wmma_linear(fov_patches, w.fov_proj_w, w.fov_proj_b, 0,
                                fov_proj_out.get(), 48, d, 768, 0)) {
            return false;
        }

        DevicePtr cls_s = w.cls_strike;
        DevicePtr cls_e = w.cls_sem;
        DevicePtr m_proj = motion_proj_out.get();
        DevicePtr g_proj = global_proj_out.get();
        DevicePtr g_pos = w.global_pos;
        DevicePtr f_proj = fov_proj_out.get();
        DevicePtr f_pos = w.fov_pos;
        DevicePtr vx = vis_x.get();
        int d_val = d;
        void* asm_args[] = {
            &cls_s, &cls_e, &m_proj, &g_proj, &g_pos, &f_proj, &f_pos, &top48_idx, &vx, &d_val};
        if (!drv->launch_kernel(fn.assemble_vis_tokens, 194U, 1U, 1U, 256U, 1U, 1U, 0U, stream, asm_args)) {
            return false;
        }

        if (!launch_transformer_stack(vis_x.get(), vis_ln.get(), w.vis_layers, 194, 0)) {
            return false;
        }
        if (!launch_layernorm(vis_x.get(), w.vis_final_ln_w, w.vis_final_ln_b, vis_ln.get(), 194, d)) {
            return false;
        }

        // tok[0] -> v_strike [d] in float32
        DevicePtr v_strike_f16 = vis_ln.get();
        DevicePtr v_strike_out = strike_tok_f32.get();
        void* f16_f32_args[] = {&v_strike_f16, &v_strike_out, &d_val};
        if (!drv->launch_kernel(fn.f16_to_f32, ceil_div_u32(static_cast<std::size_t>(d), 256U), 1U, 1U,
                                256U, 1U, 1U, 0U, stream, f16_f32_args)) {
            return false;
        }

        // tok[1] -> vis_sem_proj [1, 512] -> L2 normalize -> sem_unit_f32 [512]
        const DevicePtr tok1_ptr = vis_ln.get() + static_cast<DevicePtr>(d) * sizeof(std::uint16_t);
        if (!launch_wmma_linear(tok1_ptr, w.vis_sem_proj_w, 0, 0, sem_raw_f16.get(),
                                1, static_cast<int>(kStrikeEmbedDim), d, 0)) {
            return false;
        }
        DevicePtr sem_in = sem_raw_f16.get();
        DevicePtr sem_out = sem_unit_f32.get();
        void* l2_args[] = {&sem_in, &sem_out};
        if (!drv->launch_kernel(fn.l2_normalize_512_to_f32, 1U, 1U, 1U, 256U, 1U, 1U, 0U, stream, l2_args)) {
            return false;
        }

        out_tok.timestamp_sec = timestamp_sec;
        out_tok.v_strike.resize(static_cast<std::size_t>(d));
        if (host_upper_luma.size() != kUpperLumaFloats) {
            return false;
        }
        if (!drv->memcpy_dtoh(out_tok.v_strike.data(),
                              strike_tok_f32.get(),
                              static_cast<std::size_t>(d) * sizeof(float),
                              stream) ||
            !drv->memcpy_dtoh(out_tok.sem_embedding.data(),
                              sem_unit_f32.get(),
                              kStrikeEmbedDim * sizeof(float),
                              stream) ||
            !drv->memcpy_dtoh(host_upper_luma.data(),
                              luma_curr,
                              kUpperLumaFloats * sizeof(float),
                              stream) ||
            !drv->synchronize_stream(stream)) {
            return false;
        }
        out_tok.has_upper_zncc = compute_upper_luma_zncc_96(host_upper_luma, out_tok.upper_zncc);

        out_tok.pos_patch_score = 0.0f;
        out_tok.neg_patch_score = 0.0f;
        if (query.positive.active || query.negative.active) {
            const DevicePtr patches_ptr =
                vis_ln.get() + 2ULL * static_cast<DevicePtr>(d) * sizeof(std::uint16_t);
            if (!launch_wmma_linear(patches_ptr, w.cross_k_w, w.cross_k_b, 0,
                                    cross_k.get(), 192, d, d, 0) ||
                !launch_wmma_linear(patches_ptr, w.cross_v_w, w.cross_v_b, 0,
                                    cross_v.get(), 192, d, d, 0)) {
                return false;
            }
            if (query.positive.active && !run_cross_score_locked(query.positive, out_tok.pos_patch_score)) {
                return false;
            }
            if (query.negative.active && !run_cross_score_locked(query.negative, out_tok.neg_patch_score)) {
                return false;
            }
        }

        out_tok.valid = true;
        return true;
    }

    [[nodiscard]] bool stage_host_image_locked(const HostImageView& img, GpuFrameView& out_view) const noexcept {
        if (img.data == nullptr || img.width <= 0 || img.height <= 0 ||
            (img.channels != 1 && img.channels != 3 && img.channels != 4)) {
            return false;
        }
        const auto row_bytes = static_cast<std::size_t>(img.width) * static_cast<std::size_t>(img.channels);
        const auto src_pitch = (img.step_bytes > 0) ? static_cast<std::size_t>(img.step_bytes) : row_bytes;
        if (src_pitch < row_bytes) {
            return false;
        }
        const std::size_t total_bytes = row_bytes * static_cast<std::size_t>(img.height);
        if (!host_img_stage.resize(total_bytes)) {
            return false;
        }
        if (src_pitch == row_bytes) {
            if (!drv->memcpy_htod(host_img_stage.get(), img.data, total_bytes, stream)) {
                return false;
            }
        } else {
            if (!drv->memcpy_2d_htod(host_img_stage.get(),
                                     row_bytes,
                                     img.data,
                                     src_pitch,
                                     row_bytes,
                                     static_cast<std::size_t>(img.height),
                                     stream)) {
                return false;
            }
        }

        GpuPixelFormat fmt = GpuPixelFormat::Bgr24;
        if (img.channels == 1) {
            fmt = GpuPixelFormat::Gray8;
        } else if (img.channels == 4) {
            fmt = GpuPixelFormat::Bgra32;
        }
        out_view = GpuFrameView{
            host_img_stage.get(),
            0,
            img.width,
            img.height,
            static_cast<int>(row_bytes),
            0,
            fmt,
            ColorSpaceKind::Bt709,
            true,
            0.0,
        };
        return true;
    }

    // Runs one direction (fwd or bwd) of a Mamba block over [T, d] -> accumulates into mamba_y [T, 2d].
    [[nodiscard]] bool run_mamba_dir_locked(DevicePtr h_dir,
                                            const MambaDirWeights& md,
                                            int T,
                                            int is_bwd) const noexcept {
        const int d = static_cast<int>(cfg.d_model);
        const int d_in = 2 * d;

        // xz [T, 2*d_in] = h_dir [T, d] @ in_proj.w^T + in_proj.b
        if (!launch_wmma_linear(h_dir, md.in_proj_w, md.in_proj_b, 0,
                                mamba_xz.get(), T, 2 * d_in, d, 0)) {
            return false;
        }

        // Depthwise conv1d + SiLU -> mamba_xc [T, d_in]
        DevicePtr xz_ptr = mamba_xz.get();
        DevicePtr cw = md.conv1d_w;
        DevicePtr cb = md.conv1d_b;
        DevicePtr xc_ptr = mamba_xc.get();
        int t_val = T;
        int din_val = d_in;
        void* conv_args[] = {&xz_ptr, &cw, &cb, &xc_ptr, &t_val, &din_val};
        if (!drv->launch_kernel(
                fn.mamba_conv1d_silu,
                ceil_div_u32(static_cast<std::size_t>(d_in), 256U),
                static_cast<unsigned int>(T),
                1U,
                256U, 1U, 1U,
                0U, stream, conv_args)) {
            return false;
        }

        // ssm_proj [T, d_in] -> mamba_ssm [T, d_in + 32]
        if (!launch_wmma_linear(mamba_xc.get(), md.ssm_proj_w, md.ssm_proj_b, 0,
                                mamba_ssm.get(), T, d_in + 32, d_in, 0)) {
            return false;
        }

        // Selective scan -> mamba_y [T, d_in]
        DevicePtr ssm_ptr = mamba_ssm.get();
        DevicePtr a_log = md.A_log;
        DevicePtr d_vec = md.D_vec;
        DevicePtr y_ptr = mamba_y.get();
        int bwd_flag = is_bwd;
        void* scan_args[] = {
            &xz_ptr, &xc_ptr, &ssm_ptr, &a_log, &d_vec, &y_ptr, &t_val, &din_val, &bwd_flag};
        return drv->launch_kernel(
            fn.mamba_selective_scan,
            ceil_div_u32(static_cast<std::size_t>(d_in), 128U),
            1U, 1U,
            128U, 1U, 1U,
            0U, stream, scan_args);
    }

    [[nodiscard]] bool run_temporal_mamba_locked(
        std::span<const FrameVisualToken> seq,
        std::vector<std::array<float, 3>>& out_attrs) const noexcept {
        const std::size_t T_sz = seq.size();
        if (T_sz == 0 || T_sz > static_cast<std::size_t>(std::numeric_limits<int>::max() / 8192)) {
            return false;
        }
        const int T = static_cast<int>(T_sz);
        const auto d = static_cast<std::size_t>(cfg.d_model);
        const auto d_in = 2ULL * d;

        if (!mamba_u_f32.resize(T_sz * d * sizeof(float)) ||
            !mamba_u.resize(T_sz * d * sizeof(std::uint16_t)) ||
            !mamba_dtau_in.resize(T_sz * 2ULL * sizeof(std::uint16_t)) ||
            !mamba_dtau_proj.resize(T_sz * d * sizeof(std::uint16_t)) ||
            !mamba_h.resize(T_sz * d * sizeof(std::uint16_t)) ||
            !mamba_h_rev.resize(T_sz * d * sizeof(std::uint16_t)) ||
            !mamba_xz.resize(T_sz * 2ULL * d_in * sizeof(std::uint16_t)) ||
            !mamba_xc.resize(T_sz * d_in * sizeof(std::uint16_t)) ||
            !mamba_ssm.resize(T_sz * (d_in + 32ULL) * sizeof(std::uint16_t)) ||
            !mamba_y.resize(T_sz * d_in * sizeof(std::uint16_t)) ||
            !mamba_attrs_f32.resize(T_sz * 3ULL * sizeof(float))) {
            return false;
        }

        std::vector<float> host_u(T_sz * d, 0.0f);
        std::vector<std::uint16_t> host_dtau(T_sz * 2ULL, 0U);
        for (std::size_t t = 0; t < T_sz; ++t) {
            if (!seq[t].valid || seq[t].v_strike.size() != d) {
                return false;
            }
            std::memcpy(&host_u[t * d], seq[t].v_strike.data(), d * sizeof(float));

            const double dt_prev =
                (t > 0) ? std::max(0.0, seq[t].timestamp_sec - seq[t - 1].timestamp_sec) : 0.0;
            const double dt_next =
                (t + 1 < T_sz) ? std::max(0.0, seq[t + 1].timestamp_sec - seq[t].timestamp_sec) : 0.0;
            host_dtau[t * 2ULL + 0] = float_to_fp16_bits(static_cast<float>(std::log1p(dt_prev)));
            host_dtau[t * 2ULL + 1] = float_to_fp16_bits(static_cast<float>(std::log1p(dt_next)));
        }

        if (!drv->memcpy_htod(mamba_u_f32.get(), host_u.data(), host_u.size() * sizeof(float), stream) ||
            !drv->memcpy_htod(mamba_dtau_in.get(), host_dtau.data(), host_dtau.size() * sizeof(std::uint16_t), stream)) {
            return false;
        }

        const int total_u_elems = static_cast<int>(T_sz * d);
        DevicePtr u_f32 = mamba_u_f32.get();
        DevicePtr u_f16 = mamba_u.get();
        int n_elems = total_u_elems;
        void* cvt_args[] = {&u_f32, &u_f16, &n_elems};
        if (!drv->launch_kernel(
                fn.f32_to_f16,
                ceil_div_u32(static_cast<std::size_t>(total_u_elems), 256U), 1U, 1U,
                256U, 1U, 1U,
                0U, stream, cvt_args)) {
            return false;
        }

        // u = v_strike + delta_tau_proj([log1p(dt_prev), log1p(dt_next)])
        const int d_i = static_cast<int>(d);
        if (!launch_small_linear(mamba_dtau_in.get(), w.delta_tau_proj_w, w.delta_tau_proj_b,
                                 mamba_dtau_proj.get(), 0, T, d_i, 2, 0)) {
            return false;
        }
        DevicePtr dtau_p = mamba_dtau_proj.get();
        void* add_args[] = {&u_f16, &dtau_p, &n_elems};
        if (!drv->launch_kernel(
                fn.add_inplace_f16,
                ceil_div_u32(static_cast<std::size_t>(total_u_elems), 256U), 1U, 1U,
                256U, 1U, 1U,
                0U, stream, add_args)) {
            return false;
        }

        for (const auto& ml : w.mamba_layers) {
            if (!launch_layernorm(mamba_u.get(), ml.ln_w, ml.ln_b, mamba_h.get(), T, d_i)) {
                return false;
            }
            if (!run_mamba_dir_locked(mamba_h.get(), ml.fwd, T, 0)) {
                return false;
            }

            // Reverse mamba_h along T -> mamba_h_rev for backward scan
            DevicePtr h_src = mamba_h.get();
            DevicePtr h_rev = mamba_h_rev.get();
            int t_val = T;
            int d_val = d_i;
            void* flip_args[] = {&h_src, &h_rev, &t_val, &d_val};
            if (!drv->launch_kernel(
                    fn.flip_seq_f16,
                    ceil_div_u32(d, 256U), static_cast<unsigned int>(T), 1U,
                    256U, 1U, 1U,
                    0U, stream, flip_args)) {
                return false;
            }
            if (!run_mamba_dir_locked(mamba_h_rev.get(), ml.bwd, T, 1)) {
                return false;
            }

            // u = u + out_proj(0.5*(y_fwd + y_bwd))
            if (!launch_wmma_linear(mamba_y.get(), ml.out_proj_w, ml.out_proj_b,
                                    mamba_u.get(), mamba_u.get(), T, d_i, static_cast<int>(d_in), 2)) {
                return false;
            }
        }

        if (!launch_layernorm(mamba_u.get(), w.mamba_final_ln_w, w.mamba_final_ln_b, mamba_h.get(), T, d_i)) {
            return false;
        }
        if (!launch_small_linear(mamba_h.get(), w.attr_head_w, w.attr_head_b,
                                 0, mamba_attrs_f32.get(), T, 3, d_i, 1)) {
            return false;
        }

        out_attrs.resize(T_sz);
        return drv->memcpy_dtoh(out_attrs.data(),
                                mamba_attrs_f32.get(),
                                T_sz * sizeof(std::array<float, 3>),
                                stream) &&
               drv->synchronize_stream(stream);
    }
};

struct StrikeMambaEngine::VideoStreamSession::SessionImpl {
    const StrikeMambaEngine::Impl* engine = nullptr;
    PreparedQueryGpu query;

    ScopedDeviceBuffer luma_prev;
    ScopedDeviceBuffer luma_curr;
    ScopedDeviceBuffer luma_next;

    ScopedDeviceBuffer gpatches_curr;
    ScopedDeviceBuffer fpatches_curr;
    ScopedDeviceBuffer top48_curr;

    ScopedDeviceBuffer gpatches_next;
    ScopedDeviceBuffer fpatches_next;
    ScopedDeviceBuffer top48_next;

    double curr_ts = 0.0;
    bool has_pending = false;
    bool has_prev_luma = false;

    [[nodiscard]] bool init() noexcept {
        constexpr std::size_t kLumaBytes = 256ULL * 144ULL * sizeof(float);
        constexpr std::size_t kGpatchBytes = 144ULL * 768ULL * sizeof(std::uint16_t);
        constexpr std::size_t kFpatchBytes = 48ULL * 768ULL * sizeof(std::uint16_t);
        constexpr std::size_t kTop48Bytes = 48ULL * sizeof(std::int32_t);
        return luma_prev.resize(kLumaBytes) &&
               luma_curr.resize(kLumaBytes) &&
               luma_next.resize(kLumaBytes) &&
               gpatches_curr.resize(kGpatchBytes) &&
               fpatches_curr.resize(kFpatchBytes) &&
               top48_curr.resize(kTop48Bytes) &&
               gpatches_next.resize(kGpatchBytes) &&
               fpatches_next.resize(kFpatchBytes) &&
               top48_next.resize(kTop48Bytes);
    }

    [[nodiscard]] bool push_frame_locked(const GpuFrameView& frame,
                                         std::vector<FrameVisualToken>& out_tokens) noexcept {
        const Impl& eng = *engine;
        if (!has_pending) {
            if (!eng.extract_patches_and_luma_locked(
                    frame,
                    luma_curr.get(),
                    gpatches_curr.get(),
                    fpatches_curr.get(),
                    top48_curr.get())) {
                return false;
            }
            curr_ts = frame.timestamp_sec;
            has_pending = true;
            has_prev_luma = false;
            return true;
        }

        if (!eng.extract_patches_and_luma_locked(
                frame,
                luma_next.get(),
                gpatches_next.get(),
                fpatches_next.get(),
                top48_next.get())) {
            return false;
        }

        FrameVisualToken tok;
        const DevicePtr prev_ptr =
            has_prev_luma ? luma_prev.get() : luma_curr.get();
        if (!eng.run_vision_from_patches_locked(
                prev_ptr,
                luma_curr.get(),
                luma_next.get(),
                gpatches_curr.get(),
                fpatches_curr.get(),
                top48_curr.get(),
                curr_ts,
                query,
                tok)) {
            return false;
        }
        out_tokens.push_back(std::move(tok));

        std::swap(luma_prev, luma_curr);
        std::swap(luma_curr, luma_next);
        std::swap(gpatches_curr, gpatches_next);
        std::swap(fpatches_curr, fpatches_next);
        std::swap(top48_curr, top48_next);
        curr_ts = frame.timestamp_sec;
        has_prev_luma = true;
        return true;
    }
};

StrikeMambaEngine::VideoStreamSession::VideoStreamSession(std::unique_ptr<SessionImpl> impl) noexcept
    : impl_(std::move(impl)) {}
StrikeMambaEngine::VideoStreamSession::~VideoStreamSession() = default;
StrikeMambaEngine::VideoStreamSession::VideoStreamSession(VideoStreamSession&&) noexcept = default;
StrikeMambaEngine::VideoStreamSession& StrikeMambaEngine::VideoStreamSession::operator=(
    VideoStreamSession&&) noexcept = default;

bool StrikeMambaEngine::VideoStreamSession::push_frame(
    const GpuFrameView& frame,
    std::vector<FrameVisualToken>& out_tokens) noexcept {
    if (!impl_ || impl_->engine == nullptr || !frame.valid()) {
        return false;
    }
    try {
        const Impl& eng = *impl_->engine;
        std::scoped_lock lock(eng.mtx);
        CudaDriver::ScopedContext ctx(*eng.drv);
        if (!ctx.ok()) {
            return false;
        }
        return impl_->push_frame_locked(frame, out_tokens);
    } catch (...) {
        return false;
    }
}

bool StrikeMambaEngine::VideoStreamSession::finish_segment(
    std::vector<FrameVisualToken>& out_tokens) noexcept {
    if (!impl_ || impl_->engine == nullptr) {
        return false;
    }
    if (!impl_->has_pending) {
        return true;
    }
    try {
        const Impl& eng = *impl_->engine;
        std::scoped_lock lock(eng.mtx);
        CudaDriver::ScopedContext ctx(*eng.drv);
        if (!ctx.ok()) {
            return false;
        }

        FrameVisualToken tok;
        const DevicePtr prev_ptr =
            impl_->has_prev_luma ? impl_->luma_prev.get() : impl_->luma_curr.get();
        if (!eng.run_vision_from_patches_locked(
                prev_ptr,
                impl_->luma_curr.get(),
                impl_->luma_curr.get(),
                impl_->gpatches_curr.get(),
                impl_->fpatches_curr.get(),
                impl_->top48_curr.get(),
                impl_->curr_ts,
                impl_->query,
                tok)) {
            return false;
        }
        out_tokens.push_back(std::move(tok));

        impl_->has_pending = false;
        impl_->has_prev_luma = false;
        impl_->curr_ts = 0.0;
        return true;
    } catch (...) {
        return false;
    }
}

StrikeMambaEngine::StrikeMambaEngine(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}
StrikeMambaEngine::~StrikeMambaEngine() = default;
StrikeMambaEngine::StrikeMambaEngine(StrikeMambaEngine&&) noexcept = default;
StrikeMambaEngine& StrikeMambaEngine::operator=(StrikeMambaEngine&&) noexcept = default;

std::unique_ptr<StrikeMambaEngine> StrikeMambaEngine::create(
    const StrikeMambaConfig& config,
    std::span<const std::uint16_t> fp16_weights) noexcept {
    try {
        if (!config.valid()) {
            return nullptr;
        }
        const std::uint64_t expected_elems = config.expected_fp16_element_count();
        if (fp16_weights.size() != expected_elems) {
            return nullptr;
        }

        const CudaDriver* drv = CudaDriver::instance();
        if (drv == nullptr) {
            return nullptr;
        }

        CudaDriver::ScopedContext ctx(*drv);
        if (!ctx.ok()) {
            return nullptr;
        }

        auto impl = std::make_unique<Impl>();
        impl->drv = drv;
        impl->cfg = config;

        const std::string ptx_source = embedded_strikemamba_ptx();
        std::string jit_err;
        impl->module = drv->load_ptx_module(ptx_source, &jit_err);
        if (impl->module == nullptr) {
            BOOST_LOG_TRIVIAL(error) << "StrikeMamba PTX load failed: " << jit_err;
            return nullptr;
        }

        if (!impl->fn.load_all(*drv, impl->module)) {
            BOOST_LOG_TRIVIAL(error) << "StrikeMamba PTX missing required kernel symbols";
            return nullptr;
        }

        impl->stream = drv->create_stream();
        if (impl->stream == nullptr) {
            return nullptr;
        }

        const std::size_t weight_bytes = fp16_weights.size_bytes();
        if (!impl->weights_buf.resize(weight_bytes) ||
            !drv->memcpy_htod(impl->weights_buf.get(), fp16_weights.data(), weight_bytes, impl->stream) ||
            !drv->synchronize_stream(impl->stream)) {
            return nullptr;
        }

        impl->host_upper_luma.assign(kUpperLumaFloats, 0.0f);
        if (!impl->bind_weight_layout() || !impl->allocate_fixed_scratch()) {
            return nullptr;
        }

        return std::unique_ptr<StrikeMambaEngine>(new StrikeMambaEngine(std::move(impl)));
    } catch (...) {
        return nullptr;
    }
}

const StrikeMambaConfig& StrikeMambaEngine::config() const noexcept {
    return impl_->cfg;
}

bool StrikeMambaEngine::encode_text_tokens(std::span<const std::int32_t> token_ids,
                                           EncodedTextPrompt& out_prompt) const noexcept {
    out_prompt = EncodedTextPrompt{};
    if (!impl_ || token_ids.size() != impl_->cfg.max_seq_len) {
        return false;
    }
    try {
        // Locate first [EOS] == 3 index (fallback to max_seq_len - 1 if absent).
        std::size_t eos_idx = impl_->cfg.max_seq_len - 1U;
        for (std::size_t i = 0; i < token_ids.size(); ++i) {
            if (token_ids[i] == 3) {
                eos_idx = i;
                break;
            }
        }

        std::scoped_lock lock(impl_->mtx);
        CudaDriver::ScopedContext ctx(*impl_->drv);
        if (!ctx.ok()) {
            return false;
        }

        const int S = static_cast<int>(impl_->cfg.max_seq_len);
        const int d = static_cast<int>(impl_->cfg.d_model);
        const int vocab = static_cast<int>(impl_->cfg.vocab_size);

        if (!impl_->drv->memcpy_htod(impl_->txt_ids_gpu.get(),
                                     token_ids.data(),
                                     token_ids.size_bytes(),
                                     impl_->stream)) {
            return false;
        }

        DevicePtr ids_ptr = impl_->txt_ids_gpu.get();
        DevicePtr tok_emb = impl_->w.tok_embed;
        DevicePtr pos_emb = impl_->w.txt_pos;
        DevicePtr tx = impl_->txt_x.get();
        int s_val = S;
        int v_val = vocab;
        int d_val = d;
        void* asm_args[] = {&ids_ptr, &tok_emb, &pos_emb, &tx, &s_val, &v_val, &d_val};
        if (!impl_->drv->launch_kernel(
                impl_->fn.assemble_txt_tokens,
                static_cast<unsigned int>(S), 1U, 1U,
                256U, 1U, 1U,
                0U, impl_->stream, asm_args)) {
            return false;
        }

        if (!impl_->launch_transformer_stack(
                impl_->txt_x.get(), impl_->txt_ln.get(), impl_->w.txt_layers, S, impl_->txt_ids_gpu.get())) {
            return false;
        }
        if (!impl_->launch_layernorm(
                impl_->txt_x.get(), impl_->w.txt_final_ln_w, impl_->w.txt_final_ln_b, impl_->txt_ln.get(), S, d)) {
            return false;
        }

        const DevicePtr eos_f16_ptr =
            impl_->txt_ln.get() + static_cast<DevicePtr>(eos_idx) * static_cast<DevicePtr>(d) * sizeof(std::uint16_t);
        DevicePtr eos_src = eos_f16_ptr;
        DevicePtr eos_dst_f32 = impl_->strike_tok_f32.get();
        void* f16_f32_args[] = {&eos_src, &eos_dst_f32, &d_val};
        if (!impl_->drv->launch_kernel(
                impl_->fn.f16_to_f32,
                ceil_div_u32(static_cast<std::size_t>(d), 256U), 1U, 1U,
                256U, 1U, 1U,
                0U, impl_->stream, f16_f32_args)) {
            return false;
        }

        if (!impl_->launch_wmma_linear(eos_f16_ptr, impl_->w.txt_sem_proj_w, 0, 0,
                                       impl_->sem_raw_f16.get(), 1, static_cast<int>(kStrikeEmbedDim), d, 0)) {
            return false;
        }
        DevicePtr sem_in = impl_->sem_raw_f16.get();
        DevicePtr sem_out = impl_->sem_unit_f32.get();
        void* l2_args[] = {&sem_in, &sem_out};
        if (!impl_->drv->launch_kernel(
                impl_->fn.l2_normalize_512_to_f32,
                1U, 1U, 1U,
                256U, 1U, 1U,
                0U, impl_->stream, l2_args)) {
            return false;
        }

        out_prompt.eos_hidden.resize(static_cast<std::size_t>(d));
        if (!impl_->drv->memcpy_dtoh(out_prompt.eos_hidden.data(),
                                     impl_->strike_tok_f32.get(),
                                     static_cast<std::size_t>(d) * sizeof(float),
                                     impl_->stream) ||
            !impl_->drv->memcpy_dtoh(out_prompt.sem_embedding.data(),
                                     impl_->sem_unit_f32.get(),
                                     kStrikeEmbedDim * sizeof(float),
                                     impl_->stream) ||
            !impl_->drv->synchronize_stream(impl_->stream)) {
            out_prompt = EncodedTextPrompt{};
            return false;
        }

        out_prompt.active = true;
        return true;
    } catch (...) {
        out_prompt = EncodedTextPrompt{};
        return false;
    }
}

StrikeFrameOutput StrikeMambaEngine::evaluate_image(const HostImageView& image,
                                                    const PreparedQueryGpu& query) const noexcept {
    if (!impl_) {
        return {};
    }
    try {
        FrameVisualToken tok;
        std::vector<std::array<float, 3>> attrs;
        {
            std::scoped_lock lock(impl_->mtx);
            CudaDriver::ScopedContext ctx(*impl_->drv);
            if (!ctx.ok()) {
                return {};
            }

            GpuFrameView view;
            if (!impl_->stage_host_image_locked(image, view)) {
                return {};
            }
            if (!impl_->extract_patches_and_luma_locked(
                    view,
                    impl_->single_luma_256.get(),
                    impl_->single_gpatches.get(),
                    impl_->single_fpatches.get(),
                    impl_->single_top48.get())) {
                return {};
            }
            if (!impl_->run_vision_from_patches_locked(
                    impl_->single_luma_256.get(),
                    impl_->single_luma_256.get(),
                    impl_->single_luma_256.get(),
                    impl_->single_gpatches.get(),
                    impl_->single_fpatches.get(),
                    impl_->single_top48.get(),
                    0.0,
                    query,
                    tok)) {
                return {};
            }
            if (!impl_->run_temporal_mamba_locked(std::span<const FrameVisualToken>(&tok, 1), attrs) ||
                attrs.empty()) {
                return {};
            }
        }
        StrikeFrameOutput res = compute_final_score(
            attrs[0][0], attrs[0][1], attrs[0][2],
            tok.sem_embedding, tok.pos_patch_score, tok.neg_patch_score, query);
        res.upper_zncc = tok.upper_zncc;
        res.has_upper_zncc = tok.has_upper_zncc;
        return res;
    } catch (...) {
        return {};
    }
}

std::vector<StrikeFrameOutput> StrikeMambaEngine::evaluate_host_frames(
    std::span<const HostImageView> frames,
    const PreparedQueryGpu& query,
    bool is_temporal_sequence,
    std::span<const double> timestamps_sec) const noexcept {
    std::vector<StrikeFrameOutput> results(frames.size());
    if (!impl_ || frames.empty()) {
        return results;
    }

    if (!is_temporal_sequence) {
        for (std::size_t i = 0; i < frames.size(); ++i) {
            results[i] = evaluate_image(frames[i], query);
        }
        return results;
    }

    try {
        auto session = create_video_session(query);
        if (!session) {
            return results;
        }
        std::vector<FrameVisualToken> tokens;
        tokens.reserve(frames.size());
        std::vector<std::size_t> valid_indices;
        valid_indices.reserve(frames.size());

        for (std::size_t i = 0; i < frames.size(); ++i) {
            std::scoped_lock lock(impl_->mtx);
            CudaDriver::ScopedContext ctx(*impl_->drv);
            GpuFrameView view;
            if (!ctx.ok() || !impl_->stage_host_image_locked(frames[i], view)) {
                continue;
            }
            view.timestamp_sec = (i < timestamps_sec.size() && std::isfinite(timestamps_sec[i]))
                                     ? timestamps_sec[i]
                                     : static_cast<double>(i) * (1.0 / 30.0);
            if (session->impl_->push_frame_locked(view, tokens)) {
                valid_indices.push_back(i);
            }
        }
        if (!session->finish_segment(tokens) || tokens.size() != valid_indices.size()) {
            return results;
        }

        const auto seq_scores = score_temporal_sequence(tokens, query);
        if (seq_scores.size() == valid_indices.size()) {
            for (std::size_t k = 0; k < valid_indices.size(); ++k) {
                results[valid_indices[k]] = seq_scores[k];
            }
        }
        return results;
    } catch (...) {
        return results;
    }
}

std::unique_ptr<StrikeMambaEngine::VideoStreamSession> StrikeMambaEngine::create_video_session(
    const PreparedQueryGpu& query) const noexcept {
    if (!impl_ || impl_->drv == nullptr) {
        return nullptr;
    }
    try {
        CudaDriver::ScopedContext ctx(*impl_->drv);
        if (!ctx.ok()) {
            return nullptr;
        }
        auto simg = std::make_unique<VideoStreamSession::SessionImpl>();
        simg->engine = impl_.get();
        simg->query = query;
        if (!simg->init()) {
            return nullptr;
        }
        return std::unique_ptr<VideoStreamSession>(new VideoStreamSession(std::move(simg)));
    } catch (...) {
        return nullptr;
    }
}

std::vector<StrikeFrameOutput> StrikeMambaEngine::score_temporal_sequence(
    std::span<const FrameVisualToken> sequence,
    const PreparedQueryGpu& query,
    double pos_cos_midpoint) const noexcept {
    std::vector<StrikeFrameOutput> out(sequence.size());
    if (!impl_ || sequence.empty()) {
        return out;
    }
    try {
        std::vector<std::array<float, 3>> attrs;
        {
            std::scoped_lock lock(impl_->mtx);
            CudaDriver::ScopedContext ctx(*impl_->drv);
            if (!ctx.ok()) {
                return out;
            }
            if (!impl_->run_temporal_mamba_locked(sequence, attrs) ||
                attrs.size() != sequence.size()) {
                return out;
            }
        }
        for (std::size_t i = 0; i < sequence.size(); ++i) {
            out[i] = compute_final_score(
                attrs[i][0], attrs[i][1], attrs[i][2],
                sequence[i].sem_embedding,
                sequence[i].pos_patch_score,
                sequence[i].neg_patch_score,
                query,
                pos_cos_midpoint);
            out[i].upper_zncc = sequence[i].upper_zncc;
            out[i].has_upper_zncc = sequence[i].has_upper_zncc;
        }
        return out;
    } catch (...) {
        return out;
    }
}

#else  // !_WIN32

struct StrikeMambaEngine::Impl {
    StrikeMambaConfig cfg{};
};
struct StrikeMambaEngine::VideoStreamSession::SessionImpl {};

StrikeMambaEngine::VideoStreamSession::VideoStreamSession(std::unique_ptr<SessionImpl> impl) noexcept
    : impl_(std::move(impl)) {}
StrikeMambaEngine::VideoStreamSession::~VideoStreamSession() = default;
StrikeMambaEngine::VideoStreamSession::VideoStreamSession(VideoStreamSession&&) noexcept = default;
StrikeMambaEngine::VideoStreamSession& StrikeMambaEngine::VideoStreamSession::operator=(
    VideoStreamSession&&) noexcept = default;

bool StrikeMambaEngine::VideoStreamSession::push_frame(
    const GpuFrameView&, std::vector<FrameVisualToken>&) noexcept {
    return false;
}
bool StrikeMambaEngine::VideoStreamSession::finish_segment(
    std::vector<FrameVisualToken>&) noexcept {
    return false;
}

StrikeMambaEngine::StrikeMambaEngine(std::unique_ptr<Impl> impl) noexcept
    : impl_(std::move(impl)) {}
StrikeMambaEngine::~StrikeMambaEngine() = default;
StrikeMambaEngine::StrikeMambaEngine(StrikeMambaEngine&&) noexcept = default;
StrikeMambaEngine& StrikeMambaEngine::operator=(StrikeMambaEngine&&) noexcept = default;

std::unique_ptr<StrikeMambaEngine> StrikeMambaEngine::create(
    const StrikeMambaConfig&, std::span<const std::uint16_t>) noexcept {
    return nullptr;
}
const StrikeMambaConfig& StrikeMambaEngine::config() const noexcept {
    static const StrikeMambaConfig kEmpty{};
    return impl_ ? impl_->cfg : kEmpty;
}
bool StrikeMambaEngine::encode_text_tokens(
    std::span<const std::int32_t>, EncodedTextPrompt& out_prompt) const noexcept {
    out_prompt = EncodedTextPrompt{};
    return false;
}
StrikeFrameOutput StrikeMambaEngine::evaluate_image(
    const HostImageView&, const PreparedQueryGpu&) const noexcept {
    return {};
}
std::vector<StrikeFrameOutput> StrikeMambaEngine::evaluate_host_frames(
    std::span<const HostImageView> frames,
    const PreparedQueryGpu&,
    bool,
    std::span<const double>) const noexcept {
    return std::vector<StrikeFrameOutput>(frames.size());
}
std::unique_ptr<StrikeMambaEngine::VideoStreamSession> StrikeMambaEngine::create_video_session(
    const PreparedQueryGpu&) const noexcept {
    return nullptr;
}
std::vector<StrikeFrameOutput> StrikeMambaEngine::score_temporal_sequence(
    std::span<const FrameVisualToken> sequence,
    const PreparedQueryGpu&,
    double /*pos_cos_midpoint*/) const noexcept {
    return std::vector<StrikeFrameOutput>(sequence.size());
}

#endif  // _WIN32

}  // namespace extract::gpu
