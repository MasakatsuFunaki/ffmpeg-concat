#pragma once

// ---------------------------------------------------------------------------
// extract/gpu/strikemamba_cuda.h – StrikeMamba-XL (FFMS v2) Tensor-Core PTX
// CUDA execution engine (SM >= 8.0, FP16 WMMA/MMA, AnyRes + Top-48 Foveation,
// FlashAttention-2, Cross-Attention, and Temporal Bi-Mamba).
//
// Zero external CUDA/ONNX DLL dependencies; thread-safe across worker threads.
// ---------------------------------------------------------------------------

#include "extract/gpu/cuda_driver.h"
#include "extract/gpu/nvdec_scanner.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace extract::gpu {

inline constexpr std::size_t kStrikeEmbedDim = 512;
inline constexpr std::size_t kStrikeHeadDim = 64;
inline constexpr std::size_t kStrikeGlobalPatches = 144;    // 16 x 9 cells on 256x144
inline constexpr std::size_t kStrikeFoveaGridCells = 576;   // 32 x 18 cells on 512x288
inline constexpr std::size_t kStrikeFoveaTopK = 48;         // Top-48 high-detail cells
inline constexpr std::size_t kStrikeVisPatchTokens = kStrikeGlobalPatches + kStrikeFoveaTopK;  // 192
inline constexpr std::size_t kStrikeVisTotalTokens = 2 + kStrikeVisPatchTokens;                // 194
inline constexpr std::size_t kStrikeMambaStateDim = 16;
inline constexpr std::size_t kStrikeUpperSigRows = 6;   // Top 6 of 9 rows (upper 2/3 above subtitles/dialogue boxes)
inline constexpr std::size_t kStrikeUpperSigCols = 16;  // 16 horizontal 16x16 luma cells across 256x144 canvas
inline constexpr std::size_t kStrikeUpperSigDim = kStrikeUpperSigRows * kStrikeUpperSigCols;   // 96

inline constexpr double kDefaultClipCosMidpoint = 0.14;
inline constexpr double kAdaptiveClipCosMidpointMax = 0.24;
inline constexpr double kAdaptiveClipCosMargin = 0.03;

struct StrikeMambaConfig {
    std::uint32_t d_model = 512;          // Multiple of 16 in [64, 1024], d_model == n_heads * 64
    std::uint32_t embed_dim = 512;        // Must equal 512
    std::uint32_t n_heads = 8;            // head_dim == d_model / n_heads == 64
    std::uint32_t d_ff = 2048;            // Multiple of 16 in [64, 8192]
    std::uint32_t n_vis_layers = 12;      // [1, 32]
    std::uint32_t n_txt_layers = 6;       // [1, 32]
    std::uint32_t n_mamba_layers = 4;     // [1, 16]
    std::uint32_t vocab_size = 16384;     // [4, 65536]
    std::uint32_t max_seq_len = 64;       // [8, 256]

    [[nodiscard]] constexpr bool valid() const noexcept {
        return d_model >= 64 && d_model <= 1024 && (d_model % 16 == 0) &&
               embed_dim == kStrikeEmbedDim &&
               n_heads >= 1 && (d_model == n_heads * kStrikeHeadDim) &&
               d_ff >= 64 && d_ff <= 8192 && (d_ff % 16 == 0) &&
               n_vis_layers >= 1 && n_vis_layers <= 32 &&
               n_txt_layers >= 1 && n_txt_layers <= 32 &&
               n_mamba_layers >= 1 && n_mamba_layers <= 16 &&
               vocab_size >= 4 && vocab_size <= 65536 &&
               max_seq_len >= 8 && max_seq_len <= 256;
    }

    // Exact canonical FP16 element count in FFMS v2 tensor_blob (tensor_blob_bytes == 2 * count).
    [[nodiscard]] constexpr std::uint64_t expected_fp16_element_count() const noexcept {
        const auto d = static_cast<std::uint64_t>(d_model);
        const auto d_ff64 = static_cast<std::uint64_t>(d_ff);
        const auto d_emb = static_cast<std::uint64_t>(embed_dim);
        const auto vocab = static_cast<std::uint64_t>(vocab_size);
        const auto max_seq = static_cast<std::uint64_t>(max_seq_len);
        const auto d_in = 2ULL * d;

        // 1. Vision stem: cls_strike[d], cls_sem[d], motion_proj(w[d,4]+b[d]),
        //    patch_proj(w[d,768]+b[d]), global_pos[144,d], fov_proj(w[d,768]+b[d]), fov_pos[576,d]
        const std::uint64_t vis_stem =
            d + d + (4ULL * d + d) + (768ULL * d + d) + (144ULL * d) +
            (768ULL * d + d) + (576ULL * d);

        // Transformer layer: ln1(2d) + qkv(3d*d + 3d) + out(d*d + d) + ln2(2d) + fc1(d_ff*d + d_ff) + fc2(d*d_ff + d)
        const std::uint64_t xf_layer =
            2ULL * d + (3ULL * d * d + 3ULL * d) + (d * d + d) +
            2ULL * d + (d_ff64 * d + d_ff64) + (d * d_ff64 + d);

        // 2 & 3. Vision layers + vis_final_ln(2d) + vis_sem_proj.w[512,d]
        const std::uint64_t vis_total =
            vis_stem + static_cast<std::uint64_t>(n_vis_layers) * xf_layer +
            2ULL * d + (d_emb * d);

        // 4. Text tower: tok_embed[vocab,d] + txt_pos[max_seq,d] + n_txt_layers * xf_layer +
        //    txt_final_ln(2d) + txt_sem_proj.w[512,d]
        const std::uint64_t txt_total =
            (vocab * d) + (max_seq * d) +
            static_cast<std::uint64_t>(n_txt_layers) * xf_layer +
            2ULL * d + (d_emb * d);

        // 5. Cross-Attention: cross_q(w+b), cross_k(w+b), cross_v(w+b), cross_out(w+b) [each d*d+d],
        //    cross_score.w[1,d] + cross_score.b[1]
        const std::uint64_t cross_total = 4ULL * (d * d + d) + (d + 1ULL);

        // 6. Bi-Mamba: delta_tau_proj(w[d,2]+b[d]),
        //    n_mamba_layers * (ln(2d) + 2 * [in_proj(2*d_in*d + 2*d_in) + conv1d(3*d_in + d_in) +
        //                      ssm_proj((d_in+32)*d_in + (d_in+32)) + A_log(16*d_in) + D(d_in)] +
        //                      out_proj(d*d_in + d)),
        //    mamba_final_ln(2d) + attr_head(3*d + 3)
        const std::uint64_t mamba_dir =
            (2ULL * d_in * d + 2ULL * d_in) + (3ULL * d_in + d_in) +
            ((d_in + 32ULL) * d_in + (d_in + 32ULL)) + (16ULL * d_in) + d_in;
        const std::uint64_t mamba_layer =
            2ULL * d + 2ULL * mamba_dir + (d * d_in + d);
        const std::uint64_t mamba_total =
            (2ULL * d + d) + static_cast<std::uint64_t>(n_mamba_layers) * mamba_layer +
            2ULL * d + (3ULL * d + 3ULL);

        return vis_total + txt_total + cross_total + mamba_total;
    }
};

// Pre-encoded prompt representation (unit 512-D semantic vector + EOS hidden state [d_model])
// reusable across thousands of video frames without re-running the Text Transformer.
struct EncodedTextPrompt {
    std::array<float, kStrikeEmbedDim> sem_embedding{};  // Unit L2-normalized [512]
    std::vector<float> eos_hidden;                       // [d_model] hidden state at [EOS]
    bool active = false;
};

struct PreparedQueryGpu {
    EncodedTextPrompt positive;
    EncodedTextPrompt negative;
};

// Compact per-frame GPU vision output (~4 KB/frame) allowing 2,500+ coarse video
// samples + micro-burst frames to be swept in <15 MB RAM before running Bi-Mamba.
struct FrameVisualToken {
    double timestamp_sec = 0.0;
    std::vector<float> v_strike;                         // [d_model] vis_final_ln(tok[0])
    std::array<float, kStrikeEmbedDim> sem_embedding{};  // Unit L2-normalized [512]
    float pos_patch_score = 0.0f;                        // Cross-attn score in [0,1] if positive.active
    float neg_patch_score = 0.0f;                        // Cross-attn score in [0,1] if negative.active
    bool valid = false;
    std::array<float, kStrikeUpperSigDim> upper_zncc{};  // Zero-mean unit-L2 upper-2/3 luma layout [96]
    bool has_upper_zncc = false;
};

struct StrikeFrameOutput {
    double score = 0.0;                                  // [0, 100]
    double aesthetic = 0.0;                              // [0, 1]
    double climax = 0.0;                                 // [0, 1]
    double junk_prob = 0.0;                              // [0, 1]
    std::array<float, kStrikeEmbedDim> embedding{};      // Unit L2-normalized [512]
    bool valid = false;
    std::array<float, kStrikeUpperSigDim> upper_zncc{};  // Zero-mean unit-L2 upper-2/3 luma layout [96]
    bool has_upper_zncc = false;
};

struct HostImageView {
    const std::uint8_t* data = nullptr;
    int width = 0;
    int height = 0;
    int step_bytes = 0;                                  // Row stride in bytes
    int channels = 3;                                    // 1 (Gray8), 3 (BGR8), or 4 (BGRA8)
};

// Thread-safe GPU inference engine owning uploaded FP16 weights and PTX kernels.
class StrikeMambaEngine {
public:
    ~StrikeMambaEngine();

    StrikeMambaEngine(const StrikeMambaEngine&) = delete;
    StrikeMambaEngine& operator=(const StrikeMambaEngine&) = delete;
    StrikeMambaEngine(StrikeMambaEngine&&) noexcept;
    StrikeMambaEngine& operator=(StrikeMambaEngine&&) noexcept;

    // Validates config + exact weight count, compiles/loads embedded PTX on the
    // SM >= 8.0 GPU, and uploads all FP16 weights to VRAM. Returns nullptr if
    // !is_gpu_available() or validation/allocation fails. Never throws.
    [[nodiscard]] static std::unique_ptr<StrikeMambaEngine> create(
        const StrikeMambaConfig& config,
        std::span<const std::uint16_t> fp16_weights) noexcept;

    [[nodiscard]] const StrikeMambaConfig& config() const noexcept;

    // Runs the 6-layer Text Transformer on padded token_ids [max_seq_len]
    // (masking [PAD]==0 with -1e4f, extracting [EOS]==3 hidden state + unit 512-D vector).
    [[nodiscard]] bool encode_text_tokens(std::span<const std::int32_t> token_ids,
                                          EncodedTextPrompt& out_prompt) const noexcept;

    // Evaluates a single host image (dt_prev = dt_next = 0, L_prev = L_next = L_t).
    [[nodiscard]] StrikeFrameOutput evaluate_image(const HostImageView& image,
                                                   const PreparedQueryGpu& query) const noexcept;

    // Evaluates a batch of independent host images (or contiguous sequence if is_temporal_sequence=true
    // with optional timestamps_sec).
    [[nodiscard]] std::vector<StrikeFrameOutput> evaluate_host_frames(
        std::span<const HostImageView> frames,
        const PreparedQueryGpu& query,
        bool is_temporal_sequence = false,
        std::span<const double> timestamps_sec = {}) const noexcept;

    // Streaming Zero-Copy Video Pipeline (Stage 1 + Stage 2):
    // Stateful 3-frame luma ring buffer in VRAM so NvdecScanner callbacks stream
    // thousands of frames with exact neighbor motion m[0..3] without storing raw frames!
    class VideoStreamSession {
    public:
        ~VideoStreamSession();
        VideoStreamSession(const VideoStreamSession&) = delete;
        VideoStreamSession& operator=(const VideoStreamSession&) = delete;
        VideoStreamSession(VideoStreamSession&&) noexcept;
        VideoStreamSession& operator=(VideoStreamSession&&) noexcept;

        // Pushes next chronological VRAM frame from NvdecScanner; internally buffers
        // 1 lookahead frame so each emitted FrameVisualToken has exact (L_prev, L_t, L_next)
        // motion features! Append emitted tokens into out_tokens.
        [[nodiscard]] bool push_frame(const GpuFrameView& frame,
                                      std::vector<FrameVisualToken>& out_tokens) noexcept;

        // Flushes the final buffered frame (with L_next = L_last) into out_tokens
        // and resets the 3-frame ring buffer so the session can be reused for micro-bursts!
        [[nodiscard]] bool finish_segment(std::vector<FrameVisualToken>& out_tokens) noexcept;

    private:
        friend class StrikeMambaEngine;
        struct SessionImpl;
        explicit VideoStreamSession(std::unique_ptr<SessionImpl> impl) noexcept;
        std::unique_ptr<SessionImpl> impl_;
    };

    [[nodiscard]] std::unique_ptr<VideoStreamSession> create_video_session(
        const PreparedQueryGpu& query) const noexcept;

    // Stage 2: Runs the 4-layer Temporal Bi-Mamba scan + final score formula on GPU
    // over a chronological sequence of FrameVisualTokens (computing irregular
    // [log1p(dt_prev_sec), log1p(dt_next_sec)] from consecutive timestamp_sec values).
    [[nodiscard]] std::vector<StrikeFrameOutput> score_temporal_sequence(
        std::span<const FrameVisualToken> sequence,
        const PreparedQueryGpu& query,
        double pos_cos_midpoint = kDefaultClipCosMidpoint) const noexcept;

private:
    struct Impl;
    explicit StrikeMambaEngine(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};

}  // namespace extract::gpu
