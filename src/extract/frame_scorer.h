#pragma once

// FrameScorer -- NVIDIA-GPU-only (SM >= 8.0, CUDA Driver API PTX, zero CPU
// fallback) StrikeMamba-XL (FFMS v2) multimodal visual-strikingness, climax,
// junk-frame, and 512-D semantic scorer.
// Insulates all CUDA Driver / PTX / tensor runtime state behind PIMPL.
// Thread-safe: const evaluation and text-encoding methods may be called
// concurrently across worker threads without external synchronization.

#include <array>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <opencv2/core.hpp>

namespace fs = std::filesystem;

inline constexpr std::size_t kSemanticEmbedDim = 512;

struct ScoredFrame {
    double score = 0.0;
    double aesthetic = 0.0;
    double climax = 0.0;
    double junk_prob = 0.0;
    std::array<float, kSemanticEmbedDim> embedding{};
    bool valid = false;
};

struct ScoringQuery {
    std::string prompt;
    std::string negative_prompt;

    [[nodiscard]] constexpr bool operator==(const ScoringQuery&) const noexcept = default;
};

class FrameScorer {
public:
    // True on Windows x64 builds where embedded StrikeMamba-XL CUDA PTX support
    // is compiled in; false on unsupported OSes (e.g. Linux).
    [[nodiscard]] static bool is_platform_supported() noexcept;

    // True iff is_platform_supported() and an NVIDIA GPU with Compute
    // Capability >= 8.0 (Ampere/Ada/Hopper/Blackwell+) is accessible via the
    // CUDA Driver API (nvcuda.dll). No CPU fallback exists.
    [[nodiscard]] static bool is_gpu_available() noexcept;

    // Loads the embedded default StrikeMamba-XL (FFMS v2) model onto the GPU.
    // Fails fast (is_ready() == false) when !is_gpu_available().
    FrameScorer();
    ~FrameScorer();

    FrameScorer(const FrameScorer&) = delete;
    FrameScorer& operator=(const FrameScorer&) = delete;
    FrameScorer(FrameScorer&&) noexcept;
    FrameScorer& operator=(FrameScorer&&) noexcept;

    // Loads an FFMS v2 bundle from disk or memory onto the NVIDIA GPU.
    // Never throws on I/O, malformed/tampered input, or missing GPU; returns
    // nullptr when !is_gpu_available() or on any FFMS v2 validation failure.
    [[nodiscard]] static std::unique_ptr<FrameScorer> from_file(const fs::path& model_path);
    [[nodiscard]] static std::unique_ptr<FrameScorer> from_bytes(
        std::span<const std::byte> bundle_bytes);

    [[nodiscard]] bool is_ready() const noexcept;

    // 64-character lowercase hex SHA-256 of the full stored FFMS v2 bundle
    // bytes (empty if !is_ready()).
    [[nodiscard]] std::string_view model_id() const noexcept;

    // Encodes text into a unit L2-normalized 512-D semantic embedding on GPU.
    // Returns false and zeroes out_embedding iff !is_ready() or text is empty /
    // strictly ASCII whitespace (' ', '\t', '\r', '\n', '\v', '\f').
    [[nodiscard]] bool encode_text(std::string_view text,
                                   std::array<float, kSemanticEmbedDim>& out_embedding) const;

    // Thread-safe GPU evaluation of a single frame or image file.
    // Rejects !is_ready(), empty frame, cols <= 0, rows <= 0, depth() != CV_8U,
    // or channels() not in {1, 3, 4}, returning ScoredFrame{.valid = false}.
    [[nodiscard]] ScoredFrame evaluate(const cv::Mat& frame,
                                       const ScoringQuery& query = {}) const;
    [[nodiscard]] ScoredFrame evaluate(const fs::path& image_path,
                                       const ScoringQuery& query = {}) const;

    // Evaluates a sequence of frames in order on GPU (running temporal motion
    // + Bi-Mamba across valid consecutive frames), returning frames.size()
    // ScoredFrame entries.
    [[nodiscard]] std::vector<ScoredFrame> evaluate_batch(
        std::span<const cv::Mat> frames,
        const ScoringQuery& query = {}) const;

    // Convenience wrappers returning evaluate(...).score (0.0 on invalid input).
    [[nodiscard]] double score(const fs::path& image_path) const;
    [[nodiscard]] double score(const cv::Mat& frame) const;

private:
    struct Impl;
    explicit FrameScorer(std::unique_ptr<Impl> impl) noexcept;

    std::unique_ptr<Impl> impl_;
};
