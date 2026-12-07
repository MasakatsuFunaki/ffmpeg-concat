#include "extract/frame_scorer.h"

#include "extract/embedded_striking_model.h"
#include "extract/ffms_bundle.h"
#include "extract/frame_scorer_gpu_bridge.h"
#include "extract/gpu/cuda_driver.h"
#include "extract/gpu/strikemamba_cuda.h"
#include "extract/image_io.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <ios>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

namespace {

constexpr std::size_t kMinBundleBytes = 81;
constexpr std::streamoff kMaxBundleFileBytes = 512LL * 1024LL * 1024LL;
constexpr std::size_t kMaxPromptCacheEntries = 64;
constexpr double kMinUnitNorm = 1e-12;
constexpr double kScoreMax = 100.0;
constexpr int kChannelsGray = 1;
constexpr int kChannelsBgr = 3;
constexpr int kChannelsBgra = 4;

[[nodiscard]] double sanitize_prob(double v) noexcept {
    if (!std::isfinite(v)) {
        return 0.0;
    }
    return std::clamp(v, 0.0, 1.0);
}

[[nodiscard]] double sanitize_score(double v) noexcept {
    if (!std::isfinite(v)) {
        return 0.0;
    }
    return std::clamp(v, 0.0, kScoreMax);
}

void copy_or_normalize_512(const std::array<float, kSemanticEmbedDim>& src,
                           std::array<float, kSemanticEmbedDim>& dst) noexcept {
    double sum_sq = 0.0;
    bool all_finite = true;
    for (const float v : src) {
        if (!std::isfinite(v)) {
            all_finite = false;
            break;
        }
        const double dv = static_cast<double>(v);
        sum_sq += dv * dv;
    }

    const double norm = all_finite ? std::sqrt(sum_sq) : 0.0;
    if (!all_finite || !std::isfinite(norm) || norm <= kMinUnitNorm) {
        dst.fill(0.0f);
        dst[0] = 1.0f;
        return;
    }
    if (std::abs(norm - 1.0) <= 1e-5) {
        dst = src;
        return;
    }

    const double inv_norm = 1.0 / norm;
    for (std::size_t i = 0; i < kSemanticEmbedDim; ++i) {
        dst[i] = static_cast<float>(static_cast<double>(src[i]) * inv_norm);
    }
}

[[nodiscard]] ScoredFrame to_scored_frame(const extract::gpu::StrikeFrameOutput& out) noexcept {
    if (!out.valid) {
        return {};
    }

    ScoredFrame res;
    res.score = sanitize_score(out.score);
    res.aesthetic = sanitize_prob(out.aesthetic);
    res.climax = sanitize_prob(out.climax);
    res.junk_prob = sanitize_prob(out.junk_prob);
    copy_or_normalize_512(out.embedding, res.embedding);
    res.valid = true;
    return res;
}

[[nodiscard]] bool is_supported_mat(const cv::Mat& frame) noexcept {
    if (frame.empty() || frame.dims != 2 || frame.cols <= 0 || frame.rows <= 0 ||
        frame.depth() != CV_8U) {
        return false;
    }
    const int ch = frame.channels();
    return ch == kChannelsGray || ch == kChannelsBgr || ch == kChannelsBgra;
}

[[nodiscard]] extract::gpu::HostImageView make_host_view(const cv::Mat& frame,
                                                         cv::Mat& fallback_clone) {
    if (frame.step[0] <= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        return extract::gpu::HostImageView{
            frame.ptr<std::uint8_t>(0),
            frame.cols,
            frame.rows,
            static_cast<int>(frame.step[0]),
            frame.channels(),
        };
    }

    fallback_clone = frame.clone();
    return extract::gpu::HostImageView{
        fallback_clone.ptr<std::uint8_t>(0),
        fallback_clone.cols,
        fallback_clone.rows,
        static_cast<int>(fallback_clone.step[0]),
        fallback_clone.channels(),
    };
}

[[nodiscard]] std::optional<std::vector<std::byte>> read_bundle_file(const fs::path& model_path) {
    try {
        std::error_code ec;
        if (!fs::is_regular_file(model_path, ec) || ec) {
            return std::nullopt;
        }

        std::ifstream ifs(model_path, std::ios::binary | std::ios::ate);
        if (!ifs.is_open()) {
            return std::nullopt;
        }

        const std::streampos end_pos = ifs.tellg();
        if (end_pos == std::streampos(-1)) {
            return std::nullopt;
        }
        const std::streamoff byte_count = static_cast<std::streamoff>(end_pos);
        if (byte_count < static_cast<std::streamoff>(kMinBundleBytes) ||
            byte_count > kMaxBundleFileBytes) {
            return std::nullopt;
        }

        ifs.seekg(0, std::ios::beg);
        if (!ifs) {
            return std::nullopt;
        }

        std::vector<std::byte> buffer(static_cast<std::size_t>(byte_count));
        if (!ifs.read(reinterpret_cast<char*>(buffer.data()),
                      static_cast<std::streamsize>(byte_count))) {
            return std::nullopt;
        }
        return buffer;
    } catch (...) {
        return std::nullopt;
    }
}

[[nodiscard]] extract::gpu::StrikeMambaConfig to_gpu_config(
    const extract_detail::FfmsV2Config& cfg) noexcept {
    extract::gpu::StrikeMambaConfig gpu_cfg{};
    gpu_cfg.d_model = cfg.d_model;
    gpu_cfg.embed_dim = cfg.embed_dim;
    gpu_cfg.n_heads = cfg.n_heads;
    gpu_cfg.d_ff = cfg.d_ff;
    gpu_cfg.n_vis_layers = cfg.n_vis_layers;
    gpu_cfg.n_txt_layers = cfg.n_txt_layers;
    gpu_cfg.n_mamba_layers = cfg.n_mamba_layers;
    gpu_cfg.vocab_size = cfg.vocab_size;
    gpu_cfg.max_seq_len = cfg.max_seq_len;
    return gpu_cfg;
}

}  // namespace

struct FrameScorer::Impl {
    std::unique_ptr<extract_detail::ParsedFfmsBundle> bundle;
    std::unique_ptr<extract::gpu::StrikeMambaEngine> engine;

    mutable std::mutex text_cache_mutex;
    mutable std::unordered_map<std::string,
                               extract::gpu::EncodedTextPrompt,
                               extract_detail::TransparentStringHash,
                               std::equal_to<>>
        prompt_cache;

    [[nodiscard]] static std::unique_ptr<Impl> create(std::span<const std::byte> bundle_bytes) {
        if (!extract::gpu::is_gpu_available() || bundle_bytes.empty()) {
            return nullptr;
        }

        auto parsed = extract_detail::parse_ffms_v2_bundle(bundle_bytes);
        if (!parsed) {
            return nullptr;
        }

        const extract::gpu::StrikeMambaConfig gpu_cfg = to_gpu_config(parsed->config);
        auto gpu_engine =
            extract::gpu::StrikeMambaEngine::create(gpu_cfg, parsed->fp16_weights);
        if (!gpu_engine) {
            return nullptr;
        }

        parsed->fp16_weights.clear();
        parsed->fp16_weights.shrink_to_fit();

        auto impl = std::make_unique<Impl>();
        impl->bundle = std::move(parsed);
        impl->engine = std::move(gpu_engine);
        return impl;
    }

    [[nodiscard]] bool encode_prompt(std::string_view text,
                                     extract::gpu::EncodedTextPrompt& out_prompt) const {
        out_prompt = {};
        if (extract_detail::is_ascii_whitespace_only(text)) {
            return false;
        }

        {
            std::scoped_lock lock(text_cache_mutex);
            if (const auto it = prompt_cache.find(text); it != prompt_cache.end()) {
                out_prompt = it->second;
                return true;
            }
        }

        const std::vector<std::int32_t> token_ids = bundle->tokenize(text);

        extract::gpu::EncodedTextPrompt encoded{};
        const bool ok = engine->encode_text_tokens(token_ids, encoded);
        if (!ok || !encoded.active) {
            out_prompt = {};
            return false;
        }

        std::array<float, kSemanticEmbedDim> unit_sem{};
        copy_or_normalize_512(encoded.sem_embedding, unit_sem);
        encoded.sem_embedding = unit_sem;

        {
            std::scoped_lock lock(text_cache_mutex);
            if (prompt_cache.size() >= kMaxPromptCacheEntries) {
                prompt_cache.clear();
            }
            prompt_cache.try_emplace(std::string(text), encoded);
        }

        out_prompt = std::move(encoded);
        return true;
    }

    [[nodiscard]] bool prepare_query(const ScoringQuery& query,
                                     extract::gpu::PreparedQueryGpu& out_prepared) const {
        out_prepared = {};
        if (!extract_detail::is_ascii_whitespace_only(query.prompt)) {
            if (!encode_prompt(query.prompt, out_prepared.positive)) {
                return false;
            }
        }
        if (!extract_detail::is_ascii_whitespace_only(query.negative_prompt)) {
            if (!encode_prompt(query.negative_prompt, out_prepared.negative)) {
                return false;
            }
        }
        return true;
    }
};

namespace extract_detail {

std::unique_ptr<GpuScoringContext> create_gpu_scoring_context(const fs::path& model_path,
                                                              const ScoringQuery& query) {
    try {
        if (!extract::gpu::is_gpu_available()) {
            return nullptr;
        }

        std::optional<std::vector<std::byte>> file_bytes;
        std::span<const std::byte> source_span;
        if (!model_path.empty()) {
            file_bytes = read_bundle_file(model_path);
            if (!file_bytes) {
                return nullptr;
            }
            source_span = *file_bytes;
        } else {
            source_span = embedded_striking_model_bytes();
        }
        if (source_span.empty()) {
            return nullptr;
        }

        auto parsed = parse_ffms_v2_bundle(source_span);
        if (!parsed) {
            return nullptr;
        }
        file_bytes.reset();

        const extract::gpu::StrikeMambaConfig gpu_cfg = to_gpu_config(parsed->config);
        auto gpu_engine =
            extract::gpu::StrikeMambaEngine::create(gpu_cfg, parsed->fp16_weights);
        if (!gpu_engine) {
            return nullptr;
        }

        parsed->fp16_weights.clear();
        parsed->fp16_weights.shrink_to_fit();

        auto ctx = std::make_unique<GpuScoringContext>();
        ctx->model_id = parsed->model_id;
        ctx->bundle = std::move(parsed);
        ctx->engine = std::move(gpu_engine);

        if (!is_ascii_whitespace_only(query.prompt)) {
            const auto pos_ids = ctx->bundle->tokenize(query.prompt);
            if (!ctx->engine->encode_text_tokens(pos_ids, ctx->prepared_query.positive) ||
                !ctx->prepared_query.positive.active) {
                return nullptr;
            }
            std::array<float, kSemanticEmbedDim> unit_sem{};
            copy_or_normalize_512(ctx->prepared_query.positive.sem_embedding, unit_sem);
            ctx->prepared_query.positive.sem_embedding = unit_sem;
        }

        if (!is_ascii_whitespace_only(query.negative_prompt)) {
            const auto neg_ids = ctx->bundle->tokenize(query.negative_prompt);
            if (!ctx->engine->encode_text_tokens(neg_ids, ctx->prepared_query.negative) ||
                !ctx->prepared_query.negative.active) {
                return nullptr;
            }
            std::array<float, kSemanticEmbedDim> unit_sem{};
            copy_or_normalize_512(ctx->prepared_query.negative.sem_embedding, unit_sem);
            ctx->prepared_query.negative.sem_embedding = unit_sem;
        }

        return ctx;
    } catch (...) {
        return nullptr;
    }
}

}  // namespace extract_detail

bool FrameScorer::is_platform_supported() noexcept {
    return extract::gpu::is_platform_supported();
}

bool FrameScorer::is_gpu_available() noexcept {
    return extract::gpu::is_gpu_available();
}

FrameScorer::FrameScorer()
    : impl_(is_gpu_available()
                ? Impl::create(extract_detail::embedded_striking_model_bytes())
                : nullptr) {}

FrameScorer::FrameScorer(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

FrameScorer::~FrameScorer() = default;
FrameScorer::FrameScorer(FrameScorer&&) noexcept = default;
FrameScorer& FrameScorer::operator=(FrameScorer&&) noexcept = default;

std::unique_ptr<FrameScorer> FrameScorer::from_file(const fs::path& model_path) {
    if (!is_gpu_available()) {
        return nullptr;
    }
    const auto bytes = read_bundle_file(model_path);
    if (!bytes) {
        return nullptr;
    }
    return from_bytes(*bytes);
}

std::unique_ptr<FrameScorer> FrameScorer::from_bytes(std::span<const std::byte> bundle_bytes) {
    try {
        auto impl = Impl::create(bundle_bytes);
        if (!impl) {
            return nullptr;
        }
        return std::unique_ptr<FrameScorer>(new FrameScorer(std::move(impl)));
    } catch (...) {
        return nullptr;
    }
}

bool FrameScorer::is_ready() const noexcept { return impl_ != nullptr; }

std::string_view FrameScorer::model_id() const noexcept {
    if (!impl_ || !impl_->bundle) {
        return {};
    }
    return impl_->bundle->model_id;
}

bool FrameScorer::encode_text(std::string_view text,
                              std::array<float, kSemanticEmbedDim>& out_embedding) const {
    out_embedding.fill(0.0f);
    if (!impl_) {
        return false;
    }

    try {
        extract::gpu::EncodedTextPrompt prompt{};
        if (!impl_->encode_prompt(text, prompt)) {
            return false;
        }
        out_embedding = prompt.sem_embedding;
        return true;
    } catch (...) {
        out_embedding.fill(0.0f);
        return false;
    }
}

ScoredFrame FrameScorer::evaluate(const cv::Mat& frame, const ScoringQuery& query) const {
    if (!impl_ || !is_supported_mat(frame)) {
        return {};
    }

    try {
        extract::gpu::PreparedQueryGpu prepared{};
        if (!impl_->prepare_query(query, prepared)) {
            return {};
        }

        cv::Mat clone_holder;
        const extract::gpu::HostImageView view = make_host_view(frame, clone_holder);

        const extract::gpu::StrikeFrameOutput gpu_out =
            impl_->engine->evaluate_image(view, prepared);
        return to_scored_frame(gpu_out);
    } catch (...) {
        return {};
    }
}

ScoredFrame FrameScorer::evaluate(const fs::path& image_path, const ScoringQuery& query) const {
    if (!impl_) {
        return {};
    }
    const cv::Mat frame = extract_io::read_image(image_path);
    return evaluate(frame, query);
}

std::vector<ScoredFrame> FrameScorer::evaluate_batch(std::span<const cv::Mat> frames,
                                                     const ScoringQuery& query) const {
    std::vector<ScoredFrame> results(frames.size());
    if (!impl_ || frames.empty()) {
        return results;
    }

    try {
        extract::gpu::PreparedQueryGpu prepared{};
        if (!impl_->prepare_query(query, prepared)) {
            return results;
        }

        // Partition into maximal contiguous valid runs so invalid cv::Mat slots
        // receive ScoredFrame{.valid = false} without aborting valid frames.
        std::size_t idx = 0;
        while (idx < frames.size()) {
            if (!is_supported_mat(frames[idx])) {
                ++idx;
                continue;
            }

            const std::size_t run_start = idx;
            while (idx < frames.size() && is_supported_mat(frames[idx])) {
                ++idx;
            }
            const std::size_t run_len = idx - run_start;

            std::vector<cv::Mat> clones(run_len);
            std::vector<extract::gpu::HostImageView> views;
            views.reserve(run_len);
            for (std::size_t k = 0; k < run_len; ++k) {
                views.push_back(make_host_view(frames[run_start + k], clones[k]));
            }

            const std::vector<extract::gpu::StrikeFrameOutput> gpu_outs =
                impl_->engine->evaluate_host_frames(
                    views, prepared, /*is_temporal_sequence=*/false);

            const std::size_t n_out = std::min(run_len, gpu_outs.size());
            for (std::size_t k = 0; k < n_out; ++k) {
                results[run_start + k] = to_scored_frame(gpu_outs[k]);
            }
        }
        return results;
    } catch (...) {
        return std::vector<ScoredFrame>(frames.size());
    }
}

double FrameScorer::score(const fs::path& image_path) const {
    return evaluate(image_path).score;
}

double FrameScorer::score(const cv::Mat& frame) const { return evaluate(frame).score; }
