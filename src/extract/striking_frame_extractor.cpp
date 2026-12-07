#include "extract/striking_frame_extractor.h"

#include "av/frame_sampler.h"
#include "core/format_util.h"
#include "core/path_util.h"
#include "core/profiler.h"
#include "core/scoped_handle.h"
#include "core/thread_pool.h"
#include "extract/ffms_bundle.h"
#include "extract/fingerprint_cache.h"
#include "extract/frame_scorer.h"
#include "extract/frame_scorer_gpu_bridge.h"
#include "extract/gpu/nvdec_scanner.h"
#include "extract/gpu/strikemamba_cuda.h"
#include "extract/image_io.h"
#include "extract/mosaic_builder.h"
#include "extract/striking_selection.h"
#include "ffmpeg/ffmpeg.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <numeric>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <boost/log/trivial.hpp>
#include <openssl/evp.h>

#include <opencv2/core.hpp>

namespace {

using EvpMdCtxPtr = core::UniqueHandle<EVP_MD_CTX, EVP_MD_CTX_free>;
using extract_detail::ScoredCandidate;

constexpr int kMaxCoarseCandidates = 2500;
constexpr double kMinCoarseIntervalSec = 0.25;
constexpr double kIntervalCenterOffset = 0.5;
constexpr double kMinKeyframeSnapIntervalSec = 1.0;
constexpr double kKeyframeSnapRadiusFraction = 0.48;

constexpr std::size_t kMaxApexBursts = 24;
constexpr double kApexBurstHalfWindowSec = 0.20;
constexpr std::size_t kMaxBurstFrames = 16;
constexpr double kMinBurstVideoDurationSec = 0.60;
constexpr std::size_t kMinAdaptiveMidpointSamples = 16;

constexpr std::size_t kHostDecodeBatchSize = 32;
constexpr std::size_t kWriteDecodeBatchSize = 16;
constexpr int kIndexWidth = 4;
constexpr std::size_t kSha256Bytes = 32;
constexpr std::string_view kStrikingPrefix = "striking_";
constexpr std::string_view kJpgExtension = ".jpg";
constexpr std::string_view kHexDigits = "0123456789abcdef";

struct RankedFrame {
    std::size_t rank = 0;
    av::FrameBuffer frame;
};

[[nodiscard]] std::string sha256_hex_string(std::string_view text) {
    EvpMdCtxPtr ctx{EVP_MD_CTX_new()};
    if (!ctx) {
        return {};
    }
    if (EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1) {
        return {};
    }
    if (!text.empty() && EVP_DigestUpdate(ctx.get(), text.data(), text.size()) != 1) {
        return {};
    }

    std::array<unsigned char, EVP_MAX_MD_SIZE> hash{};
    unsigned int hash_len = 0;
    if (EVP_DigestFinal_ex(ctx.get(), hash.data(), &hash_len) != 1 || hash_len != kSha256Bytes) {
        return {};
    }

    std::string hex;
    hex.reserve(kSha256Bytes * 2U);
    for (std::size_t i = 0; i < kSha256Bytes; ++i) {
        hex.push_back(kHexDigits[(hash[i] >> 4U) & 0x0FU]);
        hex.push_back(kHexDigits[hash[i] & 0x0FU]);
    }
    return hex;
}

[[nodiscard]] std::string build_config_prefix(const StrikingDetectOptions& options,
                                              std::string_view model_id) {
    if (options.query.prompt.empty() &&
        options.query.negative_prompt.empty() &&
        options.model_path.empty()) {
        return {};
    }

    const std::string payload = std::format("v2\nmodel={}\nprompt={}\nneg={}",
                                            model_id,
                                            options.query.prompt,
                                            options.query.negative_prompt);
    return std::format("__config__:{}\n", sha256_hex_string(payload));
}

[[nodiscard]] double dot_embedding_512(
    const std::array<float, extract::gpu::kStrikeEmbedDim>& a,
    const std::array<float, extract::gpu::kStrikeEmbedDim>& b) noexcept {
    double sum = 0.0;
    for (std::size_t i = 0; i < extract::gpu::kStrikeEmbedDim; ++i) {
        sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return sum;
}

[[nodiscard]] double compute_video_pos_cos_midpoint(
    std::span<const extract::gpu::FrameVisualToken> coarse_tokens,
    const extract::gpu::PreparedQueryGpu& prepared_query) {
    if (!prepared_query.positive.active ||
        coarse_tokens.size() < kMinAdaptiveMidpointSamples) {
        return extract::gpu::kDefaultClipCosMidpoint;
    }

    std::vector<double> dots;
    dots.reserve(coarse_tokens.size());
    for (const auto& tok : coarse_tokens) {
        if (!tok.valid) {
            continue;
        }
        const double d =
            dot_embedding_512(tok.sem_embedding, prepared_query.positive.sem_embedding);
        if (std::isfinite(d)) {
            dots.push_back(std::clamp(d, -1.0, 1.0));
        }
    }
    if (dots.size() < kMinAdaptiveMidpointSamples) {
        return extract::gpu::kDefaultClipCosMidpoint;
    }

    const std::size_t mid = dots.size() / 2U;
    const auto mid_it = dots.begin() + static_cast<std::ptrdiff_t>(mid);
    std::ranges::nth_element(dots, mid_it);
    double median_dot = *mid_it;
    if ((dots.size() % 2U) == 0U) {
        const double lower_mid = *std::ranges::max_element(dots.begin(), mid_it);
        median_dot = 0.5 * (lower_mid + median_dot);
    }

    return std::clamp(median_dot + extract::gpu::kAdaptiveClipCosMargin,
                      extract::gpu::kDefaultClipCosMidpoint,
                      extract::gpu::kAdaptiveClipCosMidpointMax);
}

void append_scored_tokens(
    std::span<const extract::gpu::FrameVisualToken> tokens,
    std::span<const extract::gpu::StrikeFrameOutput> scores,
    std::vector<ScoredCandidate>& out_candidates) {
    const std::size_t n = std::min(tokens.size(), scores.size());
    for (std::size_t i = 0; i < n; ++i) {
        if (!tokens[i].valid || !scores[i].valid || !std::isfinite(scores[i].score)) {
            continue;
        }
        ScoredCandidate cand;
        cand.timestamp = tokens[i].timestamp_sec;
        cand.score = std::clamp(scores[i].score, 0.0, 100.0);
        cand.junk_prob = std::clamp(scores[i].junk_prob, 0.0, 1.0);
        cand.embedding = scores[i].embedding;
        cand.valid = true;
        cand.upper_zncc = tokens[i].upper_zncc;
        cand.has_upper_zncc = tokens[i].has_upper_zncc;
        out_candidates.push_back(cand);
    }
}

void score_host_fallback_on_gpu(av::FrameSampler& sampler,
                                std::span<const double> timestamps,
                                const extract::gpu::StrikeMambaEngine& engine,
                                const extract::gpu::PreparedQueryGpu& prepared_query,
                                std::vector<ScoredCandidate>& out_candidates) {
    for (std::size_t offset = 0; offset < timestamps.size(); offset += kHostDecodeBatchSize) {
        const std::size_t count = std::min(kHostDecodeBatchSize, timestamps.size() - offset);
        const std::span<const double> batch_ts = timestamps.subspan(offset, count);

        std::vector<double> got_ts;
        std::vector<av::FrameBuffer> got_frames;
        got_ts.reserve(count);
        got_frames.reserve(count);

        {
            core::ScopedProfile decode_prof("extract.striking.decode");
            [[maybe_unused]] const std::size_t n = sampler.sample_timestamps(
                batch_ts, [&got_ts, &got_frames, batch_ts](std::size_t idx, av::FrameBuffer&& fb) {
                    if (idx < batch_ts.size() && !fb.empty()) {
                        got_ts.push_back(batch_ts[idx]);
                        got_frames.push_back(std::move(fb));
                    }
                });
        }
        if (got_frames.empty()) {
            continue;
        }

        std::vector<extract::gpu::HostImageView> views;
        views.reserve(got_frames.size());
        for (const auto& fb : got_frames) {
            views.push_back(extract::gpu::HostImageView{
                fb.bgr24.data(),
                fb.width,
                fb.height,
                fb.stride,
                3,
            });
        }

        std::vector<extract::gpu::StrikeFrameOutput> gpu_scores;
        {
            core::ScopedProfile score_prof("extract.striking.score");
            gpu_scores = engine.evaluate_host_frames(
                views, prepared_query, /*is_temporal_sequence=*/views.size() > 1U, got_ts);
        }

        const std::size_t n_out = std::min(got_ts.size(), gpu_scores.size());
        for (std::size_t i = 0; i < n_out; ++i) {
            if (!gpu_scores[i].valid || !std::isfinite(gpu_scores[i].score)) {
                continue;
            }
            ScoredCandidate cand;
            cand.timestamp = got_ts[i];
            cand.score = std::clamp(gpu_scores[i].score, 0.0, 100.0);
            cand.junk_prob = std::clamp(gpu_scores[i].junk_prob, 0.0, 1.0);
            cand.embedding = gpu_scores[i].embedding;
            cand.valid = true;
            cand.upper_zncc = gpu_scores[i].upper_zncc;
            cand.has_upper_zncc = gpu_scores[i].has_upper_zncc;
            out_candidates.push_back(cand);
        }
    }
}

[[nodiscard]] bool detect_striking_frames(const Ffmpeg& ff,
                                          const fs::path& video_file,
                                          const fs::path& output_dir,
                                          const StrikingDetectOptions& options,
                                          const extract_detail::GpuScoringContext& gpu_ctx) {
    core::ScopedProfile total_prof("extract.striking.total");

    const fs::path hash_file = output_dir / ".detect_hash";
    const std::string config_prefix = build_config_prefix(options, gpu_ctx.model_id);
    const std::string existing_fp =
        FingerprintCache::compute_dir_fingerprint(output_dir, kStrikingPrefix);
    if (!existing_fp.empty()) {
        const std::string expected_fp = config_prefix + existing_fp;
        const std::string stored_fp = FingerprintCache::load(hash_file);
        if (!stored_fp.empty() && stored_fp == expected_fp) {
            BOOST_LOG_TRIVIAL(info)
                << "  Detect cache hit — striking frames unchanged, skipping extraction";
            return true;
        }
    }

    extract::gpu::NvdecScanner nvdec;
    const bool nvdec_open = nvdec.open(video_file);

    av::FrameSampler host_sampler;
    bool host_sampler_open = false;

    double duration = nvdec_open ? nvdec.duration_sec() : 0.0;
    if (duration <= 0.0) {
        host_sampler_open = host_sampler.open(video_file);
        if (host_sampler_open) {
            duration = host_sampler.duration_sec();
        }
    }
    if (duration <= 0.0) {
        duration = ff.duration(video_file);
    }
    if (duration <= 0.0 || (!nvdec_open && !host_sampler_open && !host_sampler.open(video_file))) {
        BOOST_LOG_TRIVIAL(error)
            << "Error: Could not open or determine duration of " << core::to_utf8(video_file);
        return false;
    }

    const double coarse_interval =
        std::max(kMinCoarseIntervalSec, duration / static_cast<double>(kMaxCoarseCandidates));
    const int num_coarse =
        std::clamp(static_cast<int>(duration / coarse_interval), 1, kMaxCoarseCandidates);

    std::vector<double> coarse_timestamps;
    coarse_timestamps.reserve(static_cast<std::size_t>(num_coarse));
    for (const int i : std::views::iota(0, num_coarse)) {
        const double ts = (static_cast<double>(i) + kIntervalCenterOffset) * coarse_interval;
        if (ts >= duration) {
            break;
        }
        coarse_timestamps.push_back(ts);
    }
    if (coarse_timestamps.empty()) {
        return false;
    }

    if (nvdec_open && coarse_interval >= kMinKeyframeSnapIntervalSec) {
        std::vector<double> snapped = nvdec.snap_coarse_timestamps(
            coarse_timestamps, kKeyframeSnapRadiusFraction * coarse_interval);
        if (!snapped.empty()) {
            coarse_timestamps = std::move(snapped);
        }
    }

    BOOST_LOG_TRIVIAL(info) << std::format(
        "  Duration: {:.2f} s, StrikeMamba-XL GPU coarse sweep: {} samples (interval: {:.2f} s)",
        duration, coarse_timestamps.size(), coarse_interval);

    std::vector<ScoredCandidate> candidates;
    candidates.reserve(coarse_timestamps.size() + kMaxApexBursts * kMaxBurstFrames);

    double pos_cos_midpoint = extract::gpu::kDefaultClipCosMidpoint;
    bool used_gpu_scanner = false;
    if (nvdec_open) {
        auto session = gpu_ctx.engine->create_video_session(gpu_ctx.prepared_query);
        if (session) {
            std::vector<extract::gpu::FrameVisualToken> coarse_tokens;
            coarse_tokens.reserve(coarse_timestamps.size());
            {
                core::ScopedProfile decode_prof("extract.striking.decode");
                [[maybe_unused]] const std::size_t sampled = nvdec.sample_timestamps_gpu(
                    coarse_timestamps,
                    [&session, &coarse_tokens](std::size_t,
                                               const extract::gpu::GpuFrameView& view) {
                        (void)session->push_frame(view, coarse_tokens);
                    });
                (void)session->finish_segment(coarse_tokens);
            }

            if (!coarse_tokens.empty()) {
                core::ScopedProfile score_prof("extract.striking.score");
                pos_cos_midpoint =
                    compute_video_pos_cos_midpoint(coarse_tokens, gpu_ctx.prepared_query);
                const auto coarse_scores = gpu_ctx.engine->score_temporal_sequence(
                    coarse_tokens, gpu_ctx.prepared_query, pos_cos_midpoint);
                append_scored_tokens(coarse_tokens, coarse_scores, candidates);
                used_gpu_scanner = !candidates.empty();
            }
        }
    }

    if (!used_gpu_scanner) {
        if (!host_sampler_open) {
            host_sampler_open = host_sampler.open(video_file);
        }
        if (host_sampler_open) {
            score_host_fallback_on_gpu(
                host_sampler, coarse_timestamps, *gpu_ctx.engine, gpu_ctx.prepared_query, candidates);
        }
    }

    if (candidates.empty()) {
        return false;
    }

    // Stage 2: +-0.20s native-frame apex micro-bursts around embedding-diverse coarse peaks.
    if (used_gpu_scanner && duration >= kMinBurstVideoDurationSec) {
        const std::vector<double> burst_centers =
            extract_detail::select_apex_burst_centers(candidates);
        for (const double center : burst_centers) {
            const double win_start = std::max(0.0, center - kApexBurstHalfWindowSec);
            const double win_end = std::min(duration, center + kApexBurstHalfWindowSec);
            if (win_end <= win_start) {
                continue;
            }

            auto burst_session = gpu_ctx.engine->create_video_session(gpu_ctx.prepared_query);
            if (!burst_session) {
                break;
            }

            std::vector<extract::gpu::FrameVisualToken> burst_tokens;
            burst_tokens.reserve(kMaxBurstFrames);
            {
                core::ScopedProfile burst_prof("extract.striking.decode");
                [[maybe_unused]] const std::size_t got = nvdec.scan_window_gpu(
                    win_start,
                    win_end,
                    kMaxBurstFrames,
                    [&burst_session, &burst_tokens](const extract::gpu::GpuFrameView& view) {
                        (void)burst_session->push_frame(view, burst_tokens);
                    });
                (void)burst_session->finish_segment(burst_tokens);
            }

            if (!burst_tokens.empty()) {
                core::ScopedProfile score_prof("extract.striking.score");
                const auto burst_scores = gpu_ctx.engine->score_temporal_sequence(
                    burst_tokens, gpu_ctx.prepared_query, pos_cos_midpoint);
                append_scored_tokens(burst_tokens, burst_scores, candidates);
            }
        }
    }

    const std::size_t total_evaluated = candidates.size();
    const bool prompt_active = !extract_detail::is_ascii_whitespace_only(options.query.prompt);

    // Stage 3: Exact Greedy Cholesky MAP-DPP selection over two-pass pre-deduplicated pool.
    std::vector<double> selected_timestamps;
    {
        core::ScopedProfile dedup_prof("extract.striking.dedup");
        selected_timestamps = extract_detail::select_striking_frames(candidates, prompt_active);
    }
    if (selected_timestamps.empty()) {
        return false;
    }

    // Clean old striking_*.jpg and stale .detect_hash only after selection succeeds.
    for (const auto& entry : fs::directory_iterator(output_dir)) {
        if (entry.is_regular_file() &&
            entry.path().extension() == kJpgExtension &&
            core::to_utf8(entry.path().filename()).starts_with(kStrikingPrefix)) {
            std::error_code ec;
            fs::remove(entry.path(), ec);
        }
    }
    {
        std::error_code ec;
        fs::remove(hash_file, ec);
    }

    // Sort decode requests chronologically so NVDEC/FrameSampler seek monotonically forward,
    // while mapping each decoded frame back to its output rank (1..M).
    const std::size_t total_selected = selected_timestamps.size();
    std::vector<std::size_t> chronological_ranks(total_selected);
    std::iota(chronological_ranks.begin(), chronological_ranks.end(), std::size_t{0});
    std::ranges::sort(chronological_ranks, [&selected_timestamps](std::size_t a, std::size_t b) noexcept {
        if (selected_timestamps[a] != selected_timestamps[b]) {
            return selected_timestamps[a] < selected_timestamps[b];
        }
        return a < b;
    });

    std::vector<double> chronological_ts(total_selected, 0.0);
    for (std::size_t s = 0; s < total_selected; ++s) {
        chronological_ts[s] = selected_timestamps[chronological_ranks[s]];
    }

    const std::size_t worker_count =
        std::min(total_selected, core::ThreadPool::default_thread_count());
    core::ThreadPool pool(worker_count);

    std::vector<std::uint8_t> rank_written(total_selected, 0U);
    std::size_t written_count = 0;

    for (std::size_t offset = 0; offset < total_selected; offset += kWriteDecodeBatchSize) {
        const std::size_t count = std::min(kWriteDecodeBatchSize, total_selected - offset);
        const std::span<const double> chunk_ts{chronological_ts.data() + offset, count};

        std::vector<RankedFrame> decoded;
        decoded.reserve(count);
        {
            core::ScopedProfile decode_prof("extract.striking.decode");
            if (nvdec_open) {
                [[maybe_unused]] const std::size_t got = nvdec.decode_bgr24_timestamps(
                    chunk_ts,
                    [&decoded, &chronological_ranks, offset, count](std::size_t sample_idx,
                                                                    av::FrameBuffer&& fb) {
                        if (sample_idx < count && !fb.empty()) {
                            decoded.push_back(RankedFrame{
                                .rank = chronological_ranks[offset + sample_idx],
                                .frame = std::move(fb),
                            });
                        }
                    });
            }
            if (decoded.empty()) {
                if (!host_sampler_open) {
                    host_sampler_open = host_sampler.open(video_file);
                }
                if (host_sampler_open) {
                    [[maybe_unused]] const std::size_t got = host_sampler.sample_timestamps(
                        chunk_ts,
                        [&decoded, &chronological_ranks, offset, count](std::size_t sample_idx,
                                                                        av::FrameBuffer&& fb) {
                            if (sample_idx < count && !fb.empty()) {
                                decoded.push_back(RankedFrame{
                                    .rank = chronological_ranks[offset + sample_idx],
                                    .frame = std::move(fb),
                                });
                            }
                        });
                }
            }
        }
        if (decoded.empty()) {
            continue;
        }

        std::vector<std::uint8_t> write_ok(decoded.size(), 0U);
        {
            core::ScopedProfile write_prof("extract.striking.write");
            pool.parallel_for(
                decoded.size(), [&decoded, &output_dir, &write_ok](std::size_t i) {
                    const fs::path dest =
                        output_dir / core::format_zero_padded(kStrikingPrefix,
                                                              static_cast<int>(decoded[i].rank) + 1,
                                                              kIndexWidth,
                                                              kJpgExtension);
                    const cv::Mat view = extract_io::as_mat_view(decoded[i].frame);
                    write_ok[i] = extract_io::write_jpeg(dest, view) ? 1U : 0U;
                });
        }

        for (const std::size_t i : std::views::iota(std::size_t{0}, write_ok.size())) {
            const std::size_t rank = decoded[i].rank;
            if (write_ok[i] != 0U) {
                rank_written[rank] = 1U;
                ++written_count;
            } else {
                BOOST_LOG_TRIVIAL(warning) << std::format(
                    "  Warning: Failed to write striking frame {:04d}",
                    static_cast<int>(rank) + 1);
            }
        }
    }

    // If any rank failed to decode/write, compact surviving striking_XXXX.jpg files in-place
    // so 1-indexed numbering has zero gaps while preserving exact rank order.
    if (written_count > 0 && written_count < total_selected) {
        int compact_index = 1;
        for (std::size_t rank = 0; rank < total_selected; ++rank) {
            if (rank_written[rank] == 0U) {
                continue;
            }
            const int orig_index = static_cast<int>(rank) + 1;
            if (orig_index != compact_index) {
                const fs::path src = output_dir / core::format_zero_padded(
                    kStrikingPrefix, orig_index, kIndexWidth, kJpgExtension);
                const fs::path dst = output_dir / core::format_zero_padded(
                    kStrikingPrefix, compact_index, kIndexWidth, kJpgExtension);
                std::error_code ec;
                fs::rename(src, dst, ec);
            }
            ++compact_index;
        }
    }

    nvdec.close();

    BOOST_LOG_TRIVIAL(info) << "  Selected " << written_count << " striking frames (from "
                            << total_evaluated << " evaluated frames)";

    if (written_count > 0) {
        const std::string dir_fp =
            FingerprintCache::compute_dir_fingerprint(output_dir, kStrikingPrefix);
        if (!dir_fp.empty()) {
            FingerprintCache::save(hash_file, config_prefix + dir_fp);
        }
    }

    return written_count > 0;
}

}  // namespace

StrikingFrameExtractor::StrikingFrameExtractor(StrikingDetectOptions options)
    : options_(std::move(options)) {}

StrikingFrameExtractor::StrikingFrameExtractor(std::optional<MosaicSpec> mosaic) noexcept
    : options_{mosaic, {}, {}} {}

bool StrikingFrameExtractor::run(const Ffmpeg& ff,
                                 const fs::path& video,
                                 const fs::path& video_out_dir) {
    if (!FrameScorer::is_gpu_available()) {
        BOOST_LOG_TRIVIAL(error)
            << "Error: StrikeMamba-XL requires an NVIDIA GPU (SM >= 8.0); CPU fallback is disabled.";
        return false;
    }

    const auto gpu_ctx =
        extract_detail::create_gpu_scoring_context(options_.model_path, options_.query);
    if (!gpu_ctx) {
        if (options_.model_path.empty()) {
            BOOST_LOG_TRIVIAL(error)
                << "Error: Failed to initialize StrikeMamba-XL GPU model context "
                   "(ensure strikemamba_model.dll is present beside extract.exe, or specify --model <path>).";
        } else {
            BOOST_LOG_TRIVIAL(error)
                << "Error: Failed to initialize StrikeMamba-XL GPU model context from: "
                << core::to_utf8(options_.model_path);
        }
        return false;
    }

    const fs::path detect_dir = video_out_dir / "detect";
    fs::create_directories(detect_dir);

    if (!detect_striking_frames(ff, video, detect_dir, options_, *gpu_ctx)) {
        BOOST_LOG_TRIVIAL(warning)
            << "Warning: Failed to detect striking frames from "
            << core::to_utf8(video.filename());
        return false;
    }

    if (options_.mosaic) {
        const fs::path mosaic_dir = video_out_dir / "mosaics";
        const MosaicBuilder builder;
        const MosaicSelectionMode mosaic_mode =
            extract_detail::is_ascii_whitespace_only(options_.query.prompt)
                ? MosaicSelectionMode::UniformSpread
                : MosaicSelectionMode::TopRanked;
        if (!builder.build(detect_dir,
                           mosaic_dir,
                           options_.mosaic->count,
                           options_.mosaic->start,
                           mosaic_mode)) {
            BOOST_LOG_TRIVIAL(warning)
                << "Warning: Failed to create mosaic from " << core::to_utf8(video.filename());
            return false;
        }
    }

    return true;
}
