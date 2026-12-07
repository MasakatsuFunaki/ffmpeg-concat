#include "extract/striking_selection.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <ranges>
#include <span>
#include <vector>

namespace extract_detail {

namespace {

constexpr std::size_t kMaxApexBursts = 24;
constexpr double kApexSuppressionRadiusSec = 0.45;
constexpr double kApexFallbackRadiusSec = 2.0;
constexpr double kApexBurstCosineCeiling = 0.94;
constexpr double kMaxPeakJunkProb = 0.80;

constexpr std::size_t kMaxUnpromptedStrikingFrames = 100;
constexpr std::size_t kMaxPromptStrikingFrames = 32;
constexpr std::size_t kMaxDppPoolSize = 600;

constexpr double kUnpromptedHardCosineThreshold = 0.88;
constexpr double kPromptHardCosineThreshold = 0.94;
constexpr double kPoolFallbackCosineCeiling = 0.995;

constexpr double kUnpromptedDppQualityTemperature = 3.0;
constexpr double kPromptDppQualityTemperature = 10.0;
constexpr double kDppPsdJitter = 1e-4;
constexpr double kMinDppResidual = 1e-12;
constexpr double kDuplicateTimestampEpsSec = 1e-3;
constexpr double kMinUnitNorm = 1e-12;
constexpr double kUnitNormTol = 1e-5;
constexpr double kMaxCandidateScore = 100.0;

constexpr std::size_t kDotUnrollWidth = 4;
static_assert(kSemanticEmbedDim % kDotUnrollWidth == 0);

struct PoolCandidate {
    ScoredCandidate cand;
    bool from_pass1 = false;
};

struct DppModeConfig {
    std::size_t max_select = kMaxUnpromptedStrikingFrames;
    double hard_cosine_ceiling = kUnpromptedHardCosineThreshold;
    double quality_temperature = kUnpromptedDppQualityTemperature;
    bool order_by_score_desc = false;
};

[[nodiscard]] constexpr DppModeConfig mode_config(bool prompt_active) noexcept {
    if (prompt_active) {
        return DppModeConfig{
            .max_select = kMaxPromptStrikingFrames,
            .hard_cosine_ceiling = kPromptHardCosineThreshold,
            .quality_temperature = kPromptDppQualityTemperature,
            .order_by_score_desc = true,
        };
    }
    return DppModeConfig{};
}

[[nodiscard]] std::array<float, kSemanticEmbedDim> normalize_unit_512(
    const std::array<float, kSemanticEmbedDim>& src) noexcept {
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
    std::array<float, kSemanticEmbedDim> out{};
    if (!all_finite || !std::isfinite(norm) || norm <= kMinUnitNorm) {
        out[0] = 1.0f;
        return out;
    }
    if (std::abs(norm - 1.0) <= kUnitNormTol) {
        return src;
    }

    const double inv_norm = 1.0 / norm;
    for (std::size_t i = 0; i < kSemanticEmbedDim; ++i) {
        out[i] = static_cast<float>(static_cast<double>(src[i]) * inv_norm);
    }
    return out;
}

[[nodiscard]] double dot_512(const std::array<float, kSemanticEmbedDim>& a,
                             const std::array<float, kSemanticEmbedDim>& b) noexcept {
    double acc0 = 0.0;
    double acc1 = 0.0;
    double acc2 = 0.0;
    double acc3 = 0.0;

    for (std::size_t i = 0; i < kSemanticEmbedDim; i += kDotUnrollWidth) {
        acc0 += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        acc1 += static_cast<double>(a[i + 1]) * static_cast<double>(b[i + 1]);
        acc2 += static_cast<double>(a[i + 2]) * static_cast<double>(b[i + 2]);
        acc3 += static_cast<double>(a[i + 3]) * static_cast<double>(b[i + 3]);
    }
    return std::clamp((acc0 + acc1) + (acc2 + acc3), -1.0, 1.0);
}

[[nodiscard]] constexpr bool score_desc_timestamp_asc(const ScoredCandidate& a,
                                                      const ScoredCandidate& b) noexcept {
    if (a.score != b.score) {
        return a.score > b.score;
    }
    return a.timestamp < b.timestamp;
}

[[nodiscard]] bool exceeds_cosine_against_pool(
    const std::array<float, kSemanticEmbedDim>& embedding,
    std::span<const ScoredCandidate> pool,
    double cosine_ceiling) noexcept {
    return std::ranges::any_of(pool, [&embedding, cosine_ceiling](const ScoredCandidate& existing) noexcept {
        return dot_512(embedding, existing.embedding) >= cosine_ceiling;
    });
}

}  // namespace

std::vector<double> select_apex_burst_centers(std::span<const ScoredCandidate> coarse) {
    std::vector<ScoredCandidate> valid_peaks;
    valid_peaks.reserve(coarse.size());
    for (const auto& cand : coarse) {
        if (!cand.valid || !std::isfinite(cand.timestamp) || !std::isfinite(cand.score) ||
            !std::isfinite(cand.junk_prob) || cand.junk_prob >= kMaxPeakJunkProb) {
            continue;
        }
        ScoredCandidate norm_cand = cand;
        norm_cand.score = std::clamp(cand.score, 0.0, kMaxCandidateScore);
        norm_cand.embedding = normalize_unit_512(cand.embedding);
        valid_peaks.push_back(norm_cand);
    }
    if (valid_peaks.empty()) {
        return {};
    }

    std::ranges::sort(valid_peaks, score_desc_timestamp_asc);

    std::vector<std::size_t> selected_indices;
    selected_indices.reserve(std::min(valid_peaks.size(), kMaxApexBursts));
    std::vector<std::uint8_t> chosen(valid_peaks.size(), 0U);

    // Pass 1: distinct visual scenes (|dt| >= 0.45s and cosine < 0.94).
    for (std::size_t i = 0; i < valid_peaks.size(); ++i) {
        if (selected_indices.size() >= kMaxApexBursts) {
            break;
        }
        const auto& cand = valid_peaks[i];
        const bool suppressed = std::ranges::any_of(
            selected_indices, [&valid_peaks, &cand](std::size_t sel_idx) noexcept {
                const auto& existing = valid_peaks[sel_idx];
                return std::abs(existing.timestamp - cand.timestamp) < kApexSuppressionRadiusSec ||
                       dot_512(cand.embedding, existing.embedding) >= kApexBurstCosineCeiling;
            });
        if (!suppressed) {
            selected_indices.push_back(i);
            chosen[i] = 1U;
        }
    }

    // Pass 2: backfill remaining < 24 slots with wider temporal spacing (|dt| >= 2.0s).
    if (selected_indices.size() < kMaxApexBursts) {
        for (std::size_t i = 0; i < valid_peaks.size(); ++i) {
            if (selected_indices.size() >= kMaxApexBursts) {
                break;
            }
            if (chosen[i] != 0U) {
                continue;
            }
            const double ts = valid_peaks[i].timestamp;
            const bool too_close = std::ranges::any_of(
                selected_indices, [&valid_peaks, ts](std::size_t sel_idx) noexcept {
                    return std::abs(valid_peaks[sel_idx].timestamp - ts) < kApexFallbackRadiusSec;
                });
            if (!too_close) {
                selected_indices.push_back(i);
                chosen[i] = 1U;
            }
        }
    }

    std::vector<double> centers;
    centers.reserve(selected_indices.size());
    for (const std::size_t sel_idx : selected_indices) {
        centers.push_back(valid_peaks[sel_idx].timestamp);
    }
    std::ranges::sort(centers);
    return centers;
}

std::vector<double> select_striking_frames(std::span<const ScoredCandidate> candidates,
                                           bool prompt_active) {
    if (candidates.empty()) {
        return {};
    }

    const DppModeConfig cfg = mode_config(prompt_active);
    if (cfg.max_select == 0) {
        return {};
    }

    std::vector<ScoredCandidate> sanitized;
    sanitized.reserve(candidates.size());
    for (const auto& cand : candidates) {
        if (!cand.valid || !std::isfinite(cand.timestamp) || !std::isfinite(cand.score)) {
            continue;
        }
        ScoredCandidate norm_cand = cand;
        norm_cand.score = std::clamp(cand.score, 0.0, kMaxCandidateScore);
        norm_cand.embedding = normalize_unit_512(cand.embedding);
        sanitized.push_back(norm_cand);
    }
    if (sanitized.empty()) {
        return {};
    }

    // Merge duplicate timestamps from overlapping coarse + micro-burst scans,
    // retaining the highest-scoring evaluation within each 1ms window.
    std::ranges::sort(sanitized, [](const ScoredCandidate& a, const ScoredCandidate& b) noexcept {
        if (a.timestamp != b.timestamp) {
            return a.timestamp < b.timestamp;
        }
        return a.score > b.score;
    });

    std::vector<ScoredCandidate> dedup_ts;
    dedup_ts.reserve(sanitized.size());
    for (const auto& cand : sanitized) {
        if (!dedup_ts.empty() &&
            std::abs(cand.timestamp - dedup_ts.back().timestamp) < kDuplicateTimestampEpsSec) {
            if (cand.score > dedup_ts.back().score) {
                dedup_ts.back() = cand;
            }
            continue;
        }
        dedup_ts.push_back(cand);
    }

    std::ranges::sort(dedup_ts, score_desc_timestamp_asc);

    // Two-pass pre-deduplicated DPP pool construction (<= 600):
    // Pass 1 admits distinct scene peaks (< hard_cosine_ceiling) so static CG holds
    // cannot starve lower-ranked scenes out of the 600-slot DPP pool.
    // Pass 2 backfills remaining slots (< 0.995) as fallback candidates only after
    // eligible Pass-1 peaks are exhausted, preventing noisy static holds from
    // preempting their higher-scoring Pass-1 apex via orthogonal jitter.
    std::vector<ScoredCandidate> pass1_accepted;
    pass1_accepted.reserve(std::min(dedup_ts.size(), kMaxDppPoolSize));
    std::vector<PoolCandidate> dpp_pool;
    dpp_pool.reserve(std::min(dedup_ts.size(), kMaxDppPoolSize));
    std::vector<std::uint8_t> in_pool(dedup_ts.size(), 0U);

    for (std::size_t i = 0; i < dedup_ts.size(); ++i) {
        if (dpp_pool.size() >= kMaxDppPoolSize) {
            break;
        }
        if (!exceeds_cosine_against_pool(
                dedup_ts[i].embedding, pass1_accepted, cfg.hard_cosine_ceiling)) {
            pass1_accepted.push_back(dedup_ts[i]);
            dpp_pool.push_back(PoolCandidate{dedup_ts[i], true});
            in_pool[i] = 1U;
        }
    }

    if (dpp_pool.size() < kMaxDppPoolSize) {
        std::vector<ScoredCandidate> all_accepted = std::move(pass1_accepted);
        all_accepted.reserve(std::min(dedup_ts.size(), kMaxDppPoolSize));
        for (std::size_t i = 0; i < dedup_ts.size(); ++i) {
            if (dpp_pool.size() >= kMaxDppPoolSize) {
                break;
            }
            if (in_pool[i] != 0U) {
                continue;
            }
            if (!exceeds_cosine_against_pool(
                    dedup_ts[i].embedding, all_accepted, kPoolFallbackCosineCeiling)) {
                all_accepted.push_back(dedup_ts[i]);
                dpp_pool.push_back(PoolCandidate{dedup_ts[i], false});
                in_pool[i] = 1U;
            }
        }
    }

    std::ranges::sort(dpp_pool, [](const PoolCandidate& a, const PoolCandidate& b) noexcept {
        return score_desc_timestamp_asc(a.cand, b.cand);
    });

    const std::size_t m = dpp_pool.size();
    const std::size_t k_cap = std::min(m, cfg.max_select);
    if (k_cap == 0) {
        return {};
    }

    // Factor L = diag(q) * S * diag(q) with S_ii = 1 so Cholesky residuals
    // sim_diag_sq[i] stay scale-free in [0, 1] across any temperature T.
    std::vector<double> quality_sq(m, 0.0);
    std::vector<double> sim_diag_sq(m, 1.0);
    for (std::size_t i = 0; i < m; ++i) {
        const double norm_score =
            std::clamp(dpp_pool[i].cand.score / kMaxCandidateScore, 0.0, 1.0);
        quality_sq[i] = std::exp(2.0 * cfg.quality_temperature * norm_score);
    }

    std::vector<std::uint8_t> eliminated(m, 0U);
    std::vector<double> sim_chol(m * k_cap, 0.0);

    std::vector<ScoredCandidate> selected;
    selected.reserve(k_cap);
    std::size_t rank = 0;

    while (selected.size() < k_cap) {
        std::size_t best_idx = m;
        double best_gain = -1.0;

        for (const bool want_pass1 : {true, false}) {
            for (std::size_t i = 0; i < m; ++i) {
                if (dpp_pool[i].from_pass1 != want_pass1 || eliminated[i] != 0U ||
                    sim_diag_sq[i] <= kMinDppResidual) {
                    continue;
                }
                const double gain = quality_sq[i] * sim_diag_sq[i];
                if (gain > best_gain) {
                    best_gain = gain;
                    best_idx = i;
                }
            }
            if (best_idx != m) {
                break;
            }
        }

        if (best_idx == m || sim_diag_sq[best_idx] <= kMinDppResidual) {
            break;
        }

        eliminated[best_idx] = 1U;
        if (exceeds_cosine_against_pool(
                dpp_pool[best_idx].cand.embedding, selected, cfg.hard_cosine_ceiling)) {
            sim_diag_sq[best_idx] = 0.0;
            continue;
        }

        selected.push_back(dpp_pool[best_idx].cand);
        if (selected.size() >= k_cap) {
            break;
        }

        const double delta = std::sqrt(sim_diag_sq[best_idx]);
        const std::size_t col = rank++;

        for (std::size_t i = 0; i < m; ++i) {
            if (eliminated[i] != 0U) {
                continue;
            }

            const double cos_sim =
                dot_512(dpp_pool[i].cand.embedding, dpp_pool[best_idx].cand.embedding);
            if (cos_sim >= cfg.hard_cosine_ceiling) {
                eliminated[i] = 1U;
                sim_diag_sq[i] = 0.0;
                continue;
            }

            const double psd_sim = (1.0 - kDppPsdJitter) * (0.5 * (1.0 + cos_sim));
            double proj = 0.0;
            const double* row_i = &sim_chol[i * k_cap];
            const double* row_best = &sim_chol[best_idx * k_cap];
            for (std::size_t t = 0; t < col; ++t) {
                proj += row_i[t] * row_best[t];
            }

            const double e_i = (psd_sim - proj) / delta;
            sim_chol[i * k_cap + col] = e_i;
            sim_diag_sq[i] = std::max(0.0, sim_diag_sq[i] - e_i * e_i);
        }
    }

    if (cfg.order_by_score_desc) {
        std::ranges::sort(selected, score_desc_timestamp_asc);
    } else {
        std::ranges::sort(selected, [](const ScoredCandidate& a, const ScoredCandidate& b) noexcept {
            return a.timestamp < b.timestamp;
        });
    }

    std::vector<double> out_timestamps;
    out_timestamps.reserve(selected.size());
    for (const auto& cand : selected) {
        out_timestamps.push_back(cand.timestamp);
    }
    return out_timestamps;
}

}  // namespace extract_detail
