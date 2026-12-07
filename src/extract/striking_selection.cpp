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
constexpr double kFallbackMinGapSec = 2.0;
constexpr double kApexBurstCosineCeiling = 0.91;
constexpr double kUpperFrameZnccCeiling = 0.94;
constexpr double kMaxPeakJunkProb = 0.80;

constexpr std::size_t kMaxUnpromptedStrikingFrames = 100;
constexpr std::size_t kMaxPromptStrikingFrames = 32;
constexpr std::size_t kMaxDppPoolSize = 600;

constexpr double kUnpromptedHardCosineThreshold = 0.88;
constexpr double kPromptHardCosineThreshold = 0.91;

constexpr double kUnpromptedDppQualityTemperature = 3.0;
constexpr double kPromptDppQualityTemperature = 8.5;
constexpr double kDppPsdJitter = 1e-4;
constexpr double kMinDppResidual = 1e-12;
constexpr double kDuplicateTimestampEpsSec = 1e-3;
constexpr double kMinUnitNorm = 1e-12;
constexpr double kUnitNormTol = 1e-5;
constexpr double kMaxCandidateScore = 100.0;

constexpr std::size_t kDotUnrollWidth = 4;
static_assert(kSemanticEmbedDim % kDotUnrollWidth == 0);
static_assert(kUpperFrameSigDim % kDotUnrollWidth == 0);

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

template <std::size_t N>
[[nodiscard]] bool try_normalize_unit(const std::array<float, N>& src,
                                      std::array<float, N>& out) noexcept {
    double sum_sq = 0.0;
    for (const float v : src) {
        if (!std::isfinite(v)) {
            out.fill(0.0f);
            return false;
        }
        const double dv = static_cast<double>(v);
        sum_sq += dv * dv;
    }

    const double norm = std::sqrt(sum_sq);
    if (!std::isfinite(norm) || norm <= kMinUnitNorm) {
        out.fill(0.0f);
        return false;
    }
    if (std::abs(norm - 1.0) <= kUnitNormTol) {
        out = src;
        return true;
    }

    const double inv_norm = 1.0 / norm;
    for (std::size_t i = 0; i < N; ++i) {
        out[i] = static_cast<float>(static_cast<double>(src[i]) * inv_norm);
    }
    return true;
}

[[nodiscard]] bool sanitize_candidate(const ScoredCandidate& cand,
                                      ScoredCandidate& out) noexcept {
    if (!cand.valid || !std::isfinite(cand.timestamp) || !std::isfinite(cand.score)) {
        return false;
    }
    out = cand;
    out.score = std::clamp(cand.score, 0.0, kMaxCandidateScore);
    if (!try_normalize_unit(cand.embedding, out.embedding)) {
        out.embedding[0] = 1.0f;
    }
    if (cand.has_upper_zncc) {
        out.has_upper_zncc = try_normalize_unit(cand.upper_zncc, out.upper_zncc);
    } else {
        out.upper_zncc.fill(0.0f);
        out.has_upper_zncc = false;
    }
    return true;
}

template <std::size_t N>
[[nodiscard]] double dot_unit(const std::array<float, N>& a,
                              const std::array<float, N>& b) noexcept {
    static_assert(N > 0 && (N % kDotUnrollWidth) == 0);
    double acc0 = 0.0;
    double acc1 = 0.0;
    double acc2 = 0.0;
    double acc3 = 0.0;

    for (std::size_t i = 0; i < N; i += kDotUnrollWidth) {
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

[[nodiscard]] bool is_pass1_scene_duplicate(const ScoredCandidate& a,
                                            const ScoredCandidate& b,
                                            double cosine_ceiling) noexcept {
    if (dot_unit(a.embedding, b.embedding) >= cosine_ceiling) {
        return true;
    }
    return a.has_upper_zncc && b.has_upper_zncc &&
           dot_unit(a.upper_zncc, b.upper_zncc) >= kUpperFrameZnccCeiling;
}

[[nodiscard]] bool is_pass2_temporal_duplicate(const ScoredCandidate& a,
                                               const ScoredCandidate& b) noexcept {
    return std::abs(a.timestamp - b.timestamp) < kFallbackMinGapSec;
}

}  // namespace

std::vector<double> select_apex_burst_centers(std::span<const ScoredCandidate> coarse) {
    std::vector<ScoredCandidate> valid_peaks;
    valid_peaks.reserve(coarse.size());
    for (const auto& cand : coarse) {
        if (!std::isfinite(cand.junk_prob) || cand.junk_prob >= kMaxPeakJunkProb) {
            continue;
        }
        ScoredCandidate norm_cand;
        if (sanitize_candidate(cand, norm_cand)) {
            valid_peaks.push_back(norm_cand);
        }
    }
    if (valid_peaks.empty()) {
        return {};
    }

    std::ranges::sort(valid_peaks, score_desc_timestamp_asc);

    std::vector<std::size_t> selected_indices;
    selected_indices.reserve(std::min(valid_peaks.size(), kMaxApexBursts));
    std::vector<std::uint8_t> chosen(valid_peaks.size(), 0U);

    // Pass 1: distinct visual scenes (|dt| >= 0.45s, semantic cosine < 0.91, upper-2/3 ZNCC < 0.94).
    for (std::size_t i = 0; i < valid_peaks.size(); ++i) {
        if (selected_indices.size() >= kMaxApexBursts) {
            break;
        }
        const auto& cand = valid_peaks[i];
        const bool suppressed = std::ranges::any_of(
            selected_indices, [&valid_peaks, &cand](std::size_t sel_idx) noexcept {
                const auto& existing = valid_peaks[sel_idx];
                return std::abs(existing.timestamp - cand.timestamp) < kApexSuppressionRadiusSec ||
                       is_pass1_scene_duplicate(cand, existing, kApexBurstCosineCeiling);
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
            const auto& cand = valid_peaks[i];
            const bool too_close = std::ranges::any_of(
                selected_indices, [&valid_peaks, &cand](std::size_t sel_idx) noexcept {
                    return is_pass2_temporal_duplicate(cand, valid_peaks[sel_idx]);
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
        ScoredCandidate norm_cand;
        if (sanitize_candidate(cand, norm_cand)) {
            sanitized.push_back(norm_cand);
        }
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
    // Pass 1 admits distinct visual scenes (semantic cosine < hard_cosine_ceiling and
    // upper-2/3 luma ZNCC < 0.94) so static CG / dialogue-box holds cannot starve
    // lower-ranked scenes out of the 600-slot DPP pool.
    // Pass 2 backfills remaining slots with temporally spaced fallback candidates
    // (|dt| >= 2.0s) that can be selected only after all Pass-1 peaks are exhausted.
    std::vector<ScoredCandidate> pass1_accepted;
    pass1_accepted.reserve(std::min(dedup_ts.size(), kMaxDppPoolSize));
    std::vector<PoolCandidate> dpp_pool;
    dpp_pool.reserve(std::min(dedup_ts.size(), kMaxDppPoolSize));
    std::vector<std::uint8_t> in_pool(dedup_ts.size(), 0U);

    for (std::size_t i = 0; i < dedup_ts.size(); ++i) {
        if (dpp_pool.size() >= kMaxDppPoolSize) {
            break;
        }
        const auto& cand = dedup_ts[i];
        const bool dup_in_pass1 = std::ranges::any_of(
            pass1_accepted, [&cand, &cfg](const ScoredCandidate& existing) noexcept {
                return is_pass1_scene_duplicate(cand, existing, cfg.hard_cosine_ceiling);
            });
        if (!dup_in_pass1) {
            pass1_accepted.push_back(cand);
            dpp_pool.push_back(PoolCandidate{cand, true});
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
            const auto& cand = dedup_ts[i];
            const bool dup_in_pass2 = std::ranges::any_of(
                all_accepted, [&cand](const ScoredCandidate& existing) noexcept {
                    return is_pass2_temporal_duplicate(cand, existing);
                });
            if (!dup_in_pass2) {
                all_accepted.push_back(cand);
                dpp_pool.push_back(PoolCandidate{cand, false});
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

    std::vector<PoolCandidate> selected;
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
        const PoolCandidate& picked = dpp_pool[best_idx];
        const bool conflicts_with_selected = std::ranges::any_of(
            selected, [&picked, &cfg](const PoolCandidate& sel) noexcept {
                return picked.from_pass1
                           ? is_pass1_scene_duplicate(picked.cand, sel.cand, cfg.hard_cosine_ceiling)
                           : is_pass2_temporal_duplicate(picked.cand, sel.cand);
            });
        if (conflicts_with_selected) {
            sim_diag_sq[best_idx] = 0.0;
            continue;
        }

        selected.push_back(picked);
        if (selected.size() >= k_cap) {
            break;
        }

        const double delta = std::sqrt(sim_diag_sq[best_idx]);
        const std::size_t col = rank++;

        for (std::size_t i = 0; i < m; ++i) {
            if (eliminated[i] != 0U) {
                continue;
            }

            const bool reject_i =
                dpp_pool[i].from_pass1
                    ? is_pass1_scene_duplicate(
                          dpp_pool[i].cand, picked.cand, cfg.hard_cosine_ceiling)
                    : is_pass2_temporal_duplicate(dpp_pool[i].cand, picked.cand);
            if (reject_i) {
                eliminated[i] = 1U;
                sim_diag_sq[i] = 0.0;
                continue;
            }

            const double cos_sim = dot_unit(dpp_pool[i].cand.embedding, picked.cand.embedding);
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
        std::ranges::sort(selected, [](const PoolCandidate& a, const PoolCandidate& b) noexcept {
            if (a.from_pass1 != b.from_pass1) {
                return a.from_pass1 > b.from_pass1;
            }
            return score_desc_timestamp_asc(a.cand, b.cand);
        });
    } else {
        std::ranges::sort(selected, [](const PoolCandidate& a, const PoolCandidate& b) noexcept {
            return a.cand.timestamp < b.cand.timestamp;
        });
    }

    std::vector<double> out_timestamps;
    out_timestamps.reserve(selected.size());
    for (const auto& item : selected) {
        out_timestamps.push_back(item.cand.timestamp);
    }
    return out_timestamps;
}

}  // namespace extract_detail
