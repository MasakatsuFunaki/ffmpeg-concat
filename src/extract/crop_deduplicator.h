#pragma once

// CropDeduplicator -- decides whether an image crop or semantic embedding is
// distinct from previously saved entries using normalized cross-correlation
// (for image crops) or unit-length cosine similarity (for 512-D embeddings).
// Thread-compatible: const methods are safe for concurrent reads when no
// mutating method (try_add / try_add_embedding / clear_cache) runs concurrently.

#include <cstddef>
#include <initializer_list>
#include <memory>
#include <span>

#include <opencv2/core.hpp>

class CropDeduplicator {
public:
    explicit CropDeduplicator(double threshold) noexcept;
    ~CropDeduplicator();

    CropDeduplicator(const CropDeduplicator&) = delete;
    CropDeduplicator& operator=(const CropDeduplicator&) = delete;
    CropDeduplicator(CropDeduplicator&&) noexcept;
    CropDeduplicator& operator=(CropDeduplicator&&) noexcept;

    // Adds crop's precomputed thumbnail to the internal cache if crop is valid
    // and visually distinct (< threshold) from every cached thumbnail.
    [[nodiscard]] bool try_add(const cv::Mat& crop);

    // Validates size() == 512 (kSemanticEmbedDim), all-finite values, and
    // non-zero L2 norm; normalizes to unit length and adds to the embedding
    // cache iff cosine dot product < threshold against all cached embeddings.
    [[nodiscard]] bool try_add_embedding(std::span<const float> unit_embedding);

    // Clears all cached thumbnails and embeddings without altering threshold.
    void clear_cache() noexcept;

    // True when crop is non-empty and visually distinct from every saved crop.
    [[nodiscard]] bool is_unique(const cv::Mat& crop,
                                 std::span<const cv::Mat> saved_crops) const;

    [[nodiscard]] bool is_unique(const cv::Mat& crop,
                                 std::initializer_list<cv::Mat> saved_crops) const {
        return is_unique(crop, std::span<const cv::Mat>{saved_crops.begin(), saved_crops.size()});
    }

    // Same visual distinctness check as try_add(), without mutating the cache.
    [[nodiscard]] bool is_unique_against_cached(const cv::Mat& crop) const;

    // Same embedding distinctness check as try_add_embedding(), without mutating
    // the cache.
    [[nodiscard]] bool is_embedding_unique_against_cached(
        std::span<const float> unit_embedding) const;

    [[nodiscard]] std::size_t cached_count() const noexcept;

private:
    struct Impl;

    double threshold_;
    std::unique_ptr<Impl> impl_;
};
