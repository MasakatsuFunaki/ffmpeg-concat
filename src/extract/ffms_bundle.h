#pragma once

// Internal FFMS v2 (StrikeMamba-XL) checked container parser, streaming zlib
// decompressor, and greedy longest-prefix WordPiece tokenizer.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace extract_detail {

inline constexpr std::uint32_t kFfmsV2Version = 2U;
inline constexpr std::uint32_t kFfmsSemanticDim = 512U;
inline constexpr std::uint32_t kFfmsHeadDim = 64U;

inline constexpr std::int32_t kPadTokenId = 0;
inline constexpr std::int32_t kUnkTokenId = 1;
inline constexpr std::int32_t kBosTokenId = 2;
inline constexpr std::int32_t kEosTokenId = 3;

struct TransparentStringHash {
    using is_transparent = void;

    [[nodiscard]] std::size_t operator()(std::string_view sv) const noexcept {
        return std::hash<std::string_view>{}(sv);
    }
};

using VocabMap =
    std::unordered_map<std::string, std::int32_t, TransparentStringHash, std::equal_to<>>;

struct FfmsV2Config {
    std::uint32_t d_model = 0;
    std::uint32_t embed_dim = 0;
    std::uint32_t n_heads = 0;
    std::uint32_t d_ff = 0;
    std::uint32_t n_vis_layers = 0;
    std::uint32_t n_txt_layers = 0;
    std::uint32_t n_mamba_layers = 0;
    std::uint32_t vocab_size = 0;
    std::uint32_t max_seq_len = 0;
};

struct ParsedFfmsBundle {
    FfmsV2Config config{};
    std::string model_id;  // 64-char lowercase hex SHA-256 of full stored bundle bytes.
    VocabMap vocab;
    std::size_t max_vocab_token_bytes = 0;

    // Unpacked little-endian IEEE-754 float16 weights in canonical StrikeMamba-XL order.
    std::vector<std::uint16_t> fp16_weights;

    // Tokenizes non-whitespace text into [BOS] + ids[:max_seq_len-2] + [EOS]
    // padded with 0 ([PAD]) to config.max_seq_len.
    [[nodiscard]] std::vector<std::int32_t> tokenize(std::string_view text) const;
};

[[nodiscard]] std::uint64_t compute_canonical_fp16_elements(const FfmsV2Config& cfg) noexcept;

[[nodiscard]] bool is_ascii_whitespace_only(std::string_view text) noexcept;

// Validates the 80-byte FFMS v2 header, 16-byte SHA-256 payload prefix,
// optional zlib stream (flags == 1), strict UTF-8 vocabulary lines, and exact
// canonical FP16 tensor byte length. Returns nullptr on any failure.
[[nodiscard]] std::unique_ptr<ParsedFfmsBundle> parse_ffms_v2_bundle(
    std::span<const std::byte> bundle_bytes);

}  // namespace extract_detail
