#include "extract/ffms_bundle.h"

#include "core/scoped_handle.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <openssl/evp.h>
#include <zlib.h>

namespace extract_detail {

namespace {

using EvpMdCtxPtr = core::UniqueHandle<EVP_MD_CTX, EVP_MD_CTX_free>;

constexpr std::size_t kHeaderBytes = 80;
constexpr std::size_t kCompressedPrefixBytes = 8;  // uint64 uncompressed_size at [80..87]
constexpr std::uint32_t kMinDModel = 64U;
constexpr std::uint32_t kMaxDModel = 1024U;
constexpr std::uint32_t kDModelAlign = 16U;
constexpr std::uint32_t kMinDFf = 64U;
constexpr std::uint32_t kMaxDFf = 8192U;
constexpr std::uint32_t kDFfAlign = 16U;
constexpr std::uint32_t kMinLayers = 1U;
constexpr std::uint32_t kMaxTransformerLayers = 32U;
constexpr std::uint32_t kMaxMambaLayers = 16U;
constexpr std::uint32_t kMinVocabSize = 4U;
constexpr std::uint32_t kMaxVocabSize = 65536U;
constexpr std::uint32_t kMinMaxSeqLen = 8U;
constexpr std::uint32_t kMaxMaxSeqLen = 256U;
constexpr std::uint32_t kMaxVocabBlobBytes = 64U * 1024U * 1024U;
constexpr std::uint64_t kMaxUncompressedPayloadBytes = 512ULL * 1024ULL * 1024ULL;
constexpr std::uint32_t kFlagUncompressed = 0U;
constexpr std::uint32_t kFlagZlib = 1U;
constexpr std::size_t kPayloadChecksumPrefixBytes = 16;
constexpr std::size_t kSha256Bytes = 32;
constexpr std::size_t kZlibChunkMax = 64U * 1024U * 1024U;
constexpr std::string_view kHexDigits = "0123456789abcdef";

[[nodiscard]] constexpr std::uint16_t read_le_u16(std::span<const std::byte> buf,
                                                  std::size_t offset) noexcept {
    return static_cast<std::uint16_t>(
        static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(buf[offset])) |
        static_cast<std::uint16_t>(
            static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(buf[offset + 1])) << 8U));
}

[[nodiscard]] constexpr std::uint32_t read_le_u32(std::span<const std::byte> buf,
                                                  std::size_t offset) noexcept {
    return static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(buf[offset])) |
           (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(buf[offset + 1])) << 8U) |
           (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(buf[offset + 2])) << 16U) |
           (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(buf[offset + 3])) << 24U);
}

[[nodiscard]] constexpr std::uint64_t read_le_u64(std::span<const std::byte> buf,
                                                  std::size_t offset) noexcept {
    return static_cast<std::uint64_t>(read_le_u32(buf, offset)) |
           (static_cast<std::uint64_t>(read_le_u32(buf, offset + 4U)) << 32U);
}

[[nodiscard]] constexpr bool is_ascii_space(unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}

[[nodiscard]] constexpr bool is_ascii_punct(unsigned char c) noexcept {
    return (c >= 0x21U && c <= 0x2FU) ||
           (c >= 0x3AU && c <= 0x40U) ||
           (c >= 0x5BU && c <= 0x60U) ||
           (c >= 0x7BU && c <= 0x7EU);
}

[[nodiscard]] constexpr char to_ascii_lower(char ch) noexcept {
    const auto u = static_cast<unsigned char>(ch);
    if (u >= 'A' && u <= 'Z') {
        return static_cast<char>(u + ('a' - 'A'));
    }
    return ch;
}

[[nodiscard]] std::optional<std::array<std::uint8_t, kSha256Bytes>> sha256_digest(
    std::span<const std::byte> data) noexcept {
    EvpMdCtxPtr ctx{EVP_MD_CTX_new()};
    if (!ctx) {
        return std::nullopt;
    }
    if (EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1) {
        return std::nullopt;
    }
    if (!data.empty() && EVP_DigestUpdate(ctx.get(), data.data(), data.size()) != 1) {
        return std::nullopt;
    }

    std::array<unsigned char, EVP_MAX_MD_SIZE> raw_hash{};
    unsigned int hash_len = 0;
    if (EVP_DigestFinal_ex(ctx.get(), raw_hash.data(), &hash_len) != 1 ||
        hash_len != kSha256Bytes) {
        return std::nullopt;
    }

    std::array<std::uint8_t, kSha256Bytes> out{};
    std::copy_n(raw_hash.data(), kSha256Bytes, out.data());
    return out;
}

[[nodiscard]] std::string digest_to_hex(
    const std::array<std::uint8_t, kSha256Bytes>& digest) {
    std::string hex;
    hex.reserve(kSha256Bytes * 2U);
    for (const std::uint8_t byte : digest) {
        hex.push_back(kHexDigits[(byte >> 4U) & 0x0FU]);
        hex.push_back(kHexDigits[byte & 0x0FU]);
    }
    return hex;
}

[[nodiscard]] bool is_valid_utf8_no_nul(std::string_view sv) noexcept {
    const std::size_t n = sv.size();
    std::size_t i = 0;
    while (i < n) {
        const auto b0 = static_cast<std::uint8_t>(sv[i]);
        if (b0 == 0x00U) {
            return false;
        }
        if (b0 <= 0x7FU) {
            ++i;
            continue;
        }
        if (b0 >= 0xC2U && b0 <= 0xDFU) {
            if (i + 1 >= n) {
                return false;
            }
            const auto b1 = static_cast<std::uint8_t>(sv[i + 1]);
            if ((b1 & 0xC0U) != 0x80U) {
                return false;
            }
            i += 2;
            continue;
        }
        if (b0 >= 0xE0U && b0 <= 0xEFU) {
            if (i + 2 >= n) {
                return false;
            }
            const auto b1 = static_cast<std::uint8_t>(sv[i + 1]);
            const auto b2 = static_cast<std::uint8_t>(sv[i + 2]);
            if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U) {
                return false;
            }
            if (b0 == 0xE0U && b1 < 0xA0U) {
                return false;
            }
            if (b0 == 0xEDU && b1 >= 0xA0U) {
                return false;
            }
            i += 3;
            continue;
        }
        if (b0 >= 0xF0U && b0 <= 0xF4U) {
            if (i + 3 >= n) {
                return false;
            }
            const auto b1 = static_cast<std::uint8_t>(sv[i + 1]);
            const auto b2 = static_cast<std::uint8_t>(sv[i + 2]);
            const auto b3 = static_cast<std::uint8_t>(sv[i + 3]);
            if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U || (b3 & 0xC0U) != 0x80U) {
                return false;
            }
            if (b0 == 0xF0U && b1 < 0x90U) {
                return false;
            }
            if (b0 == 0xF4U && b1 > 0x8FU) {
                return false;
            }
            i += 4;
            continue;
        }
        return false;
    }
    return true;
}

[[nodiscard]] bool decompress_zlib_exact(std::span<const std::byte> compressed,
                                         std::size_t expected_size,
                                         std::vector<std::byte>& out) {
    if (compressed.empty() || expected_size == 0) {
        return false;
    }

    z_stream zs{};
    if (inflateInit(&zs) != Z_OK) {
        return false;
    }
    const auto cleanup = core::make_scope_guard([&zs]() noexcept {
        (void)inflateEnd(&zs);
    });

    out.resize(expected_size);
    std::size_t in_offset = 0;
    std::size_t out_offset = 0;

    int status = Z_OK;
    while (status != Z_STREAM_END) {
        if (zs.avail_in == 0) {
            if (in_offset >= compressed.size()) {
                return false;  // Truncated stream before Z_STREAM_END.
            }
            const std::size_t in_chunk = std::min(kZlibChunkMax, compressed.size() - in_offset);
            zs.next_in = const_cast<Bytef*>(
                reinterpret_cast<const Bytef*>(compressed.data() + in_offset));
            zs.avail_in = static_cast<uInt>(in_chunk);
            in_offset += in_chunk;
        }

        const std::size_t remaining_out = expected_size - out_offset;
        const std::size_t out_chunk = std::min(kZlibChunkMax, remaining_out);
        zs.next_out = reinterpret_cast<Bytef*>(out.data() + out_offset);
        zs.avail_out = static_cast<uInt>(out_chunk);

        status = inflate(&zs, Z_NO_FLUSH);
        const std::size_t produced = out_chunk - static_cast<std::size_t>(zs.avail_out);
        out_offset += produced;

        if (status == Z_STREAM_END) {
            break;
        }
        if (status != Z_OK) {
            return false;
        }
        if (produced == 0 && zs.avail_out == 0 && out_offset == expected_size) {
            Bytef extra_byte = 0;
            zs.next_out = &extra_byte;
            zs.avail_out = 1U;
            status = inflate(&zs, Z_NO_FLUSH);
            if (status != Z_STREAM_END || zs.avail_out != 1U) {
                return false;
            }
            break;
        }
    }

    if (out_offset != expected_size || zs.avail_in != 0U || in_offset != compressed.size()) {
        return false;
    }
    return true;
}

[[nodiscard]] bool parse_vocab_lines(std::string_view vocab_sv,
                                     std::uint32_t expected_vocab_size,
                                     VocabMap& out_vocab,
                                     std::size_t& out_max_token_bytes) {
    if (!is_valid_utf8_no_nul(vocab_sv)) {
        return false;
    }

    out_vocab.clear();
    out_vocab.reserve(static_cast<std::size_t>(expected_vocab_size));
    out_max_token_bytes = 0;

    std::uint32_t token_index = 0U;
    std::size_t line_start = 0;
    for (;;) {
        const std::size_t nl = vocab_sv.find('\n', line_start);
        const std::size_t line_end = (nl == std::string_view::npos) ? vocab_sv.size() : nl;
        if (line_end <= line_start) {
            return false;
        }

        const std::string_view tok = vocab_sv.substr(line_start, line_end - line_start);
        const auto id = static_cast<std::int32_t>(token_index);
        if (id == kPadTokenId && tok != "[PAD]") {
            return false;
        }
        if (id == kUnkTokenId && tok != "[UNK]") {
            return false;
        }
        if (id == kBosTokenId && tok != "[BOS]") {
            return false;
        }
        if (id == kEosTokenId && tok != "[EOS]") {
            return false;
        }
        if (token_index >= expected_vocab_size) {
            return false;
        }

        out_max_token_bytes = std::max(out_max_token_bytes, tok.size());
        out_vocab.try_emplace(std::string(tok), id);
        ++token_index;

        if (nl == std::string_view::npos) {
            break;
        }
        line_start = nl + 1;
    }

    return token_index == expected_vocab_size;
}

void unpack_le_u16_span(std::span<const std::byte> src,
                        std::size_t elem_count,
                        std::vector<std::uint16_t>& dst) {
    dst.resize(elem_count);
    for (std::size_t i = 0; i < elem_count; ++i) {
        dst[i] = read_le_u16(src, i * 2U);
    }
}

}  // namespace

std::uint64_t compute_canonical_fp16_elements(const FfmsV2Config& cfg) noexcept {
    const auto d = static_cast<std::uint64_t>(cfg.d_model);
    const auto dff = static_cast<std::uint64_t>(cfg.d_ff);
    const auto lv = static_cast<std::uint64_t>(cfg.n_vis_layers);
    const auto lt = static_cast<std::uint64_t>(cfg.n_txt_layers);
    const auto lm = static_cast<std::uint64_t>(cfg.n_mamba_layers);
    const auto vocab = static_cast<std::uint64_t>(cfg.vocab_size);
    const auto seq = static_cast<std::uint64_t>(cfg.max_seq_len);
    const auto sem = static_cast<std::uint64_t>(cfg.embed_dim);
    const std::uint64_t d_in = 2ULL * d;

    const std::uint64_t vis_stem = 2265ULL * d;
    const std::uint64_t tx_block = 4ULL * d * d + 2ULL * d * dff + 9ULL * d + dff;
    const std::uint64_t vis_head = 2ULL * d + sem * d;
    const std::uint64_t txt_total =
        vocab * d + seq * d + lt * tx_block + 2ULL * d + sem * d;
    const std::uint64_t cross_total = 4ULL * (d * d + d) + d + 1ULL;

    const std::uint64_t mamba_branch =
        2ULL * d_in * d + 2ULL * d_in + 3ULL * d_in + d_in +
        (d_in + 32ULL) * d_in + (d_in + 32ULL) + 16ULL * d_in + d_in;
    const std::uint64_t mamba_layer = 2ULL * d + 2ULL * mamba_branch + d * d_in + d;
    const std::uint64_t mamba_total =
        3ULL * d + lm * mamba_layer + 2ULL * d + 3ULL * d + 3ULL;

    return vis_stem + lv * tx_block + vis_head + txt_total + cross_total + mamba_total;
}

bool is_ascii_whitespace_only(std::string_view text) noexcept {
    return text.empty() || std::ranges::all_of(text, [](char ch) noexcept {
               return is_ascii_space(static_cast<unsigned char>(ch));
           });
}

std::vector<std::int32_t> ParsedFfmsBundle::tokenize(std::string_view text) const {
    const std::size_t max_seq = static_cast<std::size_t>(config.max_seq_len);
    const std::size_t max_content = (max_seq >= 2U) ? (max_seq - 2U) : 0U;

    std::string lowered;
    lowered.resize(text.size());
    for (std::size_t i = 0; i < text.size(); ++i) {
        lowered[i] = to_ascii_lower(text[i]);
    }

    std::vector<std::int32_t> content_ids;
    content_ids.reserve(max_content);
    std::vector<std::int32_t> word_pieces;
    std::string subword_buf;

    const std::size_t n = lowered.size();
    std::size_t idx = 0;
    while (idx < n && content_ids.size() < max_content) {
        const auto ch = static_cast<unsigned char>(lowered[idx]);
        if (is_ascii_space(ch)) {
            ++idx;
            continue;
        }

        std::size_t word_end = idx + 1;
        if (!is_ascii_punct(ch)) {
            while (word_end < n) {
                const auto next_ch = static_cast<unsigned char>(lowered[word_end]);
                if (is_ascii_space(next_ch) || is_ascii_punct(next_ch)) {
                    break;
                }
                ++word_end;
            }
        }

        const std::string_view word(lowered.data() + idx, word_end - idx);
        idx = word_end;

        word_pieces.clear();
        bool word_failed = false;
        std::size_t start = 0;
        while (start < word.size()) {
            const std::size_t max_piece_bytes =
                (start == 0) ? max_vocab_token_bytes
                             : (max_vocab_token_bytes > 2U ? max_vocab_token_bytes - 2U : 0U);
            std::size_t end = std::min(word.size(), start + max_piece_bytes);
            bool matched = false;

            while (end > start) {
                const std::string_view slice = word.substr(start, end - start);
                if (start == 0) {
                    if (const auto it = vocab.find(slice); it != vocab.end()) {
                        word_pieces.push_back(it->second);
                        matched = true;
                        break;
                    }
                } else {
                    subword_buf.assign("##", 2);
                    subword_buf.append(slice.data(), slice.size());
                    if (const auto it = vocab.find(std::string_view{subword_buf});
                        it != vocab.end()) {
                        word_pieces.push_back(it->second);
                        matched = true;
                        break;
                    }
                }
                --end;
            }

            if (!matched) {
                word_failed = true;
                break;
            }
            start = end;
        }

        if (word_failed || word_pieces.empty()) {
            content_ids.push_back(kUnkTokenId);
        } else {
            for (const std::int32_t piece_id : word_pieces) {
                if (content_ids.size() >= max_content) {
                    break;
                }
                content_ids.push_back(piece_id);
            }
        }
    }

    std::vector<std::int32_t> framed(max_seq, kPadTokenId);
    framed[0] = kBosTokenId;
    const std::size_t count = std::min(content_ids.size(), max_content);
    for (std::size_t i = 0; i < count; ++i) {
        framed[1U + i] = content_ids[i];
    }
    framed[1U + count] = kEosTokenId;
    return framed;
}

std::unique_ptr<ParsedFfmsBundle> parse_ffms_v2_bundle(
    std::span<const std::byte> bundle_bytes) {
    if (bundle_bytes.size() <= kHeaderBytes) {
        return nullptr;
    }

    if (std::to_integer<char>(bundle_bytes[0]) != 'F' ||
        std::to_integer<char>(bundle_bytes[1]) != 'F' ||
        std::to_integer<char>(bundle_bytes[2]) != 'M' ||
        std::to_integer<char>(bundle_bytes[3]) != 'S') {
        return nullptr;
    }

    const std::uint32_t version = read_le_u32(bundle_bytes, 4);
    FfmsV2Config cfg{};
    cfg.d_model = read_le_u32(bundle_bytes, 8);
    cfg.embed_dim = read_le_u32(bundle_bytes, 12);
    cfg.n_heads = read_le_u32(bundle_bytes, 16);
    cfg.d_ff = read_le_u32(bundle_bytes, 20);
    cfg.n_vis_layers = read_le_u32(bundle_bytes, 24);
    cfg.n_txt_layers = read_le_u32(bundle_bytes, 28);
    cfg.n_mamba_layers = read_le_u32(bundle_bytes, 32);
    cfg.vocab_size = read_le_u32(bundle_bytes, 36);
    cfg.max_seq_len = read_le_u32(bundle_bytes, 40);

    const std::uint32_t vocab_blob_bytes = read_le_u32(bundle_bytes, 44);
    const std::uint64_t tensor_blob_bytes = read_le_u64(bundle_bytes, 48);
    const std::uint32_t flags = read_le_u32(bundle_bytes, 56);
    const std::uint32_t reserved = read_le_u32(bundle_bytes, 60);

    if (version != kFfmsV2Version ||
        cfg.d_model < kMinDModel || cfg.d_model > kMaxDModel ||
        (cfg.d_model % kDModelAlign) != 0U ||
        cfg.embed_dim != kFfmsSemanticDim ||
        cfg.n_heads == 0U ||
        static_cast<std::uint64_t>(cfg.n_heads) * kFfmsHeadDim != cfg.d_model ||
        cfg.d_ff < kMinDFf || cfg.d_ff > kMaxDFf ||
        (cfg.d_ff % kDFfAlign) != 0U ||
        cfg.n_vis_layers < kMinLayers || cfg.n_vis_layers > kMaxTransformerLayers ||
        cfg.n_txt_layers < kMinLayers || cfg.n_txt_layers > kMaxTransformerLayers ||
        cfg.n_mamba_layers < kMinLayers || cfg.n_mamba_layers > kMaxMambaLayers ||
        cfg.vocab_size < kMinVocabSize || cfg.vocab_size > kMaxVocabSize ||
        cfg.max_seq_len < kMinMaxSeqLen || cfg.max_seq_len > kMaxMaxSeqLen ||
        vocab_blob_bytes == 0U || vocab_blob_bytes > kMaxVocabBlobBytes ||
        (flags != kFlagUncompressed && flags != kFlagZlib) ||
        reserved != 0U) {
        return nullptr;
    }

    const std::uint64_t expected_fp16_elems = compute_canonical_fp16_elements(cfg);
    const std::uint64_t expected_tensor_bytes = expected_fp16_elems * 2ULL;
    if (tensor_blob_bytes != expected_tensor_bytes) {
        return nullptr;
    }

    if (expected_tensor_bytes > kMaxUncompressedPayloadBytes ||
        static_cast<std::uint64_t>(vocab_blob_bytes) >
            kMaxUncompressedPayloadBytes - expected_tensor_bytes) {
        return nullptr;
    }
    const std::uint64_t expected_uncompressed =
        static_cast<std::uint64_t>(vocab_blob_bytes) + expected_tensor_bytes;

    if (flags == kFlagUncompressed) {
        if (static_cast<std::uint64_t>(kHeaderBytes) + expected_uncompressed !=
            static_cast<std::uint64_t>(bundle_bytes.size())) {
            return nullptr;
        }
    } else {
        if (bundle_bytes.size() <= kHeaderBytes + kCompressedPrefixBytes) {
            return nullptr;
        }
        const std::uint64_t stored_uncompressed = read_le_u64(bundle_bytes, kHeaderBytes);
        if (stored_uncompressed != expected_uncompressed) {
            return nullptr;
        }
    }

    const auto payload_digest = sha256_digest(bundle_bytes.subspan(kHeaderBytes));
    if (!payload_digest) {
        return nullptr;
    }
    for (std::size_t i = 0; i < kPayloadChecksumPrefixBytes; ++i) {
        if ((*payload_digest)[i] != std::to_integer<std::uint8_t>(bundle_bytes[64U + i])) {
            return nullptr;
        }
    }

    const auto full_digest = sha256_digest(bundle_bytes);
    if (!full_digest) {
        return nullptr;
    }

    auto parsed = std::make_unique<ParsedFfmsBundle>();
    parsed->config = cfg;
    parsed->model_id = digest_to_hex(*full_digest);

    if (flags == kFlagUncompressed) {
        const std::string_view vocab_sv(
            reinterpret_cast<const char*>(bundle_bytes.data() + kHeaderBytes),
            static_cast<std::size_t>(vocab_blob_bytes));
        if (!parse_vocab_lines(
                vocab_sv, cfg.vocab_size, parsed->vocab, parsed->max_vocab_token_bytes)) {
            return nullptr;
        }

        const auto tensor_span = bundle_bytes.subspan(
            kHeaderBytes + static_cast<std::size_t>(vocab_blob_bytes),
            static_cast<std::size_t>(expected_tensor_bytes));
        unpack_le_u16_span(
            tensor_span, static_cast<std::size_t>(expected_fp16_elems), parsed->fp16_weights);
    } else {
        std::vector<std::byte> raw_payload;
        if (!decompress_zlib_exact(
                bundle_bytes.subspan(kHeaderBytes + kCompressedPrefixBytes),
                static_cast<std::size_t>(expected_uncompressed),
                raw_payload)) {
            return nullptr;
        }

        const std::string_view vocab_sv(
            reinterpret_cast<const char*>(raw_payload.data()),
            static_cast<std::size_t>(vocab_blob_bytes));
        if (!parse_vocab_lines(
                vocab_sv, cfg.vocab_size, parsed->vocab, parsed->max_vocab_token_bytes)) {
            return nullptr;
        }

        const std::span<const std::byte> tensor_span{
            raw_payload.data() + vocab_blob_bytes,
            static_cast<std::size_t>(expected_tensor_bytes),
        };
        unpack_le_u16_span(
            tensor_span, static_cast<std::size_t>(expected_fp16_elems), parsed->fp16_weights);
    }

    return parsed;
}

}  // namespace extract_detail
