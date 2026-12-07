#include "neural/ffnv_bundle.h"

#include "core/scoped_handle.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <openssl/evp.h>
#include <zlib.h>

namespace neural::detail {

namespace {

using EvpMdCtxPtr = core::UniqueHandle<EVP_MD_CTX, EVP_MD_CTX_free>;

constexpr std::size_t kOuterHeaderBytes = 48;  // "FFNZ"(4) + ver(4) + uncomp_len(8) + sha256(32)
constexpr std::size_t kInnerHeaderBytes = 12;  // "FFNV"(4) + ver(4) + tensor_count(4)
constexpr std::uint32_t kFormatVersion = 1U;
constexpr std::uint64_t kMaxUncompressedBytes = 256ULL * 1024ULL * 1024ULL;
constexpr std::uint32_t kMaxTensorCount = 4096U;
constexpr std::uint16_t kMaxNameBytes = 256U;
constexpr std::uint8_t kMinNdim = 1U;
constexpr std::uint8_t kMaxNdim = 4U;
constexpr std::uint64_t kTensorAlignment = 16ULL;
constexpr std::size_t kSha256Bytes = 32;
constexpr std::size_t kZlibChunkMax = 64U * 1024U * 1024U;
constexpr std::size_t kDwKernelSide = 7;
constexpr std::size_t kDwKernelArea = kDwKernelSide * kDwKernelSide;
constexpr std::string_view kHexDigits = "0123456789abcdef";

struct TransparentHash {
    using is_transparent = void;

    [[nodiscard]] std::size_t operator()(std::string_view sv) const noexcept {
        return std::hash<std::string_view>{}(sv);
    }
};

struct TensorEntry {
    std::uint8_t ndim = 0;
    std::array<std::uint32_t, kMaxNdim> shape{};
    std::size_t elem_count = 0;
    std::uint64_t raw_offset = 0;
    std::uint64_t data_nbytes = 0;
    std::size_t abs_offset = 0;
};

using TensorMap =
    std::unordered_map<std::string, TensorEntry, TransparentHash, std::equal_to<>>;

[[nodiscard]] constexpr std::uint16_t read_le_u16(std::span<const std::byte> buf,
                                                  std::size_t offset) noexcept {
    return static_cast<std::uint16_t>(
        static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(buf[offset])) |
        static_cast<std::uint16_t>(
            static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(buf[offset + 1U])) << 8U));
}

[[nodiscard]] constexpr std::uint32_t read_le_u32(std::span<const std::byte> buf,
                                                  std::size_t offset) noexcept {
    return static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(buf[offset])) |
           (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(buf[offset + 1U])) << 8U) |
           (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(buf[offset + 2U])) << 16U) |
           (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(buf[offset + 3U])) << 24U);
}

[[nodiscard]] constexpr std::uint64_t read_le_u64(std::span<const std::byte> buf,
                                                  std::size_t offset) noexcept {
    return static_cast<std::uint64_t>(read_le_u32(buf, offset)) |
           (static_cast<std::uint64_t>(read_le_u32(buf, offset + 4U)) << 32U);
}

[[nodiscard]] float fp16_to_fp32(std::uint16_t h) noexcept {
    const std::uint32_t sign = (static_cast<std::uint32_t>(h & 0x8000U)) << 16U;
    const std::uint32_t exp = (static_cast<std::uint32_t>(h) >> 10U) & 0x1FU;
    const std::uint32_t mant = static_cast<std::uint32_t>(h) & 0x03FFU;

    if (exp == 0U) {
        if (mant == 0U) {
            return std::bit_cast<float>(sign);
        }
        const float mag = std::ldexp(static_cast<float>(mant), -24);
        return (sign != 0U) ? -mag : mag;
    }
    if (exp == 31U) {
        const std::uint32_t bits = sign | 0x7F800000U | (mant << 13U);
        return std::bit_cast<float>(bits);
    }

    const std::uint32_t bits = sign | ((exp + 112U) << 23U) | (mant << 13U);
    return std::bit_cast<float>(bits);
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
    for (const std::uint8_t b : digest) {
        hex.push_back(kHexDigits[(b >> 4U) & 0x0FU]);
        hex.push_back(kHexDigits[b & 0x0FU]);
    }
    return hex;
}

[[nodiscard]] bool is_valid_tensor_name(std::string_view name) noexcept {
    if (name.empty() || name.size() > kMaxNameBytes) {
        return false;
    }
    for (const char ch : name) {
        const auto u = static_cast<unsigned char>(ch);
        if (u <= 0x20U || u >= 0x7FU) {
            return false;
        }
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
        if (zs.avail_in == 0U) {
            if (in_offset >= compressed.size()) {
                return false;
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
        if (produced == 0U && zs.avail_out == 0U && out_offset == expected_size) {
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

    return out_offset == expected_size && zs.avail_in == 0U && in_offset == compressed.size();
}

[[nodiscard]] bool shape_matches(const TensorEntry& entry,
                                 std::initializer_list<std::uint32_t> expected) noexcept {
    if (entry.ndim != expected.size()) {
        return false;
    }
    std::size_t idx = 0;
    for (const std::uint32_t dim : expected) {
        if (entry.shape[idx++] != dim) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool unpack_fp16_tensor(std::span<const std::byte> raw_stream,
                                      const TensorEntry& entry,
                                      std::vector<float>& dst) {
    dst.resize(entry.elem_count);
    const std::size_t base = entry.abs_offset;
    for (std::size_t i = 0; i < entry.elem_count; ++i) {
        const float val = fp16_to_fp32(read_le_u16(raw_stream, base + i * 2U));
        if (!std::isfinite(val)) {
            return false;
        }
        dst[i] = val;
    }
    return true;
}

[[nodiscard]] const TensorEntry* find_tensor(const TensorMap& map,
                                             std::string_view primary,
                                             std::string_view fallback = {}) {
    if (const auto it = map.find(primary); it != map.end()) {
        return &it->second;
    }
    if (!fallback.empty()) {
        if (const auto it = map.find(fallback); it != map.end()) {
            return &it->second;
        }
    }
    return nullptr;
}

[[nodiscard]] bool load_1d_or_singleton(std::span<const std::byte> raw_stream,
                                        const TensorMap& map,
                                        std::string_view name,
                                        std::uint32_t len,
                                        std::vector<float>& dst,
                                        std::string_view fallback_name = {}) {
    const TensorEntry* entry = find_tensor(map, name, fallback_name);
    if (entry == nullptr) {
        return false;
    }
    const bool ok_shape = shape_matches(*entry, {len}) ||
                          shape_matches(*entry, {1U, len}) ||
                          shape_matches(*entry, {1U, 1U, len});
    if (!ok_shape) {
        return false;
    }
    return unpack_fp16_tensor(raw_stream, *entry, dst);
}

[[nodiscard]] bool load_scalar(std::span<const std::byte> raw_stream,
                               const TensorMap& map,
                               std::string_view name,
                               float& dst) {
    std::vector<float> tmp;
    if (!load_1d_or_singleton(raw_stream, map, name, 1U, tmp)) {
        return false;
    }
    dst = tmp[0];
    return true;
}

[[nodiscard]] bool load_2d_or_leading1(std::span<const std::byte> raw_stream,
                                       const TensorMap& map,
                                       std::string_view name,
                                       std::uint32_t d0,
                                       std::uint32_t d1,
                                       std::vector<float>& dst,
                                       bool allow_leading1 = false,
                                       std::string_view fallback_name = {}) {
    const TensorEntry* entry = find_tensor(map, name, fallback_name);
    if (entry == nullptr) {
        return false;
    }
    const bool ok_shape = shape_matches(*entry, {d0, d1}) ||
                          (allow_leading1 && shape_matches(*entry, {1U, d0, d1}));
    if (!ok_shape) {
        return false;
    }
    return unpack_fp16_tensor(raw_stream, *entry, dst);
}

[[nodiscard]] bool load_convnext_block(std::span<const std::byte> raw_stream,
                                       const TensorMap& map,
                                       std::string_view prefix,
                                       ConvNeXtGlobalBlockWeights& out) {
    const std::string dw_w_name = std::format("{}.dwconv.weight", prefix);
    const TensorEntry* dw_entry = find_tensor(map, dw_w_name);
    if (dw_entry == nullptr) {
        return false;
    }
    const auto c32 = static_cast<std::uint32_t>(kSpatialChannels);
    const auto m32 = static_cast<std::uint32_t>(kSpatialMlpDim);
    const bool ok_dw_shape = shape_matches(*dw_entry, {c32, 7U, 7U}) ||
                             shape_matches(*dw_entry, {c32, 1U, 7U, 7U});
    if (!ok_dw_shape) {
        return false;
    }

    std::vector<float> dw_c_k;
    if (!unpack_fp16_tensor(raw_stream, *dw_entry, dw_c_k)) {
        return false;
    }
    // Transpose [128, 49] -> [49, 128] so inner channel loop is contiguous stride-1.
    out.dwconv_w_k_c.resize(kDwKernelArea * kSpatialChannels);
    for (std::size_t ch = 0; ch < kSpatialChannels; ++ch) {
        for (std::size_t k = 0; k < kDwKernelArea; ++k) {
            out.dwconv_w_k_c[k * kSpatialChannels + ch] = dw_c_k[ch * kDwKernelArea + k];
        }
    }

    return load_1d_or_singleton(
               raw_stream, map, std::format("{}.dwconv.bias", prefix), c32, out.dwconv_b) &&
           load_2d_or_leading1(
               raw_stream, map, std::format("{}.row_proj.weight", prefix), c32, c32, out.row_proj_w) &&
           load_2d_or_leading1(
               raw_stream, map, std::format("{}.col_proj.weight", prefix), c32, c32, out.col_proj_w) &&
           load_1d_or_singleton(
               raw_stream, map, std::format("{}.norm.weight", prefix), c32, out.norm_w) &&
           load_1d_or_singleton(
               raw_stream, map, std::format("{}.norm.bias", prefix), c32, out.norm_b) &&
           load_2d_or_leading1(
               raw_stream, map, std::format("{}.fc1.weight", prefix), m32, c32, out.fc1_w) &&
           load_1d_or_singleton(
               raw_stream, map, std::format("{}.fc1.bias", prefix), m32, out.fc1_b) &&
           load_2d_or_leading1(
               raw_stream, map, std::format("{}.fc2.weight", prefix), c32, m32, out.fc2_w) &&
           load_1d_or_singleton(
               raw_stream, map, std::format("{}.fc2.bias", prefix), c32, out.fc2_b) &&
           load_1d_or_singleton(
               raw_stream, map, std::format("{}.gamma", prefix), c32, out.gamma);
}

[[nodiscard]] bool load_temporal_block(std::span<const std::byte> raw_stream,
                                       const TensorMap& map,
                                       std::string_view prefix,
                                       TemporalConvBlockWeights& out) {
    const auto c32 = static_cast<std::uint32_t>(kTemporalChannels);
    const auto m32 = static_cast<std::uint32_t>(kTemporalMlpDim);
    const auto k32 = static_cast<std::uint32_t>(kTemporalKernel);

    const std::string cw_name = std::format("{}.conv_w", prefix);
    const TensorEntry* cw_entry = find_tensor(map, cw_name);
    if (cw_entry == nullptr || !shape_matches(*cw_entry, {k32, c32, c32})) {
        return false;
    }
    if (!unpack_fp16_tensor(raw_stream, *cw_entry, out.conv_w)) {
        return false;
    }

    return load_1d_or_singleton(
               raw_stream, map, std::format("{}.conv_b", prefix), c32, out.conv_b) &&
           load_1d_or_singleton(
               raw_stream, map, std::format("{}.norm.weight", prefix), c32, out.norm_w) &&
           load_1d_or_singleton(
               raw_stream, map, std::format("{}.norm.bias", prefix), c32, out.norm_b) &&
           load_2d_or_leading1(
               raw_stream,
               map,
               std::format("{}.fc1.weight", prefix),
               m32,
               c32,
               out.fc1_w,
               false,
               std::format("{}.fc1", prefix)) &&
           load_1d_or_singleton(
               raw_stream,
               map,
               std::format("{}.fc1.bias", prefix),
               m32,
               out.fc1_b,
               std::format("{}.b1", prefix)) &&
           load_2d_or_leading1(
               raw_stream,
               map,
               std::format("{}.fc2.weight", prefix),
               c32,
               m32,
               out.fc2_w,
               false,
               std::format("{}.fc2", prefix)) &&
           load_1d_or_singleton(
               raw_stream,
               map,
               std::format("{}.fc2.bias", prefix),
               c32,
               out.fc2_b,
               std::format("{}.b2", prefix)) &&
           load_1d_or_singleton(
               raw_stream, map, std::format("{}.gamma", prefix), c32, out.gamma);
}

}  // namespace

std::unique_ptr<ParsedFfnvBundle> parse_ffnv_bundle(std::span<const std::byte> bundle_bytes) {
    if (bundle_bytes.size() <= kOuterHeaderBytes) {
        return nullptr;
    }

    if (std::to_integer<char>(bundle_bytes[0]) != 'F' ||
        std::to_integer<char>(bundle_bytes[1]) != 'F' ||
        std::to_integer<char>(bundle_bytes[2]) != 'N' ||
        std::to_integer<char>(bundle_bytes[3]) != 'Z') {
        return nullptr;
    }

    const std::uint32_t outer_ver = read_le_u32(bundle_bytes, 4U);
    const std::uint64_t uncompressed_bytes = read_le_u64(bundle_bytes, 8U);
    if (outer_ver != kFormatVersion ||
        uncompressed_bytes <= kInnerHeaderBytes ||
        uncompressed_bytes > kMaxUncompressedBytes ||
        uncompressed_bytes > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        return nullptr;
    }

    std::vector<std::byte> raw_stream;
    if (!decompress_zlib_exact(bundle_bytes.subspan(kOuterHeaderBytes),
                               static_cast<std::size_t>(uncompressed_bytes),
                               raw_stream)) {
        return nullptr;
    }

    const auto digest = sha256_digest(raw_stream);
    if (!digest) {
        return nullptr;
    }
    for (std::size_t i = 0; i < kSha256Bytes; ++i) {
        if ((*digest)[i] != std::to_integer<std::uint8_t>(bundle_bytes[16U + i])) {
            return nullptr;
        }
    }

    const std::span<const std::byte> raw_span{raw_stream};
    if (std::to_integer<char>(raw_span[0]) != 'F' ||
        std::to_integer<char>(raw_span[1]) != 'F' ||
        std::to_integer<char>(raw_span[2]) != 'N' ||
        std::to_integer<char>(raw_span[3]) != 'V') {
        return nullptr;
    }

    const std::uint32_t inner_ver = read_le_u32(raw_span, 4U);
    const std::uint32_t tensor_count = read_le_u32(raw_span, 8U);
    if (inner_ver != kFormatVersion || tensor_count == 0U || tensor_count > kMaxTensorCount) {
        return nullptr;
    }

    TensorMap tensors;
    tensors.reserve(static_cast<std::size_t>(tensor_count));

    std::size_t cursor = kInnerHeaderBytes;
    std::uint64_t min_raw_offset = std::numeric_limits<std::uint64_t>::max();

    for (std::uint32_t idx = 0; idx < tensor_count; ++idx) {
        if (cursor + 2U > raw_span.size()) {
            return nullptr;
        }
        const std::uint16_t name_len = read_le_u16(raw_span, cursor);
        cursor += 2U;
        if (name_len == 0U || name_len > kMaxNameBytes || cursor + name_len > raw_span.size()) {
            return nullptr;
        }

        const std::string_view name_sv(
            reinterpret_cast<const char*>(raw_span.data() + cursor),
            static_cast<std::size_t>(name_len));
        cursor += static_cast<std::size_t>(name_len);
        if (!is_valid_tensor_name(name_sv) || tensors.find(name_sv) != tensors.end()) {
            return nullptr;
        }

        if (cursor + 1U > raw_span.size()) {
            return nullptr;
        }
        const auto ndim = std::to_integer<std::uint8_t>(raw_span[cursor]);
        cursor += 1U;
        if (ndim < kMinNdim || ndim > kMaxNdim) {
            return nullptr;
        }

        const std::size_t shape_and_meta_bytes =
            static_cast<std::size_t>(ndim) * 4U + 16U;
        if (cursor + shape_and_meta_bytes > raw_span.size()) {
            return nullptr;
        }

        TensorEntry entry{};
        entry.ndim = ndim;
        std::uint64_t elems = 1ULL;
        for (std::uint8_t d = 0; d < ndim; ++d) {
            const std::uint32_t dim = read_le_u32(raw_span, cursor);
            cursor += 4U;
            if (dim == 0U || dim > kMaxUncompressedBytes ||
                elems > kMaxUncompressedBytes / static_cast<std::uint64_t>(dim)) {
                return nullptr;
            }
            entry.shape[d] = dim;
            elems *= static_cast<std::uint64_t>(dim);
        }

        entry.raw_offset = read_le_u64(raw_span, cursor);
        entry.data_nbytes = read_le_u64(raw_span, cursor + 8U);
        cursor += 16U;

        if ((entry.raw_offset % kTensorAlignment) != 0ULL ||
            entry.data_nbytes != elems * 2ULL ||
            entry.data_nbytes == 0ULL) {
            return nullptr;
        }

        entry.elem_count = static_cast<std::size_t>(elems);
        min_raw_offset = std::min(min_raw_offset, entry.raw_offset);
        tensors.emplace(std::string(name_sv), entry);
    }

    const std::size_t blob_base = (cursor + 15U) & ~std::size_t{15U};
    if (blob_base > raw_span.size()) {
        return nullptr;
    }

    std::uint64_t offset_base = 0ULL;
    if (min_raw_offset == 0ULL) {
        offset_base = static_cast<std::uint64_t>(blob_base);
    } else if (min_raw_offset >= static_cast<std::uint64_t>(blob_base)) {
        offset_base = 0ULL;
    } else {
        return nullptr;
    }

    std::vector<std::pair<std::size_t, std::size_t>> spans;
    spans.reserve(tensors.size());
    for (auto& [name, entry] : tensors) {
        if (entry.raw_offset > static_cast<std::uint64_t>(raw_span.size()) - offset_base) {
            return nullptr;
        }
        const std::uint64_t abs_u64 = offset_base + entry.raw_offset;
        if ((abs_u64 % kTensorAlignment) != 0ULL ||
            abs_u64 < static_cast<std::uint64_t>(blob_base) ||
            abs_u64 > static_cast<std::uint64_t>(raw_span.size()) ||
            entry.data_nbytes > static_cast<std::uint64_t>(raw_span.size()) - abs_u64) {
            return nullptr;
        }
        entry.abs_offset = static_cast<std::size_t>(abs_u64);
        spans.emplace_back(entry.abs_offset,
                           entry.abs_offset + static_cast<std::size_t>(entry.data_nbytes));
    }

    std::ranges::sort(spans);
    for (std::size_t i = 1; i < spans.size(); ++i) {
        if (spans[i - 1U].second > spans[i].first) {
            return nullptr;  // Overlapping tensor ranges rejected.
        }
    }

    auto parsed = std::make_unique<ParsedFfnvBundle>();
    parsed->model_id = digest_to_hex(*digest);

    // 1. SpatialBoxNet
    auto& sp = parsed->spatial;
    if (!load_2d_or_leading1(raw_span, tensors, "spatial.stem.weight", 128U, 192U, sp.stem_w) ||
        !load_1d_or_singleton(raw_span, tensors, "spatial.stem.bias", 128U, sp.stem_b) ||
        !load_2d_or_leading1(
            raw_span, tensors, "spatial.pos_embed", 3840U, 128U, sp.pos_embed, /*allow_leading1=*/true)) {
        return nullptr;
    }
    for (std::size_t b = 0; b < kSpatialNumBlocks; ++b) {
        if (!load_convnext_block(
                raw_span, tensors, std::format("spatial.blocks.{}", b), sp.blocks[b])) {
            return nullptr;
        }
    }
    if (!load_1d_or_singleton(raw_span, tensors, "spatial.head_norm.weight", 128U, sp.head_norm_w) ||
        !load_1d_or_singleton(raw_span, tensors, "spatial.head_norm.bias", 128U, sp.head_norm_b) ||
        !load_2d_or_leading1(raw_span, tensors, "spatial.head.weight", 16U, 128U, sp.head_w) ||
        !load_1d_or_singleton(raw_span, tensors, "spatial.head.bias", 16U, sp.head_b)) {
        return nullptr;
    }

    // 2. GlyphEmbedNet
    auto& gl = parsed->glyph;
    if (!load_2d_or_leading1(raw_span, tensors, "glyph.stem.weight", 128U, 192U, gl.stem_w) ||
        !load_1d_or_singleton(raw_span, tensors, "glyph.stem.bias", 128U, gl.stem_b) ||
        !load_2d_or_leading1(
            raw_span, tensors, "glyph.pos_embed", 144U, 128U, gl.pos_embed, /*allow_leading1=*/true)) {
        return nullptr;
    }
    for (std::size_t b = 0; b < kGlyphNumBlocks; ++b) {
        if (!load_convnext_block(
                raw_span, tensors, std::format("glyph.blocks.{}", b), gl.blocks[b])) {
            return nullptr;
        }
    }
    if (!load_1d_or_singleton(raw_span, tensors, "glyph.head_norm.weight", 128U, gl.head_norm_w) ||
        !load_1d_or_singleton(raw_span, tensors, "glyph.head_norm.bias", 128U, gl.head_norm_b) ||
        !load_1d_or_singleton(raw_span, tensors, "glyph.attn_pool.weight", 128U, gl.attn_pool_w) ||
        !load_scalar(raw_span, tensors, "glyph.attn_pool.bias", gl.attn_pool_b) ||
        !load_1d_or_singleton(raw_span, tensors, "glyph.cls_head.weight", 128U, gl.cls_head_w) ||
        !load_scalar(raw_span, tensors, "glyph.cls_head.bias", gl.cls_head_b) ||
        !load_2d_or_leading1(raw_span, tensors, "glyph.emb_head.weight", 128U, 128U, gl.emb_head_w) ||
        !load_1d_or_singleton(raw_span, tensors, "glyph.emb_head.bias", 128U, gl.emb_head_b)) {
        return nullptr;
    }

    // 3. ShotChapterNet
    auto& tm = parsed->temporal;
    if (!load_2d_or_leading1(raw_span, tensors, "temporal.patch_proj.weight", 96U, 144U, tm.patch_proj_w) ||
        !load_1d_or_singleton(raw_span, tensors, "temporal.patch_proj.bias", 96U, tm.patch_proj_b) ||
        !load_1d_or_singleton(raw_span, tensors, "temporal.patch_attn.weight", 96U, tm.patch_attn_w) ||
        !load_scalar(raw_span, tensors, "temporal.patch_attn.bias", tm.patch_attn_b) ||
        !load_2d_or_leading1(raw_span, tensors, "temporal.frame_proj.weight", 128U, 112U, tm.frame_proj_w) ||
        !load_1d_or_singleton(raw_span, tensors, "temporal.frame_proj.bias", 128U, tm.frame_proj_b) ||
        !load_1d_or_singleton(raw_span, tensors, "temporal.frame_norm.weight", 128U, tm.frame_norm_w) ||
        !load_1d_or_singleton(raw_span, tensors, "temporal.frame_norm.bias", 128U, tm.frame_norm_b)) {
        return nullptr;
    }
    for (std::size_t b = 0; b < kTemporalNumBlocks; ++b) {
        if (!load_temporal_block(
                raw_span, tensors, std::format("temporal.blocks.{}", b), tm.blocks[b])) {
            return nullptr;
        }
    }
    if (!load_1d_or_singleton(raw_span, tensors, "temporal.head_norm.weight", 128U, tm.head_norm_w) ||
        !load_1d_or_singleton(raw_span, tensors, "temporal.head_norm.bias", 128U, tm.head_norm_b) ||
        !load_2d_or_leading1(raw_span, tensors, "temporal.head.weight", 3U, 128U, tm.head_w) ||
        !load_1d_or_singleton(raw_span, tensors, "temporal.head.bias", 3U, tm.head_b)) {
        return nullptr;
    }

    return parsed;
}

}  // namespace neural::detail
