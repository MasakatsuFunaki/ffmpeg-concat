#include "neural/vision_suite.h"

#include "av/frame_sampler.h"
#include "av/media_probe.h"
#include "av/transcoder.h"
#include "core/thread_pool.h"
#include "ffmpeg/progress_reporter.h"
#include "neural/ffnv_bundle.h"
#include "neural/neural_ops.h"
#include "support/test_sandbox.hpp"

#include <boost/json.hpp>
#include <gtest/gtest.h>
#include <openssl/evp.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <latch>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace fs = std::filesystem;

namespace {

using test_support::ScopedTempDir;

static_assert(!std::is_copy_constructible_v<neural::VisionSuite>);
static_assert(!std::is_copy_assignable_v<neural::VisionSuite>);
static_assert(std::is_move_constructible_v<neural::VisionSuite>);
static_assert(std::is_move_assignable_v<neural::VisionSuite>);

// IEEE-754 float32 -> round-to-nearest-even float16 encoder for constructing
// synthetic FFNV v1 weight bundles cleanly in unit tests.
[[nodiscard]] std::uint16_t f32_to_fp16(float value) noexcept {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t sign = (bits >> 16U) & 0x8000U;
    const std::int32_t exp = static_cast<std::int32_t>((bits >> 23U) & 0xFFU) - 127 + 15;
    std::uint32_t mant = bits & 0x007FFFFFU;

    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<std::uint16_t>(sign);
        }
        mant |= 0x00800000U;
        const auto shift = static_cast<std::uint32_t>(14 - exp);
        const std::uint32_t half_bit = 1U << (shift - 1U);
        const std::uint32_t mask = half_bit - 1U;
        std::uint32_t sub = mant >> shift;
        if ((mant & half_bit) != 0U && ((mant & mask) != 0U || (sub & 1U) != 0U)) {
            ++sub;
        }
        return static_cast<std::uint16_t>(sign | sub);
    }
    if (exp >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7C00U);
    }

    const std::uint32_t round_bit = 0x00001000U;
    if ((mant & round_bit) != 0U && ((mant & 0x00000FFFU) != 0U || ((mant >> 13U) & 1U) != 0U)) {
        mant += 0x00002000U;
        if ((mant & 0x00800000U) != 0U) {
            mant = 0U;
            if (exp + 1 >= 31) {
                return static_cast<std::uint16_t>(sign | 0x7C00U);
            }
            return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp + 1) << 10U));
        }
    }
    return static_cast<std::uint16_t>(
        sign | (static_cast<std::uint32_t>(exp) << 10U) | (mant >> 13U));
}

void append_le_u16(std::vector<std::byte>& dst, std::uint16_t v) {
    dst.push_back(static_cast<std::byte>(v & 0xFFU));
    dst.push_back(static_cast<std::byte>((v >> 8U) & 0xFFU));
}

void append_le_u32(std::vector<std::byte>& dst, std::uint32_t v) {
    for (unsigned s = 0; s < 32U; s += 8U) {
        dst.push_back(static_cast<std::byte>((v >> s) & 0xFFU));
    }
}

void append_le_u64(std::vector<std::byte>& dst, std::uint64_t v) {
    for (unsigned s = 0; s < 64U; s += 8U) {
        dst.push_back(static_cast<std::byte>((v >> s) & 0xFFU));
    }
}

void write_le_u32(std::span<std::byte> dst, std::size_t offset, std::uint32_t v) {
    for (unsigned i = 0; i < 4U; ++i) {
        dst[offset + i] = static_cast<std::byte>((v >> (i * 8U)) & 0xFFU);
    }
}

void write_le_u64(std::span<std::byte> dst, std::size_t offset, std::uint64_t v) {
    for (unsigned i = 0; i < 8U; ++i) {
        dst[offset + i] = static_cast<std::byte>((v >> (i * 8U)) & 0xFFU);
    }
}

[[nodiscard]] std::array<std::uint8_t, 32> compute_sha256(std::span<const std::byte> data) {
    std::array<std::uint8_t, 32> out{};
    unsigned int len = 0;
    EVP_Digest(data.data(), data.size(), out.data(), &len, EVP_sha256(), nullptr);
    return out;
}

[[nodiscard]] std::string sha256_hex_of(std::span<const std::byte> data) {
    constexpr std::string_view kHex = "0123456789abcdef";
    const auto digest = compute_sha256(data);
    std::string s;
    s.reserve(64);
    for (const std::uint8_t b : digest) {
        s.push_back(kHex[(b >> 4U) & 0x0FU]);
        s.push_back(kHex[b & 0x0FU]);
    }
    return s;
}

[[nodiscard]] std::vector<std::byte> zlib_compress_bytes(std::span<const std::byte> raw) {
    uLongf bound = compressBound(static_cast<uLong>(raw.size()));
    std::vector<std::byte> out(static_cast<std::size_t>(bound));
    const int rc = compress2(reinterpret_cast<Bytef*>(out.data()),
                             &bound,
                             reinterpret_cast<const Bytef*>(raw.data()),
                             static_cast<uLong>(raw.size()),
                             Z_BEST_SPEED);
    if (rc != Z_OK) {
        return {};
    }
    out.resize(static_cast<std::size_t>(bound));
    return out;
}

[[nodiscard]] std::vector<std::byte> wrap_ffnz(std::span<const std::byte> raw_ffnv) {
    const auto sha = compute_sha256(raw_ffnv);
    const auto comp = zlib_compress_bytes(raw_ffnv);

    std::vector<std::byte> out;
    out.reserve(48U + comp.size());
    out.push_back(std::byte{'F'});
    out.push_back(std::byte{'F'});
    out.push_back(std::byte{'N'});
    out.push_back(std::byte{'Z'});
    append_le_u32(out, 1U);
    append_le_u64(out, static_cast<std::uint64_t>(raw_ffnv.size()));
    for (const std::uint8_t b : sha) {
        out.push_back(static_cast<std::byte>(b));
    }
    out.insert(out.end(), comp.begin(), comp.end());
    return out;
}

struct TensorSpec {
    std::string name;
    std::vector<std::uint32_t> shape;
    std::vector<std::uint16_t> fp16_data;
};

class SyntheticFfnvBuilder {
public:
    SyntheticFfnvBuilder() { populate_zero_valid_architecture(); }

    void set_f32(std::string_view name, std::span<const float> values) {
        auto& t = require(name);
        ASSERT_EQ(t.fp16_data.size(), values.size()) << "Tensor size mismatch for " << name;
        for (std::size_t i = 0; i < values.size(); ++i) {
            t.fp16_data[i] = f32_to_fp16(values[i]);
        }
    }

    void fill_f32(std::string_view name, float v) {
        auto& t = require(name);
        std::ranges::fill(t.fp16_data, f32_to_fp16(v));
    }

    TensorSpec& require(std::string_view name) {
        const auto it = index_by_name_.find(std::string(name));
        if (it == index_by_name_.end()) {
            ADD_FAILURE() << "Missing synthetic tensor: " << name;
            return tensors_.front();
        }
        return tensors_[it->second];
    }

    void erase_tensor(std::string_view name) {
        std::erase_if(tensors_, [&](const TensorSpec& s) { return s.name == name; });
        rebuild_index();
    }

    void reshape_tensor(std::string_view name, std::vector<std::uint32_t> bad_shape) {
        auto& t = require(name);
        std::size_t prod = 1;
        for (std::uint32_t d : bad_shape) {
            prod *= static_cast<std::size_t>(d);
        }
        t.shape = std::move(bad_shape);
        t.fp16_data.assign(prod, 0U);
    }

    void add_raw_tensor(std::string name,
                        std::vector<std::uint32_t> shape,
                        std::uint16_t fill_bits = 0U) {
        std::size_t prod = 1;
        for (std::uint32_t d : shape) {
            prod *= static_cast<std::size_t>(d);
        }
        tensors_.push_back(TensorSpec{
            .name = std::move(name),
            .shape = std::move(shape),
            .fp16_data = std::vector<std::uint16_t>(prod, fill_bits),
        });
        rebuild_index();
    }

    // Builds raw FFNV v1 inner stream. Supports both stream-absolute (from raw[0])
    // and blob-relative (0-based from blob_start) 16B-aligned offsets.
    [[nodiscard]] std::vector<std::byte> serialize_raw(bool stream_absolute_offsets = true) const {
        std::size_t dir_bytes = 12U;
        for (const TensorSpec& t : tensors_) {
            dir_bytes += 2U + t.name.size() + 1U + t.shape.size() * 4U + 16U;
        }
        const std::size_t blob_start = (dir_bytes + 15U) & ~std::size_t{15U};

        std::vector<std::uint64_t> offsets(tensors_.size(), 0ULL);
        std::size_t rel_cursor = 0U;
        for (std::size_t i = 0; i < tensors_.size(); ++i) {
            offsets[i] = stream_absolute_offsets
                             ? static_cast<std::uint64_t>(blob_start + rel_cursor)
                             : static_cast<std::uint64_t>(rel_cursor);
            const std::size_t nbytes = tensors_[i].fp16_data.size() * 2U;
            rel_cursor += (nbytes + 15U) & ~std::size_t{15U};
        }

        std::vector<std::byte> raw;
        raw.reserve(blob_start + rel_cursor);
        raw.push_back(std::byte{'F'});
        raw.push_back(std::byte{'F'});
        raw.push_back(std::byte{'N'});
        raw.push_back(std::byte{'V'});
        append_le_u32(raw, 1U);
        append_le_u32(raw, static_cast<std::uint32_t>(tensors_.size()));

        for (std::size_t i = 0; i < tensors_.size(); ++i) {
            const TensorSpec& t = tensors_[i];
            append_le_u16(raw, static_cast<std::uint16_t>(t.name.size()));
            for (const char ch : t.name) {
                raw.push_back(static_cast<std::byte>(static_cast<unsigned char>(ch)));
            }
            raw.push_back(static_cast<std::byte>(static_cast<std::uint8_t>(t.shape.size())));
            for (const std::uint32_t d : t.shape) {
                append_le_u32(raw, d);
            }
            append_le_u64(raw, offsets[i]);
            append_le_u64(raw, static_cast<std::uint64_t>(t.fp16_data.size() * 2U));
        }

        raw.resize(blob_start, std::byte{0});
        for (const TensorSpec& t : tensors_) {
            for (const std::uint16_t h : t.fp16_data) {
                append_le_u16(raw, h);
            }
            const std::size_t pad = (16U - ((t.fp16_data.size() * 2U) % 16U)) % 16U;
            raw.insert(raw.end(), pad, std::byte{0});
        }
        return raw;
    }

    [[nodiscard]] std::vector<std::byte> build_ffnz(bool stream_absolute_offsets = true) const {
        const auto raw = serialize_raw(stream_absolute_offsets);
        return wrap_ffnz(raw);
    }

private:
    void add_convnext_block(std::string_view prefix) {
        add_raw_tensor(std::format("{}.dwconv.weight", prefix), {128U, 1U, 7U, 7U});
        add_raw_tensor(std::format("{}.dwconv.bias", prefix), {128U});
        add_raw_tensor(std::format("{}.row_proj.weight", prefix), {128U, 128U});
        add_raw_tensor(std::format("{}.col_proj.weight", prefix), {128U, 128U});
        add_raw_tensor(std::format("{}.norm.weight", prefix), {128U}, f32_to_fp16(1.0F));
        add_raw_tensor(std::format("{}.norm.bias", prefix), {128U});
        add_raw_tensor(std::format("{}.fc1.weight", prefix), {384U, 128U});
        add_raw_tensor(std::format("{}.fc1.bias", prefix), {384U});
        add_raw_tensor(std::format("{}.fc2.weight", prefix), {128U, 384U});
        add_raw_tensor(std::format("{}.fc2.bias", prefix), {128U});
        add_raw_tensor(std::format("{}.gamma", prefix), {128U});
    }

    void add_temporal_block(std::string_view prefix) {
        add_raw_tensor(std::format("{}.conv_w", prefix), {5U, 128U, 128U});
        add_raw_tensor(std::format("{}.conv_b", prefix), {128U});
        add_raw_tensor(std::format("{}.norm.weight", prefix), {128U}, f32_to_fp16(1.0F));
        add_raw_tensor(std::format("{}.norm.bias", prefix), {128U});
        add_raw_tensor(std::format("{}.fc1.weight", prefix), {256U, 128U});
        add_raw_tensor(std::format("{}.fc1.bias", prefix), {256U});
        add_raw_tensor(std::format("{}.fc2.weight", prefix), {128U, 256U});
        add_raw_tensor(std::format("{}.fc2.bias", prefix), {128U});
        add_raw_tensor(std::format("{}.gamma", prefix), {128U});
    }

    void populate_zero_valid_architecture() {
        // SpatialBoxNet
        add_raw_tensor("spatial.stem.weight", {128U, 192U});
        add_raw_tensor("spatial.stem.bias", {128U});
        add_raw_tensor("spatial.pos_embed", {3840U, 128U});
        for (int b = 0; b < 6; ++b) {
            add_convnext_block(std::format("spatial.blocks.{}", b));
        }
        add_raw_tensor("spatial.head_norm.weight", {128U}, f32_to_fp16(1.0F));
        add_raw_tensor("spatial.head_norm.bias", {128U});
        add_raw_tensor("spatial.head.weight", {16U, 128U});
        add_raw_tensor("spatial.head.bias", {16U});

        // GlyphEmbedNet
        add_raw_tensor("glyph.stem.weight", {128U, 192U});
        add_raw_tensor("glyph.stem.bias", {128U});
        add_raw_tensor("glyph.pos_embed", {144U, 128U});
        for (int b = 0; b < 4; ++b) {
            add_convnext_block(std::format("glyph.blocks.{}", b));
        }
        add_raw_tensor("glyph.head_norm.weight", {128U}, f32_to_fp16(1.0F));
        add_raw_tensor("glyph.head_norm.bias", {128U});
        add_raw_tensor("glyph.attn_pool.weight", {128U});
        add_raw_tensor("glyph.attn_pool.bias", {1U});
        add_raw_tensor("glyph.cls_head.weight", {128U});
        add_raw_tensor("glyph.cls_head.bias", {1U});
        add_raw_tensor("glyph.emb_head.weight", {128U, 128U});
        add_raw_tensor("glyph.emb_head.bias", {128U});

        // ShotChapterNet
        add_raw_tensor("temporal.patch_proj.weight", {96U, 144U});
        add_raw_tensor("temporal.patch_proj.bias", {96U});
        add_raw_tensor("temporal.patch_attn.weight", {96U});
        add_raw_tensor("temporal.patch_attn.bias", {1U});
        add_raw_tensor("temporal.frame_proj.weight", {128U, 112U});
        add_raw_tensor("temporal.frame_proj.bias", {128U});
        add_raw_tensor("temporal.frame_norm.weight", {128U}, f32_to_fp16(1.0F));
        add_raw_tensor("temporal.frame_norm.bias", {128U});
        for (int b = 0; b < 4; ++b) {
            add_temporal_block(std::format("temporal.blocks.{}", b));
        }
        add_raw_tensor("temporal.head_norm.weight", {128U}, f32_to_fp16(1.0F));
        add_raw_tensor("temporal.head_norm.bias", {128U});
        add_raw_tensor("temporal.head.weight", {3U, 128U});
        add_raw_tensor("temporal.head.bias", {3U});
    }

    void rebuild_index() {
        index_by_name_.clear();
        for (std::size_t i = 0; i < tensors_.size(); ++i) {
            index_by_name_[tensors_[i].name] = i;
        }
    }

    std::vector<TensorSpec> tensors_;
    std::map<std::string, std::size_t> index_by_name_;
};

[[nodiscard]] av::FrameBuffer make_solid_frame(int width,
                                               int height,
                                               double ts_sec,
                                               std::uint8_t r,
                                               std::uint8_t g,
                                               std::uint8_t b) {
    av::FrameBuffer fb{};
    fb.width = width;
    fb.height = height;
    fb.stride = width * 3;
    fb.timestamp_sec = ts_sec;
    fb.bgr24.resize(static_cast<std::size_t>(height) * static_cast<std::size_t>(fb.stride));
    for (int px = 0; px < width * height; ++px) {
        fb.bgr24[static_cast<std::size_t>(px) * 3U + 0U] = b;
        fb.bgr24[static_cast<std::size_t>(px) * 3U + 1U] = g;
        fb.bgr24[static_cast<std::size_t>(px) * 3U + 2U] = r;
    }
    return fb;
}

[[nodiscard]] float cosine_sim(std::span<const float> a, std::span<const float> b) noexcept {
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return static_cast<float>(dot / std::max(std::sqrt(na) * std::sqrt(nb), 1.0e-12));
}

// Configures analytical SpatialBoxNet weights:
//   Red patch   (R=255, G=0,   B=0)   -> activates Text core & Text full
//   Green patch (R=0,   G=255, B=0)   -> activates Face
//   Blue patch  (R=0,   G=0,   B=255) -> activates ChatHud
//   Black patch (R=0,   G=0,   B=0)   -> all 4 channels suppressed (< 0.03)
void configure_analytical_spatial_weights(SyntheticFfnvBuilder& builder, bool suppress_text_full = false) {
    std::vector<float> stem_w(128U * 192U, 0.0F);
    std::vector<float> stem_b(128U, 0.0F);
    const float inv64 = 1.0F / 64.0F;

    // Pair (0, 1): Red excess (r_n + 1) in {0, 2}
    for (std::size_t k = 0; k < 64U; ++k) {
        stem_w[0U * 192U + k] = inv64;
        stem_w[1U * 192U + k] = -inv64;
    }
    stem_b[0] = 1.0F;
    stem_b[1] = -1.0F;

    // Pair (2, 3): Green excess (g_n + 1)
    for (std::size_t k = 64U; k < 128U; ++k) {
        stem_w[2U * 192U + k] = inv64;
        stem_w[3U * 192U + k] = -inv64;
    }
    stem_b[2] = 1.0F;
    stem_b[3] = -1.0F;

    // Pair (4, 5): Blue excess (b_n + 1)
    for (std::size_t k = 128U; k < 192U; ++k) {
        stem_w[4U * 192U + k] = inv64;
        stem_w[5U * 192U + k] = -inv64;
    }
    stem_b[4] = 1.0F;
    stem_b[5] = -1.0F;

    // Pair (6, 7): constant baseline (+0.25, -0.25) so background has non-zero variance.
    stem_b[6] = 0.25F;
    stem_b[7] = -0.25F;

    builder.set_f32("spatial.stem.weight", stem_w);
    builder.set_f32("spatial.stem.bias", stem_b);

    // Exercise ConvNeXtGlobalBlock 0 with non-zero identity center tap + MLP + gamma.
    std::vector<float> dw0(128U * 49U, 0.0F);
    for (std::size_t c = 0; c < 128U; ++c) {
        dw0[c * 49U + 24U] = 1.0F;  // center (3, 3)
    }
    builder.set_f32("spatial.blocks.0.dwconv.weight", dw0);
    std::vector<float> fc1(384U * 128U, 0.0F);
    std::vector<float> fc2(128U * 384U, 0.0F);
    fc1[0U * 128U + 0U] = 0.5F;
    fc2[0U * 384U + 0U] = 0.2F;
    fc2[1U * 384U + 0U] = -0.2F;
    builder.set_f32("spatial.blocks.0.fc1.weight", fc1);
    builder.set_f32("spatial.blocks.0.fc2.weight", fc2);
    std::vector<float> gamma0(128U, 0.0F);
    gamma0[0] = 0.25F;
    gamma0[1] = 0.25F;
    builder.set_f32("spatial.blocks.0.gamma", gamma0);

    // On Red patch, head_normed[0] ~ +7.94 (vs 0 on non-Red); same for ch 2 (Green) & ch 4 (Blue).
    std::vector<float> head_w(16U * 128U, 0.0F);
    std::vector<float> head_b(16U, -4.0F);
    for (std::size_t sub = 0; sub < 4U; ++sub) {
        head_w[(0U * 4U + sub) * 128U + 0U] = 1.0F;  // ch 0: text_core
        head_w[(1U * 4U + sub) * 128U + 0U] = suppress_text_full ? 0.0F : 1.0F;  // ch 1: text_full
        head_w[(2U * 4U + sub) * 128U + 2U] = 1.0F;  // ch 2: face
        head_w[(3U * 4U + sub) * 128U + 4U] = 1.0F;  // ch 3: chat_hud
    }
    builder.set_f32("spatial.head.weight", head_w);
    builder.set_f32("spatial.head.bias", head_b);
}

// Configures analytical ShotChapterNet weights driven by the exact 16-D temporal stats:
//   st[2] (idx 98)  = dark_frac = mean(luma < 0.06)
//   st[5] (idx 101) = l1_prev1
//   st[8] (idx 104) = mean_R
void configure_analytical_temporal_weights(SyntheticFfnvBuilder& builder) {
    // Symmetric pairs keep zero mean across 128 channels after GELU:
    //   Use large positive bias shift (+4.0) on pairs so GELU(4 + delta) ~ 4 + delta linearly,
    //   paired with negative bias? Wait: GELU(-4) ~ 0, NOT -4!
    //   Instead, put +S * feature in ch k and +S * (1 - feature) in ch (k+1), plus a large
    //   zero-mean anchor (+20 in ch 10..17, -20 in ch 18..25, wait: GELU(-20) = 0!).
    //   Better yet: GELU(x) >= 0 for x >= 0 and GELU(0) = 0!
    //   If ONLY ONE channel is active at a time or we set frame_norm.weight = 0 and use
    //   frame_norm.bias? No, frame_norm.bias is constant across frames!
    //   Look how clean GELU + LayerNorm is with 3 active channels and 125 zero channels:
    //   Put constant +1.0 in ch 0 (via frame_proj.bias[0] = +4.0 -> GELU(4) = 3.9999),
    //   dark_frac * 4.0 in ch 1 (GELU(4*d)), l1_prev1 * 6.0 in ch 2, and
    //   GELU(4*(l1_prev1 + mean_R - 1.1)) in ch 3!
    //   Because 124 of 128 channels are 0, mean is tiny (< 0.1) and ch 0 (= 4.0) keeps
    //   std bounded in [0.35, 0.65], so LayerNorm preserves exact positive contrast on ch 1, 2, 3!
    std::vector<float> fp_w(128U * 112U, 0.0F);
    std::vector<float> fp_b(128U, -8.0F);  // GELU(-8) == 0 for unused channels 4..127!

    fp_b[0] = 4.0F;  // Constant positive reference channel (~4.0)

    // ch 1: linear in dark_frac (shifted by +2.0 so GELU(2 + 4*dark_frac) ~ 2 + 4*dark_frac)
    fp_w[1U * 112U + (96U + 2U)] = 4.0F;
    fp_b[1] = 2.0F;

    // ch 2: shot_cut signal from l1_prev1 (fires when l1_prev1 >= 0.35 and NOT dark)
    fp_w[2U * 112U + (96U + 5U)] = 8.0F;
    fp_w[2U * 112U + (96U + 2U)] = -8.0F;
    fp_b[2] = -1.5F;

    // ch 3: chapter signal requiring BOTH l1_prev1 >= 0.35 AND high mean_R >= 0.6
    fp_w[3U * 112U + (96U + 5U)] = 6.0F;
    fp_w[3U * 112U + (96U + 8U)] = 6.0F;
    fp_w[3U * 112U + (96U + 2U)] = -8.0F;
    fp_b[3] = -5.5F;

    builder.set_f32("temporal.frame_proj.weight", fp_w);
    builder.set_f32("temporal.frame_proj.bias", fp_b);

    // Let head read normed ch 1 (dead_air), ch 2 (shot_cut), ch 3 (chapter) relative to ch 0!
    // Notice: (z[k] - alpha * z[0]) cancels BOTH LayerNorm's 1/std scaling AND mean shift:
    //   z[1] - ((2 + 4*0.475)/4) * z[0] = ((2 + 4*d - m)/s) - 0.975 * ((4 - m)/s)
    //   At m ~ 0.06, s ~ 0.45: exact monotonic threshold in dark_frac d!
    std::vector<float> head_w(3U * 128U, 0.0F);
    std::vector<float> head_b(3U, 0.0F);

    // Row 0: shot_cut_prob -> high (> 0.9) when ch 2 > 0, low (< 0.05) when ch 2 == 0
    head_w[0U * 128U + 2U] = 1.5F;
    head_b[0] = -3.5F;

    // Row 1: chapter_prob -> high (> 0.9) when ch 3 > 0, low (< 0.05) when ch 3 == 0
    head_w[1U * 128U + 3U] = 1.5F;
    head_b[1] = -3.5F;

    // Row 2: dead_air_prob -> calibrated via (z[1] - 0.975 * z[0]) so:
    //   dark_frac = 0.00 -> logit < -3.5 (prob < 0.03)
    //   dark_frac = 0.47 -> logit ~ -0.10 (prob ~ 0.475, strictly in [0.40, 0.55) hold band!)
    //   dark_frac = 1.00 -> logit > +3.5 (prob > 0.97)
    head_w[2U * 128U + 1U] = 1.0F;
    head_w[2U * 128U + 0U] = -0.975F;
    head_b[2] = 0.0F;

    builder.set_f32("temporal.head.weight", head_w);
    builder.set_f32("temporal.head.bias", head_b);
}

struct PoisonBundleCase {
    const char* label;
    std::function<std::vector<std::byte>()> make_bytes;
};

class VisionSuitePoisonParamTest : public ::testing::TestWithParam<PoisonBundleCase> {};

TEST_P(VisionSuitePoisonParamTest, RejectsMalformedOrCorruptBundleWithoutMutatingPriorState) {
    ScopedTempDir sandbox("neural_poison");

    // First load a valid bundle so we also verify the strong error guarantee
    // (failed reload must leave prior loaded model & model_id intact).
    SyntheticFfnvBuilder valid_builder;
    const auto valid_raw = valid_builder.serialize_raw(/*stream_absolute_offsets=*/true);
    const std::string expected_id = sha256_hex_of(valid_raw);
    const fs::path valid_path = sandbox.write_bytes("valid.ffnv", wrap_ffnz(valid_raw));

    neural::VisionSuite suite;
    ASSERT_TRUE(suite.load(valid_path));
    ASSERT_TRUE(suite.is_loaded());
    ASSERT_EQ(suite.model_id(), expected_id);

    const auto& param = GetParam();
    const std::vector<std::byte> poison_bytes = param.make_bytes();
    const fs::path poison_path = sandbox.write_bytes("poison.ffnv", poison_bytes);

    EXPECT_FALSE(suite.load(poison_path)) << "Case failed to reject: " << param.label;
    EXPECT_TRUE(suite.is_loaded()) << "Failed load destroyed prior valid state in: " << param.label;
    EXPECT_EQ(suite.model_id(), expected_id) << "Prior model_id mutated in: " << param.label;

    neural::VisionSuite fresh;
    EXPECT_FALSE(fresh.load(poison_path)) << "Fresh suite accepted poison case: " << param.label;
    EXPECT_FALSE(fresh.is_loaded());
    EXPECT_TRUE(fresh.model_id().empty());
}

std::vector<PoisonBundleCase> build_poison_cases() {
    const auto base_raw = SyntheticFfnvBuilder{}.serialize_raw(true);
    const auto base_ffnz = wrap_ffnz(base_raw);

    std::vector<PoisonBundleCase> cases;

    cases.push_back({"EmptyFile", [] { return std::vector<std::byte>{}; }});

    cases.push_back({"TruncatedOuterHeader47B", [base_ffnz] {
                         return std::vector<std::byte>(base_ffnz.begin(), base_ffnz.begin() + 47);
                     }});

    cases.push_back({"OuterHeaderOnlyNoZlibPayload", [base_ffnz] {
                         return std::vector<std::byte>(base_ffnz.begin(), base_ffnz.begin() + 48);
                     }});

    cases.push_back({"BadOuterMagicFFMS", [base_ffnz] {
                         auto b = base_ffnz;
                         b[2] = std::byte{'M'};
                         b[3] = std::byte{'S'};
                         return b;
                     }});

    cases.push_back({"OuterVersionZero", [base_ffnz] {
                         auto b = base_ffnz;
                         write_le_u32(b, 4U, 0U);
                         return b;
                     }});

    cases.push_back({"OuterVersionTwo", [base_ffnz] {
                         auto b = base_ffnz;
                         write_le_u32(b, 4U, 2U);
                         return b;
                     }});

    cases.push_back({"ZeroUncompressedBytes", [base_ffnz] {
                         auto b = base_ffnz;
                         write_le_u64(b, 8U, 0ULL);
                         return b;
                     }});

    cases.push_back({"ExcessiveUncompressedBytesOver256MiB", [base_ffnz] {
                         auto b = base_ffnz;
                         write_le_u64(b, 8U, (256ULL * 1024ULL * 1024ULL) + 16ULL);
                         return b;
                     }});

    cases.push_back({"CorruptZlibPayload", [base_ffnz] {
                         auto b = base_ffnz;
                         for (std::size_t i = 48U; i < std::min<std::size_t>(b.size(), 80U); ++i) {
                             b[i] ^= std::byte{0xFF};
                         }
                         return b;
                     }});

    cases.push_back({"TruncatedZlibPayload", [base_ffnz] {
                         return std::vector<std::byte>(
                             base_ffnz.begin(), base_ffnz.end() - static_cast<std::ptrdiff_t>(12));
                     }});

    cases.push_back({"TrailingGarbageAfterZlibStreamEnd", [base_ffnz] {
                         auto b = base_ffnz;
                         b.push_back(std::byte{0xAB});
                         return b;
                     }});

    cases.push_back({"DeclaredUncompressedLargerThanZlibStream", [base_ffnz, base_raw] {
                         auto b = base_ffnz;
                         write_le_u64(b, 8U, static_cast<std::uint64_t>(base_raw.size() + 64U));
                         return b;
                     }});

    cases.push_back({"DeclaredUncompressedSmallerThanZlibStream", [base_ffnz, base_raw] {
                         auto b = base_ffnz;
                         write_le_u64(b, 8U, static_cast<std::uint64_t>(base_raw.size() - 16U));
                         return b;
                     }});

    cases.push_back({"Sha256BitFlip", [base_ffnz] {
                         auto b = base_ffnz;
                         b[31] ^= std::byte{0x01};
                         return b;
                     }});

    cases.push_back({"BadInnerMagic", [base_raw] {
                         auto r = base_raw;
                         r[3] = std::byte{'Z'};
                         return wrap_ffnz(r);
                     }});

    cases.push_back({"InnerVersionZero", [base_raw] {
                         auto r = base_raw;
                         write_le_u32(r, 4U, 0U);
                         return wrap_ffnz(r);
                     }});

    cases.push_back({"InnerVersionNinetyNine", [base_raw] {
                         auto r = base_raw;
                         write_le_u32(r, 4U, 99U);
                         return wrap_ffnz(r);
                     }});

    cases.push_back({"ZeroTensorCount", [base_raw] {
                         auto r = base_raw;
                         write_le_u32(r, 8U, 0U);
                         return wrap_ffnz(r);
                     }});

    cases.push_back({"ExcessiveTensorCountOver4096", [base_raw] {
                         auto r = base_raw;
                         write_le_u32(r, 8U, 4097U);
                         return wrap_ffnz(r);
                     }});

    cases.push_back({"EmptyTensorNameLength", [] {
                         std::vector<std::byte> r;
                         r.push_back(std::byte{'F'});
                         r.push_back(std::byte{'F'});
                         r.push_back(std::byte{'N'});
                         r.push_back(std::byte{'V'});
                         append_le_u32(r, 1U);
                         append_le_u32(r, 1U);
                         append_le_u16(r, 0U);
                         r.resize(64U, std::byte{0});
                         return wrap_ffnz(r);
                     }});

    cases.push_back({"NonAsciiTensorName", [] {
                         SyntheticFfnvBuilder b;
                         b.add_raw_tensor("bad\x7Fname", {4U});
                         return b.build_ffnz();
                     }});

    cases.push_back({"DuplicateTensorName", [base_raw] {
                         // Construct a 2-tensor stream with identical names.
                         std::vector<std::byte> r;
                         r.push_back(std::byte{'F'});
                         r.push_back(std::byte{'F'});
                         r.push_back(std::byte{'N'});
                         r.push_back(std::byte{'V'});
                         append_le_u32(r, 1U);
                         append_le_u32(r, 2U);
                         for (int i = 0; i < 2; ++i) {
                             append_le_u16(r, 3U);
                             r.push_back(std::byte{'d'});
                             r.push_back(std::byte{'u'});
                             r.push_back(std::byte{'p'});
                             r.push_back(std::byte{1});
                             append_le_u32(r, 8U);
                             append_le_u64(r, static_cast<std::uint64_t>(64 + i * 16));
                             append_le_u64(r, 16ULL);
                         }
                         r.resize(96U, std::byte{0});
                         return wrap_ffnz(r);
                     }});

    cases.push_back({"NdimZeroRejected", [] {
                         std::vector<std::byte> r;
                         r.push_back(std::byte{'F'});
                         r.push_back(std::byte{'F'});
                         r.push_back(std::byte{'N'});
                         r.push_back(std::byte{'V'});
                         append_le_u32(r, 1U);
                         append_le_u32(r, 1U);
                         append_le_u16(r, 4U);
                         r.push_back(std::byte{'t'});
                         r.push_back(std::byte{'e'});
                         r.push_back(std::byte{'s'});
                         r.push_back(std::byte{'t'});
                         r.push_back(std::byte{0});  // ndim == 0
                         append_le_u64(r, 32ULL);
                         append_le_u64(r, 2ULL);
                         r.resize(64U, std::byte{0});
                         return wrap_ffnz(r);
                     }});

    cases.push_back({"NdimFiveRejected", [] {
                         SyntheticFfnvBuilder b;
                         b.add_raw_tensor("extra.rank5", {1U, 1U, 1U, 1U, 2U});
                         return b.build_ffnz();
                     }});

    cases.push_back({"UnalignedDataOffsetNot16ByteMultiple", [base_raw] {
                         auto r = base_raw;
                         // First entry: "spatial.stem.weight" (19 bytes), ndim=2 -> offset sits at
                         // 12 + 2 + 19 + 1 + 8 = 42.
                         write_le_u64(r, 42U, 8192ULL + 8ULL);
                         return wrap_ffnz(r);
                     }});

    cases.push_back({"DataNbytesMismatchWithShape", [base_raw] {
                         auto r = base_raw;
                         write_le_u64(r, 50U, 32ULL);  // wrong nbytes for [128, 192]
                         return wrap_ffnz(r);
                     }});

    cases.push_back({"OutOfBoundsTensorSpan", [base_raw] {
                         auto r = base_raw;
                         write_le_u64(r, 42U, static_cast<std::uint64_t>(r.size()));
                         return wrap_ffnz(r);
                     }});

    cases.push_back({"OverlappingTensorByteRanges", [base_raw] {
                         auto r = base_raw;
                         // Copy entry 0's offset into entry 1 ("spatial.stem.bias") so both overlap!
                         // Entry 0 ends at 42 + 16 = 58.
                         // Entry 1: name_len(2) + "spatial.stem.bias"(17) + ndim(1) + shape(4) = 24 -> offset at 82.
                         std::uint64_t off0 = 0;
                         for (unsigned i = 0; i < 8U; ++i) {
                             off0 |= static_cast<std::uint64_t>(std::to_integer<std::uint8_t>(r[42U + i]))
                                     << (i * 8U);
                         }
                         write_le_u64(r, 82U, off0);
                         return wrap_ffnz(r);
                     }});

    cases.push_back({"MissingSpatialHeadTensor", [] {
                         SyntheticFfnvBuilder b;
                         b.erase_tensor("spatial.head.weight");
                         return b.build_ffnz();
                     }});

    cases.push_back({"MissingGlyphEmbHeadTensor", [] {
                         SyntheticFfnvBuilder b;
                         b.erase_tensor("glyph.emb_head.weight");
                         return b.build_ffnz();
                     }});

    cases.push_back({"MissingTemporalHeadTensor", [] {
                         SyntheticFfnvBuilder b;
                         b.erase_tensor("temporal.head.weight");
                         return b.build_ffnz();
                     }});

    cases.push_back({"WrongSpatialStemShape", [] {
                         SyntheticFfnvBuilder b;
                         b.reshape_tensor("spatial.stem.weight", {128U, 128U});
                         return b.build_ffnz();
                     }});

    cases.push_back({"WrongGlyphPosEmbedShape", [] {
                         SyntheticFfnvBuilder b;
                         b.reshape_tensor("glyph.pos_embed", {145U, 128U});
                         return b.build_ffnz();
                     }});

    cases.push_back({"WrongTemporalConvKernelShape", [] {
                         SyntheticFfnvBuilder b;
                         b.reshape_tensor("temporal.blocks.0.conv_w", {3U, 128U, 128U});
                         return b.build_ffnz();
                     }});

    cases.push_back({"Fp16PositiveInfWeightRejected", [] {
                         SyntheticFfnvBuilder b;
                         b.require("glyph.cls_head.bias").fp16_data[0] = 0x7C00U;  // +Inf
                         return b.build_ffnz();
                     }});

    cases.push_back({"Fp16NegativeInfWeightRejected", [] {
                         SyntheticFfnvBuilder b;
                         b.require("temporal.head.bias").fp16_data[1] = 0xFC00U;  // -Inf
                         return b.build_ffnz();
                     }});

    cases.push_back({"Fp16NanWeightRejected", [] {
                         SyntheticFfnvBuilder b;
                         b.require("spatial.head.bias").fp16_data[0] = 0x7E00U;  // quiet NaN
                         return b.build_ffnz();
                     }});

    return cases;
}

INSTANTIATE_TEST_SUITE_P(
    FfnvPoisonMatrix,
    VisionSuitePoisonParamTest,
    ::testing::ValuesIn(build_poison_cases()),
    [](const ::testing::TestParamInfo<PoisonBundleCase>& info) {
        return std::string(info.param.label);
    });

TEST(VisionSuiteLifecycleTest, UnloadedGuardsUnicodeLoadAndMoveSemantics) {
    neural::VisionSuite unloaded;
    EXPECT_FALSE(unloaded.is_loaded());
    EXPECT_TRUE(unloaded.model_id().empty());

    std::array<std::uint8_t, 64U * 36U * 3U> dummy_bgr{};
    EXPECT_TRUE(unloaded.detect_regions(dummy_bgr.data(), 64, 36, 64 * 3).empty());
    const auto unloaded_glyph = unloaded.verify_and_embed_crop(dummy_bgr.data(), 64, 36, 64 * 3);
    EXPECT_FLOAT_EQ(unloaded_glyph.text_prob, 0.0F);
    for (float v : unloaded_glyph.embedding) {
        EXPECT_FLOAT_EQ(v, 0.0F);
    }

    const auto fb = make_solid_frame(64, 36, 0.0, 128, 128, 128);
    EXPECT_TRUE(unloaded.analyze_timeline(std::span{&fb, 1U}).empty());

    ScopedTempDir sandbox("neural_unicode");
    EXPECT_FALSE(unloaded.load(sandbox.child("does_not_exist.ffnv")));
    EXPECT_FALSE(unloaded.load(sandbox.path()));  // directory, not regular file

    // Verify both stream-absolute and 0-based blob-relative offsets + Unicode path loading.
    SyntheticFfnvBuilder builder;
    const auto raw_abs = builder.serialize_raw(/*stream_absolute_offsets=*/true);
    const auto raw_rel = builder.serialize_raw(/*stream_absolute_offsets=*/false);
    const fs::path unicode_dir = sandbox.create_subdir(u8"モデル_café_weights");
    const fs::path abs_path = unicode_dir / test_support::path_from_u8(u8"vision_abs_動画.ffnv");
    const fs::path rel_path = unicode_dir / test_support::path_from_u8(u8"vision_rel_動画.ffnv");

    {
        const auto bytes_abs = wrap_ffnz(raw_abs);
        std::ofstream out(abs_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes_abs.data()),
                  static_cast<std::streamsize>(bytes_abs.size()));
    }
    {
        const auto bytes_rel = wrap_ffnz(raw_rel);
        std::ofstream out(rel_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes_rel.data()),
                  static_cast<std::streamsize>(bytes_rel.size()));
    }

    neural::VisionSuite s_abs;
    ASSERT_TRUE(s_abs.load(abs_path));
    EXPECT_EQ(s_abs.model_id(), sha256_hex_of(raw_abs));

    neural::VisionSuite s_rel;
    ASSERT_TRUE(s_rel.load(rel_path));
    EXPECT_EQ(s_rel.model_id(), sha256_hex_of(raw_rel));

    // Move construction and move assignment preserve loaded model_id cleanly.
    const std::string expected_id = s_abs.model_id();
    neural::VisionSuite moved_ctor(std::move(s_abs));
    EXPECT_TRUE(moved_ctor.is_loaded());
    EXPECT_EQ(moved_ctor.model_id(), expected_id);

    neural::VisionSuite moved_assign;
    moved_assign = std::move(moved_ctor);
    EXPECT_TRUE(moved_assign.is_loaded());
    EXPECT_EQ(moved_assign.model_id(), expected_id);

    // Invalid image dimensions / null pointer / short stride guards on loaded suite.
    EXPECT_TRUE(moved_assign.detect_regions(nullptr, 64, 36, 192).empty());
    EXPECT_TRUE(moved_assign.detect_regions(dummy_bgr.data(), 0, 36, 192).empty());
    EXPECT_TRUE(moved_assign.detect_regions(dummy_bgr.data(), 64, -1, 192).empty());
    EXPECT_TRUE(moved_assign.detect_regions(dummy_bgr.data(), 64, 36, 191).empty());
    EXPECT_TRUE(moved_assign.detect_regions(dummy_bgr.data(), 64, 36, 192, 0U).empty());
    EXPECT_TRUE(
        moved_assign
            .detect_regions(dummy_bgr.data(), 64, 36, 192, neural::kMaskAll, std::numeric_limits<float>::quiet_NaN())
            .empty());

    const auto bad_glyph = moved_assign.verify_and_embed_crop(nullptr, 64, 36, 192);
    EXPECT_FLOAT_EQ(bad_glyph.text_prob, 0.0F);
    const auto short_stride_glyph = moved_assign.verify_and_embed_crop(dummy_bgr.data(), 64, 36, 190);
    EXPECT_FLOAT_EQ(short_stride_glyph.text_prob, 0.0F);
}

TEST(VisionSuiteGlyphTest, AnalyticalForwardParityAndVerticalTategakiRotationInvariance) {
    ScopedTempDir sandbox("neural_glyph");
    SyntheticFfnvBuilder builder;

    // Closed-form analytical setup on [48, 192]:
    //   stem row 0 = +1/64 over R, row 1 = -1/64 over R -> for uniform R=255 (r_n = +1.0)
    //   across full 192x48 crop:
    //     tok[t] = [+1, -1, 0, ..., 0]
    //     mean = 0, var = 2 / 128 = 0.015625
    //     inv_std = 1 / sqrt(0.015625 + 1e-5) = 7.9974412
    //     cls_logit = 0.25 * 7.9974412 = +1.9993603 -> sigmoid = 0.8807299
    std::vector<float> stem_w(128U * 192U, 0.0F);
    for (std::size_t k = 0; k < 64U; ++k) {
        stem_w[0U * 192U + k] = 1.0F / 64.0F;
        stem_w[1U * 192U + k] = -1.0F / 64.0F;
    }
    builder.set_f32("glyph.stem.weight", stem_w);

    std::vector<float> cls_w(128U, 0.0F);
    cls_w[0] = 0.25F;
    builder.set_f32("glyph.cls_head.weight", cls_w);

    std::vector<float> emb_w(128U * 128U, 0.0F);
    emb_w[0U * 128U + 0U] = 1.0F;
    emb_w[1U * 128U + 1U] = 1.0F;
    std::vector<float> emb_b(128U, 0.0F);
    emb_b[2] = 6.0F;
    builder.set_f32("glyph.emb_head.weight", emb_w);
    builder.set_f32("glyph.emb_head.bias", emb_b);

    neural::VisionSuite suite;
    ASSERT_TRUE(suite.load(sandbox.write_bytes("glyph_exact.ffnv", builder.build_ffnz())));

    const auto red_crop = make_solid_frame(192, 48, 0.0, 255, 0, 0);
    const auto res_hi = suite.verify_and_embed_crop(red_crop.bgr24.data(), 192, 48, 192 * 3);

    const double u0 = 1.0 / std::sqrt((2.0 / 128.0) + 1.0e-5);
    const double expected_prob_hi = 1.0 / (1.0 + std::exp(-0.25 * u0));
    const double emb_norm = std::sqrt(u0 * u0 + u0 * u0 + 36.0);
    EXPECT_NEAR(res_hi.text_prob, static_cast<float>(expected_prob_hi), 1.5e-3F);
    EXPECT_NEAR(res_hi.embedding[0], static_cast<float>(u0 / emb_norm), 1.5e-3F);
    EXPECT_NEAR(res_hi.embedding[1], static_cast<float>(-u0 / emb_norm), 1.5e-3F);
    EXPECT_NEAR(res_hi.embedding[2], static_cast<float>(6.0 / emb_norm), 1.5e-3F);

    double l2_sq = 0.0;
    for (float v : res_hi.embedding) {
        l2_sq += static_cast<double>(v) * static_cast<double>(v);
    }
    EXPECT_NEAR(std::sqrt(l2_sq), 1.0, 1.0e-5);

    const auto dark_crop = make_solid_frame(192, 48, 0.0, 0, 0, 0);
    const auto res_lo = suite.verify_and_embed_crop(dark_crop.bgr24.data(), 192, 48, 192 * 3);
    const double expected_prob_lo = 1.0 / (1.0 + std::exp(+0.25 * u0));
    EXPECT_NEAR(res_lo.text_prob, static_cast<float>(expected_prob_lo), 1.5e-3F);

    // Second bundle with position-sensitive pos_embed + axial projections + attention pool
    // to prove 90-degree clockwise vertical Japanese (tategaki, H > 1.35 * W) rotation.
    SyntheticFfnvBuilder pos_builder;
    for (std::size_t k = 0; k < 64U; ++k) {
        stem_w[2U * 192U + k] = (k < 32U) ? (1.0F / 32.0F) : (-1.0F / 32.0F);
    }
    pos_builder.set_f32("glyph.stem.weight", stem_w);

    std::vector<float> pos_emb(144U * 128U, 0.0F);
    for (std::size_t t = 0; t < 144U; ++t) {
        const std::size_t col = t % 24U;
        if (col < 8U) {
            pos_emb[t * 128U + 3U] = 3.0F;
            pos_emb[t * 128U + 4U] = -3.0F;
        }
    }
    pos_builder.set_f32("glyph.pos_embed", pos_emb);

    std::vector<float> attn_w(128U, 0.0F);
    attn_w[3] = 2.0F;
    pos_builder.set_f32("glyph.attn_pool.weight", attn_w);

    std::vector<float> pos_cls_w(128U, 0.0F);
    pos_cls_w[0] = 0.6F;
    pos_builder.set_f32("glyph.cls_head.weight", pos_cls_w);

    std::vector<float> pos_emb_w(128U * 128U, 0.0F);
    for (std::size_t d = 0; d < 128U; ++d) {
        pos_emb_w[d * 128U + d] = 1.0F;
    }
    pos_builder.set_f32("glyph.emb_head.weight", pos_emb_w);

    ASSERT_TRUE(suite.load(sandbox.write_bytes("glyph_tategaki.ffnv", pos_builder.build_ffnz())));

    // Build an asymmetric horizontal glyph strip (W=160, H=40): bright Red ONLY on left quarter
    // (c < 40) where pos_embed selects attention weight, dark on right three-quarters (c >= 40).
    cv::Mat horiz(40, 160, CV_8UC3);
    for (int r = 0; r < horiz.rows; ++r) {
        auto* row = horiz.ptr<cv::Vec3b>(r);
        for (int c = 0; c < horiz.cols; ++c) {
            const auto red = static_cast<std::uint8_t>((c < 45) ? 250 : 5);
            const auto grn = static_cast<std::uint8_t>((r < 14) ? 220 : 30);
            const auto blu = static_cast<std::uint8_t>((c % 17 < 8) ? 240 : 15);
            row[c] = cv::Vec3b(blu, grn, red);
        }
    }

    // Rotate 90 degrees counter-clockwise to form a vertical tategaki column (W=40, H=160, H/W = 4.0 > 1.35).
    // VisionSuite::verify_and_embed_crop must rotate 90 degrees clockwise back to horiz!
    cv::Mat vert_ccw;
    cv::rotate(horiz, vert_ccw, cv::ROTATE_90_COUNTERCLOCKWISE);
    ASSERT_EQ(vert_ccw.cols, 40);
    ASSERT_EQ(vert_ccw.rows, 160);

    // Control: 90 degrees clockwise vertical image (upside-down after CW unrotation) must differ!
    cv::Mat vert_cw_flipped;
    cv::rotate(horiz, vert_cw_flipped, cv::ROTATE_90_CLOCKWISE);

    const auto g_horiz = suite.verify_and_embed_crop(
        horiz.data, horiz.cols, horiz.rows, static_cast<int>(horiz.step[0]));
    const auto g_vert = suite.verify_and_embed_crop(
        vert_ccw.data, vert_ccw.cols, vert_ccw.rows, static_cast<int>(vert_ccw.step[0]));
    const auto g_flipped = suite.verify_and_embed_crop(
        vert_cw_flipped.data,
        vert_cw_flipped.cols,
        vert_cw_flipped.rows,
        static_cast<int>(vert_cw_flipped.step[0]));

    EXPECT_NEAR(g_horiz.text_prob, g_vert.text_prob, 1.0e-5F);
    EXPECT_GT(cosine_sim(g_horiz.embedding, g_vert.embedding), 0.99999F);
    EXPECT_GT(std::abs(g_horiz.text_prob - g_flipped.text_prob), 1.0e-2F);
}

TEST(VisionSuiteSpatialTest, DbUnshrinkClassPaddingIouMergingMaskFilterAndTextFullGate) {
    ScopedTempDir sandbox("neural_spatial");
    SyntheticFfnvBuilder builder;
    configure_analytical_spatial_weights(builder, /*suppress_text_full=*/false);

    neural::VisionSuite suite;
    ASSERT_TRUE(suite.load(sandbox.write_bytes("spatial_ok.ffnv", builder.build_ffnz())));

    // 1280 x 768 = exact 2x of 640 x 384, so 1 stem patch (8x8 in 640x384) = 16x16 px in 1280x768,
    // and 1 output grid cell in [96, 160] = 8x8 px in 1280x768.
    constexpr int kImgW = 1280;
    constexpr int kImgH = 768;
    cv::Mat canvas(kImgH, kImgW, CV_8UC3, cv::Scalar(0, 0, 0));

    // 1) Red Text core block: patches pc in [20..29] (x=[320..480), w=160), pr in [10..13] (y=[160..224), h=64)
    //    Center = (400, 192). DB unshrink (1.54x, 1.62x):
    //      w' = 160 * 1.54 = 246.4 -> [276.8, 523.2] -> floor/ceil [276, 524], width = 248
    //      h' = 64  * 1.62 = 103.68 -> [140.16, 243.84] -> floor/ceil [140, 244], height = 104
    cv::rectangle(canvas, cv::Rect(320, 160, 160, 64), cv::Scalar(0, 0, 255), cv::FILLED);

    // 2) Green Face block: patches pc in [50..54] (x=[800..880), w=80), pr in [20..23] (y=[320..384), h=64)
    //    Center = (840, 352). 1.15x pad:
    //      w' = 80 * 1.15 = 92.0 -> [794, 886], width = 92
    //      h' = 64 * 1.15 = 73.6 -> [315.2, 388.8] -> [315, 389], height = 74
    cv::rectangle(canvas, cv::Rect(800, 320, 80, 64), cv::Scalar(0, 255, 0), cv::FILLED);

    // 3) Blue ChatHud block: patches pc in [5..12] (x=[80..208), w=128), pr in [30..35] (y=[480..576), h=96)
    //    Center = (144, 528). 1.15x pad:
    //      w' = 128 * 1.15 = 147.2 -> [70.4, 217.6] -> [70, 218], width = 148
    //      h' = 96  * 1.15 = 110.4 -> [472.8, 583.2] -> [472, 584], height = 112
    cv::rectangle(canvas, cv::Rect(80, 480, 128, 96), cv::Scalar(255, 0, 0), cv::FILLED);

    const auto all_boxes = suite.detect_regions(
        canvas.data, kImgW, kImgH, static_cast<int>(canvas.step[0]), neural::kMaskAll, 0.50F);
    ASSERT_EQ(all_boxes.size(), 3U);

    const auto find_kind = [&](neural::RegionClass kind) -> const neural::DetectedBox* {
        for (const auto& b : all_boxes) {
            if (b.kind == kind) {
                return &b;
            }
        }
        return nullptr;
    };

    const auto* text_box = find_kind(neural::RegionClass::Text);
    ASSERT_NE(text_box, nullptr);
    EXPECT_NEAR(text_box->x, 276, 1);
    EXPECT_NEAR(text_box->y, 140, 1);
    EXPECT_NEAR(text_box->width, 248, 2);
    EXPECT_NEAR(text_box->height, 104, 2);
    EXPECT_GT(text_box->confidence, 0.90F);

    const auto* face_box = find_kind(neural::RegionClass::Face);
    ASSERT_NE(face_box, nullptr);
    EXPECT_NEAR(face_box->x, 794, 1);
    EXPECT_NEAR(face_box->y, 315, 1);
    EXPECT_NEAR(face_box->width, 92, 2);
    EXPECT_NEAR(face_box->height, 74, 2);
    EXPECT_GT(face_box->confidence, 0.90F);

    const auto* chat_box = find_kind(neural::RegionClass::ChatHud);
    ASSERT_NE(chat_box, nullptr);
    EXPECT_NEAR(chat_box->x, 70, 1);
    EXPECT_NEAR(chat_box->y, 472, 1);
    EXPECT_NEAR(chat_box->width, 148, 2);
    EXPECT_NEAR(chat_box->height, 112, 2);
    EXPECT_GT(chat_box->confidence, 0.90F);

    // Class-mask filtering isolates requested subsets cleanly.
    const auto only_face = suite.detect_regions(
        canvas.data, kImgW, kImgH, static_cast<int>(canvas.step[0]), neural::kMaskFace, 0.50F);
    ASSERT_EQ(only_face.size(), 1U);
    EXPECT_EQ(only_face[0].kind, neural::RegionClass::Face);

    const auto text_and_chat = suite.detect_regions(
        canvas.data,
        kImgW,
        kImgH,
        static_cast<int>(canvas.step[0]),
        neural::kMaskText | neural::kMaskChatHud,
        0.50F);
    ASSERT_EQ(text_and_chat.size(), 2U);

    // Overlapping Text boxes (IoU >= 0.35 after 1.54x unshrink) merge into ONE union box:
    cv::Mat merge_canvas(kImgH, kImgW, CV_8UC3, cv::Scalar(0, 0, 0));
    // Two 128x64 Red cores separated by only 16px (1 patch):
    //   Left core  [160, 288) -> unshrunk [125.44, 322.56]
    //   Right core [304, 432) -> unshrunk [269.44, 466.56], wait: overlap = 53.12 / 341.12 = 0.155
    //   Use two taller overlapping L/U or adjacent 160px cores with vertical shift so 8-conn
    //   keeps them separate while 1.62x vertical unshrink gives IoU > 0.45!
    //   Core A: x=[320..640) (w=320), y=[160..224) (h=64) -> unshrunk y=[140.16..243.84]
    //   Core B: x=[320..640) (w=320), y=[240..304) (h=64, 16px gap = 2 grid rows -> separate 8-conn!)
    //     unshrunk Core A y=[140.16..243.84], wait: overlap with Core B y=[220.16..323.84] is 23.68px.
    //   Even larger vertical cores: h=128 (pr=[8..15], y=[128..256)) and pr=[17..24] (y=[272..400), 16px gap!):
    //     Core A unshrunk h = 207.36 -> y=[88.32, 295.68]
    //     Core B unshrunk h = 207.36 -> y=[232.32, 439.68]
    //     Wait: overlap = 63.36 / 351.36 = 0.18. What if Core B is nested inside a C-shape?
    //     Wait: in a U-shape around a smaller inner core (separated by 16px gap on all sides!):
    //       Outer U-core spans x=[320..640), y=[160..416) (hollow center x=[368..592), y=[208..368))
    //       Inner core spans x=[384..576), y=[224..352) -> after 1.54x/1.62x unshrink, inner box
    //       covers ~70% of outer box area (IoU > 0.55) while 8-connected components are disjoint!
    // Outer hollow ring [320, 160, 320, 256] with 16px-thick frame + 16px black moat +
    // inner core [352, 192, 256, 192]: 8-connected components are disjoint, while unshrunk
    // boxes have exact area ratio (256 * 192) / (320 * 256) = 0.60 >= 0.35 -> must merge!
    cv::rectangle(merge_canvas, cv::Rect(320, 160, 320, 256), cv::Scalar(0, 0, 255), cv::FILLED);
    cv::rectangle(merge_canvas, cv::Rect(336, 176, 288, 224), cv::Scalar(0, 0, 0), cv::FILLED);
    cv::rectangle(merge_canvas, cv::Rect(352, 192, 256, 192), cv::Scalar(0, 0, 255), cv::FILLED);

    const auto merged_boxes = suite.detect_regions(
        merge_canvas.data, kImgW, kImgH, static_cast<int>(merge_canvas.step[0]), neural::kMaskText, 0.50F);
    ASSERT_EQ(merged_boxes.size(), 1U) << "Disjoint components with IoU >= 0.35 must merge";

    // Verify Text-full gate: if text_core fires (> 0.95) but mean(text_full) < score_threshold,
    // Text candidates are rejected while Face & ChatHud still fire!
    SyntheticFfnvBuilder gated_builder;
    configure_analytical_spatial_weights(gated_builder, /*suppress_text_full=*/true);
    ASSERT_TRUE(suite.load(sandbox.write_bytes("spatial_gated.ffnv", gated_builder.build_ffnz())));

    const auto gated_boxes = suite.detect_regions(
        canvas.data, kImgW, kImgH, static_cast<int>(canvas.step[0]), neural::kMaskAll, 0.50F);
    ASSERT_EQ(gated_boxes.size(), 2U);
    for (const auto& b : gated_boxes) {
        EXPECT_NE(b.kind, neural::RegionClass::Text);
    }
}

TEST(VisionSuiteTemporalTest, DilatedReceptiveFieldHysteresisSplitPointsAndDeadAirOnMp4) {
    ScopedTempDir sandbox("neural_temporal");

    // Part A: Verify exact dilated 1D-conv tap indexing (d = 1, 2, 4, 8) on a 25-step sequence
    // with an impulse at t = 12. Setting tap k=0 (shift = -2*d) in block 3 (d = 8, shift = -16 ->
    // out-of-bounds for t=12, in-bounds at t = 12 + 16? Wait: src_t = t + (k - 2)*d = t - 16,
    // so impulse at src_t = 4 appears at output t = 4 + 16 = 20!).
    {
        SyntheticFfnvBuilder dil_builder;
        std::vector<float> fp_w(128U * 112U, 0.0F);
        std::vector<float> fp_b(128U, -8.0F);
        fp_b[0] = 4.0F;
        fp_w[1U * 112U + (96U + 8U)] = 6.0F;  // ch 1 responds to mean_R
        fp_b[1] = -2.0F;
        dil_builder.set_f32("temporal.frame_proj.weight", fp_w);
        dil_builder.set_f32("temporal.frame_proj.bias", fp_b);

        // Block 2 has dilation d = 4: tap k = 0 reads src_t = t - 8, so impulse at t = 3
        // propagates to t = 3 + 8 = 11!
        std::vector<float> conv2_w(5U * 128U * 128U, 0.0F);
        conv2_w[0U * 128U * 128U + (0U * 128U + 1U)] = 4.0F;  // tap k=0: out_ch 0 <- in_ch 1
        dil_builder.set_f32("temporal.blocks.2.conv_w", conv2_w);
        std::vector<float> fc1_w(256U * 128U, 0.0F);
        std::vector<float> fc2_w(128U * 256U, 0.0F);
        fc1_w[0U * 128U + 0U] = 3.0F;
        fc2_w[4U * 256U + 0U] = 3.0F;  // write into ch 4
        dil_builder.set_f32("temporal.blocks.2.fc1.weight", fc1_w);
        dil_builder.set_f32("temporal.blocks.2.fc2.weight", fc2_w);
        std::vector<float> gamma2(128U, 0.0F);
        gamma2[4] = 2.0F;
        dil_builder.set_f32("temporal.blocks.2.gamma", gamma2);

        std::vector<float> head_w(3U * 128U, 0.0F);
        std::vector<float> head_b(3U, -3.0F);
        head_w[0U * 128U + 4U] = 2.0F;
        dil_builder.set_f32("temporal.head.weight", head_w);
        dil_builder.set_f32("temporal.head.bias", head_b);

        neural::VisionSuite dil_suite;
        ASSERT_TRUE(dil_suite.load(sandbox.write_bytes("dilated.ffnv", dil_builder.build_ffnz())));

        std::vector<av::FrameBuffer> seq;
        for (int t = 0; t < 16; ++t) {
            const std::uint8_t r = (t == 3) ? 255 : 0;
            seq.push_back(make_solid_frame(64, 36, static_cast<double>(t) * 0.25, r, 40, 40));
        }
        const auto preds = dil_suite.analyze_timeline(seq);
        ASSERT_EQ(preds.size(), 16U);
        EXPECT_GT(preds[11].shot_cut_prob, 0.80F) << "Impulse at t=3 must shift +8 steps (d=4, k=0) to t=11";
        EXPECT_LT(preds[3].shot_cut_prob, 0.20F);
        EXPECT_LT(preds[10].shot_cut_prob, 0.20F);
        EXPECT_LT(preds[12].shot_cut_prob, 0.20F);
    }

    // Part B: End-to-end ShotChapterNet over both in-memory frames (proving exact hysteresis
    // hold vs non-entry) AND a real encoded multi-segment H.264 .mp4 video file!
    SyntheticFfnvBuilder builder;
    configure_analytical_temporal_weights(builder);
    neural::VisionSuite suite;
    ASSERT_TRUE(suite.load(sandbox.write_bytes("temporal_e2e.ffnv", builder.build_ffnz())));

    // Verify in-memory frame having ~47% black pixels lands strictly in the hysteresis hold band
    // [0.40, 0.55) while 100% black > 0.90 and 0% black < 0.05.
    av::FrameBuffer half_dark = make_solid_frame(64, 36, 0.5, 180, 180, 180);
    const int dark_rows = 17;  // 17 / 36 = 0.4722 dark fraction
    std::fill_n(half_dark.bgr24.data(), static_cast<std::size_t>(dark_rows * half_dark.stride), std::uint8_t{0});
    const std::array<av::FrameBuffer, 3> cal_seq = {
        make_solid_frame(64, 36, 0.0, 0, 220, 220),
        half_dark,
        make_solid_frame(64, 36, 1.0, 0, 0, 0),
    };
    const auto cal_preds = suite.analyze_timeline(cal_seq);
    ASSERT_EQ(cal_preds.size(), 3U);
    EXPECT_LT(cal_preds[0].dead_air_prob, 0.15F);
    EXPECT_GE(cal_preds[1].dead_air_prob, 0.40F);
    EXPECT_LT(cal_preds[1].dead_air_prob, 0.55F);
    EXPECT_GT(cal_preds[2].dead_air_prob, 0.90F);

    // Synthesize a deterministic 12.00s (300 frames @ 25 fps) H.264 .mp4 clip in-process via
    // image2 BMP sequence + av::transcode:
    //   [0.00, 1.52)  : bright Cyan  (R=0,   G=235, B=235)
    //   [1.52, 3.00)  : pure Black   (dead-air #1, 1.48s >= 0.75s)
    //   [3.00, 5.00)  : bright Cyan
    //   [5.00, 7.52)  : bright Green (R=0,   G=235, B=20)  -> shot_cut at t=5.0s (NOT chapter, mean_R ~ 0)
    //   [7.52, 7.84)  : pure Black   (0.32s) + [7.84, 8.12) Green gap (0.28s < 0.50s) + [8.12, 9.12) Black (1.00s)
    //                   -> merged into dead-air #2 [7.52, 9.12) (~1.60s)!
    //   [9.12, 9.52)  : bright Green
    //   [9.52, 12.00) : bright Red   (R=245, G=15,  B=15)  -> BOTH shot_cut AND chapter at t=9.5s!
    const cv::Mat img_cyan(36, 64, CV_8UC3, cv::Scalar(235, 235, 0));
    const cv::Mat img_green(36, 64, CV_8UC3, cv::Scalar(20, 235, 0));
    const cv::Mat img_red(36, 64, CV_8UC3, cv::Scalar(15, 15, 245));
    const cv::Mat img_black(36, 64, CV_8UC3, cv::Scalar(0, 0, 0));

    std::vector<uchar> bmp_cyan;
    std::vector<uchar> bmp_green;
    std::vector<uchar> bmp_red;
    std::vector<uchar> bmp_black;
    ASSERT_TRUE(cv::imencode(".bmp", img_cyan, bmp_cyan));
    ASSERT_TRUE(cv::imencode(".bmp", img_green, bmp_green));
    ASSERT_TRUE(cv::imencode(".bmp", img_red, bmp_red));
    ASSERT_TRUE(cv::imencode(".bmp", img_black, bmp_black));

    const fs::path seq_dir = sandbox.create_subdir("seq_bmp");
    for (int f = 0; f < 300; ++f) {
        const double t = static_cast<double>(f) / 25.0;
        const std::vector<uchar>* chosen = &bmp_cyan;
        if ((t >= 1.52 && t < 3.00) || (t >= 7.52 && t < 7.84) || (t >= 8.12 && t < 9.12)) {
            chosen = &bmp_black;
        } else if (t >= 9.52) {
            chosen = &bmp_red;
        } else if (t >= 5.00) {
            chosen = &bmp_green;
        }
        const auto bytes_span =
            std::as_bytes(std::span<const uchar>{chosen->data(), chosen->size()});
        (void)sandbox.write_bytes(std::format("seq_bmp/frame_{:03d}.bmp", f), bytes_span);
    }

    const fs::path synth_mp4 = sandbox.child("timeline_synth.mp4");
    av::TranscodeRequest req{};
    req.inputs = {seq_dir / "frame_%03d.bmp"};
    req.output = synth_mp4;
    req.video_encoder = "libx264";
    req.video_options = {{"preset", "ultrafast"}, {"crf", "10"}, {"g", "4"}};
    req.audio_copy = false;
    req.filter_description = "[in0v]format=yuv420p[outv]";

    NullProgressReporter null_progress;
    ASSERT_TRUE(av::transcode(req, null_progress, 12.0));
    const av::MediaInfo info = av::probe(synth_mp4);
    ASSERT_TRUE(info.ok);
    ASSERT_NEAR(info.duration_sec, 12.0, 0.4);

    // 1) Dead-air detection with gap-merge (< 0.50s) and min_interval_sec = 0.75:
    const auto dead_air = suite.detect_dead_air_intervals(synth_mp4, 0.75);
    ASSERT_EQ(dead_air.size(), 2U);
    EXPECT_NEAR(dead_air[0].start, 1.50, 0.35);
    EXPECT_NEAR(dead_air[0].end, 3.00, 0.35);
    EXPECT_NEAR(dead_air[1].start, 7.50, 0.35);
    EXPECT_NEAR(dead_air[1].end, 9.10, 0.35);

    // Raising min_interval_sec to 1.58s keeps only the merged ~1.60s second interval
    // (or raising to 5.0s filters all intervals cleanly).
    EXPECT_TRUE(suite.detect_dead_air_intervals(synth_mp4, 5.0).empty());

    // 2) Split-point detection:
    //    chapters_only = true -> ONLY the Red chapter transition around t = 9.5s!
    const auto chapters = suite.detect_split_points(synth_mp4, /*chapters_only=*/true, 2.0);
    ASSERT_EQ(chapters.size(), 1U);
    EXPECT_NEAR(chapters[0], 9.50, 0.40);

    //    chapters_only = false -> shot cuts (e.g. bright recovery ~3.1s, Green cut ~5.0s, Red cut ~9.5s),
    //    strictly sorted ascending and spaced by >= min_part_sec (2.0s), within [2.0, duration - 2.0].
    const auto shots = suite.detect_split_points(synth_mp4, /*chapters_only=*/false, 2.0);
    ASSERT_GE(shots.size(), 2U);
    for (std::size_t i = 0; i < shots.size(); ++i) {
        EXPECT_GE(shots[i], 2.0);
        EXPECT_LE(shots[i], info.duration_sec - 2.0);
        if (i > 0U) {
            EXPECT_GE(shots[i] - shots[i - 1U], 2.0);
        }
    }

    // Error & boundary guards on video file methods:
    EXPECT_TRUE(suite.detect_split_points(sandbox.child("missing.mp4"), false, 2.0).empty());
    EXPECT_TRUE(suite.detect_split_points(synth_mp4, false, -1.0).empty());
    EXPECT_TRUE(suite.detect_split_points(synth_mp4, false, 20.0).empty());  // duration < 2 * min_part_sec
    EXPECT_TRUE(suite.detect_dead_air_intervals(sandbox.child("missing.mp4"), 0.75).empty());
    EXPECT_TRUE(suite.detect_dead_air_intervals(synth_mp4, -0.1).empty());
}

TEST(VisionSuiteConcurrencyTest, EightThreadsConcurrentConstInferenceIsDeterministic) {
    ScopedTempDir sandbox("neural_threads");
    SyntheticFfnvBuilder builder;
    configure_analytical_spatial_weights(builder, false);
    configure_analytical_temporal_weights(builder);

    std::vector<float> g_cls(128U, 0.0F);
    g_cls[0] = 0.5F;
    builder.set_f32("glyph.cls_head.weight", g_cls);
    std::vector<float> g_stem(128U * 192U, 0.0F);
    for (std::size_t k = 0; k < 64U; ++k) {
        g_stem[0U * 192U + k] = 1.0F / 64.0F;
        g_stem[1U * 192U + k] = -1.0F / 64.0F;
    }
    builder.set_f32("glyph.stem.weight", g_stem);

    neural::VisionSuite suite;
    ASSERT_TRUE(suite.load(sandbox.write_bytes("concurrent.ffnv", builder.build_ffnz())));
    const neural::VisionSuite& const_suite = suite;

    cv::Mat frame(384, 640, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::rectangle(frame, cv::Rect(160, 96, 80, 48), cv::Scalar(0, 0, 255), cv::FILLED);
    cv::rectangle(frame, cv::Rect(400, 180, 64, 64), cv::Scalar(0, 255, 0), cv::FILLED);

    const auto crop = make_solid_frame(96, 48, 0.0, 220, 40, 20);
    const std::array<av::FrameBuffer, 4> timeline = {
        make_solid_frame(64, 36, 0.00, 0, 220, 220),
        make_solid_frame(64, 36, 0.25, 0, 0, 0),
        make_solid_frame(64, 36, 0.50, 240, 20, 20),
        make_solid_frame(64, 36, 0.75, 240, 20, 20),
    };

    const auto ref_boxes = const_suite.detect_regions(
        frame.data, frame.cols, frame.rows, static_cast<int>(frame.step[0]));
    const auto ref_glyph = const_suite.verify_and_embed_crop(
        crop.bgr24.data(), crop.width, crop.height, crop.stride);
    const auto ref_time = const_suite.analyze_timeline(timeline);

    ASSERT_EQ(ref_boxes.size(), 2U);
    ASSERT_EQ(ref_time.size(), 4U);

    constexpr std::size_t kThreads = 8U;
    std::latch start_gun(static_cast<std::ptrdiff_t>(kThreads));
    std::array<bool, kThreads> thread_ok{};
    thread_ok.fill(false);

    {
        std::vector<std::jthread> workers;
        workers.reserve(kThreads);
        for (std::size_t tid = 0; tid < kThreads; ++tid) {
            workers.emplace_back([&, tid] {
                start_gun.arrive_and_wait();
                bool ok = true;
                for (int iter = 0; iter < 4; ++iter) {
                    const auto boxes = const_suite.detect_regions(
                        frame.data, frame.cols, frame.rows, static_cast<int>(frame.step[0]));
                    const auto glyph = const_suite.verify_and_embed_crop(
                        crop.bgr24.data(), crop.width, crop.height, crop.stride);
                    const auto time_preds = const_suite.analyze_timeline(timeline);

                    if (boxes.size() != ref_boxes.size() ||
                        time_preds.size() != ref_time.size() ||
                        std::abs(glyph.text_prob - ref_glyph.text_prob) > 1.0e-6F) {
                        ok = false;
                        break;
                    }
                    for (std::size_t i = 0; i < boxes.size(); ++i) {
                        if (boxes[i].x != ref_boxes[i].x || boxes[i].y != ref_boxes[i].y ||
                            boxes[i].width != ref_boxes[i].width ||
                            boxes[i].height != ref_boxes[i].height ||
                            boxes[i].kind != ref_boxes[i].kind) {
                            ok = false;
                        }
                    }
                }
                thread_ok[tid] = ok;
            });
        }
    }

    for (std::size_t tid = 0; tid < kThreads; ++tid) {
        EXPECT_TRUE(thread_ok[tid]) << "Concurrent mismatch on worker " << tid;
    }
}

#if !NEURAL_HAS_TRAINED_MODEL

TEST(VisionSuiteDefaultModelTest, RejectsPlaceholderFallbackCleanlyWithoutTrainedModel) {
    neural::VisionSuite suite;
    bool loaded = true;
    EXPECT_NO_THROW(loaded = suite.load());
    EXPECT_FALSE(loaded);
    EXPECT_FALSE(suite.is_loaded());
    EXPECT_TRUE(suite.model_id().empty());
}

#else

[[nodiscard]] fs::path current_neural_ut_bin_dir() {
#ifdef _WIN32
    std::wstring buf(1024, L'\0');
    while (buf.size() <= 65536U) {
        const DWORD len = ::GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
        if (len == 0U) {
            return fs::current_path();
        }
        if (len < buf.size()) {
            buf.resize(len);
            return fs::path(buf).parent_path();
        }
        buf.resize(buf.size() * 2U, L'\0');
    }
    return fs::current_path();
#else
    std::error_code ec;
    const fs::path self = fs::read_symlink("/proc/self/exe", ec);
    return (!ec && !self.empty()) ? self.parent_path() : fs::current_path();
#endif
}

[[nodiscard]] std::vector<std::byte> read_companion_ffnv_bytes() {
#ifdef _WIN32
    class ScopedModule {
    public:
        explicit ScopedModule(HMODULE handle) noexcept : handle_(handle) {}
        ~ScopedModule() noexcept {
            if (handle_ != nullptr) {
                ::FreeLibrary(handle_);
            }
        }
        ScopedModule(const ScopedModule&) = delete;
        ScopedModule& operator=(const ScopedModule&) = delete;
        [[nodiscard]] HMODULE get() const noexcept { return handle_; }

    private:
        HMODULE handle_ = nullptr;
    };

    const fs::path dll_path = current_neural_ut_bin_dir() / "neural_models.dll";
    const ScopedModule mod(::LoadLibraryExW(
        dll_path.c_str(),
        nullptr,
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32));
    if (mod.get() == nullptr) {
        return {};
    }

    using GetEmbeddedFfnvFn = const unsigned char* (*)(std::uint64_t*);
    const auto fn = reinterpret_cast<GetEmbeddedFfnvFn>(
        reinterpret_cast<void*>(::GetProcAddress(mod.get(), "ffnv_get_embedded_model")));
    if (fn == nullptr) {
        return {};
    }

    std::uint64_t raw_size = 0U;
    const unsigned char* raw_ptr = fn(&raw_size);
    if (raw_ptr == nullptr || raw_size == 0U) {
        return {};
    }
    const auto* byte_ptr = reinterpret_cast<const std::byte*>(raw_ptr);
    return std::vector<std::byte>(byte_ptr, byte_ptr + static_cast<std::size_t>(raw_size));
#else
    const fs::path ffnv_path = current_neural_ut_bin_dir() / "neural_models.ffnv";
    std::error_code ec;
    if (!fs::is_regular_file(ffnv_path, ec) || ec) {
        return {};
    }
    return test_support::read_file_bytes(ffnv_path);
#endif
}

[[nodiscard]] float json_as_float(const boost::json::value& val) {
    return static_cast<float>(val.to_number<double>());
}

TEST(VisionSuiteDefaultModelTest, GoldenVectorsFp16ParityAcrossAllThreeModels) {
    constexpr float kGoldenFp16ParityTol = 2.0e-3F;
    constexpr std::size_t kSpatialH = 384U;
    constexpr std::size_t kSpatialW = 640U;
    constexpr std::size_t kSpatialMapH = 96U;
    constexpr std::size_t kSpatialMapW = 160U;
    constexpr std::size_t kSpatialPlaneFloats = kSpatialMapH * kSpatialMapW;

    const fs::path golden_path = test_support::path_from_utf8(NEURAL_GOLDEN_VECTORS_FILE);
    ASSERT_TRUE(fs::is_regular_file(golden_path))
        << "Trained vision_v1.s* model is staged, so golden_vectors.json is mandatory at: "
        << test_support::path_to_utf8(golden_path);

    const std::string json_text = test_support::read_file_text(golden_path);
    ASSERT_FALSE(json_text.empty());

    boost::system::error_code jec;
    const boost::json::value root_val = boost::json::parse(json_text, jec);
    ASSERT_FALSE(jec) << "Failed to parse golden_vectors.json: " << jec.message();
    ASSERT_TRUE(root_val.is_object());
    const boost::json::object& root = root_val.as_object();

    // 1. Companion VisionSuite::load() & uncompressed SHA-256 model_id parity.
    neural::VisionSuite suite;
    ASSERT_TRUE(suite.load()) << "VisionSuite::load() failed against staged companion model";
    ASSERT_TRUE(suite.is_loaded());

    const boost::json::object& container_obj = root.at("container").as_object();
    const boost::json::string& sha_jstr = container_obj.at("uncompressed_sha256").as_string();
    const std::string expected_sha256(sha_jstr.c_str(), sha_jstr.size());
    ASSERT_EQ(expected_sha256.size(), 64U);
    EXPECT_EQ(suite.model_id(), expected_sha256);

    const std::vector<std::byte> companion_bytes = read_companion_ffnv_bytes();
    ASSERT_FALSE(companion_bytes.empty()) << "Failed reading staged companion FFNV bundle";
    const auto parsed_bundle = neural::detail::parse_ffnv_bundle(companion_bytes);
    ASSERT_NE(parsed_bundle, nullptr);
    EXPECT_EQ(parsed_bundle->model_id, expected_sha256);

    // 2. SpatialBoxNet FP16 -> C++20 float32 forward parity (< 2.0e-3f):
    //    Formula: uint8 RGB(y, x, c) = (y * 131 + x * 17 + c * 53) % 256, mapped to [-1, 1].
    std::vector<float> sp_norm_rgb(kSpatialH * kSpatialW * 3U, 0.0F);
    std::vector<std::uint8_t> sp_bgr24(kSpatialH * kSpatialW * 3U, 0U);
    for (std::size_t y = 0U; y < kSpatialH; ++y) {
        for (std::size_t x = 0U; x < kSpatialW; ++x) {
            const std::size_t base = (y * kSpatialW + x) * 3U;
            const auto r_u8 = static_cast<std::uint8_t>((y * 131U + x * 17U + 0U * 53U) % 256U);
            const auto g_u8 = static_cast<std::uint8_t>((y * 131U + x * 17U + 1U * 53U) % 256U);
            const auto b_u8 = static_cast<std::uint8_t>((y * 131U + x * 17U + 2U * 53U) % 256U);
            sp_norm_rgb[base + 0U] = (static_cast<float>(r_u8) / 255.0F) * 2.0F - 1.0F;
            sp_norm_rgb[base + 1U] = (static_cast<float>(g_u8) / 255.0F) * 2.0F - 1.0F;
            sp_norm_rgb[base + 2U] = (static_cast<float>(b_u8) / 255.0F) * 2.0F - 1.0F;
            sp_bgr24[base + 0U] = b_u8;
            sp_bgr24[base + 1U] = g_u8;
            sp_bgr24[base + 2U] = r_u8;
        }
    }

    const std::vector<float> sp_probs =
        neural::detail::forward_spatial_box_net(sp_norm_rgb, parsed_bundle->spatial, nullptr);
    ASSERT_EQ(sp_probs.size(), 4U * kSpatialPlaneFloats);

    core::ThreadPool verify_pool(4U);
    const std::vector<float> sp_probs_mt =
        neural::detail::forward_spatial_box_net(sp_norm_rgb, parsed_bundle->spatial, &verify_pool);
    ASSERT_EQ(sp_probs_mt.size(), sp_probs.size());
    for (std::size_t idx = 0U; idx < sp_probs.size(); ++idx) {
        ASSERT_NEAR(sp_probs_mt[idx], sp_probs[idx], 1.0e-6F);
    }

    const boost::json::object& spatial_obj = root.at("spatial").as_object();
    const boost::json::array& sp_means = spatial_obj.at("channel_means").as_array();
    const boost::json::array& sp_maxes = spatial_obj.at("channel_maxes").as_array();
    ASSERT_EQ(sp_means.size(), 4U);
    ASSERT_EQ(sp_maxes.size(), 4U);

    for (std::size_t ch = 0U; ch < 4U; ++ch) {
        const float* plane = sp_probs.data() + ch * kSpatialPlaneFloats;
        double sum = 0.0;
        float max_v = 0.0F;
        for (std::size_t idx = 0U; idx < kSpatialPlaneFloats; ++idx) {
            sum += static_cast<double>(plane[idx]);
            max_v = std::max(max_v, plane[idx]);
        }
        const auto mean_v = static_cast<float>(sum / static_cast<double>(kSpatialPlaneFloats));
        const float exp_mean = json_as_float(sp_means[ch]);
        const float exp_max = json_as_float(sp_maxes[ch]);
        EXPECT_LT(std::abs(mean_v - exp_mean), kGoldenFp16ParityTol)
            << "Spatial channel_means[" << ch << "] actual=" << mean_v << " expected=" << exp_mean;
        EXPECT_LT(std::abs(max_v - exp_max), kGoldenFp16ParityTol)
            << "Spatial channel_maxes[" << ch << "] actual=" << max_v << " expected=" << exp_max;
    }

    const boost::json::array& sp_samples = spatial_obj.at("sample_points_ch_r_c").as_array();
    ASSERT_EQ(sp_samples.size(), 20U);
    for (std::size_t i = 0U; i < sp_samples.size(); ++i) {
        const boost::json::object& pt = sp_samples[i].as_object();
        const auto ch = static_cast<std::size_t>(pt.at("ch").to_number<int>());
        const auto r = static_cast<std::size_t>(pt.at("r").to_number<int>());
        const auto col = static_cast<std::size_t>(pt.at("c").to_number<int>());
        const float exp_prob = json_as_float(pt.at("prob"));
        ASSERT_LT(ch, 4U);
        ASSERT_LT(r, kSpatialMapH);
        ASSERT_LT(col, kSpatialMapW);
        const float got_prob = sp_probs[ch * kSpatialPlaneFloats + r * kSpatialMapW + col];
        EXPECT_LT(std::abs(got_prob - exp_prob), kGoldenFp16ParityTol)
            << "Spatial sample (" << ch << "," << r << "," << col << ") actual=" << got_prob
            << " expected=" << exp_prob;
    }

    const boost::json::array& sp_patch = spatial_obj.at("center_patch_4x8x8_r44_c76").as_array();
    ASSERT_EQ(sp_patch.size(), 4U);
    for (std::size_t ch = 0U; ch < 4U; ++ch) {
        const boost::json::array& patch_rows = sp_patch[ch].as_array();
        ASSERT_EQ(patch_rows.size(), 8U);
        for (std::size_t dr = 0U; dr < 8U; ++dr) {
            const boost::json::array& patch_cols = patch_rows[dr].as_array();
            ASSERT_EQ(patch_cols.size(), 8U);
            for (std::size_t dc = 0U; dc < 8U; ++dc) {
                const float exp_v = json_as_float(patch_cols[dc]);
                const float got_v =
                    sp_probs[ch * kSpatialPlaneFloats + (44U + dr) * kSpatialMapW + (76U + dc)];
                EXPECT_LT(std::abs(got_v - exp_v), kGoldenFp16ParityTol)
                    << "Spatial center_patch[" << ch << "][" << dr << "][" << dc
                    << "] actual=" << got_v << " expected=" << exp_v;
            }
        }
    }

    const auto sp_boxes = suite.detect_regions(
        sp_bgr24.data(), static_cast<int>(kSpatialW), static_cast<int>(kSpatialH),
        static_cast<int>(kSpatialW * 3U));
    for (const auto& b : sp_boxes) {
        EXPECT_GE(b.x, 0);
        EXPECT_GE(b.y, 0);
        EXPECT_GT(b.width, 0);
        EXPECT_GT(b.height, 0);
        EXPECT_LE(b.x + b.width, static_cast<int>(kSpatialW));
        EXPECT_LE(b.y + b.height, static_cast<int>(kSpatialH));
    }

    // 3. GlyphEmbedNet FP16 -> C++20 VisionSuite::verify_and_embed_crop parity (< 2.0e-3f):
    const boost::json::object& glyph_obj = root.at("glyph").as_object();
    {
        constexpr int kHorizH = 48;
        constexpr int kHorizW = 120;
        std::vector<std::uint8_t> horiz_bgr(static_cast<std::size_t>(kHorizH * kHorizW * 3), 0U);
        for (int y = 0; y < kHorizH; ++y) {
            for (int x = 0; x < kHorizW; ++x) {
                const auto base = static_cast<std::size_t>((y * kHorizW + x) * 3);
                horiz_bgr[base + 2U] = static_cast<std::uint8_t>((y * 73 + x * 29 + 0 * 41) % 256);
                horiz_bgr[base + 1U] = static_cast<std::uint8_t>((y * 73 + x * 29 + 1 * 41) % 256);
                horiz_bgr[base + 0U] = static_cast<std::uint8_t>((y * 73 + x * 29 + 2 * 41) % 256);
            }
        }

        const neural::GlyphVerification got_h =
            suite.verify_and_embed_crop(horiz_bgr.data(), kHorizW, kHorizH, kHorizW * 3);
        const boost::json::object& h_obj = glyph_obj.at("horiz_48x120").as_object();
        const float exp_h_prob = json_as_float(h_obj.at("text_prob"));
        EXPECT_LT(std::abs(got_h.text_prob - exp_h_prob), kGoldenFp16ParityTol)
            << "Glyph horiz_48x120 text_prob actual=" << got_h.text_prob
            << " expected=" << exp_h_prob;

        const boost::json::array& exp_h_emb = h_obj.at("embed_128").as_array();
        ASSERT_EQ(exp_h_emb.size(), neural::kGlyphEmbedDim);
        for (std::size_t d = 0U; d < neural::kGlyphEmbedDim; ++d) {
            const float exp_e = json_as_float(exp_h_emb[d]);
            EXPECT_LT(std::abs(got_h.embedding[d] - exp_e), kGoldenFp16ParityTol)
                << "Glyph horiz_48x120 embed[" << d << "] actual=" << got_h.embedding[d]
                << " expected=" << exp_e;
        }
    }
    {
        constexpr int kVertH = 140;
        constexpr int kVertW = 48;
        std::vector<std::uint8_t> vert_bgr(static_cast<std::size_t>(kVertH * kVertW * 3), 0U);
        for (int y = 0; y < kVertH; ++y) {
            for (int x = 0; x < kVertW; ++x) {
                const auto base = static_cast<std::size_t>((y * kVertW + x) * 3);
                vert_bgr[base + 2U] = static_cast<std::uint8_t>((y * 89 + x * 31 + 0 * 59) % 256);
                vert_bgr[base + 1U] = static_cast<std::uint8_t>((y * 89 + x * 31 + 1 * 59) % 256);
                vert_bgr[base + 0U] = static_cast<std::uint8_t>((y * 89 + x * 31 + 2 * 59) % 256);
            }
        }

        const neural::GlyphVerification got_v =
            suite.verify_and_embed_crop(vert_bgr.data(), kVertW, kVertH, kVertW * 3);
        const boost::json::object& v_obj = glyph_obj.at("vert_140x48_rot90cw").as_object();
        const float exp_v_prob = json_as_float(v_obj.at("text_prob"));
        EXPECT_LT(std::abs(got_v.text_prob - exp_v_prob), kGoldenFp16ParityTol)
            << "Glyph vert_140x48_rot90cw text_prob actual=" << got_v.text_prob
            << " expected=" << exp_v_prob;

        const boost::json::array& exp_v_emb = v_obj.at("embed_128").as_array();
        ASSERT_EQ(exp_v_emb.size(), neural::kGlyphEmbedDim);
        for (std::size_t d = 0U; d < neural::kGlyphEmbedDim; ++d) {
            const float exp_e = json_as_float(exp_v_emb[d]);
            EXPECT_LT(std::abs(got_v.embedding[d] - exp_e), kGoldenFp16ParityTol)
                << "Glyph vert_140x48_rot90cw embed[" << d << "] actual=" << got_v.embedding[d]
                << " expected=" << exp_e;
        }
    }

    // 4. ShotChapterNet FP16 -> C++20 VisionSuite::analyze_timeline parity (< 2.0e-3f):
    constexpr int kTempH = 36;
    constexpr int kTempW = 64;
    constexpr std::size_t kTempSeqLen = 16U;
    std::vector<av::FrameBuffer> tm_frames(kTempSeqLen);
    for (std::size_t t = 0U; t < kTempSeqLen; ++t) {
        av::FrameBuffer& fb = tm_frames[t];
        fb.width = kTempW;
        fb.height = kTempH;
        fb.stride = kTempW * 3;
        fb.timestamp_sec = static_cast<double>(t) * 0.25;
        fb.bgr24.resize(static_cast<std::size_t>(kTempH * fb.stride), 3U);
        if (t < 11U) {
            for (int y = 0; y < kTempH; ++y) {
                for (int x = 0; x < kTempW; ++x) {
                    const auto base = static_cast<std::size_t>((y * kTempW + x) * 3);
                    if (t < 5U) {
                        const int ti = static_cast<int>(t);
                        fb.bgr24[base + 2U] =
                            static_cast<std::uint8_t>((y * 37 + x * 13 + ti * 7 + 0 * 23) % 256);
                        fb.bgr24[base + 1U] =
                            static_cast<std::uint8_t>((y * 37 + x * 13 + ti * 7 + 1 * 23) % 256);
                        fb.bgr24[base + 0U] =
                            static_cast<std::uint8_t>((y * 37 + x * 13 + ti * 7 + 2 * 23) % 256);
                    } else {
                        const int ti = static_cast<int>(t);
                        fb.bgr24[base + 2U] =
                            static_cast<std::uint8_t>((y * 97 + x * 53 + ti * 11 + 0 * 67) % 256);
                        fb.bgr24[base + 1U] =
                            static_cast<std::uint8_t>((y * 97 + x * 53 + ti * 11 + 1 * 67) % 256);
                        fb.bgr24[base + 0U] =
                            static_cast<std::uint8_t>((y * 97 + x * 53 + ti * 11 + 2 * 67) % 256);
                    }
                }
            }
        }
    }

    const std::vector<neural::TemporalStepPred> tm_preds = suite.analyze_timeline(tm_frames);
    ASSERT_EQ(tm_preds.size(), kTempSeqLen);

    const boost::json::object& temporal_obj = root.at("temporal").as_object();
    const boost::json::array& exp_tm_probs = temporal_obj.at("probs_16x3").as_array();
    ASSERT_EQ(exp_tm_probs.size(), kTempSeqLen);

    for (std::size_t t = 0U; t < kTempSeqLen; ++t) {
        const boost::json::array& row = exp_tm_probs[t].as_array();
        ASSERT_EQ(row.size(), 3U);
        const float exp_shot = json_as_float(row[0]);
        const float exp_chap = json_as_float(row[1]);
        const float exp_dead = json_as_float(row[2]);
        EXPECT_DOUBLE_EQ(tm_preds[t].timestamp_sec, static_cast<double>(t) * 0.25);
        EXPECT_LT(std::abs(tm_preds[t].shot_cut_prob - exp_shot), kGoldenFp16ParityTol)
            << "Temporal probs_16x3[" << t << "][0] shot_cut actual=" << tm_preds[t].shot_cut_prob
            << " expected=" << exp_shot;
        EXPECT_LT(std::abs(tm_preds[t].chapter_prob - exp_chap), kGoldenFp16ParityTol)
            << "Temporal probs_16x3[" << t << "][1] chapter actual=" << tm_preds[t].chapter_prob
            << " expected=" << exp_chap;
        EXPECT_LT(std::abs(tm_preds[t].dead_air_prob - exp_dead), kGoldenFp16ParityTol)
            << "Temporal probs_16x3[" << t << "][2] dead_air actual=" << tm_preds[t].dead_air_prob
            << " expected=" << exp_dead;
    }
}

#endif

}  // namespace
