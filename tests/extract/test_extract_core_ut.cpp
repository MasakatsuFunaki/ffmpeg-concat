#include "av/transcoder.h"
#include "extract/crop_deduplicator.h"
#include "extract/crop_filter.h"
#include "extract/fingerprint_cache.h"
#include "extract/frame_scorer.h"
#include "extract/mosaic_builder.h"
#include "extract/striking_selection.h"
#include "extract/text_crop_extractor.h"
#include "extract/text_region_detector.h"
#include "ffmpeg/ffmpeg.h"
#include "ffmpeg/progress_reporter.h"
#include "support/test_sandbox.hpp"

#include <gtest/gtest.h>
#include <openssl/evp.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <initializer_list>
#include <latch>
#include <limits>
#include <memory>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr std::size_t kSha256HexLen = 64;
constexpr int kMosaicWidth = 1920;
constexpr int kMosaicHeight = 1080;
constexpr int kJpegQuality = 95;

[[nodiscard]] bool is_lowercase_sha256_hex(std::string_view hex) noexcept {
    if (hex.size() != kSha256HexLen) {
        return false;
    }
    return std::ranges::all_of(hex, [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    });
}

// Builds an even-sized grayscale 2-level checkerboard with exact mean 128.0
// and exact population standard deviation equal to `delta`.
[[nodiscard]] cv::Mat make_exact_stddev_patch(int side, int delta) {
    cv::Mat patch(side, side, CV_8UC1);
    const auto lo = static_cast<std::uint8_t>(128 - delta);
    const auto hi = static_cast<std::uint8_t>(128 + delta);
    for (int r = 0; r < side; ++r) {
        auto* row = patch.ptr<std::uint8_t>(r);
        for (int c = 0; c < side; ++c) {
            row[c] = ((r + c) % 2 == 0) ? lo : hi;
        }
    }
    return patch;
}

[[nodiscard]] cv::Mat make_stripe_pattern(int height, int width, bool horizontal, int channels) {
    cv::Mat gray(height, width, CV_8UC1);
    for (int r = 0; r < height; ++r) {
        auto* row = gray.ptr<std::uint8_t>(r);
        for (int c = 0; c < width; ++c) {
            const int band = horizontal ? (r / 8) : (c / 8);
            row[c] = (band % 2 == 0) ? 20 : 235;
        }
    }
    if (channels == 1) {
        return gray;
    }
    cv::Mat out;
    if (channels == 3) {
        cv::cvtColor(gray, out, cv::COLOR_GRAY2BGR);
        return out;
    }
    cv::cvtColor(gray, out, cv::COLOR_GRAY2BGRA);
    return out;
}

[[nodiscard]] cv::Mat make_diagonal_checker(int height, int width) {
    cv::Mat img(height, width, CV_8UC3);
    for (int r = 0; r < height; ++r) {
        auto* row = img.ptr<cv::Vec3b>(r);
        for (int c = 0; c < width; ++c) {
            const bool even = (((r / 12) + (c / 12)) % 2) == 0;
            row[c] = even ? cv::Vec3b(20, 40, 220) : cv::Vec3b(230, 210, 30);
        }
    }
    return img;
}

[[nodiscard]] cv::Mat make_vibrant_checkerboard(int side, int tile) {
    cv::Mat img(side, side, CV_8UC3);
    const std::array<cv::Vec3b, 4> palette{{
        {0, 0, 255},
        {255, 255, 0},
        {0, 255, 255},
        {255, 0, 0},
    }};
    for (int r = 0; r < side; ++r) {
        auto* row = img.ptr<cv::Vec3b>(r);
        for (int c = 0; c < side; ++c) {
            const std::size_t idx =
                static_cast<std::size_t>(((r / tile) * 2 + (c / tile)) % 4);
            row[c] = palette[idx];
        }
    }
    return img;
}

[[nodiscard]] bool write_jpeg(const fs::path& path, const cv::Mat& img) {
    std::vector<std::uint8_t> buf;
    if (!cv::imencode(".jpg", img, buf, {cv::IMWRITE_JPEG_QUALITY, kJpegQuality})) {
        return false;
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return false;
    }
    out.write(reinterpret_cast<const char*>(buf.data()),
              static_cast<std::streamsize>(buf.size()));
    out.flush();
    return static_cast<bool>(out);
}

[[nodiscard]] cv::Mat read_jpeg_bgr(const fs::path& path) {
    const auto bytes = test_support::read_file_bytes(path);
    if (bytes.empty()) {
        return {};
    }
    std::vector<std::uint8_t> encoded;
    encoded.reserve(bytes.size());
    for (const std::byte b : bytes) {
        encoded.push_back(std::to_integer<std::uint8_t>(b));
    }
    return cv::imdecode(encoded, cv::IMREAD_COLOR);
}

template <typename Pred>
[[nodiscard]] int count_bgr_pixels(const cv::Mat& bgr, Pred pred) {
    int count = 0;
    for (int r = 0; r < bgr.rows; ++r) {
        const auto* row = bgr.ptr<cv::Vec3b>(r);
        for (int c = 0; c < bgr.cols; ++c) {
            if (pred(row[c])) {
                ++count;
            }
        }
    }
    return count;
}

constexpr std::size_t kFfmsV2HeaderBytes = 80;
constexpr std::size_t kFfmsV2CompressedPrefixBytes = 88;
constexpr std::size_t kSha256DigestBytes = 32;
constexpr std::size_t kFfmsPayloadHashPrefixBytes = 16;
constexpr std::uint32_t kFfmsVersionV2 = 2u;
constexpr std::uint32_t kFfmsEmbedDimV2 = 512u;
constexpr std::uint32_t kFfmsHeadDim = 64u;
constexpr std::uint32_t kFfmsMinDModel = 64u;
constexpr std::uint32_t kFfmsMaxDModel = 1024u;
constexpr std::uint32_t kFfmsMinDFf = 64u;
constexpr std::uint32_t kFfmsMaxDFf = 8192u;
constexpr std::uint32_t kFfmsMaxVisLayers = 32u;
constexpr std::uint32_t kFfmsMaxTxtLayers = 32u;
constexpr std::uint32_t kFfmsMaxMambaLayers = 16u;
constexpr std::uint32_t kFfmsMinVocabSize = 4u;
constexpr std::uint32_t kFfmsMaxVocabSize = 65536u;
constexpr std::uint32_t kFfmsMinSeqLen = 8u;
constexpr std::uint32_t kFfmsDefaultTestSeqLen = 64u;
constexpr std::uint32_t kFfmsMaxSeqLen = 256u;

[[nodiscard]] std::array<std::uint8_t, kSha256DigestBytes> sha256_raw(
    std::span<const std::byte> data) {
    std::array<std::uint8_t, kSha256DigestBytes> digest{};
    unsigned int out_len = 0;
    const void* ptr = data.empty() ? static_cast<const void*>("") : data.data();
    const int ok = EVP_Digest(ptr, data.size(), digest.data(), &out_len, EVP_sha256(), nullptr);
    EXPECT_EQ(ok, 1);
    EXPECT_EQ(out_len, static_cast<unsigned int>(kSha256DigestBytes));
    return digest;
}

[[nodiscard]] std::string sha256_hex_bytes(std::span<const std::byte> data) {
    constexpr std::string_view kHexDigits = "0123456789abcdef";
    const auto digest = sha256_raw(data);
    std::string out;
    out.reserve(kSha256HexLen);
    for (const std::uint8_t b : digest) {
        out.push_back(kHexDigits[(b >> 4u) & 0x0Fu]);
        out.push_back(kHexDigits[b & 0x0Fu]);
    }
    return out;
}

[[nodiscard]] std::uint16_t float_to_fp16_bits(float value) noexcept {
    const auto fbits = std::bit_cast<std::uint32_t>(value);
    const auto sign = static_cast<std::uint16_t>((fbits >> 16u) & 0x8000u);
    const int exp32 = static_cast<int>((fbits >> 23u) & 0xFFu) - 127;
    const std::uint32_t mant32 = fbits & 0x007F'FFFFu;
    if (exp32 <= -15) {
        return sign;
    }
    if (exp32 >= 16) {
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    const auto exp16 = static_cast<std::uint16_t>((exp32 + 15) << 10u);
    const auto mant16 = static_cast<std::uint16_t>((mant32 + 0x0000'1000u) >> 13u);
    return static_cast<std::uint16_t>(sign + exp16 + mant16);
}

void write_le_u16(std::span<std::uint8_t> dst, std::size_t offset, std::uint16_t val) noexcept {
    dst[offset] = static_cast<std::uint8_t>(val & 0xFFu);
    dst[offset + 1] = static_cast<std::uint8_t>((val >> 8u) & 0xFFu);
}

void write_le_u32(std::span<std::byte> dst, std::size_t offset, std::uint32_t val) noexcept {
    dst[offset] = static_cast<std::byte>(val & 0xFFu);
    dst[offset + 1] = static_cast<std::byte>((val >> 8u) & 0xFFu);
    dst[offset + 2] = static_cast<std::byte>((val >> 16u) & 0xFFu);
    dst[offset + 3] = static_cast<std::byte>((val >> 24u) & 0xFFu);
}

void write_le_u64(std::span<std::byte> dst, std::size_t offset, std::uint64_t val) noexcept {
    for (std::size_t i = 0; i < 8; ++i) {
        dst[offset + i] = static_cast<std::byte>((val >> (8u * i)) & 0xFFu);
    }
}

// Encodes an arbitrary payload into a valid RFC-1950 zlib stream using RFC-1951 stored blocks
// (CMF=0x78, FLG=0x01, <=65535-byte uncompressed DEFLATE blocks, big-endian Adler-32 trailer).
[[nodiscard]] std::vector<std::byte> encode_rfc1950_zlib_stored(std::span<const std::byte> raw) {
    constexpr std::size_t kMaxStoredBlock = 65535u;
    constexpr std::uint32_t kAdlerMod = 65521u;

    std::vector<std::byte> out;
    out.reserve(raw.size() + ((raw.size() / kMaxStoredBlock) + 2u) * 5u + 6u);
    out.push_back(std::byte{0x78});
    out.push_back(std::byte{0x01});

    std::size_t offset = 0;
    do {
        const std::size_t rem = raw.size() - offset;
        const std::size_t chunk = std::min(rem, kMaxStoredBlock);
        const bool is_final = (offset + chunk) >= raw.size();
        out.push_back(is_final ? std::byte{0x01} : std::byte{0x00});
        const auto len16 = static_cast<std::uint16_t>(chunk);
        const auto nlen16 = static_cast<std::uint16_t>(~len16);
        out.push_back(static_cast<std::byte>(len16 & 0xFFu));
        out.push_back(static_cast<std::byte>((len16 >> 8u) & 0xFFu));
        out.push_back(static_cast<std::byte>(nlen16 & 0xFFu));
        out.push_back(static_cast<std::byte>((nlen16 >> 8u) & 0xFFu));
        if (chunk > 0) {
            const auto slice = raw.subspan(offset, chunk);
            out.insert(out.end(), slice.begin(), slice.end());
        }
        offset += chunk;
    } while (offset < raw.size());

    std::uint32_t s1 = 1u;
    std::uint32_t s2 = 0u;
    for (const std::byte b : raw) {
        s1 = (s1 + std::to_integer<std::uint32_t>(b)) % kAdlerMod;
        s2 = (s2 + s1) % kAdlerMod;
    }
    const std::uint32_t adler = (s2 << 16u) | s1;
    out.push_back(static_cast<std::byte>((adler >> 24u) & 0xFFu));
    out.push_back(static_cast<std::byte>((adler >> 16u) & 0xFFu));
    out.push_back(static_cast<std::byte>((adler >> 8u) & 0xFFu));
    out.push_back(static_cast<std::byte>(adler & 0xFFu));
    return out;
}

struct FfmsV2Spec {
    std::array<char, 4> magic{'F', 'F', 'M', 'S'};
    std::uint32_t version = kFfmsVersionV2;
    std::uint32_t d_model = kFfmsMinDModel;
    std::uint32_t embed_dim = kFfmsEmbedDimV2;
    std::uint32_t n_heads = kFfmsMinDModel / kFfmsHeadDim;
    std::uint32_t d_ff = kFfmsMinDFf;
    std::uint32_t n_vis_layers = 1u;
    std::uint32_t n_txt_layers = 1u;
    std::uint32_t n_mamba_layers = 1u;
    std::uint32_t vocab_size = 13u;
    std::uint32_t max_seq_len = kFfmsDefaultTestSeqLen;
    std::uint32_t flags = 0u;
    std::uint32_t reserved = 0u;
    std::string vocab_blob;
    std::vector<std::uint8_t> tensor_blob_fp16;
};

// Allocates canonical StrikeMamba-XL FP16 tensors in exact FFMS v2 layout order and
// populates deterministic analytical weights for clean-room oracle verification:
//   - Pure Red 16:9 BGR (0,0,255) -> v_sem = +e_0, aesthetic=0.50, climax=0.50, junk_prob=0.50
//   - "boss" -> +e_0, "menu" -> -e_0, cross_score -> Sigmoid(0) = 0.50
//   - Position-sensitive text Q/K over all non-PAD positions up to max_seq_len.
[[nodiscard]] std::vector<std::uint8_t> build_canonical_strikemamba_tensors(
    const FfmsV2Spec& spec) {
    const std::size_t d = spec.d_model;
    const std::size_t d_ff = spec.d_ff;
    const std::size_t d_in = 2u * d;
    const std::uint16_t fp16_one = float_to_fp16_bits(1.0f);
    const std::uint16_t fp16_neg_one = float_to_fp16_bits(-1.0f);

    std::vector<std::uint16_t> elems;
    elems.reserve(400'000);

    const auto alloc = [&](std::size_t count, std::uint16_t fill = 0u) -> std::size_t {
        const std::size_t base = elems.size();
        elems.insert(elems.end(), count, fill);
        return base;
    };

    // 1. Vision stem & positional embeddings
    (void)alloc(d);           // cls_strike [d]
    (void)alloc(d);           // cls_sem [d]
    (void)alloc(d * 4u);      // motion_proj.w [d, 4]
    (void)alloc(d);           // motion_proj.b [d]
    const std::size_t patch_proj_w = alloc(d * 768u);  // [d, 768]
    (void)alloc(d);                                    // patch_proj.b [d]
    (void)alloc(144u * d);                             // global_pos [144, d]
    const std::size_t fov_proj_w = alloc(d * 768u);    // [d, 768]
    (void)alloc(d);                                    // fov_proj.b [d]
    (void)alloc(576u * d);                             // fov_pos [576, d]

    const auto wire_rgb_patch_proj = [&](std::size_t base) {
        // Planar [C=3, 16, 16]: R at 0, G at 256, B at 512.
        // Pair (0,1): +(R - B), -(R - B); Pair (2,3): +(G - B), -(G - B); Pair (4,5): +(R + B), -(R + B).
        elems[base + (0u * 768u) + 0u] = fp16_one;
        elems[base + (0u * 768u) + 512u] = fp16_neg_one;
        elems[base + (1u * 768u) + 0u] = fp16_neg_one;
        elems[base + (1u * 768u) + 512u] = fp16_one;

        elems[base + (2u * 768u) + 256u] = fp16_one;
        elems[base + (2u * 768u) + 512u] = fp16_neg_one;
        elems[base + (3u * 768u) + 256u] = fp16_neg_one;
        elems[base + (3u * 768u) + 512u] = fp16_one;

        elems[base + (4u * 768u) + 0u] = fp16_one;
        elems[base + (4u * 768u) + 512u] = fp16_one;
        elems[base + (5u * 768u) + 0u] = fp16_neg_one;
        elems[base + (5u * 768u) + 512u] = fp16_neg_one;
    };
    wire_rgb_patch_proj(patch_proj_w);
    wire_rgb_patch_proj(fov_proj_w);

    // 2. Vision Transformer layers
    for (std::uint32_t l = 0; l < spec.n_vis_layers; ++l) {
        (void)alloc(d, fp16_one);                   // ln1.w [d]
        (void)alloc(d);                             // ln1.b [d]
        const std::size_t qkv_w = alloc(3u * d * d);  // qkv.w [3d, d]
        (void)alloc(3u * d);                        // qkv.b [3d]
        const std::size_t out_w = alloc(d * d);     // out.w [d, d]
        (void)alloc(d);                             // out.b [d]
        (void)alloc(d, fp16_one);                   // ln2.w [d]
        (void)alloc(d);                             // ln2.b [d]
        (void)alloc(d_ff * d);                      // fc1.w [d_ff, d]
        (void)alloc(d_ff);                          // fc1.b [d_ff]
        (void)alloc(d * d_ff);                      // fc2.w [d, d_ff]
        (void)alloc(d);                             // fc2.b [d]
        if (l == 0u) {
            for (std::size_t i = 0; i < 6u && i < d; ++i) {
                elems[qkv_w + ((2u * d + i) * d) + i] = fp16_one;
                elems[out_w + (i * d) + i] = fp16_one;
            }
        }
    }

    // 3. Vision final LN & semantic projection [512, d]
    (void)alloc(d, fp16_one);
    (void)alloc(d);
    const std::size_t vis_sem_w = alloc(kFfmsEmbedDimV2 * d);
    for (std::size_t k = 0; k < 3u; ++k) {
        elems[vis_sem_w + (k * d) + (2u * k)] = fp16_one;
        elems[vis_sem_w + (k * d) + (2u * k + 1u)] = fp16_neg_one;
    }

    // 4. Text embeddings, Transformer layers, final LN & semantic projection [512, d]
    const std::size_t tok_embed = alloc(static_cast<std::size_t>(spec.vocab_size) * d);
    const std::size_t txt_pos = alloc(static_cast<std::size_t>(spec.max_seq_len) * d);
    if (spec.vocab_size >= 13u && d >= 64u) {
        // Token 4 ("boss") -> (+1,-1) on (0,1); Token 7 ("menu") -> (-1,+1) on (0,1).
        elems[tok_embed + (4u * d) + 0u] = fp16_one;
        elems[tok_embed + (4u * d) + 1u] = fp16_neg_one;
        elems[tok_embed + (7u * d) + 0u] = fp16_neg_one;
        elems[tok_embed + (7u * d) + 1u] = fp16_one;

        constexpr std::array<std::size_t, 8> kOtherToks{{1, 5, 6, 8, 9, 10, 11, 12}};
        for (std::size_t idx = 0; idx < kOtherToks.size(); ++idx) {
            const std::size_t tok = kOtherToks[idx];
            const std::size_t c0 = 2u * (idx + 1u);
            elems[tok_embed + (tok * d) + c0] = fp16_one;
            elems[tok_embed + (tok * d) + c0 + 1u] = fp16_neg_one;
        }
    }
    if (d >= 34u) {
        for (std::size_t t = 0; t < spec.max_seq_len; ++t) {
            const float p = 0.0625f * static_cast<float>(t + 1u);
            elems[txt_pos + (t * d) + 32u] = float_to_fp16_bits(p);
            elems[txt_pos + (t * d) + 33u] = float_to_fp16_bits(-p);
        }
    }

    for (std::uint32_t l = 0; l < spec.n_txt_layers; ++l) {
        (void)alloc(d, fp16_one);
        (void)alloc(d);
        const std::size_t qkv_w = alloc(3u * d * d);
        (void)alloc(3u * d);
        const std::size_t out_w = alloc(d * d);
        (void)alloc(d);
        (void)alloc(d, fp16_one);
        (void)alloc(d);
        (void)alloc(d_ff * d);
        (void)alloc(d_ff);
        (void)alloc(d * d_ff);
        (void)alloc(d);
        if (l == 0u && d >= 34u) {
            // Q and K attend monotonically by position channel 32; V copies token channels 0..31.
            elems[qkv_w + (0u * d) + 32u] = fp16_one;
            elems[qkv_w + (d * d) + 32u] = fp16_one;
            for (std::size_t i = 0; i < 32u; ++i) {
                elems[qkv_w + ((2u * d + i) * d) + i] = fp16_one;
                elems[out_w + (i * d) + i] = fp16_one;
            }
        }
    }

    (void)alloc(d, fp16_one);
    (void)alloc(d);
    const std::size_t txt_sem_w = alloc(kFfmsEmbedDimV2 * d);
    for (std::size_t k = 0; k < 16u && (2u * k + 1u) < d; ++k) {
        elems[txt_sem_w + (k * d) + (2u * k)] = fp16_one;
        elems[txt_sem_w + (k * d) + (2u * k + 1u)] = fp16_neg_one;
    }

    // 5. Cross-Attention (zero weights -> cross_score = Sigmoid(0) = 0.50 exact)
    (void)alloc(d * d);  // cross_q.w
    (void)alloc(d);      // cross_q.b
    (void)alloc(d * d);  // cross_k.w
    (void)alloc(d);      // cross_k.b
    (void)alloc(d * d);  // cross_v.w
    (void)alloc(d);      // cross_v.b
    (void)alloc(d * d);  // cross_out.w
    (void)alloc(d);      // cross_out.b
    (void)alloc(d);      // cross_score.w [1, d]
    (void)alloc(1u);     // cross_score.b [1]

    // 6. Bi-Mamba + attribute head (zero attr_head -> Sigmoid(0) = [0.50, 0.50, 0.50] exact)
    (void)alloc(d * 2u);  // delta_tau_proj.w [d, 2]
    (void)alloc(d);       // delta_tau_proj.b [d]
    for (std::uint32_t l = 0; l < spec.n_mamba_layers; ++l) {
        (void)alloc(d, fp16_one);  // ln.w
        (void)alloc(d);            // ln.b
        for (int dir = 0; dir < 2; ++dir) {
            (void)alloc((2u * d_in) * d);       // in_proj.w [2*d_in, d]
            (void)alloc(2u * d_in);             // in_proj.b [2*d_in]
            (void)alloc(d_in * 3u);             // conv1d.w [d_in, 3]
            (void)alloc(d_in);                  // conv1d.b [d_in]
            (void)alloc((d_in + 32u) * d_in);   // ssm_proj.w [d_in+32, d_in]
            (void)alloc(d_in + 32u);            // ssm_proj.b [d_in+32]
            (void)alloc(d_in * 16u);            // A_log [d_in, 16]
            (void)alloc(d_in);                  // D [d_in]
        }
        (void)alloc(d * d_in);  // out_proj.w [d, d_in]
        (void)alloc(d);         // out_proj.b [d]
    }
    (void)alloc(d, fp16_one);  // mamba_final_ln.w [d]
    (void)alloc(d);            // mamba_final_ln.b [d]
    (void)alloc(3u * d);       // attr_head.w [3, d]
    (void)alloc(3u);           // attr_head.b [3]

    std::vector<std::uint8_t> bytes(elems.size() * sizeof(std::uint16_t));
    for (std::size_t i = 0; i < elems.size(); ++i) {
        write_le_u16(bytes, i * sizeof(std::uint16_t), elems[i]);
    }
    return bytes;
}

void recompute_ffms_v2_payload_hash(std::vector<std::byte>& bundle) {
    if (bundle.size() < kFfmsV2HeaderBytes) {
        return;
    }
    const auto stored_payload = std::span<const std::byte>{bundle}.subspan(kFfmsV2HeaderBytes);
    const auto digest = sha256_raw(stored_payload);
    for (std::size_t i = 0; i < kFfmsPayloadHashPrefixBytes; ++i) {
        bundle[64 + i] = static_cast<std::byte>(digest[i]);
    }
}

[[nodiscard]] std::vector<std::byte> pack_ffms_v2_bundle(const FfmsV2Spec& spec) {
    const std::size_t raw_payload_size = spec.vocab_blob.size() + spec.tensor_blob_fp16.size();
    std::vector<std::byte> raw_payload(raw_payload_size);
    if (!spec.vocab_blob.empty()) {
        std::memcpy(raw_payload.data(), spec.vocab_blob.data(), spec.vocab_blob.size());
    }
    if (!spec.tensor_blob_fp16.empty()) {
        std::memcpy(raw_payload.data() + spec.vocab_blob.size(),
                    spec.tensor_blob_fp16.data(),
                    spec.tensor_blob_fp16.size());
    }

    std::vector<std::byte> out;
    if (spec.flags == 1u) {
        const std::vector<std::byte> zstream = encode_rfc1950_zlib_stored(raw_payload);
        out.resize(kFfmsV2CompressedPrefixBytes + zstream.size());
        write_le_u64(out, kFfmsV2HeaderBytes, static_cast<std::uint64_t>(raw_payload_size));
        std::memcpy(out.data() + kFfmsV2CompressedPrefixBytes, zstream.data(), zstream.size());
    } else {
        out.resize(kFfmsV2HeaderBytes + raw_payload.size());
        if (!raw_payload.empty()) {
            std::memcpy(out.data() + kFfmsV2HeaderBytes, raw_payload.data(), raw_payload.size());
        }
    }

    for (std::size_t i = 0; i < 4; ++i) {
        out[i] = static_cast<std::byte>(static_cast<std::uint8_t>(spec.magic[i]));
    }
    write_le_u32(out, 4, spec.version);
    write_le_u32(out, 8, spec.d_model);
    write_le_u32(out, 12, spec.embed_dim);
    write_le_u32(out, 16, spec.n_heads);
    write_le_u32(out, 20, spec.d_ff);
    write_le_u32(out, 24, spec.n_vis_layers);
    write_le_u32(out, 28, spec.n_txt_layers);
    write_le_u32(out, 32, spec.n_mamba_layers);
    write_le_u32(out, 36, static_cast<std::uint32_t>(spec.vocab_size));
    write_le_u32(out, 40, spec.max_seq_len);
    write_le_u32(out, 44, static_cast<std::uint32_t>(spec.vocab_blob.size()));
    write_le_u64(out, 48, static_cast<std::uint64_t>(spec.tensor_blob_fp16.size()));
    write_le_u32(out, 56, spec.flags);
    write_le_u32(out, 60, spec.reserved);

    recompute_ffms_v2_payload_hash(out);
    return out;
}

[[nodiscard]] FfmsV2Spec make_valid_ffms_v2_spec(std::uint32_t flags = 0u) {
    FfmsV2Spec spec;
    spec.flags = flags;
    spec.vocab_size = 13u;
    spec.max_seq_len = kFfmsDefaultTestSeqLen;
    spec.vocab_blob =
        "[PAD]\n[UNK]\n[BOS]\n[EOS]\nboss\nfight\n##ing\nmenu\nblur\n-\n!\nact\naz";
    spec.tensor_blob_fp16 = build_canonical_strikemamba_tensors(spec);
    return spec;
}

[[nodiscard]] double embedding_l2_norm(std::span<const float> v) noexcept {
    double sum_sq = 0.0;
    for (const float x : v) {
        sum_sq += static_cast<double>(x) * static_cast<double>(x);
    }
    return std::sqrt(sum_sq);
}

[[nodiscard]] float max_abs_embedding_diff(
    std::span<const float, kSemanticEmbedDim> a,
    std::span<const float, kSemanticEmbedDim> b) noexcept {
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < kSemanticEmbedDim; ++i) {
        max_diff = std::max(max_diff, std::abs(a[i] - b[i]));
    }
    return max_diff;
}

}  // namespace

// FingerprintCache

TEST(FingerprintCacheTest, Sha256FileMatchesNistVectorsAndSignBitBoundaries) {
    test_support::ScopedTempDir sandbox("ut_sha256");

    // Official NIST FIPS 180-4 SHA-256 test vectors.
    struct NistVector {
        std::string_view filename;
        std::string_view content;
        std::string_view expected_hex;
    };
    constexpr std::array<NistVector, 3> kShortVectors{{
        {"empty.bin",
         "",
         "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
        {"abc.bin",
         "abc",
         "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
        {"block_seam_56.bin",
         "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
         "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"},
    }};

    for (const auto& vec : kShortVectors) {
        SCOPED_TRACE(vec.filename);
        const fs::path p = sandbox.write_text(vec.filename, vec.content);
        EXPECT_EQ(FingerprintCache::sha256_file(p), vec.expected_hex);
    }

    // NIST FIPS 180-4 1,000,000 'a's vector exercises >122 8KB streaming chunks.
    constexpr std::size_t kOneMillion = 1'000'000;
    const std::string one_million_a(kOneMillion, 'a');
    const fs::path large_file = sandbox.write_text("million_a.bin", one_million_a);
    EXPECT_EQ(FingerprintCache::sha256_file(large_file),
              "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");

    // Missing file returns empty digest.
    EXPECT_EQ(FingerprintCache::sha256_file(sandbox.child("missing.bin")), "");

    // Sign-bit bytes (0x00, 0x7F, 0x80, 0xFF) and Windows Ctrl-Z (0x1A) binary-mode seam.
    const std::array<std::vector<std::byte>, 6> binary_payloads{{
        test_support::to_bytes({0x00, 0x7F, 0x80, 0xFF}),
        test_support::to_bytes({0x00, 0x7F, 0x00, 0xFF}),
        test_support::to_bytes({0x00, 0x7F, 0x7F, 0xFF}),
        test_support::to_bytes({0x00, 0x7F, 0x80, 0x7F}),
        test_support::to_bytes({0x41, 0x1A, 0x00, 0x42}),
        test_support::to_bytes({0x41, 0x1A, 0x00, 0x43}),
    }};

    std::array<std::string, binary_payloads.size()> digests;
    for (std::size_t i = 0; i < binary_payloads.size(); ++i) {
        const fs::path p = sandbox.write_bytes("bin_" + std::to_string(i) + ".dat",
                                               binary_payloads[i]);
        digests[i] = FingerprintCache::sha256_file(p);
        SCOPED_TRACE(i);
        EXPECT_TRUE(is_lowercase_sha256_hex(digests[i]));
    }
    for (std::size_t i = 0; i < digests.size(); ++i) {
        for (std::size_t j = i + 1; j < digests.size(); ++j) {
            EXPECT_NE(digests[i], digests[j]);
        }
    }
}

TEST(FingerprintCacheTest, ComputeDirFingerprintIsOrderIndependentPrefixFilteredAndSensitive) {
    test_support::ScopedTempDir sandbox("ut_dir_fp");
    const fs::path dir_a = sandbox.create_subdir("order_a");
    const fs::path dir_b = sandbox.create_subdir("order_b");

    // Different creation order, identical jpg contents -> identical sorted "name:sha256" lines.
    sandbox.write_text("order_a/striking_0002.jpg", "");
    sandbox.write_text("order_a/striking_0001.jpg", "abc");
    sandbox.write_text("order_b/striking_0001.jpg", "abc");
    sandbox.write_text("order_b/striking_0002.jpg", "");

    const std::string fp_a = FingerprintCache::compute_dir_fingerprint(dir_a);
    const std::string fp_b = FingerprintCache::compute_dir_fingerprint(dir_b);
    EXPECT_EQ(fp_a, fp_b);

    constexpr std::string_view kEntry1 =
        "striking_0001.jpg:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    constexpr std::string_view kEntry2 =
        "striking_0002.jpg:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
    const std::size_t pos1 = fp_a.find(kEntry1);
    const std::size_t pos2 = fp_a.find(kEntry2);
    ASSERT_NE(pos1, std::string::npos);
    ASSERT_NE(pos2, std::string::npos);
    EXPECT_LT(pos1, pos2);

    // Non-.jpg files and subdirectories must not alter the fingerprint.
    sandbox.write_text("order_a/notes.txt", "ignored");
    sandbox.write_text("order_a/.detect_hash", "ignored");
    (void)sandbox.create_subdir("order_a/subdir.jpg");
    EXPECT_EQ(FingerprintCache::compute_dir_fingerprint(dir_a), fp_a);

    // Prefix filtering ignores non-matching .jpg files and tracks matching ones.
    sandbox.write_text("order_a/other_0001.jpg", "unrelated_v1");
    const std::string fp_prefix_v1 =
        FingerprintCache::compute_dir_fingerprint(dir_a, "striking_");
    EXPECT_EQ(fp_prefix_v1, fp_a);
    EXPECT_NE(FingerprintCache::compute_dir_fingerprint(dir_a, ""), fp_prefix_v1);

    sandbox.write_text("order_a/other_0001.jpg", "unrelated_v2_modified");
    EXPECT_EQ(FingerprintCache::compute_dir_fingerprint(dir_a, "striking_"), fp_prefix_v1);

    // Mutating a single byte in a matching .jpg changes the fingerprint.
    sandbox.write_text("order_a/striking_0002.jpg", "x");
    const std::string fp_mutated =
        FingerprintCache::compute_dir_fingerprint(dir_a, "striking_");
    EXPECT_NE(fp_mutated, fp_prefix_v1);

    // Deleting a matching .jpg changes the fingerprint again.
    fs::remove(dir_a / "striking_0002.jpg");
    const std::string fp_deleted =
        FingerprintCache::compute_dir_fingerprint(dir_a, "striking_");
    EXPECT_NE(fp_deleted, fp_mutated);
    EXPECT_NE(fp_deleted, fp_prefix_v1);

    // Missing and empty directories are handled cleanly.
    EXPECT_EQ(FingerprintCache::compute_dir_fingerprint(sandbox.child("missing_dir")), "");
    const fs::path empty_dir = sandbox.create_subdir("empty_dir");
    const fs::path non_jpg_dir = sandbox.create_subdir("non_jpg_dir");
    sandbox.write_text("non_jpg_dir/readme.txt", "no images here");
    EXPECT_EQ(FingerprintCache::compute_dir_fingerprint(empty_dir), "");
    EXPECT_EQ(FingerprintCache::compute_dir_fingerprint(non_jpg_dir), "");
}

TEST(FingerprintCacheTest, SaveAndLoadRoundTripAndOverwrite) {
    test_support::ScopedTempDir sandbox("ut_fp_io");
    const fs::path hash_file = sandbox.child(".cache_hash");

    EXPECT_EQ(FingerprintCache::load(hash_file), "");

    constexpr std::string_view kFirstValue =
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
    FingerprintCache::save(hash_file, kFirstValue);
    EXPECT_EQ(FingerprintCache::load(hash_file), kFirstValue);

    // Overwriting with a shorter string must truncate prior bytes.
    constexpr std::string_view kSecondValue = "short_v2";
    FingerprintCache::save(hash_file, kSecondValue);
    EXPECT_EQ(FingerprintCache::load(hash_file), kSecondValue);

    // Round-trip an actual multi-file directory fingerprint.
    const fs::path img_dir = sandbox.create_subdir("imgs");
    sandbox.write_text("imgs/a.jpg", "aaa");
    sandbox.write_text("imgs/b.jpg", "bbb");
    const std::string dir_fp = FingerprintCache::compute_dir_fingerprint(img_dir);
    FingerprintCache::save(hash_file, dir_fp);
    EXPECT_EQ(FingerprintCache::load(hash_file), dir_fp);
}

// CropFilter Chain of Responsibility

TEST(CropFilterTest, ContrastFilterEnforcesExactStddevBoundary) {
    constexpr int kPatchSide = 64;
    const ContrastFilter filter;

    EXPECT_FALSE(filter.accept(cv::Mat{}));
    EXPECT_FALSE(filter.accept(cv::Mat(kPatchSide, kPatchSide, CV_8UC1, cv::Scalar(128))));

    struct StddevCase {
        int delta;
        bool expected_accept;
    };
    constexpr std::array<StddevCase, 3> kBoundaryCases{{
        {24, false},
        {25, true},
        {26, true},
    }};

    for (const auto& tc : kBoundaryCases) {
        SCOPED_TRACE(tc.delta);
        const cv::Mat patch = make_exact_stddev_patch(kPatchSide, tc.delta);
        EXPECT_EQ(filter.accept(patch), tc.expected_accept);
    }
}

TEST(CropFilterTest, EdgeDensityFilterRejectsFlatAndLowEdgeAcceptsDenseGrid) {
    const EdgeDensityFilter filter;

    EXPECT_FALSE(filter.accept(cv::Mat{}));
    EXPECT_FALSE(filter.accept(cv::Mat(64, 128, CV_8UC1, cv::Scalar(128))));

    // Single sharp vertical split on a 200x200 image produces < 1.5% edges (< 5% threshold).
    cv::Mat single_edge(200, 200, CV_8UC1, cv::Scalar(30));
    single_edge(cv::Rect(100, 0, 100, 200)).setTo(cv::Scalar(225));
    EXPECT_FALSE(filter.accept(single_edge));

    // Dense 6px black/white checkerboard avoids 3x3 Sobel/Canny NMS aliasing
    // while yielding well over 5% edge density (~25-30%).
    cv::Mat dense_grid(64, 128, CV_8UC1);
    for (int r = 0; r < dense_grid.rows; ++r) {
        auto* row = dense_grid.ptr<std::uint8_t>(r);
        for (int c = 0; c < dense_grid.cols; ++c) {
            row[c] = (((r / 6) + (c / 6)) % 2 == 0) ? 0 : 255;
        }
    }
    EXPECT_TRUE(filter.accept(dense_grid));
}

TEST(CropFilterTest, ComponentCountFilterRejectsUniformAndSingleBlobAcceptsTextRow) {
    const ComponentCountFilter filter;

    EXPECT_FALSE(filter.accept(cv::Mat{}));
    EXPECT_FALSE(filter.accept(cv::Mat(64, 200, CV_8UC1, cv::Scalar(220))));

    // One isolated rectangle on a 300px-wide canvas: 1 * 100 / 300 = 0.33 < 1.0.
    cv::Mat single_blob(64, 300, CV_8UC1, cv::Scalar(240));
    cv::rectangle(single_blob, cv::Rect(130, 16, 20, 32), cv::Scalar(15), cv::FILLED);
    EXPECT_FALSE(filter.accept(single_blob));

    // Eight well-separated hollow dark glyph rings on a 200px-wide canvas:
    // produces >= 8 components (>= 4.0 per 100px) under either Otsu threshold polarity.
    cv::Mat glyph_row(64, 200, CV_8UC1, cv::Scalar(240));
    constexpr int kGlyphCount = 8;
    for (int i = 0; i < kGlyphCount; ++i) {
        const int x = 10 + (i * 22);
        cv::rectangle(glyph_row, cv::Rect(x, 16, 14, 30), cv::Scalar(15), 3);
    }
    EXPECT_TRUE(filter.accept(glyph_row));
}

// CropDeduplicator

TEST(CropDeduplicatorTest, HandlesEmptyMultiItemResizeThresholdAndChannelCount) {
    const CropDeduplicator dedup(0.85);

    const cv::Mat h_bgr = make_stripe_pattern(80, 120, true, 3);
    const cv::Mat v_bgr = make_stripe_pattern(80, 120, false, 3);
    const cv::Mat diag_bgr = make_diagonal_checker(80, 120);
    const cv::Mat h_gray = make_stripe_pattern(80, 120, true, 1);
    const cv::Mat h_bgra = make_stripe_pattern(80, 120, true, 4);

    // Empty candidate always rejected; valid candidate against empty set accepted.
    const std::span<const cv::Mat> empty_saved{};
    EXPECT_FALSE(dedup.is_unique(cv::Mat{}, empty_saved));
    EXPECT_TRUE(dedup.is_unique(h_bgr, empty_saved));
    EXPECT_FALSE(dedup.is_unique(cv::Mat{}, {h_bgr}));

    // Identical images rejected across 1ch, 3ch, and 4ch inputs.
    EXPECT_FALSE(dedup.is_unique(h_bgr.clone(), {h_bgr}));
    EXPECT_FALSE(dedup.is_unique(h_gray.clone(), {h_gray}));
    EXPECT_FALSE(dedup.is_unique(h_bgra.clone(), {h_bgra}));
    EXPECT_FALSE(dedup.is_unique(h_gray, {h_bgr}));
    EXPECT_FALSE(dedup.is_unique(h_bgra, {h_bgr}));

    // Multi-item set: duplicate matches item #2 of 3 (middle element).
    const std::vector<cv::Mat> saved_three{h_bgr, v_bgr, diag_bgr};
    EXPECT_FALSE(dedup.is_unique(v_bgr.clone(), std::span<const cv::Mat>{saved_three}));

    // Distinct patterns accepted as unique.
    EXPECT_TRUE(dedup.is_unique(v_bgr, {h_bgr}));

    // Resize invariance: exact same visual pattern scaled 2x must deduplicate.
    cv::Mat h_double;
    cv::resize(h_bgr, h_double, cv::Size(240, 160), 0.0, 0.0, cv::INTER_NEAREST);
    EXPECT_FALSE(dedup.is_unique(h_double, {h_bgr}));

    // Threshold seam: 50/50 blend of two orthogonal half-split patterns has
    // Pearson r ~= 0.707 and uncentered cosine ~= 0.866 — strictly in (0.50, 0.999).
    cv::Mat half_h(64, 64, CV_8UC3, cv::Scalar(0, 0, 0));
    half_h(cv::Rect(0, 32, 64, 32)).setTo(cv::Scalar(255, 255, 255));
    cv::Mat half_v(64, 64, CV_8UC3, cv::Scalar(0, 0, 0));
    half_v(cv::Rect(32, 0, 32, 64)).setTo(cv::Scalar(255, 255, 255));
    cv::Mat blended;
    cv::addWeighted(half_h, 0.5, half_v, 0.5, 0.0, blended);

    const CropDeduplicator loose(0.50);
    const CropDeduplicator strict(0.999);
    EXPECT_FALSE(loose.is_unique(blended, {half_h}));
    EXPECT_TRUE(strict.is_unique(blended, {half_h}));
}

TEST(CropDeduplicatorTest, CachedThumbnailApiMatchesStatelessDecisionsAndLifecycle) {
    static_assert(!std::is_copy_constructible_v<CropDeduplicator>);
    static_assert(!std::is_copy_assignable_v<CropDeduplicator>);
    static_assert(std::is_move_constructible_v<CropDeduplicator>);
    static_assert(std::is_move_assignable_v<CropDeduplicator>);

    constexpr double kDefaultThreshold = 0.85;
    constexpr double kLooseThreshold = 0.50;
    constexpr double kStrictThreshold = 0.999;
    constexpr int kCropHeight = 80;
    constexpr int kCropWidth = 120;
    constexpr int kDoubleWidth = 240;
    constexpr int kDoubleHeight = 160;
    constexpr int kSeamSide = 64;
    constexpr int kHalfSide = 32;

    const cv::Mat h_bgr = make_stripe_pattern(kCropHeight, kCropWidth, true, 3);
    const cv::Mat v_bgr = make_stripe_pattern(kCropHeight, kCropWidth, false, 3);
    const cv::Mat diag_bgr = make_diagonal_checker(kCropHeight, kCropWidth);
    const cv::Mat h_gray = make_stripe_pattern(kCropHeight, kCropWidth, true, 1);
    const cv::Mat h_bgra = make_stripe_pattern(kCropHeight, kCropWidth, true, 4);
    cv::Mat h_double;
    cv::resize(h_bgr, h_double, cv::Size(kDoubleWidth, kDoubleHeight), 0.0, 0.0, cv::INTER_NEAREST);

    CropDeduplicator cached(kDefaultThreshold);
    const CropDeduplicator stateless(kDefaultThreshold);
    std::vector<cv::Mat> saved_reference;

    EXPECT_EQ(cached.cached_count(), 0u);
    EXPECT_FALSE(cached.is_unique_against_cached(cv::Mat{}));
    EXPECT_FALSE(cached.try_add(cv::Mat{}));
    EXPECT_EQ(cached.cached_count(), 0u);

    // Unsupported pixel depth (CV_32FC3) and channel count (2ch) must be rejected
    // identically by stateless is_unique and cached APIs even when saved set is empty.
    const cv::Mat float_crop(kCropHeight, kCropWidth, CV_32FC3, cv::Scalar(0.5F, 0.5F, 0.5F));
    const cv::Mat two_ch_crop(kCropHeight, kCropWidth, CV_8UC2, cv::Scalar(64, 192));
    const std::span<const cv::Mat> empty_saved{};
    EXPECT_FALSE(stateless.is_unique(float_crop, empty_saved));
    EXPECT_FALSE(cached.is_unique_against_cached(float_crop));
    EXPECT_FALSE(cached.try_add(float_crop));
    EXPECT_FALSE(stateless.is_unique(two_ch_crop, empty_saved));
    EXPECT_FALSE(cached.is_unique_against_cached(two_ch_crop));
    EXPECT_FALSE(cached.try_add(two_ch_crop));
    EXPECT_EQ(cached.cached_count(), 0u);

    // Non-mutating check must leave cache empty.
    EXPECT_TRUE(cached.is_unique_against_cached(h_bgr));
    EXPECT_EQ(cached.cached_count(), 0u);

    // Verify step-by-step decision parity across 1ch/3ch/4ch, resize, empty seam, and multi-item sets.
    struct SequenceStep {
        std::string_view label;
        cv::Mat crop;
        bool expected_unique;
    };
    const std::array<SequenceStep, 10> steps{{
        {"first_horizontal_bgr", h_bgr, true},
        {"dup_horizontal_bgr", h_bgr.clone(), false},
        {"dup_horizontal_gray_1ch", h_gray, false},
        {"dup_horizontal_bgra_4ch", h_bgra, false},
        {"dup_horizontal_resized_2x", h_double, false},
        {"empty_mid_session_seam", cv::Mat{}, false},
        {"distinct_vertical_bgr", v_bgr, true},
        {"distinct_diagonal_bgr", diag_bgr, true},
        {"dup_middle_element_vertical", v_bgr.clone(), false},
        {"dup_diagonal_clone", diag_bgr.clone(), false},
    }};

    for (const auto& step : steps) {
        SCOPED_TRACE(step.label);
        const bool stateless_unique =
            stateless.is_unique(step.crop, std::span<const cv::Mat>{saved_reference});
        const bool cached_peek = cached.is_unique_against_cached(step.crop);
        EXPECT_EQ(stateless_unique, step.expected_unique);
        EXPECT_EQ(cached_peek, stateless_unique);

        const std::size_t count_before = cached.cached_count();
        const bool added = cached.try_add(step.crop);
        EXPECT_EQ(added, stateless_unique);
        if (added) {
            saved_reference.push_back(step.crop);
            EXPECT_EQ(cached.cached_count(), count_before + 1u);
        } else {
            EXPECT_EQ(cached.cached_count(), count_before);
        }
    }
    EXPECT_EQ(cached.cached_count(), saved_reference.size());

    // Move preserves cached thumbnails and deduplication decisions.
    CropDeduplicator moved_ctor(std::move(cached));
    EXPECT_EQ(moved_ctor.cached_count(), saved_reference.size());
    EXPECT_FALSE(moved_ctor.is_unique_against_cached(h_bgr));
    EXPECT_FALSE(moved_ctor.try_add(v_bgr.clone()));
    EXPECT_EQ(moved_ctor.cached_count(), saved_reference.size());

    CropDeduplicator moved_assign(kLooseThreshold);
    moved_assign = std::move(moved_ctor);
    EXPECT_EQ(moved_assign.cached_count(), saved_reference.size());
    EXPECT_FALSE(moved_assign.is_unique_against_cached(diag_bgr));

    // clear_cache() empties stored thumbnails while preserving threshold.
    moved_assign.clear_cache();
    EXPECT_EQ(moved_assign.cached_count(), 0u);
    EXPECT_TRUE(moved_assign.is_unique_against_cached(h_bgr));
    EXPECT_TRUE(moved_assign.try_add(h_bgr));
    EXPECT_EQ(moved_assign.cached_count(), 1u);
    EXPECT_FALSE(moved_assign.try_add(h_bgr.clone()));

    // Threshold seam parity: 50/50 blend of orthogonal half-splits strictly in (0.50, 0.999).
    cv::Mat half_h(kSeamSide, kSeamSide, CV_8UC3, cv::Scalar(0, 0, 0));
    half_h(cv::Rect(0, kHalfSide, kSeamSide, kHalfSide)).setTo(cv::Scalar(255, 255, 255));
    cv::Mat half_v(kSeamSide, kSeamSide, CV_8UC3, cv::Scalar(0, 0, 0));
    half_v(cv::Rect(kHalfSide, 0, kHalfSide, kSeamSide)).setTo(cv::Scalar(255, 255, 255));
    cv::Mat blended;
    cv::addWeighted(half_h, 0.5, half_v, 0.5, 0.0, blended);

    CropDeduplicator loose(kLooseThreshold);
    CropDeduplicator strict(kStrictThreshold);
    ASSERT_TRUE(loose.try_add(half_h));
    ASSERT_TRUE(strict.try_add(half_h));
    EXPECT_EQ(loose.is_unique_against_cached(blended), loose.is_unique(blended, {half_h}));
    EXPECT_EQ(strict.is_unique_against_cached(blended), strict.is_unique(blended, {half_h}));
    EXPECT_FALSE(loose.try_add(blended));
    EXPECT_TRUE(strict.try_add(blended));
    EXPECT_EQ(loose.cached_count(), 1u);
    EXPECT_EQ(strict.cached_count(), 2u);
}

TEST(CropDeduplicatorTest, EmbeddingDeduplicationEnforcesDimensionFiniteZeroCosineSeamsAndReset) {
    constexpr double kThreshold = 0.80;
    constexpr float kBoundaryEps = 1.0e-4f;
    CropDeduplicator dedup(kThreshold);

    // Wrong dimensions (0, 255, 257) rejected without mutating cache.
    const std::vector<float> empty_vec;
    const std::vector<float> short_vec(kSemanticEmbedDim - 1, 0.25f);
    const std::vector<float> long_vec(kSemanticEmbedDim + 1, 0.25f);
    EXPECT_FALSE(dedup.is_embedding_unique_against_cached(empty_vec));
    EXPECT_FALSE(dedup.try_add_embedding(empty_vec));
    EXPECT_FALSE(dedup.is_embedding_unique_against_cached(short_vec));
    EXPECT_FALSE(dedup.try_add_embedding(short_vec));
    EXPECT_FALSE(dedup.is_embedding_unique_against_cached(long_vec));
    EXPECT_FALSE(dedup.try_add_embedding(long_vec));
    EXPECT_EQ(dedup.cached_count(), 0u);

    // Zero vector and non-finite (NaN / +Inf / -Inf) vectors rejected at start, middle, and end.
    std::array<float, kSemanticEmbedDim> zero_embed{};
    EXPECT_FALSE(dedup.is_embedding_unique_against_cached(zero_embed));
    EXPECT_FALSE(dedup.try_add_embedding(zero_embed));

    struct NonFiniteCase {
        std::string_view label;
        std::size_t index;
        float bad_value;
    };
    const std::array<NonFiniteCase, 5> non_finite_cases{{
        {"nan_at_0", 0, std::numeric_limits<float>::quiet_NaN()},
        {"nan_at_mid", kSemanticEmbedDim / 2, std::numeric_limits<float>::quiet_NaN()},
        {"nan_at_last", kSemanticEmbedDim - 1, std::numeric_limits<float>::quiet_NaN()},
        {"pos_inf_at_0", 0, std::numeric_limits<float>::infinity()},
        {"neg_inf_at_last", kSemanticEmbedDim - 1, -std::numeric_limits<float>::infinity()},
    }};
    for (const auto& tc : non_finite_cases) {
        SCOPED_TRACE(tc.label);
        std::array<float, kSemanticEmbedDim> poisoned{};
        poisoned[0] = 1.0f;
        poisoned[tc.index] = tc.bad_value;
        EXPECT_FALSE(dedup.is_embedding_unique_against_cached(poisoned));
        EXPECT_FALSE(dedup.try_add_embedding(poisoned));
        EXPECT_EQ(dedup.cached_count(), 0u);
    }

    // Seed e_0 via non-unit scaled vector [5.0, 0, ...]: must normalize internally and store 1 item.
    std::array<float, kSemanticEmbedDim> scaled_e0{};
    scaled_e0[0] = 5.0f;
    EXPECT_TRUE(dedup.is_embedding_unique_against_cached(scaled_e0));
    EXPECT_EQ(dedup.cached_count(), 0u);
    ASSERT_TRUE(dedup.try_add_embedding(scaled_e0));
    EXPECT_EQ(dedup.cached_count(), 1u);

    // Different positive scale [2.5, 0, ...] has unit cosine 1.0 >= 0.80 -> rejected.
    std::array<float, kSemanticEmbedDim> rescaled_e0{};
    rescaled_e0[0] = 2.5f;
    EXPECT_FALSE(dedup.is_embedding_unique_against_cached(rescaled_e0));
    EXPECT_FALSE(dedup.try_add_embedding(rescaled_e0));
    EXPECT_EQ(dedup.cached_count(), 1u);

    // Valid -> Failing -> Valid seam: mid-session invalid vector leaves cached e_0 uncorrupted.
    std::array<float, kSemanticEmbedDim> mid_nan{};
    mid_nan[0] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(dedup.try_add_embedding(mid_nan));
    EXPECT_FALSE(dedup.try_add_embedding(short_vec));
    EXPECT_EQ(dedup.cached_count(), 1u);
    EXPECT_FALSE(dedup.is_embedding_unique_against_cached(rescaled_e0));

    // Exact cosine threshold seam against e_0 = [1, 0, ...]:
    //   dot = 0.80 (exact 3-4-5 Pythagorean triple [0.80, 0.60, 0, ...]) -> rejected (>= threshold)
    //   dot = 0.80 + eps -> rejected
    //   dot = 0.80 - eps -> accepted (< threshold)
    const auto make_planar_unit = [](float cos_val, std::size_t orth_axis) {
        std::array<float, kSemanticEmbedDim> v{};
        v[0] = cos_val;
        v[orth_axis] = std::sqrt(std::max(0.0f, 1.0f - (cos_val * cos_val)));
        return v;
    };

    std::array<float, kSemanticEmbedDim> exact_on_threshold{};
    exact_on_threshold[0] = 0.80f;
    exact_on_threshold[1] = 0.60f;
    EXPECT_FALSE(dedup.is_embedding_unique_against_cached(exact_on_threshold));
    EXPECT_FALSE(dedup.try_add_embedding(exact_on_threshold));

    const auto above_threshold = make_planar_unit(0.80f + kBoundaryEps, 1);
    EXPECT_FALSE(dedup.is_embedding_unique_against_cached(above_threshold));
    EXPECT_FALSE(dedup.try_add_embedding(above_threshold));
    EXPECT_EQ(dedup.cached_count(), 1u);

    // Place orthogonal component on axis 2 so adding below_threshold does not collide with axis 1 checks.
    const auto below_threshold = make_planar_unit(0.80f - kBoundaryEps, 2);
    EXPECT_TRUE(dedup.is_embedding_unique_against_cached(below_threshold));
    ASSERT_TRUE(dedup.try_add_embedding(below_threshold));
    EXPECT_EQ(dedup.cached_count(), 2u);

    // Anti-parallel vector [-1, 0, ...] has cosine -1.0 < 0.80 -> must be accepted (catches abs(dot) bug).
    std::array<float, kSemanticEmbedDim> neg_e0{};
    neg_e0[0] = -1.0f;
    EXPECT_TRUE(dedup.is_embedding_unique_against_cached(neg_e0));
    ASSERT_TRUE(dedup.try_add_embedding(neg_e0));
    EXPECT_EQ(dedup.cached_count(), 3u);

    // Move construction & clear_cache() reset stored embeddings while preserving threshold.
    CropDeduplicator moved(std::move(dedup));
    EXPECT_EQ(moved.cached_count(), 3u);
    EXPECT_FALSE(moved.is_embedding_unique_against_cached(scaled_e0));

    moved.clear_cache();
    EXPECT_EQ(moved.cached_count(), 0u);
    EXPECT_TRUE(moved.is_embedding_unique_against_cached(scaled_e0));
    EXPECT_TRUE(moved.try_add_embedding(scaled_e0));
    EXPECT_EQ(moved.cached_count(), 1u);
    EXPECT_FALSE(moved.try_add_embedding(exact_on_threshold));
}

// FrameScorer (StrikeMamba-XL FFMS v2, 512-D, NVIDIA-GPU-only SM >= 8.0)

TEST(FrameScorerTest, PlatformGpuProbeAndFfmsV2BinaryAndZlibSeams) {
    static_assert(kSemanticEmbedDim == 512u);
    static_assert(!std::is_copy_constructible_v<FrameScorer>);
    static_assert(!std::is_copy_assignable_v<FrameScorer>);
    static_assert(std::is_nothrow_move_constructible_v<FrameScorer>);
    static_assert(std::is_nothrow_move_assignable_v<FrameScorer>);

    const ScoringQuery query_a{.prompt = "boss", .negative_prompt = "menu"};
    const ScoringQuery query_b{.prompt = "boss", .negative_prompt = "blur"};
    EXPECT_EQ(query_a, query_a);
    EXPECT_NE(query_a, query_b);

#ifdef _WIN32
    EXPECT_TRUE(FrameScorer::is_platform_supported());
#else
    EXPECT_FALSE(FrameScorer::is_platform_supported());
    EXPECT_FALSE(FrameScorer::is_gpu_available());
#endif

    const FfmsV2Spec base_f0 = make_valid_ffms_v2_spec(0u);
    const FfmsV2Spec base_f1 = make_valid_ffms_v2_spec(1u);
    const std::vector<std::byte> valid_f0 = pack_ffms_v2_bundle(base_f0);
    const std::vector<std::byte> valid_f1 = pack_ffms_v2_bundle(base_f1);

    test_support::ScopedTempDir sandbox("ut_ffms_v2_loader");
    const fs::path unicode_dir = sandbox.create_subdir(u8"models_café_動画");
    const fs::path valid_file = unicode_dir / test_support::path_from_u8(u8"striking_v2_動画.ffms");
    {
        std::ofstream out(valid_file, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(static_cast<bool>(out));
        out.write(reinterpret_cast<const char*>(valid_f1.data()),
                  static_cast<std::streamsize>(valid_f1.size()));
        out.flush();
        ASSERT_TRUE(static_cast<bool>(out));
    }

    if (!FrameScorer::is_gpu_available()) {
        // Strict zero-CPU-fallback fail-fast contract when SM >= 8.0 GPU is absent.
        const FrameScorer no_gpu_default;
        EXPECT_FALSE(no_gpu_default.is_ready());
        EXPECT_TRUE(no_gpu_default.model_id().empty());
        EXPECT_EQ(FrameScorer::from_bytes(valid_f0), nullptr);
        EXPECT_EQ(FrameScorer::from_bytes(valid_f1), nullptr);
        EXPECT_EQ(FrameScorer::from_file(valid_file), nullptr);

        std::array<float, kSemanticEmbedDim> emb{};
        emb.fill(7.0f);
        EXPECT_FALSE(no_gpu_default.encode_text("boss", emb));
        EXPECT_TRUE(std::ranges::all_of(emb, [](float x) noexcept { return x == 0.0f; }));

        const cv::Mat sample(180, 320, CV_8UC3, cv::Scalar(0, 0, 255));
        const ScoredFrame failed = no_gpu_default.evaluate(sample);
        EXPECT_FALSE(failed.valid);
        EXPECT_DOUBLE_EQ(failed.score, 0.0);
        EXPECT_DOUBLE_EQ(failed.climax, 0.0);
        EXPECT_DOUBLE_EQ(no_gpu_default.score(sample), 0.0);

        GTEST_SKIP() << "NVIDIA CUDA GPU (SM >= 8.0) unavailable on host (is_platform_supported="
                     << FrameScorer::is_platform_supported()
                     << "); fail-fast contract verified";
    }

    const std::string expected_id_f0 = sha256_hex_bytes(valid_f0);
    const std::string expected_id_f1 = sha256_hex_bytes(valid_f1);
    ASSERT_TRUE(is_lowercase_sha256_hex(expected_id_f0));
    ASSERT_TRUE(is_lowercase_sha256_hex(expected_id_f1));
    EXPECT_NE(expected_id_f0, expected_id_f1);

    auto scorer_f0 = FrameScorer::from_bytes(valid_f0);
    auto scorer_f1 = FrameScorer::from_bytes(valid_f1);
    ASSERT_NE(scorer_f0, nullptr);
    ASSERT_NE(scorer_f1, nullptr);
    EXPECT_TRUE(scorer_f0->is_ready());
    EXPECT_TRUE(scorer_f1->is_ready());
    EXPECT_EQ(scorer_f0->model_id(), expected_id_f0);
    EXPECT_EQ(scorer_f1->model_id(), expected_id_f1);

    // flags=0 (uncompressed) and flags=1 (zlib-compressed) produce identical GPU evaluations.
    const cv::Mat red_16x9(180, 320, CV_8UC3, cv::Scalar(0, 0, 255));
    const ScoredFrame eval_f0 = scorer_f0->evaluate(red_16x9, query_a);
    const ScoredFrame eval_f1 = scorer_f1->evaluate(red_16x9, query_a);
    ASSERT_TRUE(eval_f0.valid);
    ASSERT_TRUE(eval_f1.valid);
    EXPECT_NEAR(eval_f0.score, eval_f1.score, 1.0e-4);
    EXPECT_LT(max_abs_embedding_diff(eval_f0.embedding, eval_f1.embedding), 1.0e-4f);

    // Exact minimum boundaries (vocab_size == 4, max_seq_len == 8, flags == 1) succeed and
    // enforce header-driven max_seq_len truncation (6 content tokens kept, 7th truncated).
    {
        FfmsV2Spec min_spec = base_f1;
        min_spec.vocab_size = kFfmsMinVocabSize;
        min_spec.max_seq_len = kFfmsMinSeqLen;
        min_spec.vocab_blob = "[PAD]\n[UNK]\n[BOS]\n[EOS]";
        min_spec.tensor_blob_fp16 = build_canonical_strikemamba_tensors(min_spec);
        const auto min_bundle = pack_ffms_v2_bundle(min_spec);
        auto min_scorer = FrameScorer::from_bytes(min_bundle);
        ASSERT_NE(min_scorer, nullptr);
        EXPECT_TRUE(min_scorer->is_ready());
        EXPECT_EQ(min_scorer->model_id(), sha256_hex_bytes(min_bundle));

        std::array<float, kSemanticEmbedDim> emb6{};
        std::array<float, kSemanticEmbedDim> emb7{};
        ASSERT_TRUE(min_scorer->encode_text("a a a a a a", emb6));
        ASSERT_TRUE(min_scorer->encode_text("a a a a a a b", emb7));
        EXPECT_LT(max_abs_embedding_diff(emb6, emb7), 1.0e-4f);
    }

    // from_file Unicode path parity + invalid file rejection.
    auto file_scorer = FrameScorer::from_file(valid_file);
    ASSERT_NE(file_scorer, nullptr);
    EXPECT_TRUE(file_scorer->is_ready());
    EXPECT_EQ(file_scorer->model_id(), expected_id_f1);
    EXPECT_EQ(file_scorer->model_id(), FingerprintCache::sha256_file(valid_file));

    EXPECT_EQ(FrameScorer::from_file(sandbox.child("missing.ffms")), nullptr);
    EXPECT_EQ(FrameScorer::from_file(unicode_dir), nullptr);
    EXPECT_EQ(FrameScorer::from_file(sandbox.write_bytes("empty.ffms", {})), nullptr);
    EXPECT_EQ(FrameScorer::from_file(sandbox.write_text("corrupt.ffms", "not_ffms_v2")), nullptr);

    // Table-driven FFMS v2 80-byte header + zlib boundary & poison seams.
    struct PoisonCase {
        std::string_view label;
        std::vector<std::byte> bytes;
    };
    std::vector<PoisonCase> poison_cases;

    poison_cases.push_back({"empty_buffer", {}});
    poison_cases.push_back(
        {"truncated_79_byte_header",
         std::vector<std::byte>(valid_f0.begin(), valid_f0.begin() + 79)});
    poison_cases.push_back(
        {"header_only_80_bytes",
         std::vector<std::byte>(valid_f0.begin(), valid_f0.begin() + kFfmsV2HeaderBytes)});

    {
        auto b = valid_f0;
        b[3] = static_cast<std::byte>('X');
        recompute_ffms_v2_payload_hash(b);
        poison_cases.push_back({"bad_magic_ffmx", std::move(b)});
    }
    for (const std::uint32_t bad_ver : {0u, 1u, 3u}) {
        auto b = valid_f0;
        write_le_u32(b, 4, bad_ver);
        recompute_ffms_v2_payload_hash(b);
        poison_cases.push_back(
            {bad_ver == 0u ? "bad_version_0"
                           : (bad_ver == 1u ? "bad_version_1_legacy" : "bad_version_3"),
             std::move(b)});
    }
    for (const std::uint32_t bad_d : {48u, 80u, kFfmsMaxDModel + 64u}) {
        auto b = valid_f0;
        write_le_u32(b, 8, bad_d);
        recompute_ffms_v2_payload_hash(b);
        poison_cases.push_back(
            {bad_d == 48u ? "d_model_below_min_48"
                          : (bad_d == 80u ? "d_model_head_dim_mismatch_80"
                                          : "d_model_above_max_1088"),
             std::move(b)});
    }
    for (const std::uint32_t bad_emb : {256u, 511u, 513u}) {
        auto b = valid_f0;
        write_le_u32(b, 12, bad_emb);
        recompute_ffms_v2_payload_hash(b);
        poison_cases.push_back(
            {bad_emb == 256u ? "embed_dim_256_legacy"
                             : (bad_emb == 511u ? "embed_dim_511" : "embed_dim_513"),
             std::move(b)});
    }
    for (const std::uint32_t bad_heads : {0u, 2u}) {
        auto b = valid_f0;
        write_le_u32(b, 16, bad_heads);
        recompute_ffms_v2_payload_hash(b);
        poison_cases.push_back(
            {bad_heads == 0u ? "n_heads_0" : "n_heads_mismatch_d_model", std::move(b)});
    }
    for (const std::uint32_t bad_dff : {48u, 65u, kFfmsMaxDFf + 16u}) {
        auto b = valid_f0;
        write_le_u32(b, 20, bad_dff);
        recompute_ffms_v2_payload_hash(b);
        poison_cases.push_back(
            {bad_dff == 48u ? "d_ff_below_min_48"
                            : (bad_dff == 65u ? "d_ff_unaligned_65" : "d_ff_above_max_8208"),
             std::move(b)});
    }
    for (const std::uint32_t bad_vis : {0u, kFfmsMaxVisLayers + 1u}) {
        auto b = valid_f0;
        write_le_u32(b, 24, bad_vis);
        recompute_ffms_v2_payload_hash(b);
        poison_cases.push_back(
            {bad_vis == 0u ? "n_vis_layers_0" : "n_vis_layers_33", std::move(b)});
    }
    for (const std::uint32_t bad_txt : {0u, kFfmsMaxTxtLayers + 1u}) {
        auto b = valid_f0;
        write_le_u32(b, 28, bad_txt);
        recompute_ffms_v2_payload_hash(b);
        poison_cases.push_back(
            {bad_txt == 0u ? "n_txt_layers_0" : "n_txt_layers_33", std::move(b)});
    }
    for (const std::uint32_t bad_mamba : {0u, kFfmsMaxMambaLayers + 1u}) {
        auto b = valid_f0;
        write_le_u32(b, 32, bad_mamba);
        recompute_ffms_v2_payload_hash(b);
        poison_cases.push_back(
            {bad_mamba == 0u ? "n_mamba_layers_0" : "n_mamba_layers_17", std::move(b)});
    }
    {
        FfmsV2Spec s = base_f0;
        s.vocab_size = kFfmsMinVocabSize - 1u;
        s.vocab_blob = "[PAD]\n[UNK]\n[BOS]";
        s.tensor_blob_fp16 = build_canonical_strikemamba_tensors(s);
        poison_cases.push_back({"vocab_size_below_min_3", pack_ffms_v2_bundle(s)});
    }
    {
        auto b = valid_f0;
        write_le_u32(b, 36, kFfmsMaxVocabSize + 1u);
        recompute_ffms_v2_payload_hash(b);
        poison_cases.push_back({"vocab_size_above_max_65537", std::move(b)});
    }
    for (const std::uint32_t bad_seq : {kFfmsMinSeqLen - 1u, kFfmsMaxSeqLen + 1u}) {
        auto b = valid_f0;
        write_le_u32(b, 40, bad_seq);
        recompute_ffms_v2_payload_hash(b);
        poison_cases.push_back(
            {bad_seq < kFfmsMinSeqLen ? "max_seq_len_below_min_7" : "max_seq_len_above_max_257",
             std::move(b)});
    }
    {
        auto b = valid_f0;
        write_le_u32(b, 44, 0u);
        recompute_ffms_v2_payload_hash(b);
        poison_cases.push_back({"zero_vocab_blob_bytes", std::move(b)});
    }
    {
        FfmsV2Spec s = base_f0;
        s.tensor_blob_fp16.resize(s.tensor_blob_fp16.size() - 2u);
        poison_cases.push_back({"tensor_blob_bytes_minus_2", pack_ffms_v2_bundle(s)});
    }
    {
        FfmsV2Spec s = base_f0;
        s.tensor_blob_fp16.push_back(0u);
        s.tensor_blob_fp16.push_back(0u);
        poison_cases.push_back({"tensor_blob_bytes_plus_2", pack_ffms_v2_bundle(s)});
    }
    {
        // uint64 wraparound seam: 80ULL + vocab_blob_bytes + tensor_blob_bytes wraps in 64-bit.
        auto b = valid_f0;
        write_le_u64(b, 48, std::numeric_limits<std::uint64_t>::max() - 16ULL);
        recompute_ffms_v2_payload_hash(b);
        poison_cases.push_back({"uint64_total_size_wraparound_overflow", std::move(b)});
    }
    for (const std::uint32_t bad_flags : {2u, 0x8000'0000u}) {
        auto b = valid_f0;
        write_le_u32(b, 56, bad_flags);
        recompute_ffms_v2_payload_hash(b);
        poison_cases.push_back(
            {bad_flags == 2u ? "bad_flags_2" : "bad_flags_sign_bit", std::move(b)});
    }
    {
        auto b = valid_f0;
        write_le_u32(b, 60, 1u);
        recompute_ffms_v2_payload_hash(b);
        poison_cases.push_back({"nonzero_reserved_field", std::move(b)});
    }
    {
        auto b = valid_f0;
        b.push_back(std::byte{0x00});
        recompute_ffms_v2_payload_hash(b);
        poison_cases.push_back({"flags0_trailing_extra_byte", std::move(b)});
    }
    {
        auto b = valid_f0;
        b.pop_back();
        recompute_ffms_v2_payload_hash(b);
        poison_cases.push_back({"flags0_truncated_1_byte", std::move(b)});
    }
    {
        auto b = valid_f0;
        b[kFfmsV2HeaderBytes + 4] ^= std::byte{0x01};
        poison_cases.push_back({"one_bit_flipped_payload_sha256_mismatch", std::move(b)});
    }
    {
        auto b = valid_f1;
        b[79] ^= std::byte{0x01};
        poison_cases.push_back({"one_bit_flipped_sha256_last_byte_79", std::move(b)});
    }
    {
        FfmsV2Spec s = base_f0;
        s.vocab_blob = "[PAD]\n[UNK]\n[BOS]\n[EOS]\nboss\nfight\n##ing\nmenu\nblur\n-\n!\nact";
        poison_cases.push_back({"vocab_fewer_lines_than_vocab_size", pack_ffms_v2_bundle(s)});
    }
    {
        FfmsV2Spec s = base_f0;
        s.vocab_blob.push_back('\n');
        poison_cases.push_back({"vocab_trailing_newline", pack_ffms_v2_bundle(s)});
    }
    {
        FfmsV2Spec s = base_f0;
        s.vocab_blob = "[PAD]\n[UNK]\n[BOS]\n[EOS]\n\nfight\n##ing\nmenu\nblur\n-\n!\nact\naz";
        poison_cases.push_back({"vocab_empty_interior_token", pack_ffms_v2_bundle(s)});
    }
    {
        FfmsV2Spec s = base_f0;
        s.vocab_blob = "pad0\n[UNK]\n[BOS]\n[EOS]\nboss\nfight\n##ing\nmenu\nblur\n-\n!\nact\naz";
        poison_cases.push_back({"vocab_missing_pad_token_0", pack_ffms_v2_bundle(s)});
    }
    {
        FfmsV2Spec s = base_f0;
        s.vocab_blob = "[PAD]\nunk1\n[BOS]\n[EOS]\nboss\nfight\n##ing\nmenu\nblur\n-\n!\nact\naz";
        poison_cases.push_back({"vocab_missing_unk_token_1", pack_ffms_v2_bundle(s)});
    }
    {
        FfmsV2Spec s = base_f0;
        s.vocab_blob = "[PAD]\n[UNK]\nbos2\n[EOS]\nboss\nfight\n##ing\nmenu\nblur\n-\n!\nact\naz";
        poison_cases.push_back({"vocab_missing_bos_token_2", pack_ffms_v2_bundle(s)});
    }
    {
        FfmsV2Spec s = base_f0;
        s.vocab_blob = "[PAD]\n[UNK]\n[BOS]\neos3\nboss\nfight\n##ing\nmenu\nblur\n-\n!\nact\naz";
        poison_cases.push_back({"vocab_missing_eos_token_3", pack_ffms_v2_bundle(s)});
    }
    {
        // flags=1 truncated right at 88 bytes (missing zlib stream).
        auto b = std::vector<std::byte>(valid_f1.begin(),
                                        valid_f1.begin() + kFfmsV2CompressedPrefixBytes);
        recompute_ffms_v2_payload_hash(b);
        poison_cases.push_back({"flags1_truncated_at_88_bytes", std::move(b)});
    }
    {
        auto b = valid_f1;
        const std::uint64_t wrong_uncomp =
            base_f1.vocab_blob.size() + base_f1.tensor_blob_fp16.size() + 2u;
        write_le_u64(b, kFfmsV2HeaderBytes, wrong_uncomp);
        recompute_ffms_v2_payload_hash(b);
        poison_cases.push_back({"flags1_uncompressed_size_mismatch", std::move(b)});
    }
    {
        auto b = valid_f1;
        write_le_u64(b, kFfmsV2HeaderBytes, std::numeric_limits<std::uint64_t>::max());
        recompute_ffms_v2_payload_hash(b);
        poison_cases.push_back({"flags1_uncompressed_size_u64_max", std::move(b)});
    }
    {
        auto b = valid_f1;
        b[88] = std::byte{0x78};
        b[89] = std::byte{0x00};
        recompute_ffms_v2_payload_hash(b);
        poison_cases.push_back({"flags1_corrupt_zlib_header_fcheck", std::move(b)});
    }
    {
        auto b = valid_f1;
        b.back() ^= std::byte{0x01};
        recompute_ffms_v2_payload_hash(b);
        poison_cases.push_back({"flags1_corrupt_zlib_adler32", std::move(b)});
    }
    {
        auto b = std::vector<std::byte>(valid_f1.begin(), valid_f1.end() - 12);
        recompute_ffms_v2_payload_hash(b);
        poison_cases.push_back({"flags1_truncated_zlib_mid_stream", std::move(b)});
    }
    {
        // Valid zlib stream that inflates to 16 bytes while header expects full payload.
        const std::array<std::byte, 16> tiny_raw{};
        const auto tiny_z = encode_rfc1950_zlib_stored(tiny_raw);
        std::vector<std::byte> b(kFfmsV2CompressedPrefixBytes + tiny_z.size());
        std::memcpy(b.data(), valid_f1.data(), kFfmsV2CompressedPrefixBytes);
        std::memcpy(b.data() + kFfmsV2CompressedPrefixBytes, tiny_z.data(), tiny_z.size());
        recompute_ffms_v2_payload_hash(b);
        poison_cases.push_back({"flags1_zlib_short_inflated_length", std::move(b)});
    }

    for (const auto& tc : poison_cases) {
        SCOPED_TRACE(tc.label);
        EXPECT_EQ(FrameScorer::from_bytes(tc.bytes), nullptr);
    }
}

TEST(FrameScorerTest, WordPieceMaxSeq64AndHandCalculatedStrikeMambaScoringSeams) {
    if (!FrameScorer::is_gpu_available()) {
        GTEST_SKIP() << "NVIDIA CUDA GPU (SM >= 8.0) unavailable; skipping live GPU scoring UT";
    }

    constexpr double kNormTol = 1.0e-3;
    constexpr float kFp16EmbedTol = 2.5e-3f;
    constexpr double kPinnedScoreTol = 0.08;

    const auto bundle = pack_ffms_v2_bundle(make_valid_ffms_v2_spec(1u));
    auto scorer = FrameScorer::from_bytes(bundle);
    ASSERT_NE(scorer, nullptr);
    ASSERT_TRUE(scorer->is_ready());

    // Empty and ASCII-whitespace-only strings return false and zero out pre-dirtied 512-D buffer.
    for (const std::string_view blank : {"", " ", "  \t\r\n\v\f  "}) {
        SCOPED_TRACE(blank.size());
        std::array<float, kSemanticEmbedDim> dirty{};
        dirty.fill(42.0f);
        EXPECT_FALSE(scorer->encode_text(blank, dirty));
        EXPECT_TRUE(std::ranges::all_of(dirty, [](float x) noexcept { return x == 0.0f; }));
    }

    // Punctuation-only query isolates into valid 1-char tokens and L2-normalizes to unit norm.
    std::array<float, kSemanticEmbedDim> punct_only{};
    ASSERT_TRUE(scorer->encode_text("!!!", punct_only));
    EXPECT_NEAR(embedding_l2_norm(punct_only), 1.0, kNormTol);

    // Case folding ('A'..'Z' inclusive) + punctuation splitting + determinism.
    std::array<float, kSemanticEmbedDim> boss_fight_mixed{};
    std::array<float, kSemanticEmbedDim> boss_fight_spaced{};
    std::array<float, kSemanticEmbedDim> boss_fight_repeat{};
    ASSERT_TRUE(scorer->encode_text("BOSS-Fight!!!", boss_fight_mixed));
    ASSERT_TRUE(scorer->encode_text("  boss - fight ! ! !  ", boss_fight_spaced));
    ASSERT_TRUE(scorer->encode_text("BOSS-Fight!!!", boss_fight_repeat));
    EXPECT_NEAR(embedding_l2_norm(boss_fight_mixed), 1.0, kNormTol);
    EXPECT_LT(max_abs_embedding_diff(boss_fight_mixed, boss_fight_spaced), kFp16EmbedTol);
    EXPECT_LT(max_abs_embedding_diff(boss_fight_mixed, boss_fight_repeat), 1.0e-5f);

    std::array<float, kSemanticEmbedDim> upper_az{};
    std::array<float, kSemanticEmbedDim> lower_az{};
    ASSERT_TRUE(scorer->encode_text("AZ", upper_az));
    ASSERT_TRUE(scorer->encode_text("az", lower_az));
    EXPECT_LT(max_abs_embedding_diff(upper_az, lower_az), kFp16EmbedTol);

    // Greedy "##" subword ("fighting" -> ["fight", "##ing"]) vs whole-word [UNK] fallback ("fightxyz").
    std::array<float, kSemanticEmbedDim> emb_fight{};
    std::array<float, kSemanticEmbedDim> emb_fighting{};
    std::array<float, kSemanticEmbedDim> emb_partial_unk{};
    std::array<float, kSemanticEmbedDim> emb_pure_unk{};
    ASSERT_TRUE(scorer->encode_text("fight", emb_fight));
    ASSERT_TRUE(scorer->encode_text("fighting", emb_fighting));
    ASSERT_TRUE(scorer->encode_text("fightxyz", emb_partial_unk));
    ASSERT_TRUE(scorer->encode_text("zzzzunknown", emb_pure_unk));
    EXPECT_GT(max_abs_embedding_diff(emb_fighting, emb_fight), 0.05f);
    EXPECT_GT(max_abs_embedding_diff(emb_fighting, emb_pure_unk), 0.05f);
    EXPECT_LT(max_abs_embedding_diff(emb_partial_unk, emb_pure_unk), kFp16EmbedTol);
    EXPECT_GT(max_abs_embedding_diff(emb_partial_unk, emb_fight), 0.05f);

    // Truncation seam at max_seq_len = 64 ([BOS] + ids[:62] + [EOS] -> 62 content tokens):
    //   61 != 62_fight, 62_fight != 62_menu, 62_fight == 63 == 85.
    std::string q61;
    for (int i = 0; i < 60; ++i) {
        q61 += "act ";
    }
    q61 += "fight";
    const std::string q62_fight = q61 + " fight";
    const std::string q62_menu = q61 + " menu";
    const std::string q63 = q62_fight + " blur";
    std::string q85 = q62_fight;
    for (int i = 0; i < 23; ++i) {
        q85 += " blur";
    }

    std::array<float, kSemanticEmbedDim> e61{};
    std::array<float, kSemanticEmbedDim> e62_fight{};
    std::array<float, kSemanticEmbedDim> e62_menu{};
    std::array<float, kSemanticEmbedDim> e63{};
    std::array<float, kSemanticEmbedDim> e85{};
    ASSERT_TRUE(scorer->encode_text(q61, e61));
    ASSERT_TRUE(scorer->encode_text(q62_fight, e62_fight));
    ASSERT_TRUE(scorer->encode_text(q62_menu, e62_menu));
    ASSERT_TRUE(scorer->encode_text(q63, e63));
    ASSERT_TRUE(scorer->encode_text(q85, e85));
    EXPECT_GT(max_abs_embedding_diff(e61, e62_fight), 0.005f);
    EXPECT_GT(max_abs_embedding_diff(e62_fight, e62_menu), 0.01f);
    EXPECT_LT(max_abs_embedding_diff(e62_fight, e63), kFp16EmbedTol);
    EXPECT_LT(max_abs_embedding_diff(e62_fight, e85), kFp16EmbedTol);

    // Pinned hand-calculated StrikeMamba-XL vectors on 16:9 pure Red BGR (0, 0, 255):
    //   aesthetic = 0.50, climax = 0.50, junk_prob = 0.50, patch_score = 0.50, v_sem = +e_0
    //   encode_text("boss") = +e_0, encode_text("menu") = -e_0
    //   clean_gate = 1 - 0.90*0.50 = 0.55; visual_appeal = 0.65*0.50 + 0.35*0.50 = 0.50;
    //   appeal_mult = 0.82 + 0.18*0.50 = 0.91
    //   1) default {}           -> 100 * 0.55 * 0.50 = 27.5
    //   2) prompt="boss"        -> dot_pos = +1.0, s_cos = 1/(1+exp(-18*(1.0-0.14))) ~= 1.0;
    //                              pos_match = 0.75*1.0 + 0.25*0.50 = 0.875;
    //                              rel = 0.875 * 0.91 = 0.79625; score = 55.0 * 0.79625 = 43.79375
    //   3) neg="boss"           -> dot_neg = +1.0, s_neg_cos = 1/(1+exp(-18*(1.0-0.16))) ~= 1.0;
    //                              s_neg = 1.0 * (0.75 + 0.25*0.50) = 0.875;
    //                              neg_gate = 1 - 0.85*0.875 = 0.25625; score = 27.5 * 0.25625 = 7.046875
    //   4) neg="menu"           -> dot_neg = -1.0, s_neg_cos = 1/(1+exp(-18*(-1.0-0.16))) ~= 0.0;
    //                              s_neg ~= 0.0, neg_gate ~= 1.0; score = 27.5
    //   5) prompt="boss" + neg  -> neg="boss": 43.79375 * 0.25625 = 11.2221484375;
    //                              neg="menu": 43.79375 * 1.0 = 43.79375
    std::array<float, kSemanticEmbedDim> emb_boss{};
    std::array<float, kSemanticEmbedDim> emb_menu{};
    ASSERT_TRUE(scorer->encode_text("boss", emb_boss));
    ASSERT_TRUE(scorer->encode_text("menu", emb_menu));
    EXPECT_NEAR(emb_boss[0], 1.0f, kFp16EmbedTol);
    EXPECT_NEAR(emb_menu[0], -1.0f, kFp16EmbedTol);

    const cv::Mat red_bgr(180, 320, CV_8UC3, cv::Scalar(0, 0, 255));
    const ScoredFrame res_default = scorer->evaluate(red_bgr);
    ASSERT_TRUE(res_default.valid);
    EXPECT_NEAR(res_default.aesthetic, 0.50, 1.0e-3);
    EXPECT_NEAR(res_default.climax, 0.50, 1.0e-3);
    EXPECT_NEAR(res_default.junk_prob, 0.50, 1.0e-3);
    EXPECT_NEAR(res_default.embedding[0], 1.0f, kFp16EmbedTol);
    EXPECT_NEAR(res_default.score, 27.5, kPinnedScoreTol);
    EXPECT_NEAR(scorer->score(red_bgr), res_default.score, 1.0e-6);

    const ScoredFrame res_ws_query =
        scorer->evaluate(red_bgr, ScoringQuery{.prompt = "  \t\n ", .negative_prompt = " \r "});
    ASSERT_TRUE(res_ws_query.valid);
    EXPECT_NEAR(res_ws_query.score, 27.5, kPinnedScoreTol);

    const ScoredFrame res_pos =
        scorer->evaluate(red_bgr, ScoringQuery{.prompt = "boss", .negative_prompt = {}});
    ASSERT_TRUE(res_pos.valid);
    EXPECT_NEAR(res_pos.score, 43.79375, kPinnedScoreTol);

    const ScoredFrame res_neg_hit =
        scorer->evaluate(red_bgr, ScoringQuery{.prompt = {}, .negative_prompt = "boss"});
    ASSERT_TRUE(res_neg_hit.valid);
    EXPECT_NEAR(res_neg_hit.score, 7.046875, kPinnedScoreTol);

    const ScoredFrame res_neg_clamped =
        scorer->evaluate(red_bgr, ScoringQuery{.prompt = {}, .negative_prompt = "menu"});
    ASSERT_TRUE(res_neg_clamped.valid);
    EXPECT_NEAR(res_neg_clamped.score, 27.5, kPinnedScoreTol);

    const ScoredFrame res_pos_neg_hit =
        scorer->evaluate(red_bgr, ScoringQuery{.prompt = "boss", .negative_prompt = "boss"});
    ASSERT_TRUE(res_pos_neg_hit.valid);
    EXPECT_NEAR(res_pos_neg_hit.score, 11.2221484375, kPinnedScoreTol);

    const ScoredFrame res_pos_neg_clear =
        scorer->evaluate(red_bgr, ScoringQuery{.prompt = "boss", .negative_prompt = "menu"});
    ASSERT_TRUE(res_pos_neg_clear.valid);
    EXPECT_NEAR(res_pos_neg_clear.score, 43.79375, kPinnedScoreTol);

    // Pinned evaluate_batch on [red (+e_0), empty, cyan (-e_0: R-B=-2, G-B=0, R+B=0)] with prompt="boss":
    //   red -> 43.79375; empty -> invalid (0.0);
    //   cyan (dot=-1 -> s_cos~=0, pos_match=0.125, rel=0.125*0.91=0.11375) -> 55.0 * 0.11375 = 6.25625.
    const cv::Mat cyan_bgr(180, 320, CV_8UC3, cv::Scalar(255, 255, 0));
    const std::array<cv::Mat, 3> pinned_batch{{red_bgr, cv::Mat{}, cyan_bgr}};
    const auto pinned_batch_out = scorer->evaluate_batch(
        pinned_batch, ScoringQuery{.prompt = "boss", .negative_prompt = {}});
    ASSERT_EQ(pinned_batch_out.size(), 3u);
    EXPECT_TRUE(pinned_batch_out[0].valid);
    EXPECT_FALSE(pinned_batch_out[1].valid);
    EXPECT_TRUE(pinned_batch_out[2].valid);
    EXPECT_NEAR(pinned_batch_out[0].score, 43.79375, kPinnedScoreTol);
    EXPECT_DOUBLE_EQ(pinned_batch_out[1].score, 0.0);
    EXPECT_NEAR(pinned_batch_out[2].score, 6.25625, kPinnedScoreTol);
    EXPECT_NEAR(pinned_batch_out[0].embedding[0], 1.0f, kFp16EmbedTol);
    EXPECT_NEAR(pinned_batch_out[2].embedding[0], -1.0f, kFp16EmbedTol);

    // Move lifecycle & moved-from (!is_ready()) contract.
    FrameScorer moved_ctor(std::move(*scorer));
    EXPECT_FALSE(scorer->is_ready());
    EXPECT_TRUE(scorer->model_id().empty());
    std::array<float, kSemanticEmbedDim> moved_from_emb{};
    moved_from_emb.fill(3.0f);
    EXPECT_FALSE(scorer->encode_text("boss", moved_from_emb));
    EXPECT_TRUE(std::ranges::all_of(moved_from_emb, [](float x) noexcept { return x == 0.0f; }));
    EXPECT_FALSE(scorer->evaluate(red_bgr).valid);
    EXPECT_TRUE(scorer->evaluate_batch(pinned_batch).empty() ||
                !scorer->evaluate_batch(pinned_batch)[0].valid);
    EXPECT_DOUBLE_EQ(scorer->score(red_bgr), 0.0);

    EXPECT_TRUE(moved_ctor.is_ready());
    EXPECT_EQ(moved_ctor.model_id(), sha256_hex_bytes(bundle));
    EXPECT_NEAR(
        moved_ctor.evaluate(red_bgr, ScoringQuery{.prompt = "boss", .negative_prompt = {}}).score,
        43.79375,
        kPinnedScoreTol);

    FrameScorer moved_assign;
    moved_assign = std::move(moved_ctor);
    EXPECT_FALSE(moved_ctor.is_ready());
    EXPECT_TRUE(moved_assign.is_ready());
    EXPECT_NEAR(moved_assign.evaluate(red_bgr).score, 27.5, kPinnedScoreTol);
}

TEST(FrameScorerTest, EvaluateChannelParityBatchOrderStateRecoveryAndConcurrentThreadSafety) {
    if (!FrameScorer::is_gpu_available()) {
        GTEST_SKIP() << "NVIDIA CUDA GPU (SM >= 8.0) unavailable; skipping live GPU FrameScorer UT";
    }

    test_support::ScopedTempDir sandbox("ut_frame_scorer");
    const FrameScorer scorer;
    ASSERT_TRUE(scorer.is_ready());
    EXPECT_TRUE(is_lowercase_sha256_hex(scorer.model_id()));

    // Invalid cv::Mat depths, channel counts, and empty matrices return default invalid ScoredFrame.
    const std::array<cv::Mat, 7> invalid_mats{{
        cv::Mat{},
        cv::Mat(32, 32, CV_8SC3, cv::Scalar(10, 20, 30)),
        cv::Mat(32, 32, CV_16UC3, cv::Scalar(1000, 2000, 3000)),
        cv::Mat(32, 32, CV_32SC3, cv::Scalar(10, 20, 30)),
        cv::Mat(32, 32, CV_32FC3, cv::Scalar(0.5F, 0.5F, 0.5F)),
        cv::Mat(32, 32, CV_8UC2, cv::Scalar(64, 192)),
        cv::Mat::zeros(32, 32, CV_8UC(5)),
    }};
    for (std::size_t i = 0; i < invalid_mats.size(); ++i) {
        SCOPED_TRACE(i);
        const ScoredFrame invalid_res = scorer.evaluate(invalid_mats[i]);
        EXPECT_FALSE(invalid_res.valid);
        EXPECT_DOUBLE_EQ(invalid_res.score, 0.0);
        EXPECT_DOUBLE_EQ(invalid_res.aesthetic, 0.0);
        EXPECT_DOUBLE_EQ(invalid_res.climax, 0.0);
        EXPECT_DOUBLE_EQ(invalid_res.junk_prob, 0.0);
        EXPECT_TRUE(std::ranges::all_of(
            invalid_res.embedding, [](float x) noexcept { return x == 0.0f; }));
        EXPECT_DOUBLE_EQ(scorer.score(invalid_mats[i]), 0.0);
    }

    // Invalid paths (missing, directory, empty, corrupt, Unicode missing) return valid == false.
    const fs::path missing_jpg = sandbox.child("missing.jpg");
    const fs::path empty_jpg = sandbox.write_bytes("empty.jpg", {});
    const fs::path corrupt_jpg = sandbox.write_text("corrupt.jpg", "not_a_jpeg_payload");
    const fs::path sub_dir = sandbox.create_subdir("not_a_file");
    for (const fs::path& bad_path : {missing_jpg, empty_jpg, corrupt_jpg, sub_dir}) {
        SCOPED_TRACE(test_support::path_to_utf8(bad_path));
        EXPECT_FALSE(scorer.evaluate(bad_path).valid);
        EXPECT_DOUBLE_EQ(scorer.score(bad_path), 0.0);
    }

    // 1-channel Gray / 3-channel BGR / 4-channel BGRA (alpha=0 and alpha=255) parity.
    constexpr double kChannelScoreTol = 5.0e-3;
    constexpr float kChannelEmbedTol = 2.5e-3f;
    const cv::Mat gray_1ch = make_stripe_pattern(180, 320, true, 1);
    const cv::Mat gray_3ch = make_stripe_pattern(180, 320, true, 3);
    cv::Mat gray_4ch_opaque = make_stripe_pattern(180, 320, true, 4);
    cv::Mat gray_4ch_transparent = gray_4ch_opaque.clone();
    for (int r = 0; r < gray_4ch_transparent.rows; ++r) {
        auto* row = gray_4ch_transparent.ptr<cv::Vec4b>(r);
        for (int c = 0; c < gray_4ch_transparent.cols; ++c) {
            row[c][3] = 0;
        }
    }

    const ScoredFrame eval_1ch = scorer.evaluate(gray_1ch);
    const ScoredFrame eval_3ch = scorer.evaluate(gray_3ch);
    const ScoredFrame eval_4ch_a255 = scorer.evaluate(gray_4ch_opaque);
    const ScoredFrame eval_4ch_a0 = scorer.evaluate(gray_4ch_transparent);
    ASSERT_TRUE(eval_1ch.valid);
    ASSERT_TRUE(eval_3ch.valid);
    ASSERT_TRUE(eval_4ch_a255.valid);
    ASSERT_TRUE(eval_4ch_a0.valid);
    EXPECT_NEAR(eval_1ch.score, eval_3ch.score, kChannelScoreTol);
    EXPECT_NEAR(eval_4ch_a255.score, eval_3ch.score, kChannelScoreTol);
    EXPECT_NEAR(eval_4ch_a0.score, eval_3ch.score, kChannelScoreTol);
    EXPECT_LT(max_abs_embedding_diff(eval_1ch.embedding, eval_3ch.embedding), kChannelEmbedTol);
    EXPECT_LT(max_abs_embedding_diff(eval_4ch_a0.embedding, eval_3ch.embedding), kChannelEmbedTol);

    // Upscale (16x16), aspect-preserving letterbox/pillarbox, and non-contiguous ROI parity.
    const cv::Mat canvas = make_vibrant_checkerboard(320, 16);
    const cv::Mat roi_non_contig = canvas(cv::Rect(24, 32, 180, 140));
    ASSERT_FALSE(roi_non_contig.isContinuous());
    const ScoredFrame eval_roi = scorer.evaluate(roi_non_contig);
    const ScoredFrame eval_roi_cloned = scorer.evaluate(roi_non_contig.clone());
    ASSERT_TRUE(eval_roi.valid);
    EXPECT_NEAR(eval_roi.score, eval_roi_cloned.score, kChannelScoreTol);
    EXPECT_LT(max_abs_embedding_diff(eval_roi.embedding, eval_roi_cloned.embedding),
              kChannelEmbedTol);

    const cv::Mat tiny(16, 16, CV_8UC3, cv::Scalar(40, 180, 240));
    const ScoredFrame eval_tiny = scorer.evaluate(tiny);
    ASSERT_TRUE(eval_tiny.valid);
    EXPECT_GE(eval_tiny.score, 0.0);
    EXPECT_LE(eval_tiny.score, 100.0);
    EXPECT_GE(eval_tiny.aesthetic, 0.0);
    EXPECT_LE(eval_tiny.aesthetic, 1.0);
    EXPECT_GE(eval_tiny.climax, 0.0);
    EXPECT_LE(eval_tiny.climax, 1.0);
    EXPECT_GE(eval_tiny.junk_prob, 0.0);
    EXPECT_LE(eval_tiny.junk_prob, 1.0);
    EXPECT_NEAR(embedding_l2_norm(eval_tiny.embedding), 1.0, 1.0e-3);

    // Valid -> Failing -> Valid state seam + Unicode disk path parity with query.
    const ScoringQuery query{.prompt = "BOSS-Fight!!!", .negative_prompt = "menu blur"};
    const ScoredFrame before_fail = scorer.evaluate(canvas, query);
    ASSERT_TRUE(before_fail.valid);
    EXPECT_FALSE(scorer.evaluate(cv::Mat{}, query).valid);
    EXPECT_FALSE(scorer.evaluate(invalid_mats[4], query).valid);
    EXPECT_FALSE(scorer.evaluate(corrupt_jpg, query).valid);
    const ScoredFrame after_fail = scorer.evaluate(canvas, query);
    ASSERT_TRUE(after_fail.valid);
    EXPECT_NEAR(after_fail.score, before_fail.score, kChannelScoreTol);
    EXPECT_LT(max_abs_embedding_diff(after_fail.embedding, before_fail.embedding), kChannelEmbedTol);

    const fs::path unicode_dir = sandbox.create_subdir(u8"scorer_café_動画");
    const fs::path unicode_jpg = unicode_dir / test_support::path_from_u8(u8"café_動画_scene.jpg");
    ASSERT_TRUE(write_jpeg(unicode_jpg, canvas));
    const cv::Mat decoded_jpg = read_jpeg_bgr(unicode_jpg);
    ASSERT_FALSE(decoded_jpg.empty());
    const ScoredFrame disk_eval = scorer.evaluate(unicode_jpg, query);
    const ScoredFrame mem_eval = scorer.evaluate(decoded_jpg, query);
    ASSERT_TRUE(disk_eval.valid);
    EXPECT_NEAR(disk_eval.score, mem_eval.score, kChannelScoreTol);
    EXPECT_LT(max_abs_embedding_diff(disk_eval.embedding, mem_eval.embedding), kChannelEmbedTol);
    EXPECT_NEAR(scorer.score(unicode_jpg), scorer.score(decoded_jpg), kChannelScoreTol);
    EXPECT_DOUBLE_EQ(
        scorer.score(unicode_dir / test_support::path_from_u8(u8"missing_動画.jpg")), 0.0);

    // evaluate_batch: 0 items, 1 item, and 5-item mixed valid/invalid order preservation.
    const std::span<const cv::Mat> empty_batch{};
    EXPECT_TRUE(scorer.evaluate_batch(empty_batch, query).empty());

    const std::array<cv::Mat, 1> single_batch{{canvas}};
    const auto single_out = scorer.evaluate_batch(single_batch, query);
    ASSERT_EQ(single_out.size(), 1u);
    ASSERT_TRUE(single_out[0].valid);
    EXPECT_NEAR(single_out[0].score, before_fail.score, kChannelScoreTol);

    const cv::Mat diag = make_diagonal_checker(180, 320);
    const ScoredFrame diag_ref = scorer.evaluate(diag, query);
    const std::array<cv::Mat, 5> mixed_batch{{
        canvas,
        cv::Mat{},
        diag,
        invalid_mats[4],
        gray_1ch,
    }};
    const auto batch_out = scorer.evaluate_batch(mixed_batch, query);
    ASSERT_EQ(batch_out.size(), mixed_batch.size());
    EXPECT_TRUE(batch_out[0].valid);
    EXPECT_FALSE(batch_out[1].valid);
    EXPECT_TRUE(batch_out[2].valid);
    EXPECT_FALSE(batch_out[3].valid);
    EXPECT_TRUE(batch_out[4].valid);
    EXPECT_DOUBLE_EQ(batch_out[1].score, 0.0);
    EXPECT_DOUBLE_EQ(batch_out[3].score, 0.0);
    for (const std::size_t idx : {std::size_t{0}, std::size_t{2}, std::size_t{4}}) {
        SCOPED_TRACE(idx);
        EXPECT_GE(batch_out[idx].score, 0.0);
        EXPECT_LE(batch_out[idx].score, 100.0);
        EXPECT_GE(batch_out[idx].aesthetic, 0.0);
        EXPECT_LE(batch_out[idx].aesthetic, 1.0);
        EXPECT_GE(batch_out[idx].climax, 0.0);
        EXPECT_LE(batch_out[idx].climax, 1.0);
        EXPECT_GE(batch_out[idx].junk_prob, 0.0);
        EXPECT_LE(batch_out[idx].junk_prob, 1.0);
        EXPECT_NEAR(embedding_l2_norm(batch_out[idx].embedding), 1.0, 1.0e-3);
    }

    // Reversed valid order [gray_1ch, diag, canvas] must reverse output semantic embeddings.
    const std::array<cv::Mat, 3> reversed_batch{{gray_1ch, diag, canvas}};
    const auto reversed_out = scorer.evaluate_batch(reversed_batch, query);
    ASSERT_EQ(reversed_out.size(), 3u);
    ASSERT_TRUE(reversed_out[0].valid);
    ASSERT_TRUE(reversed_out[1].valid);
    ASSERT_TRUE(reversed_out[2].valid);
    const auto dot512 = [](std::span<const float, kSemanticEmbedDim> a,
                           std::span<const float, kSemanticEmbedDim> b) noexcept {
        double s = 0.0;
        for (std::size_t i = 0; i < kSemanticEmbedDim; ++i) {
            s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        }
        return s;
    };
    EXPECT_GT(dot512(batch_out[0].embedding, reversed_out[2].embedding), 0.98);
    EXPECT_GT(dot512(batch_out[2].embedding, reversed_out[1].embedding), 0.98);
    EXPECT_GT(dot512(batch_out[4].embedding, reversed_out[0].embedding), 0.98);

    // Default model WordPiece case/punctuation + 62/63/85 1-char token truncation seam (max_seq_len=64).
    std::array<float, kSemanticEmbedDim> def_mixed{};
    std::array<float, kSemanticEmbedDim> def_spaced{};
    ASSERT_TRUE(scorer.encode_text("BOSS-Fight!!!", def_mixed));
    ASSERT_TRUE(scorer.encode_text("boss - fight ! ! !", def_spaced));
    EXPECT_NEAR(embedding_l2_norm(def_mixed), 1.0, 1.0e-3);
    EXPECT_LT(max_abs_embedding_diff(def_mixed, def_spaced), kChannelEmbedTol);

    std::string bang62;
    for (int i = 0; i < 62; ++i) {
        bang62 += "! ";
    }
    const std::string bang63 = bang62 + "-";
    std::string bang85 = bang62;
    for (int i = 0; i < 23; ++i) {
        bang85 += "- ";
    }
    std::array<float, kSemanticEmbedDim> def_b62{};
    std::array<float, kSemanticEmbedDim> def_b63{};
    std::array<float, kSemanticEmbedDim> def_b85{};
    ASSERT_TRUE(scorer.encode_text(bang62, def_b62));
    ASSERT_TRUE(scorer.encode_text(bang63, def_b63));
    ASSERT_TRUE(scorer.encode_text(bang85, def_b85));
    EXPECT_LT(max_abs_embedding_diff(def_b62, def_b63), kChannelEmbedTol);
    EXPECT_LT(max_abs_embedding_diff(def_b62, def_b85), kChannelEmbedTol);

    // Concurrent thread-safety stress across 8 synchronized worker threads on one const FrameScorer.
    constexpr std::size_t kThreadCount = 8;
    constexpr std::size_t kItersPerThread = 16;
    std::latch start_gate(static_cast<std::ptrdiff_t>(kThreadCount));
    std::array<bool, kThreadCount> thread_ok{};
    {
        std::vector<std::jthread> workers;
        workers.reserve(kThreadCount);
        for (std::size_t tid = 0; tid < kThreadCount; ++tid) {
            workers.emplace_back([&, tid] {
                start_gate.arrive_and_wait();
                bool ok = true;
                for (std::size_t iter = 0; iter < kItersPerThread; ++iter) {
                    const bool pick_diag = ((tid + iter) % 2u) == 0u;
                    const cv::Mat& img = pick_diag ? diag : canvas;
                    const ScoredFrame& ref = pick_diag ? diag_ref : before_fail;
                    const ScoredFrame got = scorer.evaluate(img, query);
                    if (!got.valid || std::abs(got.score - ref.score) > kChannelScoreTol ||
                        max_abs_embedding_diff(got.embedding, ref.embedding) > kChannelEmbedTol) {
                        ok = false;
                        break;
                    }
                    std::array<float, kSemanticEmbedDim> text_emb{};
                    if (!scorer.encode_text("BOSS-Fight!!!", text_emb) ||
                        max_abs_embedding_diff(text_emb, def_mixed) > kChannelEmbedTol) {
                        ok = false;
                        break;
                    }
                }
                thread_ok[tid] = ok;
            });
        }
    }
    for (std::size_t tid = 0; tid < kThreadCount; ++tid) {
        SCOPED_TRACE(tid);
        EXPECT_TRUE(thread_ok[tid]);
    }
}

// MosaicBuilder

TEST(MosaicBuilderTest, BuildsHonorsStartOffsetCachesHitsAndRejectsInvalidParams) {
    test_support::ScopedTempDir sandbox("ut_mosaic");
    const fs::path detect_dir = sandbox.create_subdir("detect");
    const fs::path mosaic_dir = sandbox.create_subdir("mosaic");

    // Six solid distinct-color frames: 1=Red, 2=Green, 3=Blue, 4=Yellow, 5=Cyan, 6=Magenta.
    const std::array<cv::Scalar, 6> colors{{
        cv::Scalar(0, 0, 255),
        cv::Scalar(0, 255, 0),
        cv::Scalar(255, 0, 0),
        cv::Scalar(0, 255, 255),
        cv::Scalar(255, 255, 0),
        cv::Scalar(255, 0, 255),
    }};
    for (std::size_t i = 0; i < colors.size(); ++i) {
        const cv::Mat frame(180, 320, CV_8UC3, colors[i]);
        const fs::path frame_path =
            detect_dir / ("striking_000" + std::to_string(i + 1) + ".jpg");
        ASSERT_TRUE(write_jpeg(frame_path, frame));
    }

    const auto is_red = [](const cv::Vec3b& p) { return p[2] > 180 && p[1] < 60 && p[0] < 60; };
    const auto is_green = [](const cv::Vec3b& p) { return p[1] > 180 && p[2] < 60 && p[0] < 60; };
    const auto is_later_palette = [](const cv::Vec3b& p) {
        const bool blue = p[0] > 180 && p[1] < 60 && p[2] < 60;
        const bool yellow = p[2] > 180 && p[1] > 180 && p[0] < 60;
        const bool cyan = p[0] > 180 && p[1] > 180 && p[2] < 60;
        const bool magenta = p[0] > 180 && p[2] > 180 && p[1] < 60;
        return blue || yellow || cyan || magenta;
    };

    const MosaicBuilder builder;
    const fs::path mosaic_path = mosaic_dir / "mosaic.jpg";
    const fs::path hash_path = mosaic_dir / ".mosaic_hash";

    // Build with count=2, start=1: must include frames from start=1 (red/green region present).
    ASSERT_TRUE(builder.build(detect_dir, mosaic_dir, 2, 1));
    ASSERT_TRUE(fs::is_regular_file(mosaic_path));
    ASSERT_TRUE(fs::is_regular_file(hash_path));
    const std::string hash_start1 = FingerprintCache::load(hash_path);
    EXPECT_FALSE(hash_start1.empty());

    const cv::Mat img_start1 = cv::imread(mosaic_path.string());
    ASSERT_FALSE(img_start1.empty());
    EXPECT_EQ(img_start1.cols, kMosaicWidth);
    EXPECT_EQ(img_start1.rows, kMosaicHeight);
    EXPECT_GT(count_bgr_pixels(img_start1, is_red) + count_bgr_pixels(img_start1, is_green),
              100'000);

    // Build with count=2, start=3: frames 1 and 2 excluded; hash and pixels must change.
    ASSERT_TRUE(builder.build(detect_dir, mosaic_dir, 2, 3));
    const std::string hash_start3 = FingerprintCache::load(hash_path);
    EXPECT_FALSE(hash_start3.empty());
    EXPECT_NE(hash_start3, hash_start1);

    const cv::Mat img_start3 = cv::imread(mosaic_path.string());
    ASSERT_FALSE(img_start3.empty());
    EXPECT_EQ(img_start3.cols, kMosaicWidth);
    EXPECT_EQ(img_start3.rows, kMosaicHeight);
    EXPECT_LT(count_bgr_pixels(img_start3, is_red) + count_bgr_pixels(img_start3, is_green),
              1000);
    EXPECT_GT(count_bgr_pixels(img_start3, is_later_palette), 200'000);
    EXPECT_GT(cv::norm(img_start1, img_start3, cv::NORM_L1), 0.0);

    // Cache hit: pin mtime in past and re-run identical parameters -> zero rewrite.
    const auto pinned_mtime = test_support::pin_mtime_in_past(mosaic_path);
    ASSERT_TRUE(builder.build(detect_dir, mosaic_dir, 2, 3));
    EXPECT_EQ(fs::last_write_time(mosaic_path), pinned_mtime);

    // Invalid and out-of-range parameters return false and produce no mosaic.jpg.
    struct InvalidCase {
        std::string_view label;
        int count;
        int start;
    };
    constexpr std::array<InvalidCase, 6> kInvalidCases{{
        {"zero_count", 0, 1},
        {"negative_count", -1, 1},
        {"zero_start", 2, 0},
        {"negative_start", 2, -1},
        {"start_past_end", 2, 7},
        {"insufficient_frames_from_start", 5, 3},
    }};

    for (const auto& tc : kInvalidCases) {
        SCOPED_TRACE(tc.label);
        const fs::path out = sandbox.create_subdir(std::string("bad_") + std::string(tc.label));
        EXPECT_FALSE(builder.build(detect_dir, out, tc.count, tc.start));
        EXPECT_FALSE(fs::exists(out / "mosaic.jpg"));
    }

    const fs::path out_missing = sandbox.create_subdir("bad_missing_dir");
    EXPECT_FALSE(builder.build(sandbox.child("nonexistent_detect"), out_missing, 2, 1));
    EXPECT_FALSE(fs::exists(out_missing / "mosaic.jpg"));

    const fs::path empty_detect = sandbox.create_subdir("empty_detect");
    const fs::path out_empty = sandbox.create_subdir("bad_empty_dir");
    EXPECT_FALSE(builder.build(empty_detect, out_empty, 2, 1));
    EXPECT_FALSE(fs::exists(out_empty / "mosaic.jpg"));
}

TEST(MosaicBuilderTest, TopRankedSlicesContiguousPrefixAndSeparatesCacheFromUniformSpread) {
    test_support::ScopedTempDir sandbox("ut_mosaic_top_ranked");
    const fs::path detect_dir = sandbox.create_subdir("detect");
    const fs::path mosaic_dir = sandbox.create_subdir("mosaic");

    // Six solid frames in rank order: 1=Red, 2=Green, 3=Blue, 4=Yellow, 5=Cyan, 6=Magenta.
    const std::array<cv::Scalar, 6> colors{{
        cv::Scalar(0, 0, 255),
        cv::Scalar(0, 255, 0),
        cv::Scalar(255, 0, 0),
        cv::Scalar(0, 255, 255),
        cv::Scalar(255, 255, 0),
        cv::Scalar(255, 0, 255),
    }};
    for (std::size_t i = 0; i < colors.size(); ++i) {
        const cv::Mat frame(180, 320, CV_8UC3, colors[i]);
        const fs::path frame_path =
            detect_dir / ("striking_000" + std::to_string(i + 1) + ".jpg");
        ASSERT_TRUE(write_jpeg(frame_path, frame));
    }

    const auto is_red = [](const cv::Vec3b& p) { return p[2] > 180 && p[1] < 60 && p[0] < 60; };
    const auto is_green = [](const cv::Vec3b& p) { return p[1] > 180 && p[2] < 60 && p[0] < 60; };
    const auto is_blue = [](const cv::Vec3b& p) { return p[0] > 180 && p[1] < 60 && p[2] < 60; };
    const auto is_yellow = [](const cv::Vec3b& p) { return p[2] > 180 && p[1] > 180 && p[0] < 60; };
    const auto is_cyan = [](const cv::Vec3b& p) { return p[0] > 180 && p[1] > 180 && p[2] < 60; };
    const auto is_magenta = [](const cv::Vec3b& p) { return p[0] > 180 && p[2] > 180 && p[1] < 60; };

    const MosaicBuilder builder;
    const fs::path mosaic_path = mosaic_dir / "mosaic.jpg";
    const fs::path hash_path = mosaic_dir / ".mosaic_hash";

    // 1. UniformSpread (count=2, start=1 over 6 frames) picks endpoints #1 (Red) + #6 (Magenta).
    ASSERT_TRUE(builder.build(
        detect_dir, mosaic_dir, 2, 1, MosaicSelectionMode::UniformSpread));
    const cv::Mat spread_img = read_jpeg_bgr(mosaic_path);
    ASSERT_FALSE(spread_img.empty());
    EXPECT_EQ(spread_img.cols, kMosaicWidth);
    EXPECT_EQ(spread_img.rows, kMosaicHeight);
    EXPECT_GT(count_bgr_pixels(spread_img, is_red), 400'000);
    EXPECT_GT(count_bgr_pixels(spread_img, is_magenta), 400'000);
    EXPECT_LT(count_bgr_pixels(spread_img, is_green), 1'000);
    const std::string spread_hash = FingerprintCache::load(hash_path);

    // 2. TopRanked on the SAME mosaic_dir (count=2, start=1) must invalidate UniformSpread cache
    //    and slice contiguous #1 (Red) + #2 (Green), excluding #6 (Magenta).
    const auto spread_mtime = test_support::pin_mtime_in_past(mosaic_path);
    ASSERT_TRUE(builder.build(
        detect_dir, mosaic_dir, 2, 1, MosaicSelectionMode::TopRanked));
    EXPECT_NE(fs::last_write_time(mosaic_path), spread_mtime);
    const std::string ranked_hash = FingerprintCache::load(hash_path);
    EXPECT_NE(ranked_hash, spread_hash);

    const cv::Mat ranked_page1 = read_jpeg_bgr(mosaic_path);
    ASSERT_FALSE(ranked_page1.empty());
    EXPECT_GT(count_bgr_pixels(ranked_page1, is_red), 400'000);
    EXPECT_GT(count_bgr_pixels(ranked_page1, is_green), 400'000);
    EXPECT_LT(count_bgr_pixels(ranked_page1, is_magenta), 1'000);

    // 3. TopRanked pagination (count=2, start=3) slices contiguous #3 (Blue) + #4 (Yellow).
    ASSERT_TRUE(builder.build(
        detect_dir, mosaic_dir, 2, 3, MosaicSelectionMode::TopRanked));
    const cv::Mat ranked_page2 = read_jpeg_bgr(mosaic_path);
    ASSERT_FALSE(ranked_page2.empty());
    EXPECT_GT(count_bgr_pixels(ranked_page2, is_blue), 400'000);
    EXPECT_GT(count_bgr_pixels(ranked_page2, is_yellow), 400'000);
    EXPECT_LT(count_bgr_pixels(ranked_page2, is_cyan) + count_bgr_pixels(ranked_page2, is_magenta),
              1'000);

    // 4. Repeat identical TopRanked call hits cache with zero rewrite.
    const auto ranked_mtime = test_support::pin_mtime_in_past(mosaic_path);
    ASSERT_TRUE(builder.build(
        detect_dir, mosaic_dir, 2, 3, MosaicSelectionMode::TopRanked));
    EXPECT_EQ(fs::last_write_time(mosaic_path), ranked_mtime);
}

// StrikingSelection (pure Stage 2 burst-center & Stage 3 MAP-DPP core)

TEST(StrikingSelectionTest, ApexBurstCentersDiversifiesAcrossStaticHoldsAndBackfillsShortClips) {
    using extract_detail::ScoredCandidate;
    using extract_detail::select_apex_burst_centers;

    const auto basis_vec = [](std::size_t axis) noexcept {
        std::array<float, kSemanticEmbedDim> emb{};
        emb[axis % kSemanticEmbedDim] = 1.0f;
        return emb;
    };

    // 1. Empty and poison-input rejection seams (invalid, NaN/Inf, junk_prob >= 0.80 boundary).
    const std::span<const ScoredCandidate> empty_span{};
    EXPECT_TRUE(select_apex_burst_centers(empty_span).empty());

    const std::array<ScoredCandidate, 6> poison_cases{{
        ScoredCandidate{1.0, 90.0, 0.10, basis_vec(0), false},
        ScoredCandidate{std::numeric_limits<double>::quiet_NaN(), 90.0, 0.10, basis_vec(1), true},
        ScoredCandidate{2.0, std::numeric_limits<double>::infinity(), 0.10, basis_vec(2), true},
        ScoredCandidate{3.0, 95.0, 0.80, basis_vec(3), true},   // exact >= 0.80 boundary rejected
        ScoredCandidate{4.0, 99.0, 0.95, basis_vec(4), true},
        ScoredCandidate{5.5, 72.0, 0.799, basis_vec(5), true},  // < 0.80 accepted
    }};
    const std::vector<double> poison_out = select_apex_burst_centers(poison_cases);
    ASSERT_EQ(poison_out.size(), 1u);
    EXPECT_DOUBLE_EQ(poison_out[0], 5.5);

    // 2. 2,800-candidate static-CG flood: 700 frames of static CG #0 (score 88..96, cos >= 0.997)
    //    followed by 23 distinct visual scenes (80 frames each = 1,840 frames, peaks 84..62)
    //    plus 260 junk frames (junk=0.85, score=99). Pass 1 must pick exactly 1 peak per scene
    //    across all 24 distinct scenes in chronological order instead of piling onto CG #0.
    std::vector<ScoredCandidate> coarse;
    coarse.reserve(2800);
    for (std::size_t i = 0; i < 700; ++i) {
        ScoredCandidate c;
        c.timestamp = static_cast<double>(i) * 0.5;
        c.score = (i == 25u) ? 96.0 : (88.0 + 0.01 * static_cast<double>(i % 50u));
        c.junk_prob = 0.05;
        c.embedding = basis_vec(0);
        c.embedding[100u + (i % 64u)] = 0.05f;  // cos >= 0.9975 against apex at i=25 (t=12.5s)
        c.valid = true;
        coarse.push_back(c);
    }
    for (std::size_t s = 1; s <= 23; ++s) {
        const double scene_base_ts = 400.0 + static_cast<double>(s) * 50.0;
        for (std::size_t k = 0; k < 80; ++k) {
            ScoredCandidate c;
            c.timestamp = scene_base_ts + static_cast<double>(k) * 0.5;
            c.score = (k == 20u) ? (85.0 - static_cast<double>(s)) : 50.0;
            c.junk_prob = 0.05;
            c.embedding = basis_vec(s);
            c.embedding[200u + (k % 32u)] = 0.05f;
            c.valid = true;
            coarse.push_back(c);
        }
    }
    for (std::size_t j = 0; j < 260; ++j) {
        coarse.push_back(ScoredCandidate{
            2000.0 + static_cast<double>(j),
            99.0,
            0.85,
            basis_vec(300u + (j % 100u)),
            true,
        });
    }
    ASSERT_EQ(coarse.size(), 2800u);

    const std::vector<double> diverse_centers = select_apex_burst_centers(coarse);
    ASSERT_EQ(diverse_centers.size(), 24u);
    EXPECT_DOUBLE_EQ(diverse_centers[0], 12.5);
    for (std::size_t s = 1; s <= 23; ++s) {
        SCOPED_TRACE(s);
        EXPECT_DOUBLE_EQ(diverse_centers[s], 400.0 + static_cast<double>(s) * 50.0 + 10.0);
    }

    // 3. Pass 2 temporal backfill (|dt| >= 2.0s) when a 12s clip has only 1 static scene.
    std::vector<ScoredCandidate> single_scene;
    single_scene.reserve(24);
    for (std::size_t i = 0; i < 24; ++i) {
        single_scene.push_back(ScoredCandidate{
            static_cast<double>(i) * 0.5,
            90.0 - 0.5 * static_cast<double>(i),
            0.0,
            basis_vec(0),
            true,
        });
    }
    const std::vector<double> backfill_centers = select_apex_burst_centers(single_scene);
    const std::vector<double> expected_backfill{0.0, 2.0, 4.0, 6.0, 8.0, 10.0};
    EXPECT_EQ(backfill_centers, expected_backfill);
}

TEST(StrikingSelectionTest, TwoPassDppPoolDefeatsStaticCgStarvationAndHonorsPromptRanking) {
    using extract_detail::ScoredCandidate;
    using extract_detail::select_striking_frames;

    // Construct 24 distinct moon scenes sharing prompt direction e_0 with exact pairwise
    // cosine = 0.90 (0.88 < 0.90 < 0.91):
    //   v_m = sqrt(0.90) * e_0 + sqrt(0.10) * e_{1 + m}.
    const float shared_w = static_cast<float>(std::sqrt(0.90));
    const float unique_w = static_cast<float>(std::sqrt(0.10));
    const auto make_moon_vec = [shared_w, unique_w](std::size_t m) noexcept {
        std::array<float, kSemanticEmbedDim> v{};
        v[0] = shared_w;
        v[1u + m] = unique_w;
        return v;
    };

    // Place higher-scoring moon scenes at LATER timestamps (5000, 4800, ..., 400) so
    // score-descending output [5000..400] is strictly opposite to chronological [400..5000].
    std::vector<ScoredCandidate> candidates;
    candidates.reserve(2884);
    std::array<double, 24> expected_moon_ts_by_score_desc{};

    for (std::size_t m = 0; m < 24; ++m) {
        const double apex_ts = 5000.0 - static_cast<double>(m) * 200.0;
        const double apex_score = 88.0 - static_cast<double>(m);  // 88.0 down to 65.0
        const auto apex_emb = make_moon_vec(m);
        expected_moon_ts_by_score_desc[m] = apex_ts;

        candidates.push_back(ScoredCandidate{apex_ts, apex_score, 0.02, apex_emb, true});

        // Flood the first 4 static moon CGs with 174 near-identical holds each (4 * 175 = 700 > 600)
        // at scores 84.5..84.3 > moon scenes m=4..23 (84..65), reproducing #39 pool starvation.
        if (m < 4u) {
            const float hold_main = static_cast<float>(std::sqrt(0.98));
            const float hold_jit = static_cast<float>(std::sqrt(0.02));
            for (std::size_t dup = 1; dup <= 174; ++dup) {
                std::array<float, kSemanticEmbedDim> hold_emb{};
                for (std::size_t d = 0; d < 26u; ++d) {
                    hold_emb[d] = hold_main * apex_emb[d];
                }
                hold_emb[40u + (dup % 32u)] = hold_jit;  // unit norm, dot(hold, apex) = sqrt(0.98) ~= 0.99
                candidates.push_back(ScoredCandidate{
                    apex_ts + static_cast<double>(dup) * 0.25,
                    84.5 - 0.001 * static_cast<double>(dup),
                    0.02,
                    hold_emb,
                    true,
                });
            }
        }
    }

    // Add 2,164 off-prompt orthogonal indoor scenes (cos = 0.0 vs moon cone, score <= 48.0).
    // By Sherman-Morrison, after 23 moon picks (rho ~= 0.95), the 24th moon residual is 0.05225
    // vs 0.7374 for orthogonal indoor (14.11x diversity penalty); T = 8.5 gives exp(2.89) = 17.99x
    // quality advantage (17.993 * 0.05225 = 0.9401 > 0.7374) so all 24 moon scenes still beat
    // every indoor distractor.
    for (std::size_t j = 0; j < 2164; ++j) {
        std::array<float, kSemanticEmbedDim> indoor_emb{};
        indoor_emb[100u + (j % 400u)] = 1.0f;
        candidates.push_back(ScoredCandidate{
            10.0 + static_cast<double>(j) * 0.5,
            48.0 - 0.005 * static_cast<double>(j),
            0.05,
            indoor_emb,
            true,
        });
    }
    ASSERT_EQ(candidates.size(), 2884u);

    // 1. Prompted mode (prompt_active = true): returns 32 frames ordered by score descending,
    //    with slots 0..23 equal to all 24 distinct moon scenes in exact score-descending order.
    const std::vector<double> prompted = select_striking_frames(candidates, /*prompt_active=*/true);
    ASSERT_EQ(prompted.size(), 32u);
    for (std::size_t m = 0; m < 24; ++m) {
        SCOPED_TRACE(m);
        EXPECT_DOUBLE_EQ(prompted[m], expected_moon_ts_by_score_desc[m]);
    }

    // 2. Unprompted mode (prompt_active = false): cos = 0.90 >= 0.88 collapses the 24 moon
    //    scenes to 1 representative, caps at 100, and outputs in chronological ascending order.
    const std::vector<double> unprompted =
        select_striking_frames(candidates, /*prompt_active=*/false);
    ASSERT_EQ(unprompted.size(), 100u);
    std::size_t moon_in_unprompted = 0;
    for (std::size_t i = 0; i < unprompted.size(); ++i) {
        if (i > 0u) {
            EXPECT_GT(unprompted[i], unprompted[i - 1u]);
        }
        if (std::ranges::find(expected_moon_ts_by_score_desc, unprompted[i]) !=
            expected_moon_ts_by_score_desc.end()) {
            ++moon_in_unprompted;
        }
    }
    EXPECT_EQ(moon_in_unprompted, 1u);

    // 3. 1ms timestamp-dedup seam: |dt| = 0.5ms (< 1ms) merges to higher score; |dt| = 1.5ms keeps both.
    std::array<float, kSemanticEmbedDim> e1{};
    std::array<float, kSemanticEmbedDim> e2{};
    std::array<float, kSemanticEmbedDim> e3{};
    e1[0] = 1.0f;
    e2[1] = 1.0f;
    e3[2] = 1.0f;
    const std::array<ScoredCandidate, 3> ts_seam{{
        ScoredCandidate{5.0000, 40.0, 0.0, e1, true},
        ScoredCandidate{5.0005, 85.0, 0.0, e2, true},
        ScoredCandidate{5.0020, 70.0, 0.0, e3, true},
    }};
    const std::vector<double> merged_prompted = select_striking_frames(ts_seam, true);
    const std::vector<double> expected_merged{5.0005, 5.0020};
    EXPECT_EQ(merged_prompted, expected_merged);
}

TEST(StrikingSelectionTest, StaticDialogueDuplicateSeamAt091SuppressesHoldFloodInPromptedAndBurstModes) {
    using extract_detail::ScoredCandidate;
    using extract_detail::select_apex_burst_centers;
    using extract_detail::select_striking_frames;

    // 1. Visual-novel / talking-head static dialogue cluster:
    //    6 dialogue-box variations on the same static background (t = 10..30s, scores 92.0..89.5)
    //    with pairwise cosine = 0.92 (>= 0.91):
    //      d_k = sqrt(0.92) * e_0 + sqrt(0.08) * e_{1 + k}
    //    ahead of a distinct target scene at score = 74.0 (orthogonal e_20, t = 130s) and 22
    //    additional distinct scenes (scores 73.0..52.0, orthogonal e_{21..42}, t = 160..790s).
    const float dlg_shared = static_cast<float>(std::sqrt(0.92));
    const float dlg_unique = static_cast<float>(std::sqrt(0.08));
    std::vector<ScoredCandidate> scene_stream;
    scene_stream.reserve(29);

    for (std::size_t k = 0; k < 6; ++k) {
        std::array<float, kSemanticEmbedDim> emb{};
        emb[0] = dlg_shared;
        emb[1u + k] = dlg_unique;
        scene_stream.push_back(ScoredCandidate{
            10.0 + static_cast<double>(k) * 4.0,
            92.0 - 0.5 * static_cast<double>(k),
            0.03,
            emb,
            true,
        });
    }
    for (std::size_t s = 0; s < 23; ++s) {
        std::array<float, kSemanticEmbedDim> emb{};
        emb[20u + s] = 1.0f;
        scene_stream.push_back(ScoredCandidate{
            130.0 + static_cast<double>(s) * 30.0,
            74.0 - static_cast<double>(s),
            0.04,
            emb,
            true,
        });
    }

    // Prompted MAP-DPP (prompt_active = true) must keep all 24 distinct Pass-1 visual scenes
    // ahead of any Pass-2 temporal backfill: rank #1 = 10.0s @ 92.0 (apex of the 0.92 dialogue
    // cluster), ranks #2..#24 = all 23 distinct scenes (130.0s..790.0s), followed by the 5
    // reachable Pass-2 backfill holds (14.0s..30.0s, |dt| = 4.0s >= 2.0s) in slots 24..28.
    const std::vector<double> prompted =
        select_striking_frames(scene_stream, /*prompt_active=*/true);
    ASSERT_EQ(prompted.size(), 29u);
    EXPECT_DOUBLE_EQ(prompted[0], 10.0);
    EXPECT_DOUBLE_EQ(prompted[1], 130.0);
    for (std::size_t s = 0; s < 23; ++s) {
        SCOPED_TRACE(s);
        EXPECT_DOUBLE_EQ(prompted[1u + s], 130.0 + static_cast<double>(s) * 30.0);
    }
    for (std::size_t k = 1; k < 6; ++k) {
        SCOPED_TRACE(k);
        EXPECT_DOUBLE_EQ(prompted[23u + k], 10.0 + static_cast<double>(k) * 4.0);
    }

    // Stage 2 select_apex_burst_centers must likewise admit only 1 burst center (10.0s) from
    // the 0.92 dialogue cluster so all 23 distinct scenes receive micro-burst windows.
    const std::vector<double> burst_centers = select_apex_burst_centers(scene_stream);
    ASSERT_EQ(burst_centers.size(), 24u);
    EXPECT_DOUBLE_EQ(burst_centers[0], 10.0);
    for (std::size_t s = 0; s < 23; ++s) {
        SCOPED_TRACE(s);
        EXPECT_DOUBLE_EQ(burst_centers[1u + s], 130.0 + static_cast<double>(s) * 30.0);
    }

    // 2. Exact 0.91 cosine ceiling boundary seam (< 0.91 accepted vs >= 0.91 rejected):
    //    Spaced by 0.60s (>= 0.45s Pass-1 gap, < 2.0s Pass-2 backfill gap) against e_0 at t = 1.0s.
    std::array<float, kSemanticEmbedDim> anchor_e0{};
    anchor_e0[0] = 1.0f;

    std::array<float, kSemanticEmbedDim> at_ceiling{};
    at_ceiling[0] = 0.91f;  // IEEE-754 binary32 = 0.9100000262 >= 0.91 -> rejected
    at_ceiling[1] = std::sqrt(std::max(0.0f, 1.0f - (0.91f * 0.91f)));

    std::array<float, kSemanticEmbedDim> below_ceiling{};
    below_ceiling[0] = 0.9095f;  // 0.9095000029 < 0.91 -> accepted
    below_ceiling[2] = std::sqrt(std::max(0.0f, 1.0f - (0.9095f * 0.9095f)));

    const std::array<ScoredCandidate, 3> seam_cases{{
        ScoredCandidate{1.0, 95.0, 0.02, anchor_e0, true},
        ScoredCandidate{1.6, 90.0, 0.02, at_ceiling, true},
        ScoredCandidate{2.2, 85.0, 0.02, below_ceiling, true},
    }};
    const std::vector<double> expected_seam{1.0, 2.2};
    EXPECT_EQ(select_striking_frames(seam_cases, /*prompt_active=*/true), expected_seam);
    EXPECT_EQ(select_apex_burst_centers(seam_cases), expected_seam);
}

TEST(StrikingSelectionTest, UpperFrameZnccDialogueToggleAndStationaryClipPass2BackfillSeams) {
    using extract_detail::kUpperFrameSigDim;
    using extract_detail::ScoredCandidate;
    using extract_detail::select_apex_burst_centers;
    using extract_detail::select_striking_frames;

    const auto make_sem_basis = [](std::size_t axis) noexcept {
        std::array<float, kSemanticEmbedDim> v{};
        v[axis % kSemanticEmbedDim] = 1.0f;
        return v;
    };
    const auto make_upper_basis = [](std::size_t axis) noexcept {
        std::array<float, kUpperFrameSigDim> u{};
        u[axis % kUpperFrameSigDim] = 1.0f;
        return u;
    };

    // 1. Upper-2/3 luma ZNCC 0.94 boundary seam when semantic cosine is 0.84 (< 0.91)
    //    due to a toggled bottom dialogue box, with 31 additional distinct Pass-1 scenes
    //    (|P_1| = 33 >= 32 so Pass 2 is not needed):
    //      - Anchor A (t=5.0s, score=95.0): sem = e_0, upper = u_0
    //      - Dialogue-toggle duplicate B1 (t=9.0s, score=93.0): sem cos = 0.84 < 0.91,
    //        upper ZNCC = 0.94f (IEEE-754 binary32 >= 0.94 exact ceiling) -> suppressed in Pass 1!
    //      - Distinct upper-layout scene B2 (t=13.0s, score=91.0): sem cos = 0.84 < 0.91,
    //        upper ZNCC = 0.939f (< 0.94) -> kept in Pass 1!
    //      - Degenerate NaN upper_zncc candidate B3 (t=17.0s, score=89.0): has_upper_zncc = true
    //        with NaN entry -> canonicalized to has_upper_zncc = false at ingress and kept via sem!
    std::array<float, kSemanticEmbedDim> sem_anchor = make_sem_basis(0);
    std::array<float, kSemanticEmbedDim> sem_b1{};
    sem_b1[0] = 0.84f;
    sem_b1[1] = std::sqrt(std::max(0.0f, 1.0f - (0.84f * 0.84f)));

    std::array<float, kSemanticEmbedDim> sem_b2{};
    sem_b2[0] = 0.84f;
    sem_b2[2] = std::sqrt(std::max(0.0f, 1.0f - (0.84f * 0.84f)));

    std::array<float, kUpperFrameSigDim> upper_anchor = make_upper_basis(0);
    std::array<float, kUpperFrameSigDim> upper_at_094{};
    upper_at_094[0] = std::nextafter(0.94f, 1.0f);  // strictly >= 0.94 in double
    upper_at_094[1] = std::sqrt(std::max(0.0f, 1.0f - (upper_at_094[0] * upper_at_094[0])));

    std::array<float, kUpperFrameSigDim> upper_below_094{};
    upper_below_094[0] = 0.939f;  // < 0.94 in double
    upper_below_094[2] = std::sqrt(std::max(0.0f, 1.0f - (0.939f * 0.939f)));

    std::array<float, kUpperFrameSigDim> upper_nan = upper_anchor;
    upper_nan[5] = std::numeric_limits<float>::quiet_NaN();

    std::vector<ScoredCandidate> zncc_stream;
    zncc_stream.reserve(35);
    zncc_stream.push_back(ScoredCandidate{5.0, 95.0, 0.02, sem_anchor, true, upper_anchor, true});
    zncc_stream.push_back(ScoredCandidate{9.0, 93.0, 0.02, sem_b1, true, upper_at_094, true});
    zncc_stream.push_back(ScoredCandidate{13.0, 91.0, 0.02, sem_b2, true, upper_below_094, true});
    zncc_stream.push_back(
        ScoredCandidate{17.0, 89.0, 0.02, make_sem_basis(3), true, upper_nan, true});

    for (std::size_t s = 0; s < 30; ++s) {
        zncc_stream.push_back(ScoredCandidate{
            30.0 + static_cast<double>(s) * 5.0,
            85.0 - static_cast<double>(s),
            0.03,
            make_sem_basis(10u + s),
            true,
            make_upper_basis(4u + s),
            true,
        });
    }

    const std::vector<double> zncc_prompted =
        select_striking_frames(zncc_stream, /*prompt_active=*/true);
    ASSERT_EQ(zncc_prompted.size(), 32u);
    EXPECT_DOUBLE_EQ(zncc_prompted[0], 5.0);
    EXPECT_DOUBLE_EQ(zncc_prompted[1], 13.0);
    EXPECT_DOUBLE_EQ(zncc_prompted[2], 17.0);
    EXPECT_EQ(std::ranges::find(zncc_prompted, 9.0), zncc_prompted.end())
        << "Dialogue-box duplicate at t=9.0s (upper_zncc >= 0.94) must be suppressed in Pass 1";

    const std::vector<double> zncc_bursts = select_apex_burst_centers(zncc_stream);
    ASSERT_EQ(zncc_bursts.size(), 24u);
    EXPECT_DOUBLE_EQ(zncc_bursts[0], 5.0);
    EXPECT_DOUBLE_EQ(zncc_bursts[1], 13.0);
    EXPECT_DOUBLE_EQ(zncc_bursts[2], 17.0);
    EXPECT_EQ(std::ranges::find(zncc_bursts, 9.0), zncc_bursts.end());

    // 2. Stationary-tripod clip Pass-2 temporal backfill seam (|dt| >= 2.0s):
    //    Only 2 distinct Pass-1 shots exist (t=10.0s @ 95.0 on e_0, t=30.0s @ 68.0 on e_1),
    //    while secondary static-camera traffic frames on e_0/u_0 sit at:
    //      - t=11.99s @ 91.0 (|dt| = 1.99s < 2.0s -> rejected!)
    //      - t=12.00s @ 90.0 (|dt| = 2.00s >= 2.0s -> accepted in Pass 2!)
    //      - t=13.50s @ 89.5 (|13.50 - 12.00| = 1.50s < 2.0s -> rejected!)
    //      - t=14.50s @ 88.0 (|14.50 - 12.00| = 2.50s >= 2.0s -> accepted in Pass 2!)
    //      - t=17.00s @ 86.0 (|17.00 - 14.50| = 2.50s >= 2.0s -> accepted in Pass 2!)
    const std::array<ScoredCandidate, 7> tripod_clip{{
        ScoredCandidate{10.00, 95.0, 0.02, sem_anchor, true, upper_anchor, true},
        ScoredCandidate{30.00, 68.0, 0.02, make_sem_basis(1), true, make_upper_basis(1), true},
        ScoredCandidate{11.99, 91.0, 0.02, sem_anchor, true, upper_anchor, true},
        ScoredCandidate{12.00, 90.0, 0.02, sem_anchor, true, upper_anchor, true},
        ScoredCandidate{13.50, 89.5, 0.02, sem_anchor, true, upper_anchor, true},
        ScoredCandidate{14.50, 88.0, 0.02, sem_anchor, true, upper_anchor, true},
        ScoredCandidate{17.00, 86.0, 0.02, sem_anchor, true, upper_anchor, true},
    }};

    // Prompted mode ranks both distinct Pass-1 shots (#1=10.0, #2=30.0) ahead of Pass-2 backfill
    // (#3=12.0, #4=14.5, #5=17.0) even though Pass-2 frames have higher raw scores (90..86 > 68).
    const std::vector<double> tripod_prompted_expected{10.00, 30.00, 12.00, 14.50, 17.00};
    EXPECT_EQ(select_striking_frames(tripod_clip, /*prompt_active=*/true),
              tripod_prompted_expected);

    // Unprompted mode selects the exact same 5 frames in ascending chronological order.
    const std::vector<double> tripod_unprompted_expected{10.00, 12.00, 14.50, 17.00, 30.00};
    EXPECT_EQ(select_striking_frames(tripod_clip, /*prompt_active=*/false),
              tripod_unprompted_expected);
}

// TextRegionDetector

TEST(TextRegionDetectorTest, RejectsEmptyAndUniformAndLocatesSyntheticTextBand) {
    const TextRegionDetector detector;

    EXPECT_TRUE(detector.detect(cv::Mat{}).empty());
    EXPECT_TRUE(detector.detect(cv::Mat(200, 800, CV_8UC3, cv::Scalar(128, 128, 128))).empty());

    constexpr int kCanvasWidth = 800;
    constexpr int kCanvasHeight = 200;
    constexpr double kFontScale = 1.4;
    constexpr int kThickness = 3;
    const cv::Point origin(120, 115);
    const std::string text = "HELLO WORLD 2026";

    cv::Mat canvas(kCanvasHeight, kCanvasWidth, CV_8UC3, cv::Scalar(245, 245, 245));
    int baseline = 0;
    const cv::Size text_size =
        cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, kFontScale, kThickness, &baseline);
    cv::putText(canvas, text, origin, cv::FONT_HERSHEY_SIMPLEX, kFontScale,
                cv::Scalar(15, 15, 15), kThickness, cv::LINE_AA);

    const cv::Rect text_band(origin.x, origin.y - text_size.height,
                             text_size.width, text_size.height + baseline);

    const std::vector<cv::Rect> rects = detector.detect(canvas);
    ASSERT_GE(rects.size(), 1u);

    bool overlaps_text_band = false;
    for (const auto& r : rects) {
        EXPECT_GT(r.width, 0);
        EXPECT_GT(r.height, 0);
        EXPECT_GE(r.x, 0);
        EXPECT_GE(r.y, 0);
        EXPECT_LE(r.x + r.width, kCanvasWidth);
        EXPECT_LE(r.y + r.height, kCanvasHeight);
        if ((r & text_band).area() > 0) {
            overlaps_text_band = true;
        }
    }
    EXPECT_TRUE(overlaps_text_band);
}

namespace {

// Draws deterministic Gothic-style CJK Kanji/Kana stroke characters on a [0..24]x[0..24]
// proportional grid scaled to `cell_px`, producing authentic multi-stroke horizontal,
// vertical, enclosed-counter, and diagonal radical geometry with zero font-file dependencies.
void draw_cjk_glyph(cv::Mat& canvas,
                    int glyph_id,
                    cv::Point top_left,
                    int cell_px,
                    const cv::Scalar& color,
                    int thickness) {
    const auto pt = [&](int gx, int gy) noexcept {
        return cv::Point(
            top_left.x + (gx * cell_px) / 24,
            top_left.y + (gy * cell_px) / 24);
    };
    const auto seg = [&](int x1, int y1, int x2, int y2) {
        cv::line(canvas, pt(x1, y1), pt(x2, y2), color, thickness, cv::LINE_AA);
    };
    const auto box = [&](int x1, int y1, int x2, int y2) {
        seg(x1, y1, x2, y1);
        seg(x2, y1, x2, y2);
        seg(x2, y2, x1, y2);
        seg(x1, y2, x1, y1);
    };

    switch (glyph_id & 15) {
        case 0:  // 日
            box(5, 3, 19, 21);
            seg(5, 12, 19, 12);
            break;
        case 1:  // 本
            seg(3, 7, 21, 7);
            seg(12, 2, 12, 22);
            seg(12, 8, 4, 18);
            seg(12, 8, 20, 18);
            seg(7, 17, 17, 17);
            break;
        case 2:  // 語
            seg(3, 4, 9, 4);
            seg(2, 8, 10, 8);
            seg(3, 12, 9, 12);
            box(3, 15, 9, 21);
            seg(12, 4, 21, 4);
            seg(16, 4, 15, 12);
            seg(12, 9, 20, 9);
            seg(11, 13, 22, 13);
            box(13, 15, 20, 21);
            break;
        case 3:  // 東
            seg(4, 5, 20, 5);
            box(5, 8, 19, 15);
            seg(5, 11, 19, 11);
            seg(12, 2, 12, 22);
            seg(11, 15, 3, 21);
            seg(13, 15, 21, 21);
            break;
        case 4:  // 京
            seg(12, 2, 12, 5);
            seg(3, 5, 21, 5);
            box(6, 8, 18, 13);
            seg(12, 13, 12, 21);
            seg(7, 16, 4, 21);
            seg(17, 16, 20, 21);
            break;
        case 5:  // 山
            seg(12, 3, 12, 20);
            seg(4, 8, 4, 20);
            seg(4, 20, 20, 20);
            seg(20, 8, 20, 20);
            break;
        case 6:  // 川
            seg(6, 4, 5, 21);
            seg(12, 4, 12, 20);
            seg(18, 3, 18, 22);
            break;
        case 7:  // 田
            box(4, 4, 20, 20);
            seg(12, 4, 12, 20);
            seg(4, 12, 20, 12);
            break;
        case 8:  // 目
            box(5, 3, 19, 21);
            seg(5, 9, 19, 9);
            seg(5, 15, 19, 15);
            break;
        case 9:  // 口
            box(5, 5, 19, 19);
            break;
        case 10:  // 中
            box(4, 7, 20, 15);
            seg(12, 2, 12, 22);
            break;
        case 11:  // 大
            seg(3, 9, 21, 9);
            seg(12, 3, 11, 13);
            seg(11, 13, 4, 21);
            seg(12, 12, 20, 21);
            break;
        case 12:  // 天
            seg(4, 5, 20, 5);
            seg(3, 11, 21, 11);
            seg(12, 5, 11, 14);
            seg(11, 14, 4, 21);
            seg(12, 13, 20, 21);
            break;
        case 13:  // 王
            seg(4, 4, 20, 4);
            seg(5, 12, 19, 12);
            seg(3, 20, 21, 20);
            seg(12, 4, 12, 20);
            break;
        case 14:  // 正
            seg(4, 4, 20, 4);
            seg(12, 4, 12, 20);
            seg(12, 11, 19, 11);
            seg(6, 10, 6, 20);
            seg(3, 20, 21, 20);
            break;
        default:  // 月
            seg(6, 3, 6, 16);
            seg(6, 16, 4, 22);
            seg(6, 3, 18, 3);
            seg(18, 3, 18, 21);
            seg(6, 9, 18, 9);
            seg(6, 15, 18, 15);
            break;
    }
}

void draw_cjk_run(cv::Mat& canvas,
                  std::span<const int> glyph_ids,
                  cv::Point origin,
                  int cell_px,
                  int step_px,
                  bool vertical,
                  const cv::Scalar& fg,
                  const cv::Scalar& outline) {
    for (std::size_t i = 0; i < glyph_ids.size(); ++i) {
        const cv::Point pos = vertical
            ? cv::Point(origin.x, origin.y + static_cast<int>(i) * step_px)
            : cv::Point(origin.x + static_cast<int>(i) * step_px, origin.y);
        if (outline[3] >= 0.0) {
            draw_cjk_glyph(canvas, glyph_ids[i], pos, cell_px, outline, 5);
        }
        draw_cjk_glyph(canvas, glyph_ids[i], pos, cell_px, fg, 2);
    }
}

[[nodiscard]] bool encode_frames_to_mp4(
    const test_support::ScopedTempDir& sandbox,
    std::string_view tag,
    std::span<const cv::Mat> bgr_frames,
    int fps,
    const fs::path& dst_mp4) {
    if (bgr_frames.empty() || fps <= 0) {
        return false;
    }
    const int width = bgr_frames.front().cols;
    const int height = bgr_frames.front().rows;
    if ((width % 2) != 0 || (height % 2) != 0) {
        return false;
    }

    const fs::path frames_dir = sandbox.create_subdir(std::string(tag) + "_bmp");
    std::vector<std::uint8_t> bmp_bytes;
    for (std::size_t idx = 0; idx < bgr_frames.size(); ++idx) {
        const cv::Mat& bgr = bgr_frames[idx];
        if (bgr.cols != width || bgr.rows != height || bgr.type() != CV_8UC3) {
            std::error_code ec_rm;
            fs::remove_all(frames_dir, ec_rm);
            return false;
        }
        bmp_bytes.clear();
        if (!cv::imencode(".bmp", bgr, bmp_bytes) || bmp_bytes.empty()) {
            std::error_code ec_rm;
            fs::remove_all(frames_dir, ec_rm);
            return false;
        }
        const fs::path bmp_path = frames_dir / std::format("frame_{:04d}.bmp", idx);
        std::ofstream out(bmp_path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bmp_bytes.data()),
                  static_cast<std::streamsize>(bmp_bytes.size()));
        if (!out) {
            std::error_code ec_rm;
            fs::remove_all(frames_dir, ec_rm);
            return false;
        }
    }

    av::TranscodeRequest req;
    req.inputs = {frames_dir / "frame_%04d.bmp"};
    req.output = dst_mp4;
    req.filter_description = std::format(
        "[in0v]setpts=(25.0/{0})*PTS+0.5,fps={0}/1,format=yuv420p[outv]",
        fps);
    req.video_encoder = "libx264";
    req.video_options = {
        {"crf", "15"},
        {"preset", "ultrafast"},
        {"x264-params", "keyint=5:min-keyint=1"},
    };
    req.audio_copy = false;
    NullProgressReporter progress;
    const double total_sec =
        static_cast<double>(bgr_frames.size()) / static_cast<double>(fps);
    const bool ok = av::transcode(req, progress, total_sec);
    std::error_code ec;
    fs::remove_all(frames_dir, ec);
    return ok;
}

}  // namespace

TEST(TextRegionDetectorTest, RectIouAndCandidateUnionExactBoundaryAndOverflowSeams) {
    using extract_detail::compute_rect_iou;
    using extract_detail::merge_non_overlapping_candidates;

    // 1. Hand-calculated concrete IoU vectors and edge-touching / invalid seams.
    EXPECT_DOUBLE_EQ(compute_rect_iou(cv::Rect(0, 0, 10, 10), cv::Rect(10, 0, 10, 10)), 0.0);
    EXPECT_DOUBLE_EQ(compute_rect_iou(cv::Rect(5, 5, 20, 30), cv::Rect(5, 5, 20, 30)), 1.0);
    EXPECT_NEAR(compute_rect_iou(cv::Rect(0, 0, 10, 10), cv::Rect(5, 0, 10, 10)),
                1.0 / 3.0,
                1.0e-12);
    EXPECT_DOUBLE_EQ(compute_rect_iou(cv::Rect(0, 0, 100, 10), cv::Rect(0, 0, 30, 10)), 0.30);
    EXPECT_DOUBLE_EQ(compute_rect_iou(cv::Rect(0, 0, 0, 10), cv::Rect(0, 0, 10, 10)), 0.0);
    EXPECT_DOUBLE_EQ(compute_rect_iou(cv::Rect(0, 0, 10, -4), cv::Rect(0, 0, 10, 10)), 0.0);

    // 2. 32-bit signed offset + width overflow seam (x + width > INT_MAX).
    const int near_max = std::numeric_limits<int>::max() - 5;
    const double overflow_iou = compute_rect_iou(
        cv::Rect(near_max, 10, 20, 10),
        cv::Rect(near_max + 4, 10, 20, 10));
    // Intersection width = 16, union width = 24 -> exact IoU = 16 / 24 = 2 / 3.
    EXPECT_NEAR(overflow_iou, 2.0 / 3.0, 1.0e-12);

    // 3. Candidate union exact max_iou = 0.30 (< vs <= mutation seam), clamping & sort order.
    const cv::Size frame_size{640, 360};
    const std::array<cv::Rect, 2> primary{{
        cv::Rect(100, 100, 100, 20),  // area = 2000
        cv::Rect(-10, -5, 50, 25),    // clamps to (0, 0, 40, 20)
    }};
    const std::array<cv::Rect, 5> secondary{{
        cv::Rect(100, 100, 30, 20),   // IoU = 600 / 2000 = 0.30 exact -> rejected
        cv::Rect(100, 100, 29, 20),   // IoU = 580 / 2000 = 0.29 < 0.30 -> accepted
        cv::Rect(500, 40, 200, 30),   // clamps to (500, 40, 140, 30) -> accepted
        cv::Rect(20, 20, 0, 15),      // zero width -> rejected
        cv::Rect(700, 400, 30, 30),   // completely outside frame -> rejected
    }};

    const std::vector<cv::Rect> merged =
        merge_non_overlapping_candidates(primary, secondary, frame_size, 0.30);
    const std::vector<cv::Rect> expected{
        cv::Rect(0, 0, 40, 20),
        cv::Rect(500, 40, 140, 30),
        cv::Rect(100, 100, 29, 20),
        cv::Rect(100, 100, 100, 20),
    };
    EXPECT_EQ(merged, expected);

    // 4. Invalid frame_size and out-of-range / NaN max_iou return empty.
    EXPECT_TRUE(merge_non_overlapping_candidates(primary, secondary, cv::Size{0, 360}, 0.30).empty());
    EXPECT_TRUE(merge_non_overlapping_candidates(primary, secondary, cv::Size{640, -1}, 0.30).empty());
    EXPECT_TRUE(merge_non_overlapping_candidates(
                    primary, secondary, frame_size, std::numeric_limits<double>::quiet_NaN())
                    .empty());
    EXPECT_TRUE(merge_non_overlapping_candidates(primary, secondary, frame_size, -0.01).empty());
    EXPECT_TRUE(merge_non_overlapping_candidates(primary, secondary, frame_size, 1.01).empty());
}

TEST(TextRegionDetectorTest, BilingualVerticalColumnsAndInvalidMatTotalization) {
    // Render a vertical Japanese tategaki column (6 glyphs stacked at x=540, y=40..250)
    // alongside a horizontal title band at y=50, x=60..340.
    cv::Mat canvas(360, 640, CV_8UC3, cv::Scalar(244, 244, 246));
    cv::putText(canvas, "PROLOGUE", cv::Point(60, 86),
                cv::FONT_HERSHEY_SIMPLEX, 1.2, cv::Scalar(18, 18, 22), 3, cv::LINE_AA);

    constexpr std::array<int, 6> kVerticalKanji{{0, 1, 2, 3, 4, 10}};
    draw_cjk_run(canvas, kVerticalKanji, cv::Point(540, 40), 30, 36,
                 /*vertical=*/true, cv::Scalar(18, 18, 22), cv::Scalar(0, 0, 0, -1.0));
    const cv::Rect expected_vert_band(536, 36, 38, 220);

    const TextRegionDetector classical;
    const TextRegionDetector bilingual(TextDetectOptions{
        .min_block_aspect = TextDetectOptions::kBilingualMinBlockAspect,
        .allow_vertical_columns = true,
    });

    const auto classical_rects = classical.detect(canvas);
    const auto bilingual_rects = bilingual.detect(canvas);
    ASSERT_GE(classical_rects.size(), 1u);
    ASSERT_GE(bilingual_rects.size(), 2u);

    const auto hits_vertical_column = [&](std::span<const cv::Rect> rects) {
        return std::ranges::any_of(rects, [&](const cv::Rect& r) {
            return (r & expected_vert_band).area() > 0 && r.height > r.width;
        });
    };
    EXPECT_FALSE(hits_vertical_column(classical_rects))
        << "Classical Latin MSER detector (min_block_aspect=1.2) must reject tall narrow columns";
    EXPECT_TRUE(hits_vertical_column(bilingual_rects))
        << "Bilingual MSER detector (aspect>=0.15, allow_vertical_columns=true) must locate tategaki";

    // Invalid Mat depths/channels, non-finite options, and moved-from state never throw or corrupt.
    const cv::Mat float_mat(120, 320, CV_32FC3, cv::Scalar(0.5F, 0.5F, 0.5F));
    const cv::Mat two_ch_mat(120, 320, CV_8UC2, cv::Scalar(40, 200));
    EXPECT_TRUE(bilingual.detect(float_mat).empty());
    EXPECT_TRUE(bilingual.detect(two_ch_mat).empty());
    // Valid -> Failing -> Valid state check.
    EXPECT_TRUE(hits_vertical_column(bilingual.detect(canvas)));

    TextRegionDetector normalized_opts(TextDetectOptions{
        .min_block_aspect = std::numeric_limits<double>::quiet_NaN(),
        .allow_vertical_columns = false,
    });
    EXPECT_FALSE(normalized_opts.detect(canvas).empty());

    TextRegionDetector moved_target = std::move(normalized_opts);
    EXPECT_TRUE(normalized_opts.detect(canvas).empty());
    EXPECT_FALSE(moved_target.detect(canvas).empty());
}

TEST(TextCropExtractorTest, ExplicitModelValidationAndBilingualMovingBackgroundDeduplication) {
    test_support::ScopedTempDir sandbox("ut_text_crop_extractor");

    // 1. Explicit invalid / missing / directory model paths fail fast without creating "text" dir.
    const fs::path missing_model = sandbox.child("missing.ffnv");
    const fs::path dir_as_model = sandbox.create_subdir("not_a_file_model");
    const fs::path corrupt_model = sandbox.write_text("corrupt.ffnv", "FFNZ_bad_payload_bytes");

    TextCropExtractor bad_missing(missing_model);
    TextCropExtractor bad_dir(dir_as_model);
    TextCropExtractor bad_corrupt(corrupt_model);
    EXPECT_FALSE(bad_missing.is_neural_loaded());
    EXPECT_FALSE(bad_missing.is_valid());
    EXPECT_FALSE(bad_dir.is_neural_loaded());
    EXPECT_FALSE(bad_dir.is_valid());
    EXPECT_FALSE(bad_corrupt.is_neural_loaded());
    EXPECT_FALSE(bad_corrupt.is_valid());

    // 2. Synthesize a 5-second (50 frames @ 10 fps -> sampled at 0.5s, 1.5s, 2.5s, 3.5s, 4.5s)
    //    bilingual video testing:
    //      - 0.0..2.0s (samples 0.5s, 1.5s): IDENTICAL English subtitle "CHAPTER ONE: DAWN"
    //        over two completely different moving backgrounds -> deduplicated to 1 crop!
    //      - 2.0..3.0s (sample 2.5s): Pure foliage/checkerboard non-text texture -> 0 crops!
    //      - 3.0..4.0s (sample 3.5s): Visual-novel dialogue box with JP Sentence A + vertical tategaki!
    //      - 4.0..5.0s (sample 4.5s): Exact same dialogue box with distinct JP Sentence B!
    constexpr int kFps = 10;
    constexpr int kWidth = 640;
    constexpr int kHeight = 360;
    constexpr std::array<int, 8> kJpSentenceA{{3, 4, 0, 1, 2, 10, 11, 13}};
    constexpr std::array<int, 8> kJpSentenceB{{5, 6, 12, 15, 7, 9, 14, 8}};
    constexpr std::array<int, 6> kJpVertical{{0, 1, 2, 3, 4, 10}};

    std::vector<cv::Mat> frames;
    frames.reserve(52);
    for (int f = 0; f < 52; ++f) {
        cv::Mat img(kHeight, kWidth, CV_8UC3);
        if (f < 20) {
            // Moving background: f < 10 has warm diagonal stripes; 10 <= f < 20 has cool rings.
            for (int r = 0; r < kHeight; ++r) {
                auto* row = img.ptr<cv::Vec3b>(r);
                for (int c = 0; c < kWidth; ++c) {
                    if (f < 10) {
                        const int v = ((r + c + f * 9) / 18) % 2;
                        row[c] = v ? cv::Vec3b(35, 70, 175) : cv::Vec3b(65, 130, 215);
                    } else {
                        const double dx = static_cast<double>(c - 320 + (f - 15) * 14);
                        const double dy = static_cast<double>(r - 140);
                        const int ring = static_cast<int>(std::hypot(dx, dy) / 24.0) % 2;
                        row[c] = ring ? cv::Vec3b(185, 95, 30) : cv::Vec3b(95, 175, 75);
                    }
                }
            }
            // Identical crisp English subtitle over completely different moving backgrounds.
            cv::putText(img, "CHAPTER ONE: DAWN", cv::Point(112, 312),
                        cv::FONT_HERSHEY_DUPLEX, 1.15, cv::Scalar(10, 10, 12), 6, cv::LINE_AA);
            cv::putText(img, "CHAPTER ONE: DAWN", cv::Point(112, 312),
                        cv::FONT_HERSHEY_DUPLEX, 1.15, cv::Scalar(250, 250, 250), 2, cv::LINE_AA);
        } else if (f < 30) {
            // Pure non-text brick/foliage texture frame (hard negative).
            img.setTo(cv::Scalar(48, 92, 42));
            for (int r = 0; r < kHeight; r += 24) {
                cv::line(img, cv::Point(0, r), cv::Point(kWidth, r), cv::Scalar(38, 74, 34), 2);
            }
        } else {
            img.setTo(cv::Scalar(52, 48, 62));
            // Visual-novel dialogue box at bottom.
            cv::rectangle(img, cv::Rect(48, 250, 460, 84), cv::Scalar(246, 246, 248), cv::FILLED);
            cv::rectangle(img, cv::Rect(48, 250, 460, 84), cv::Scalar(35, 35, 45), 2);
            if (f < 40) {
                draw_cjk_run(img, kJpSentenceA, cv::Point(74, 276), 34, 48,
                             /*vertical=*/false, cv::Scalar(16, 16, 20),
                             cv::Scalar(0, 0, 0, -1.0));
                // Vertical tategaki banner on right margin.
                cv::rectangle(img, cv::Rect(548, 28, 54, 236), cv::Scalar(246, 246, 248), cv::FILLED);
                draw_cjk_run(img, kJpVertical, cv::Point(560, 40), 30, 36,
                             /*vertical=*/true, cv::Scalar(16, 16, 20),
                             cv::Scalar(0, 0, 0, -1.0));
            } else {
                draw_cjk_run(img, kJpSentenceB, cv::Point(74, 276), 34, 48,
                             /*vertical=*/false, cv::Scalar(16, 16, 20),
                             cv::Scalar(0, 0, 0, -1.0));
            }
        }
        frames.push_back(std::move(img));
    }

    const fs::path synth_video = sandbox.child("bilingual_ut.mp4");
    ASSERT_TRUE(encode_frames_to_mp4(sandbox, "bilingual_ut", frames, kFps, synth_video));

    const Ffmpeg runner;
    const fs::path bad_out_dir = sandbox.child("bad_out");
    EXPECT_FALSE(bad_corrupt.run(runner, synth_video, bad_out_dir));
    EXPECT_FALSE(fs::exists(bad_out_dir / "text"));

    TextCropExtractor extractor;
    EXPECT_TRUE(extractor.is_valid());
    EXPECT_TRUE(extractor.is_neural_loaded())
        << "Companion neural vision model should be staged beside test_extract_core_ut";

    const fs::path good_out_dir = sandbox.child("good_out");
    ASSERT_TRUE(extractor.run(runner, synth_video, good_out_dir));

    const fs::path text_dir = good_out_dir / "text";
    const auto crops = test_support::list_regular_files(text_dir, ".jpg", "text_");
    // Expected unique text crops:
    //   1) "CHAPTER ONE: DAWN" (deduplicated across t=0.5s and t=1.5s moving backgrounds!)
    //   2) JP Sentence A (t=3.5s)
    //   3) Vertical JP tategaki column (t=3.5s)
    //   4) JP Sentence B in the same VN box (t=4.5s, kept distinct from Sentence A!)
    ASSERT_GE(crops.size(), 3u);
    EXPECT_LE(crops.size(), 5u);

    bool saw_vertical_crop = false;
    bool saw_horizontal_crop = false;
    for (const auto& crop_path : crops) {
        SCOPED_TRACE(test_support::path_to_utf8(crop_path));
        const cv::Mat decoded = read_jpeg_bgr(crop_path);
        ASSERT_FALSE(decoded.empty());
        EXPECT_LE(decoded.cols, kWidth);
        EXPECT_LE(decoded.rows, kHeight);
        if (decoded.rows > decoded.cols) {
            saw_vertical_crop = true;
        } else {
            saw_horizontal_crop = true;
        }
    }
    EXPECT_TRUE(saw_horizontal_crop);
    EXPECT_TRUE(saw_vertical_crop)
        << "Expected vertical Japanese tategaki column crop among extracted crops";
}
