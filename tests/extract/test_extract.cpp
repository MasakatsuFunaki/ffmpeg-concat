#include "extract/extract.h"
#include "extract/fingerprint_cache.h"
#include "extract/frame_scorer.h"
#include "extract/gpu/cuda_driver.h"
#include "extract/gpu/nvdec_scanner.h"

#include "av/av_capabilities.h"
#include "av/media_probe.h"
#include "av/transcoder.h"
#include "ffmpeg/progress_reporter.h"
#include "support/cli_runner.hpp"
#include "support/media_assertions.hpp"
#include "support/test_sandbox.hpp"

#include <gtest/gtest.h>
#include <openssl/evp.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;

constexpr int kMosaicWidth = 1920;
constexpr int kMosaicHeight = 1080;
constexpr std::size_t kBgrChannelCount = 3;
constexpr std::size_t kMinStrikingFrames = 1;
constexpr std::size_t kMaxStrikingFrames = 100;
constexpr std::size_t kMinLifecycleStrikingFrames = 3;
constexpr std::size_t kDetectHashFileCount = 1;
constexpr std::size_t kSha256HexLength = 64;
constexpr std::size_t kMinJpegBytes = 4;
constexpr unsigned kJpegSoiFirst = 0xFFu;
constexpr unsigned kJpegSoiSecond = 0xD8u;
constexpr double kMinImageStdDev = 1.0;
constexpr auto kPinnedMtimeAge = std::chrono::seconds{120};
constexpr std::size_t kMultiVideoInputCount = 2;
constexpr std::size_t kMultiVideoImageCount = 4;
constexpr std::size_t kCombinedImageCount = 3;
constexpr std::size_t kSameDirImageCount = 3;
constexpr std::size_t kSameDirExpectedEntries = 2;
constexpr std::size_t kExpectedSingleSubdir = 1;
constexpr std::size_t kExpectedMosaicEntries = 2;
constexpr std::size_t kExpectedCombinedSubdirs = 3;
constexpr std::string_view kTempCandidatesDirName = "_temp_candidates";
constexpr std::string_view kTempTextDirName = "_temp_text";
constexpr std::u8string_view kUnicodeVideoRel =
    u8"in_café_動画/café_動画_2026-01-01 00-00-00.mp4";
constexpr std::u8string_view kUnicodeVideoStem = u8"café_動画_2026-01-01 00-00-00";
constexpr std::u8string_view kUnicodeOutDir = u8"out_café_動画";

struct PinnedFile {
    fs::path path;
    fs::file_time_type pinned_mtime;
    test_support::FileSnapshot snapshot;
};

[[nodiscard]] constexpr bool is_hex_char(char c) noexcept {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

[[nodiscard]] constexpr bool is_lowercase_hex_char(char c) noexcept {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
}

[[nodiscard]] double max_channel_stddev(const cv::Mat& image) {
    cv::Scalar mean{};
    cv::Scalar stddev{};
    cv::meanStdDev(image, mean, stddev);
    const std::array<double, kBgrChannelCount> channels{stddev[0], stddev[1], stddev[2]};
    return std::ranges::max(channels);
}

[[nodiscard]] std::string read_trimmed_text(const fs::path& file) {
    std::string text = test_support::read_file_text(file);
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r' || text.back() == ' ')) {
        text.pop_back();
    }
    return text;
}

[[nodiscard]] std::string read_non_empty_cache_file(const fs::path& hash_file) {
    const std::string display = test_support::path_to_utf8(hash_file);
    EXPECT_TRUE(fs::is_regular_file(hash_file)) << "Missing cache file: " << display;
    if (!fs::is_regular_file(hash_file)) {
        return {};
    }
    const std::string text = read_trimmed_text(hash_file);
    EXPECT_FALSE(text.empty()) << "Empty cache file: " << display;
    return text;
}

[[nodiscard]] std::string read_verified_dir_fingerprint_file(
    const fs::path& hash_file, std::size_t expected_entry_count) {
    const std::string display = test_support::path_to_utf8(hash_file);
    const std::string text = read_non_empty_cache_file(hash_file);
    if (text.empty()) {
        return {};
    }
    std::size_t line_count = 0;
    std::size_t pos = 0;
    while (pos <= text.size()) {
        const auto nl = text.find('\n', pos);
        const std::string_view raw_line =
            (nl == std::string::npos) ? std::string_view(text).substr(pos)
                                      : std::string_view(text).substr(pos, nl - pos);
        const std::string_view line =
            (!raw_line.empty() && raw_line.back() == '\r') ? raw_line.substr(0, raw_line.size() - 1)
                                                           : raw_line;
        if (!line.empty()) {
            const auto colon = line.rfind(':');
            EXPECT_NE(colon, std::string_view::npos)
                << "Expected name:sha256 entry in " << display << ": " << line;
            if (colon != std::string_view::npos) {
                const auto name = line.substr(0, colon);
                const auto hex = line.substr(colon + 1);
                EXPECT_FALSE(name.empty()) << "Empty filename in fingerprint line: " << line;
                EXPECT_EQ(hex.size(), kSha256HexLength)
                    << "Unexpected SHA-256 hex length in " << display << ": " << line;
                EXPECT_TRUE(std::ranges::all_of(hex, is_hex_char))
                    << "Non-hex characters in " << display << ": " << line;
            }
            ++line_count;
        }
        if (nl == std::string::npos) {
            break;
        }
        pos = nl + 1;
    }
    EXPECT_EQ(line_count, expected_entry_count)
        << "Fingerprint line count mismatch in: " << display;
    return text;
}

// Verifies non-default .detect_hash format:
//   Line 1: "__config__:<64 lowercase hex>"
//   Lines 2..N+1: exact sorted "striking_XXXX.jpg:<64 lowercase hex>" fingerprint of detect_dir.
[[nodiscard]] std::string read_verified_configured_detect_hash(
    const fs::path& detect_dir,
    std::size_t expected_striking_count,
    std::string& out_config_hex) {
    out_config_hex.clear();
    const fs::path hash_file = detect_dir / ".detect_hash";
    const std::string display = test_support::path_to_utf8(hash_file);
    const std::string text = read_verified_dir_fingerprint_file(
        hash_file, expected_striking_count + 1u);
    if (text.empty()) {
        return {};
    }

    const auto first_nl = text.find('\n');
    EXPECT_NE(first_nl, std::string::npos)
        << "Expected __config__ header + striking entries in: " << display;
    if (first_nl == std::string::npos) {
        return {};
    }

    std::string_view header_line(text.data(), first_nl);
    if (!header_line.empty() && header_line.back() == '\r') {
        header_line.remove_suffix(1);
    }
    constexpr std::string_view kConfigPrefix = "__config__:";
    EXPECT_TRUE(header_line.starts_with(kConfigPrefix))
        << "First line of configured .detect_hash must start with __config__: in " << display
        << " (got: " << header_line << ")";
    if (header_line.starts_with(kConfigPrefix)) {
        const std::string_view hex = header_line.substr(kConfigPrefix.size());
        EXPECT_EQ(hex.size(), kSha256HexLength);
        EXPECT_TRUE(std::ranges::all_of(hex, is_lowercase_hex_char));
        out_config_hex.assign(hex.begin(), hex.end());
    }

    std::string body = text.substr(first_nl + 1u);
    while (!body.empty() && (body.back() == '\n' || body.back() == '\r')) {
        body.pop_back();
    }
    std::string expected_body =
        FingerprintCache::compute_dir_fingerprint(detect_dir, "striking_");
    while (!expected_body.empty() &&
           (expected_body.back() == '\n' || expected_body.back() == '\r')) {
        expected_body.pop_back();
    }
    EXPECT_EQ(body, expected_body)
        << "Configured .detect_hash body drifted from compute_dir_fingerprint in: " << display;
    return text;
}

// Builds a compact valid uncompressed FFMS v2 bundle (d_model=64, 1/1/1 layers, 512-D)
// for testing ExtractApp --model <path> custom bundle loading through the public CLI.
[[nodiscard]] std::vector<std::byte> build_custom_cli_ffms_v2_bundle() {
    constexpr std::uint32_t kDModel = 64u;
    constexpr std::uint32_t kEmbedDim = 512u;
    constexpr std::uint32_t kNHeads = 1u;
    constexpr std::uint32_t kDFf = 64u;
    constexpr std::uint32_t kVocabSize = 8u;
    constexpr std::uint32_t kMaxSeq = 16u;
    constexpr std::uint16_t kFp16One = 0x3C00u;
    constexpr std::uint16_t kFp16NegOne = 0xBC00u;
    constexpr std::string_view kVocabBlob =
        "[PAD]\n[UNK]\n[BOS]\n[EOS]\nboss\nfight\nmenu\nblur";

    const std::size_t d = kDModel;
    const std::size_t d_in = 2u * d;
    std::vector<std::uint16_t> elems;
    elems.reserve(370'000);
    const auto alloc = [&](std::size_t n, std::uint16_t fill = 0u) -> std::size_t {
        const std::size_t pos = elems.size();
        elems.insert(elems.end(), n, fill);
        return pos;
    };

    (void)alloc(d);
    (void)alloc(d);
    (void)alloc(d * 4u);
    (void)alloc(d);
    const std::size_t patch_w = alloc(d * 768u);
    (void)alloc(d);
    (void)alloc(144u * d);
    const std::size_t fov_w = alloc(d * 768u);
    (void)alloc(d);
    (void)alloc(576u * d);
    for (std::size_t k = 0; k < 8u; ++k) {
        elems[patch_w + ((2u * k) * 768u) + (k * 91u) % 768u] = kFp16One;
        elems[patch_w + ((2u * k + 1u) * 768u) + (k * 91u + 256u) % 768u] = kFp16NegOne;
        elems[fov_w + ((2u * k) * 768u) + (k * 53u) % 768u] = kFp16One;
        elems[fov_w + ((2u * k + 1u) * 768u) + (k * 53u + 256u) % 768u] = kFp16NegOne;
    }

    const auto alloc_tf = [&] {
        (void)alloc(d, kFp16One);
        (void)alloc(d);
        const std::size_t qkv = alloc(3u * d * d);
        (void)alloc(3u * d);
        const std::size_t out = alloc(d * d);
        (void)alloc(d);
        (void)alloc(d, kFp16One);
        (void)alloc(d);
        (void)alloc(kDFf * d);
        (void)alloc(kDFf);
        (void)alloc(d * kDFf);
        (void)alloc(d);
        for (std::size_t i = 0; i < 16u; ++i) {
            elems[qkv + ((2u * d + i) * d) + i] = kFp16One;
            elems[out + (i * d) + i] = kFp16One;
        }
    };
    alloc_tf();
    (void)alloc(d, kFp16One);
    (void)alloc(d);
    const std::size_t vis_sem = alloc(kEmbedDim * d);
    for (std::size_t k = 0; k < 8u; ++k) {
        elems[vis_sem + (k * d) + (2u * k)] = kFp16One;
        elems[vis_sem + (k * d) + (2u * k + 1u)] = kFp16NegOne;
    }

    const std::size_t tok_emb = alloc(kVocabSize * d);
    for (std::size_t v = 1; v < kVocabSize; ++v) {
        elems[tok_emb + (v * d) + (2u * v)] = kFp16One;
        elems[tok_emb + (v * d) + (2u * v + 1u)] = kFp16NegOne;
    }
    (void)alloc(kMaxSeq * d);
    alloc_tf();
    (void)alloc(d, kFp16One);
    (void)alloc(d);
    const std::size_t txt_sem = alloc(kEmbedDim * d);
    for (std::size_t k = 0; k < 8u; ++k) {
        elems[txt_sem + (k * d) + (2u * k)] = kFp16One;
        elems[txt_sem + (k * d) + (2u * k + 1u)] = kFp16NegOne;
    }

    (void)alloc(4u * d * d + 5u * d + 1u);
    (void)alloc(3u * d);
    (void)alloc(d, kFp16One);
    (void)alloc(d);
    for (int dir = 0; dir < 2; ++dir) {
        (void)alloc((2u * d_in) * d + 2u * d_in + 4u * d_in +
                    (d_in + 32u) * (d_in + 1u) + 17u * d_in);
    }
    (void)alloc(d * d_in + d);
    (void)alloc(d, kFp16One);
    (void)alloc(d + 3u * d + 3u);

    const std::size_t tensor_bytes = elems.size() * sizeof(std::uint16_t);
    std::vector<std::byte> bundle(80u + kVocabBlob.size() + tensor_bytes);
    bundle[0] = std::byte{'F'};
    bundle[1] = std::byte{'F'};
    bundle[2] = std::byte{'M'};
    bundle[3] = std::byte{'S'};
    const auto put_u32 = [&](std::size_t off, std::uint32_t v) {
        for (std::size_t i = 0; i < 4; ++i) {
            bundle[off + i] = static_cast<std::byte>((v >> (8u * i)) & 0xFFu);
        }
    };
    const auto put_u64 = [&](std::size_t off, std::uint64_t v) {
        for (std::size_t i = 0; i < 8; ++i) {
            bundle[off + i] = static_cast<std::byte>((v >> (8u * i)) & 0xFFu);
        }
    };
    put_u32(4, 2u);
    put_u32(8, kDModel);
    put_u32(12, kEmbedDim);
    put_u32(16, kNHeads);
    put_u32(20, kDFf);
    put_u32(24, 1u);
    put_u32(28, 1u);
    put_u32(32, 1u);
    put_u32(36, kVocabSize);
    put_u32(40, kMaxSeq);
    put_u32(44, static_cast<std::uint32_t>(kVocabBlob.size()));
    put_u64(48, static_cast<std::uint64_t>(tensor_bytes));
    put_u32(56, 0u);
    put_u32(60, 0u);

    std::memcpy(bundle.data() + 80u, kVocabBlob.data(), kVocabBlob.size());
    std::size_t pos = 80u + kVocabBlob.size();
    for (const std::uint16_t bits : elems) {
        bundle[pos++] = static_cast<std::byte>(bits & 0xFFu);
        bundle[pos++] = static_cast<std::byte>((bits >> 8u) & 0xFFu);
    }

    std::array<std::uint8_t, 32> md{};
    unsigned int md_len = 0;
    const int ok = EVP_Digest(
        bundle.data() + 80u, bundle.size() - 80u, md.data(), &md_len, EVP_sha256(), nullptr);
    EXPECT_EQ(ok, 1);
    for (std::size_t i = 0; i < 16u; ++i) {
        bundle[64u + i] = static_cast<std::byte>(md[i]);
    }
    return bundle;
}

// Verifies raw JPEG SOI markers and independent OpenCV BGR decoding from memory.
[[nodiscard]] cv::Mat decode_verified_jpeg(
    const fs::path& file, std::optional<cv::Size> expected_size = std::nullopt) {
    const std::string display = test_support::path_to_utf8(file);
    EXPECT_TRUE(fs::is_regular_file(file)) << "Missing JPEG: " << display;
    if (!fs::is_regular_file(file)) {
        return {};
    }

    const auto bytes = test_support::read_file_bytes(file);
    EXPECT_GE(bytes.size(), kMinJpegBytes) << "Truncated JPEG: " << display;
    if (bytes.size() < kMinJpegBytes) {
        return {};
    }
    EXPECT_EQ(std::to_integer<unsigned>(bytes[0]), kJpegSoiFirst)
        << "Bad JPEG SOI[0]: " << display;
    EXPECT_EQ(std::to_integer<unsigned>(bytes[1]), kJpegSoiSecond)
        << "Bad JPEG SOI[1]: " << display;

    std::vector<std::uint8_t> encoded;
    encoded.reserve(bytes.size());
    for (const std::byte b : bytes) {
        encoded.push_back(std::to_integer<std::uint8_t>(b));
    }
    cv::Mat image = cv::imdecode(encoded, cv::IMREAD_COLOR);
    EXPECT_FALSE(image.empty()) << "OpenCV failed to decode JPEG: " << display;
    if (image.empty()) {
        return {};
    }

    EXPECT_EQ(image.channels(), static_cast<int>(kBgrChannelCount))
        << "Unexpected channel count: " << display;
    EXPECT_GT(image.cols, 0) << "Invalid width: " << display;
    EXPECT_GT(image.rows, 0) << "Invalid height: " << display;
    if (expected_size) {
        EXPECT_EQ(image.cols, expected_size->width) << "Width mismatch: " << display;
        EXPECT_EQ(image.rows, expected_size->height) << "Height mismatch: " << display;
    }
    return image;
}

[[nodiscard]] cv::Mat decode_verified_mosaic(const fs::path& mosaic_file) {
    cv::Mat mosaic = decode_verified_jpeg(mosaic_file, cv::Size{kMosaicWidth, kMosaicHeight});
    if (mosaic.empty()) {
        return {};
    }
    EXPECT_GT(max_channel_stddev(mosaic), kMinImageStdDev)
        << "Mosaic appears visually uniform: " << test_support::path_to_utf8(mosaic_file);
    return mosaic;
}

[[nodiscard]] std::vector<cv::Mat> verify_equally_spaced_frames(
    const fs::path& image_dir, std::size_t expected_count, cv::Size expected_size) {
    const std::string display = test_support::path_to_utf8(image_dir);
    EXPECT_TRUE(fs::is_directory(image_dir)) << "Expected image dir: " << display;
    const auto entries = test_support::list_all_entries(image_dir);
    EXPECT_EQ(entries.size(), expected_count) << "Unexpected entry count in: " << display;

    std::vector<cv::Mat> decoded;
    decoded.reserve(expected_count);
    for (const auto index : std::views::iota(std::size_t{1}, expected_count + 1)) {
        const fs::path frame_path = image_dir / std::format("frame_{:04d}.jpg", index);
        decoded.push_back(decode_verified_jpeg(frame_path, expected_size));
    }
    return decoded;
}

[[nodiscard]] std::vector<fs::path> collect_verified_striking_frames(
    const fs::path& detect_dir, cv::Size expected_size) {
    const std::string display = test_support::path_to_utf8(detect_dir);
    EXPECT_TRUE(fs::is_directory(detect_dir)) << "Expected detect dir: " << display;
    const auto striking_files = test_support::list_regular_files(detect_dir, ".jpg", "striking_");
    EXPECT_GE(striking_files.size(), kMinStrikingFrames) << "Expected at least 1 striking frame";
    EXPECT_LE(striking_files.size(), kMaxStrikingFrames)
        << "Striking frame count exceeded documented limit";

    const auto all_entries = test_support::list_all_entries(detect_dir);
    EXPECT_EQ(all_entries.size(), striking_files.size() + kDetectHashFileCount)
        << "Unexpected stray files or temp dirs in: " << display;

    for (const auto& frame_path : striking_files) {
        const cv::Mat frame = decode_verified_jpeg(frame_path, expected_size);
        EXPECT_FALSE(frame.empty())
            << "Failed decoding striking frame: " << test_support::path_to_utf8(frame_path);
    }
    return striking_files;
}

void verify_pinned_files_untouched(std::span<const PinnedFile> pinned, std::string_view phase) {
    SCOPED_TRACE(std::string(phase));
    for (const auto& item : pinned) {
        const std::string display = test_support::path_to_utf8(item.path);
        EXPECT_TRUE(fs::is_regular_file(item.path)) << "Pinned file missing: " << display;
        if (!fs::is_regular_file(item.path)) {
            continue;
        }
        EXPECT_EQ(fs::last_write_time(item.path), item.pinned_mtime)
            << "File rewritten despite expected cache hit: " << display;
        EXPECT_TRUE(item.snapshot.is_unchanged())
            << "File content changed despite expected cache hit: " << display;
    }
}

void expect_no_stray_temp_dirs(const fs::path& root_dir) {
    if (!fs::exists(root_dir)) {
        return;
    }
    for (const auto& entry : fs::recursive_directory_iterator(root_dir)) {
        const std::string name = test_support::path_to_utf8(entry.path().filename());
        EXPECT_NE(name, kTempCandidatesDirName)
            << "Stray temp directory leaked: " << test_support::path_to_utf8(entry.path());
        EXPECT_NE(name, kTempTextDirName)
            << "Stray temp directory leaked: " << test_support::path_to_utf8(entry.path());
    }
}

[[nodiscard]] bool has_any_files_recursively(const fs::path& dir) {
    if (!fs::exists(dir)) {
        return false;
    }
    for (const auto& entry : fs::recursive_directory_iterator(dir)) {
        if (entry.is_regular_file()) {
            return true;
        }
    }
    return false;
}

}  // namespace

TEST(ExtractAppTest, MultiVideoDirectoryEquallySpacedExtraction) {
    const fs::path clip1_src = test_support::require_fixture(test_support::kFixtureUniformClip1);
    const fs::path clip2_src = test_support::require_fixture(test_support::kFixtureUniformClip2);
    ASSERT_TRUE(fs::is_regular_file(clip1_src));
    ASSERT_TRUE(fs::is_regular_file(clip2_src));

    const test_support::ScopedTempDir sandbox("extract_multi_video");
    const fs::path in_dir = sandbox.create_subdir("input");
    const fs::path out_dir = sandbox.child("output");

    const fs::path clip1 = sandbox.copy_in(clip1_src, "input/scene alpha.mp4");
    const fs::path clip2 = sandbox.copy_in(clip2_src, "input/scene_beta.mp4");
    const fs::path ignored_txt = sandbox.write_text("input/notes.txt", "non-video metadata\n");

    const av::MediaInfo info1 = av::probe(clip1);
    const av::MediaInfo info2 = av::probe(clip2);
    ASSERT_TRUE(info1.ok);
    ASSERT_TRUE(info2.ok);
    ASSERT_GT(info1.width, 0);
    ASSERT_GT(info1.height, 0);
    ASSERT_GT(info2.width, 0);
    ASSERT_GT(info2.height, 0);

    const test_support::FileSnapshot snap1(clip1);
    const test_support::FileSnapshot snap2(clip2);
    const test_support::FileSnapshot txt_snap(ignored_txt);

    const std::string in_arg = in_dir.string();
    const std::string out_arg = out_dir.string();
    const int rc = test_support::run_tool_app<ExtractApp>(
        {"extract", "-i", in_arg, "-o", out_arg, "--image", "4"});
    ASSERT_EQ(rc, 0);

    const auto out_entries = test_support::list_all_entries(out_dir);
    EXPECT_EQ(out_entries.size(), kMultiVideoInputCount);
    EXPECT_FALSE(fs::exists(out_dir / "notes"));

    const fs::path stem1_dir = out_dir / clip1.stem();
    const fs::path stem2_dir = out_dir / clip2.stem();
    EXPECT_EQ(test_support::list_all_entries(stem1_dir).size(), kExpectedSingleSubdir);
    EXPECT_EQ(test_support::list_all_entries(stem2_dir).size(), kExpectedSingleSubdir);

    const auto frames1 = verify_equally_spaced_frames(
        stem1_dir / "image", kMultiVideoImageCount, cv::Size{info1.width, info1.height});
    const auto frames2 = verify_equally_spaced_frames(
        stem2_dir / "image", kMultiVideoImageCount, cv::Size{info2.width, info2.height});
    EXPECT_EQ(frames1.size(), kMultiVideoImageCount);
    EXPECT_EQ(frames2.size(), kMultiVideoImageCount);

    EXPECT_TRUE(snap1.is_unchanged());
    EXPECT_TRUE(snap2.is_unchanged());
    EXPECT_TRUE(txt_snap.is_unchanged());
}

TEST(ExtractAppTest, SingleFileCombinedImageDetectAndMosaic) {
    const fs::path video = test_support::require_fixture(test_support::kFixtureMainVideo);
    ASSERT_TRUE(fs::is_regular_file(video));

    const av::MediaInfo src_info = av::probe(video);
    ASSERT_TRUE(src_info.ok);
    ASSERT_EQ(src_info.width, kMosaicWidth);
    ASSERT_EQ(src_info.height, kMosaicHeight);
    const cv::Size src_size{src_info.width, src_info.height};

    const test_support::FileSnapshot video_snap(video);
    const test_support::ScopedTempDir sandbox("extract_combined");
    const fs::path out_dir = sandbox.child("output");

    const std::string in_arg = video.string();
    const std::string out_arg = out_dir.string();
    const int rc = test_support::run_tool_app<ExtractApp>(
        {"extract", "-i", in_arg, "-o", out_arg, "--image", "3", "--image-detect", "--mosaic",
         "3"});
    if (!FrameScorer::is_gpu_available()) {
        EXPECT_EQ(rc, 1);
        EXPECT_FALSE(fs::exists(out_dir / video.stem() / "detect"));
        EXPECT_TRUE(video_snap.is_unchanged());
        GTEST_SKIP() << "NVIDIA CUDA GPU (SM >= 8.0) unavailable; fail-fast exit=1 verified";
    }
    ASSERT_EQ(rc, 0);

    const fs::path stem_dir = out_dir / video.stem();
    EXPECT_EQ(test_support::list_all_entries(stem_dir).size(), kExpectedCombinedSubdirs);

    const auto image_frames =
        verify_equally_spaced_frames(stem_dir / "image", kCombinedImageCount, src_size);
    ASSERT_EQ(image_frames.size(), kCombinedImageCount);
    ASSERT_FALSE(image_frames.front().empty());
    ASSERT_FALSE(image_frames.back().empty());
    EXPECT_GT(cv::norm(image_frames.front(), image_frames.back(), cv::NORM_L2), 0.0);

    const fs::path detect_dir = stem_dir / "detect";
    const auto striking_files = collect_verified_striking_frames(detect_dir, src_size);
    EXPECT_FALSE(striking_files.empty());
    const std::string detect_hash =
        read_verified_dir_fingerprint_file(detect_dir / ".detect_hash", striking_files.size());
    EXPECT_FALSE(detect_hash.empty());

    const fs::path mosaics_dir = stem_dir / "mosaics";
    EXPECT_EQ(test_support::list_all_entries(mosaics_dir).size(), kExpectedMosaicEntries);
    const cv::Mat mosaic = decode_verified_mosaic(mosaics_dir / "mosaic.jpg");
    EXPECT_FALSE(mosaic.empty());
    const std::string mosaic_hash = read_non_empty_cache_file(mosaics_dir / ".mosaic_hash");
    EXPECT_FALSE(mosaic_hash.empty());

    expect_no_stray_temp_dirs(out_dir);
    EXPECT_TRUE(video_snap.is_unchanged());
}

TEST(ExtractAppTest, DetectAndMosaicCacheHitAndInvalidationLifecycle) {
    const fs::path video = test_support::require_fixture(test_support::kFixtureMainVideo);
    ASSERT_TRUE(fs::is_regular_file(video));

    const av::MediaInfo src_info = av::probe(video);
    ASSERT_TRUE(src_info.ok);
    ASSERT_EQ(src_info.width, kMosaicWidth);
    ASSERT_EQ(src_info.height, kMosaicHeight);
    const cv::Size src_size{src_info.width, src_info.height};

    const test_support::FileSnapshot video_snap(video);
    const test_support::ScopedTempDir sandbox("extract_cache_lifecycle");
    const fs::path out_dir = sandbox.child("output");
    const std::string in_arg = video.string();
    const std::string out_arg = out_dir.string();

    const fs::path stem_dir = out_dir / video.stem();
    const fs::path detect_dir = stem_dir / "detect";
    const fs::path mosaics_dir = stem_dir / "mosaics";
    const fs::path detect_hash_file = detect_dir / ".detect_hash";
    const fs::path mosaic_file = mosaics_dir / "mosaic.jpg";
    const fs::path mosaic_hash_file = mosaics_dir / ".mosaic_hash";

    // Cold detect + mosaic(N=2, P=1).
    const int cold_rc = test_support::run_tool_app<ExtractApp>(
        {"extract", "-i", in_arg, "-o", out_arg, "--image-detect", "--mosaic", "2"});
    if (!FrameScorer::is_gpu_available()) {
        EXPECT_EQ(cold_rc, 1);
        EXPECT_FALSE(has_any_files_recursively(out_dir));
        EXPECT_TRUE(video_snap.is_unchanged());
        GTEST_SKIP() << "NVIDIA CUDA GPU (SM >= 8.0) unavailable; fail-fast exit=1 verified";
    }
    ASSERT_EQ(cold_rc, 0);
    expect_no_stray_temp_dirs(out_dir);

    const auto initial_striking = collect_verified_striking_frames(detect_dir, src_size);
    ASSERT_GE(initial_striking.size(), kMinLifecycleStrikingFrames);
    const std::string detect_hash_1 =
        read_verified_dir_fingerprint_file(detect_hash_file, initial_striking.size());
    const std::string mosaic_hash_n2_p1 = read_non_empty_cache_file(mosaic_hash_file);
    const cv::Mat mosaic_n2_p1 = decode_verified_mosaic(mosaic_file);
    ASSERT_FALSE(mosaic_n2_p1.empty());

    std::vector<PinnedFile> pinned_striking;
    pinned_striking.reserve(initial_striking.size());
    for (const auto& path : initial_striking) {
        const auto mtime = test_support::pin_mtime_in_past(path, kPinnedMtimeAge);
        pinned_striking.push_back(PinnedFile{path, mtime, test_support::FileSnapshot(path)});
    }
    const auto pinned_mosaic_mtime = test_support::pin_mtime_in_past(mosaic_file, kPinnedMtimeAge);
    const auto mosaic_digest_1 = test_support::digest_file(mosaic_file);

    // Repeat identical invocation hits both detect and mosaic caches without rewrites.
    ASSERT_EQ(test_support::run_tool_app<ExtractApp>(
                  {"extract", "-i", in_arg, "-o", out_arg, "--image-detect", "--mosaic", "2"}),
              0);
    EXPECT_EQ(test_support::list_regular_files(detect_dir, ".jpg", "striking_"), initial_striking);
    verify_pinned_files_untouched(pinned_striking, "full cache hit");
    ASSERT_TRUE(fs::is_regular_file(mosaic_file));
    EXPECT_EQ(fs::last_write_time(mosaic_file), pinned_mosaic_mtime);
    EXPECT_EQ(test_support::digest_file(mosaic_file), mosaic_digest_1);
    EXPECT_EQ(read_verified_dir_fingerprint_file(detect_hash_file, initial_striking.size()),
              detect_hash_1);
    EXPECT_EQ(read_non_empty_cache_file(mosaic_hash_file), mosaic_hash_n2_p1);

    // Deleting mosaic.jpg regenerates mosaic only while detect frames remain cached.
    ASSERT_TRUE(fs::remove(mosaic_file));
    ASSERT_EQ(test_support::run_tool_app<ExtractApp>(
                  {"extract", "-i", in_arg, "-o", out_arg, "--image-detect", "--mosaic", "2"}),
              0);
    ASSERT_FALSE(decode_verified_mosaic(mosaic_file).empty());
    verify_pinned_files_untouched(pinned_striking, "mosaic-only regeneration after deletion");

    // Changing mosaic count (N=2 -> N=3) invalidates mosaic cache only.
    const auto pinned_before_n3 = test_support::pin_mtime_in_past(mosaic_file, kPinnedMtimeAge);
    ASSERT_EQ(test_support::run_tool_app<ExtractApp>(
                  {"extract", "-i", in_arg, "-o", out_arg, "--image-detect", "--mosaic", "3"}),
              0);
    const std::string mosaic_hash_n3_p1 = read_non_empty_cache_file(mosaic_hash_file);
    EXPECT_NE(mosaic_hash_n3_p1, mosaic_hash_n2_p1);
    ASSERT_TRUE(fs::is_regular_file(mosaic_file));
    EXPECT_NE(fs::last_write_time(mosaic_file), pinned_before_n3);
    const cv::Mat mosaic_n3_p1 = decode_verified_mosaic(mosaic_file);
    ASSERT_FALSE(mosaic_n3_p1.empty());
    EXPECT_GT(cv::norm(mosaic_n2_p1, mosaic_n3_p1, cv::NORM_L2), 0.0);
    verify_pinned_files_untouched(pinned_striking, "mosaic invalidation on count change");

    // Changing start position (P=1 -> P=2) invalidates mosaic cache only.
    const auto pinned_before_p2 = test_support::pin_mtime_in_past(mosaic_file, kPinnedMtimeAge);
    ASSERT_EQ(test_support::run_tool_app<ExtractApp>(
                  {"extract", "-i", in_arg, "-o", out_arg, "--image-detect", "--mosaic", "2", "2"}),
              0);
    const std::string mosaic_hash_n2_p2 = read_non_empty_cache_file(mosaic_hash_file);
    EXPECT_NE(mosaic_hash_n2_p2, mosaic_hash_n3_p1);
    EXPECT_NE(mosaic_hash_n2_p2, mosaic_hash_n2_p1);
    ASSERT_TRUE(fs::is_regular_file(mosaic_file));
    EXPECT_NE(fs::last_write_time(mosaic_file), pinned_before_p2);
    const cv::Mat mosaic_n2_p2 = decode_verified_mosaic(mosaic_file);
    ASSERT_FALSE(mosaic_n2_p2.empty());
    EXPECT_GT(cv::norm(mosaic_n2_p1, mosaic_n2_p2, cv::NORM_L2), 0.0);
    verify_pinned_files_untouched(pinned_striking, "mosaic invalidation on start position change");

    // Deleting one striking frame invalidates detect cache and restores the full set.
    const fs::path deleted_frame = pinned_striking.front().path;
    const auto deleted_pinned_mtime = pinned_striking.front().pinned_mtime;
    ASSERT_TRUE(fs::remove(deleted_frame));
    ASSERT_EQ(test_support::run_tool_app<ExtractApp>(
                  {"extract", "-i", in_arg, "-o", out_arg, "--image-detect"}),
              0);

    const auto restored_striking = test_support::list_regular_files(detect_dir, ".jpg", "striking_");
    EXPECT_EQ(restored_striking.size(), initial_striking.size());
    ASSERT_TRUE(fs::is_regular_file(deleted_frame));
    EXPECT_NE(fs::last_write_time(deleted_frame), deleted_pinned_mtime);
    EXPECT_FALSE(decode_verified_jpeg(deleted_frame, src_size).empty());
    EXPECT_EQ(
        test_support::list_all_entries(detect_dir).size(),
        restored_striking.size() + kDetectHashFileCount);
    const std::string detect_hash_2 =
        read_verified_dir_fingerprint_file(detect_hash_file, restored_striking.size());
    EXPECT_FALSE(detect_hash_2.empty());

    expect_no_stray_temp_dirs(out_dir);
    EXPECT_TRUE(video_snap.is_unchanged());
}

TEST(ExtractAppTest, SameInputOutputDirPreservesSourceVideo) {
    const fs::path clip_src = test_support::require_fixture(test_support::kFixtureUniformClip1);
    ASSERT_TRUE(fs::is_regular_file(clip_src));

    const test_support::ScopedTempDir sandbox("extract_same_dir");
    const fs::path video_copy = sandbox.copy_in(clip_src, "same_dir_clip.mp4");

    const av::MediaInfo src_info = av::probe(video_copy);
    ASSERT_TRUE(src_info.ok);
    ASSERT_GT(src_info.width, 0);
    ASSERT_GT(src_info.height, 0);

    const test_support::FileSnapshot snap(video_copy);
    const std::string dir_arg = sandbox.path().string();
    const int rc = test_support::run_tool_app<ExtractApp>(
        {"extract", "-i", dir_arg, "-o", dir_arg, "--image", "3"});
    ASSERT_EQ(rc, 0);

    EXPECT_TRUE(snap.is_unchanged());
    EXPECT_EQ(test_support::list_all_entries(sandbox.path()).size(), kSameDirExpectedEntries);

    const fs::path stem_dir = sandbox.path() / video_copy.stem();
    EXPECT_EQ(test_support::list_all_entries(stem_dir).size(), kExpectedSingleSubdir);
    const auto frames = verify_equally_spaced_frames(
        stem_dir / "image", kSameDirImageCount, cv::Size{src_info.width, src_info.height});
    EXPECT_EQ(frames.size(), kSameDirImageCount);
}

TEST(ExtractAppTest, ExtractTextModeProducesOnlyValidCropsAndPreservesInput) {
    const fs::path video = test_support::require_fixture(test_support::kFixtureMainVideo);
    ASSERT_TRUE(fs::is_regular_file(video));

    const av::MediaInfo src_info = av::probe(video);
    ASSERT_TRUE(src_info.ok);
    ASSERT_GT(src_info.width, 0);
    ASSERT_GT(src_info.height, 0);

    const test_support::FileSnapshot video_snap(video);
    const test_support::ScopedTempDir sandbox("extract_text");
    const fs::path out_dir = sandbox.child("output");

    const std::string in_arg = video.string();
    const std::string out_arg = out_dir.string();
    const int rc = test_support::run_tool_app<ExtractApp>(
        {"extract", "-i", in_arg, "-o", out_arg, "--extract-text"});
    ASSERT_EQ(rc, 0);

    const fs::path stem_dir = out_dir / video.stem();
    EXPECT_EQ(test_support::list_all_entries(stem_dir).size(), kExpectedSingleSubdir);

    const fs::path text_dir = stem_dir / "text";
    ASSERT_TRUE(fs::is_directory(text_dir));

    const auto all_entries = test_support::list_all_entries(text_dir);
    const auto jpg_crops = test_support::list_regular_files(text_dir, ".jpg", "text_");
    EXPECT_EQ(all_entries.size(), jpg_crops.size())
        << "Stray non-crop files found in text output dir: "
        << test_support::path_to_utf8(text_dir);
    ASSERT_GE(jpg_crops.size(), 1u)
        << "Expected at least one detected text crop from real capture in: "
        << test_support::path_to_utf8(text_dir);

    for (const auto& crop_path : jpg_crops) {
        const std::string display = test_support::path_to_utf8(crop_path);
        const cv::Mat crop = decode_verified_jpeg(crop_path);
        ASSERT_FALSE(crop.empty()) << "Failed to decode text crop: " << display;
        EXPECT_LE(crop.cols, src_info.width);
        EXPECT_LE(crop.rows, src_info.height);
        EXPECT_GT(max_channel_stddev(crop), 0.0)
            << "Text crop has zero pixel contrast: " << display;
    }

    expect_no_stray_temp_dirs(out_dir);
    EXPECT_TRUE(video_snap.is_unchanged());
}

TEST(ExtractAppTest, RejectsInvalidCliOptionsWithoutLeakingOutputs) {
    const fs::path clip = test_support::require_fixture(test_support::kFixtureUniformClip1);
    ASSERT_TRUE(fs::is_regular_file(clip));

    const test_support::FileSnapshot clip_snap(clip);
    const test_support::ScopedTempDir sandbox("extract_invalid_cli");
    const fs::path missing_path = sandbox.child("does_not_exist_input");
    const fs::path missing_model = sandbox.child("missing_model.ffms");
    const fs::path corrupt_short_model = sandbox.write_text("corrupt_short.ffms", "bad_ffms");
    std::vector<std::byte> corrupt_header_bytes(128, std::byte{0});
    corrupt_header_bytes[0] = std::byte{'F'};
    corrupt_header_bytes[1] = std::byte{'F'};
    corrupt_header_bytes[2] = std::byte{'M'};
    corrupt_header_bytes[3] = std::byte{'X'};
    const fs::path corrupt_v2_model =
        sandbox.write_bytes("corrupt_header_v2.ffms", corrupt_header_bytes);
    const fs::path valid_custom_model =
        sandbox.write_bytes("valid_custom_v2.ffms", build_custom_cli_ffms_v2_bundle());

    const std::string missing_model_s = test_support::path_to_utf8(missing_model);
    const std::string corrupt_short_s = test_support::path_to_utf8(corrupt_short_model);
    const std::string corrupt_v2_s = test_support::path_to_utf8(corrupt_v2_model);
    const std::string valid_model_s = test_support::path_to_utf8(valid_custom_model);

    struct DynamicInvalidCliCase {
        std::string_view label;
        bool use_missing_input = false;
        std::vector<std::string> extra_args;
    };
    const std::vector<DynamicInvalidCliCase> invalid_cases{
        {"missing_mode_flags", false, {}},
        {"nonexistent_input", true, {"--image", "2"}},
        {"zero_image_count", false, {"--image", "0"}},
        {"mosaic_without_detect", false, {"--image", "2", "--mosaic", "2"}},
        {"mosaic_zero_count", false, {"--image-detect", "--mosaic", "0"}},
        {"mosaic_zero_start", false, {"--image-detect", "--mosaic", "2", "0"}},
        {"mosaic_negative_start", false, {"--image-detect", "--mosaic", "2", "-1"}},
        {"empty_prompt", false, {"--prompt", ""}},
        {"whitespace_only_prompt", false, {"--prompt", "   \t\r\n  "}},
        {"empty_negative_prompt", false, {"--negative-prompt", ""}},
        {"whitespace_only_negative_prompt", false, {"--negative-prompt", "  \t  "}},
        {"model_without_detect_bare", false, {"--model", valid_model_s}},
        {"model_without_detect_image_only", false, {"--image", "2", "--model", valid_model_s}},
        {"model_missing_file_with_detect", false, {"--image-detect", "--model", missing_model_s}},
        {"model_missing_file_with_prompt",
         false,
         {"--prompt", "dramatic action", "--model", missing_model_s}},
        {"model_corrupt_short_with_detect",
         false,
         {"--image-detect", "--model", corrupt_short_s}},
        {"model_corrupt_header_with_prompt",
         false,
         {"--prompt", "dramatic action", "--model", corrupt_v2_s}},
        {"neural_model_without_extract_text_bare",
         false,
         {"--neural-model", missing_model_s}},
        {"neural_model_without_extract_text_image_only",
         false,
         {"--image", "2", "--neural-model", missing_model_s}},
        {"neural_model_empty_with_extract_text",
         false,
         {"--extract-text", "--neural-model", ""}},
        {"neural_model_whitespace_with_extract_text",
         false,
         {"--extract-text", "--neural-model", "   \t  "}},
        {"neural_model_missing_with_extract_text",
         false,
         {"--extract-text", "--neural-model", missing_model_s}},
        {"neural_model_corrupt_with_extract_text",
         false,
         {"--extract-text", "--neural-model", corrupt_short_s}},
    };

    for (const auto& tc : invalid_cases) {
        SCOPED_TRACE(std::string(tc.label));
        const fs::path case_out = sandbox.child(tc.label);
        std::vector<std::string> args{
            "extract",
            "-i",
            test_support::path_to_utf8(tc.use_missing_input ? missing_path : clip),
            "-o",
            test_support::path_to_utf8(case_out),
        };
        args.insert(args.end(), tc.extra_args.begin(), tc.extra_args.end());

        const int rc = test_support::run_tool_app<ExtractApp>(args);
        EXPECT_EQ(rc, 1);
        EXPECT_FALSE(has_any_files_recursively(case_out))
            << "Invalid CLI case leaked output files into: "
            << test_support::path_to_utf8(case_out);
    }

    if (FrameScorer::is_gpu_available()) {
        // Pre-existing valid detect outputs must remain untouched on mid-invocation bad --model.
        const fs::path rollback_out = sandbox.child("rollback_preserve");
        const std::string clip_s = test_support::path_to_utf8(clip);
        const std::string rollback_s = test_support::path_to_utf8(rollback_out);
        ASSERT_EQ(test_support::run_tool_app<ExtractApp>(
                      {"extract", "-i", clip_s, "-o", rollback_s, "--image-detect"}),
                  0);
        const fs::path detect_dir = rollback_out / clip.stem() / "detect";
        const auto existing_files = test_support::list_all_entries(detect_dir);
        ASSERT_GE(existing_files.size(), 2u);
        std::vector<PinnedFile> pinned_existing;
        pinned_existing.reserve(existing_files.size());
        for (const auto& f : existing_files) {
            const auto mtime = test_support::pin_mtime_in_past(f, kPinnedMtimeAge);
            pinned_existing.push_back(PinnedFile{f, mtime, test_support::FileSnapshot(f)});
        }

        EXPECT_EQ(test_support::run_tool_app<ExtractApp>(
                      {"extract", "-i", clip_s, "-o", rollback_s, "--image-detect", "--model",
                       corrupt_v2_s}),
                  1);
        verify_pinned_files_untouched(pinned_existing, "corrupt --model non-clobbering rollback");
        expect_no_stray_temp_dirs(rollback_out);
    }

    const fs::path overflow_out = sandbox.child("mosaic_overflow");
    const std::string clip_arg = test_support::path_to_utf8(clip);
    const std::string overflow_arg = test_support::path_to_utf8(overflow_out);
    const fs::path mosaics_dir = overflow_out / clip.stem() / "mosaics";

    EXPECT_EQ(test_support::run_tool_app<ExtractApp>(
                  {"extract", "-i", clip_arg, "-o", overflow_arg, "--image-detect", "--mosaic",
                   "500"}),
              1);
    EXPECT_FALSE(fs::exists(mosaics_dir / "mosaic.jpg"));
    EXPECT_FALSE(fs::exists(mosaics_dir / ".mosaic_hash"));

    EXPECT_EQ(test_support::run_tool_app<ExtractApp>(
                  {"extract", "-i", clip_arg, "-o", overflow_arg, "--image-detect", "--mosaic",
                   "2", "9999"}),
              1);
    EXPECT_FALSE(fs::exists(mosaics_dir / "mosaic.jpg"));
    EXPECT_FALSE(fs::exists(mosaics_dir / ".mosaic_hash"));

    expect_no_stray_temp_dirs(overflow_out);
    EXPECT_TRUE(clip_snap.is_unchanged());
}

TEST(ExtractAppTest, UnicodeNonAsciiPathsExtractImageDetectAndMosaic) {
    const fs::path video = test_support::require_fixture(test_support::kFixtureMainVideo);
    ASSERT_TRUE(fs::is_regular_file(video));

    const test_support::ScopedTempDir sandbox("extract_unicode");
    const fs::path video_copy = sandbox.copy_in(video, kUnicodeVideoRel);
    const fs::path out_dir = sandbox.child(kUnicodeOutDir);

    const av::MediaInfo src_info = av::probe(video_copy);
    ASSERT_TRUE(src_info.ok);
    ASSERT_EQ(src_info.width, kMosaicWidth);
    ASSERT_EQ(src_info.height, kMosaicHeight);
    const cv::Size src_size{src_info.width, src_info.height};

    const test_support::FileSnapshot video_snap(video_copy);
    const std::string in_arg = test_support::path_to_utf8(video_copy);
    const std::string out_arg = test_support::path_to_utf8(out_dir);
    const int rc = test_support::run_tool_app<ExtractApp>(
        {"extract", "-i", in_arg, "-o", out_arg, "--image", "3", "--image-detect", "--mosaic",
         "2"});
    if (!FrameScorer::is_gpu_available()) {
        EXPECT_EQ(rc, 1);
        EXPECT_FALSE(fs::exists(out_dir / video_copy.stem() / "detect"));
        EXPECT_TRUE(video_snap.is_unchanged());
        GTEST_SKIP() << "NVIDIA CUDA GPU (SM >= 8.0) unavailable; fail-fast exit=1 verified";
    }
    ASSERT_EQ(rc, 0);

    expect_no_stray_temp_dirs(out_dir);
    EXPECT_EQ(test_support::list_all_entries(out_dir).size(), kExpectedSingleSubdir);

    const fs::path stem_dir = out_dir / video_copy.stem();
    EXPECT_EQ(test_support::path_to_utf8(video_copy.stem()),
              test_support::u8_to_utf8(kUnicodeVideoStem));
    EXPECT_EQ(test_support::list_all_entries(stem_dir).size(), kExpectedCombinedSubdirs);

    const auto image_frames =
        verify_equally_spaced_frames(stem_dir / "image", kCombinedImageCount, src_size);
    ASSERT_EQ(image_frames.size(), kCombinedImageCount);
    ASSERT_FALSE(image_frames.front().empty());
    ASSERT_FALSE(image_frames.back().empty());
    EXPECT_GT(cv::norm(image_frames.front(), image_frames.back(), cv::NORM_L2), 0.0);

    const fs::path detect_dir = stem_dir / "detect";
    const auto striking_files = collect_verified_striking_frames(detect_dir, src_size);
    EXPECT_FALSE(striking_files.empty());
    const std::string detect_hash =
        read_verified_dir_fingerprint_file(detect_dir / ".detect_hash", striking_files.size());
    EXPECT_FALSE(detect_hash.empty());

    const fs::path mosaics_dir = stem_dir / "mosaics";
    EXPECT_EQ(test_support::list_all_entries(mosaics_dir).size(), kExpectedMosaicEntries);
    const cv::Mat mosaic = decode_verified_mosaic(mosaics_dir / "mosaic.jpg");
    EXPECT_FALSE(mosaic.empty());
    const std::string mosaic_hash = read_non_empty_cache_file(mosaics_dir / ".mosaic_hash");
    EXPECT_FALSE(mosaic_hash.empty());

    EXPECT_TRUE(video_snap.is_unchanged());
    EXPECT_EQ(test_support::list_all_entries(video_copy.parent_path()).size(),
              kExpectedSingleSubdir);
}

TEST(ExtractAppTest, IndependentColdRunsProduceConsistentDetectAndMosaicOutputs) {
    const fs::path video = test_support::require_fixture(test_support::kFixtureMainVideo);
    ASSERT_TRUE(fs::is_regular_file(video));

    const av::MediaInfo src_info = av::probe(video);
    ASSERT_TRUE(src_info.ok);
    ASSERT_EQ(src_info.width, kMosaicWidth);
    ASSERT_EQ(src_info.height, kMosaicHeight);
    const cv::Size src_size{src_info.width, src_info.height};

    const test_support::FileSnapshot video_snap(video);
    const test_support::ScopedTempDir sandbox("extract_determinism");
    const fs::path out_dir_a = sandbox.child("run_a");
    const fs::path out_dir_b = sandbox.child("run_b");

    const std::string in_arg = test_support::path_to_utf8(video);
    const std::string out_arg_a = test_support::path_to_utf8(out_dir_a);
    const std::string out_arg_b = test_support::path_to_utf8(out_dir_b);

    const int rc_a = test_support::run_tool_app<ExtractApp>(
        {"extract", "-i", in_arg, "-o", out_arg_a, "--image", "3", "--image-detect", "--mosaic",
         "2"});
    if (!FrameScorer::is_gpu_available()) {
        EXPECT_EQ(rc_a, 1);
        EXPECT_TRUE(video_snap.is_unchanged());
        GTEST_SKIP() << "NVIDIA CUDA GPU (SM >= 8.0) unavailable; fail-fast exit=1 verified";
    }
    ASSERT_EQ(rc_a, 0);
    ASSERT_EQ(test_support::run_tool_app<ExtractApp>(
                  {"extract", "-i", in_arg, "-o", out_arg_b, "--image", "3", "--image-detect",
                   "--mosaic", "2"}),
              0);

    expect_no_stray_temp_dirs(out_dir_a);
    expect_no_stray_temp_dirs(out_dir_b);

    const fs::path stem_a = out_dir_a / video.stem();
    const fs::path stem_b = out_dir_b / video.stem();
    EXPECT_EQ(test_support::list_all_entries(stem_a).size(), kExpectedCombinedSubdirs);
    EXPECT_EQ(test_support::list_all_entries(stem_b).size(), kExpectedCombinedSubdirs);

    const auto images_a =
        verify_equally_spaced_frames(stem_a / "image", kCombinedImageCount, src_size);
    const auto images_b =
        verify_equally_spaced_frames(stem_b / "image", kCombinedImageCount, src_size);
    ASSERT_EQ(images_a.size(), images_b.size());

    const auto striking_a = collect_verified_striking_frames(stem_a / "detect", src_size);
    const auto striking_b = collect_verified_striking_frames(stem_b / "detect", src_size);
    ASSERT_EQ(striking_a.size(), striking_b.size())
        << "Independent cold runs produced different striking frame counts";

    EXPECT_FALSE(read_verified_dir_fingerprint_file(
                     stem_a / "detect" / ".detect_hash", striking_a.size())
                     .empty());
    EXPECT_FALSE(read_verified_dir_fingerprint_file(
                     stem_b / "detect" / ".detect_hash", striking_b.size())
                     .empty());

    EXPECT_EQ(test_support::list_all_entries(stem_a / "mosaics").size(), kExpectedMosaicEntries);
    EXPECT_EQ(test_support::list_all_entries(stem_b / "mosaics").size(), kExpectedMosaicEntries);
    const cv::Mat mosaic_a = decode_verified_mosaic(stem_a / "mosaics" / "mosaic.jpg");
    const cv::Mat mosaic_b = decode_verified_mosaic(stem_b / "mosaics" / "mosaic.jpg");
    ASSERT_FALSE(mosaic_a.empty());
    ASSERT_FALSE(mosaic_b.empty());
    EXPECT_EQ(mosaic_a.size(), mosaic_b.size());
    EXPECT_FALSE(read_non_empty_cache_file(stem_a / "mosaics" / ".mosaic_hash").empty());
    EXPECT_FALSE(read_non_empty_cache_file(stem_b / "mosaics" / ".mosaic_hash").empty());

    EXPECT_TRUE(video_snap.is_unchanged());
}

TEST(ExtractAppTest, PromptNegativePromptAndCustomModelDriveDetectAndMosaicParity) {
    const fs::path video = test_support::require_fixture(test_support::kFixtureMainVideo);
    const fs::path short_clip = test_support::require_fixture(test_support::kFixtureUniformClip1);
    ASSERT_TRUE(fs::is_regular_file(video));
    ASSERT_TRUE(fs::is_regular_file(short_clip));

    const av::MediaInfo src_info = av::probe(video);
    const av::MediaInfo short_info = av::probe(short_clip);
    ASSERT_TRUE(src_info.ok);
    ASSERT_TRUE(short_info.ok);
    ASSERT_EQ(src_info.width, kMosaicWidth);
    ASSERT_EQ(src_info.height, kMosaicHeight);
    const cv::Size src_size{src_info.width, src_info.height};
    const cv::Size short_size{short_info.width, short_info.height};

    const test_support::FileSnapshot video_snap(video);
    const test_support::FileSnapshot short_snap(short_clip);
    const test_support::ScopedTempDir sandbox("extract_prompt_modes");
    const std::string in_arg = test_support::path_to_utf8(video);

    // 1. --prompt standalone implies --image-detect and writes __config__:<64hex> + N lines.
    const fs::path out_pos = sandbox.child("pos_only");
    const int rc_pos = test_support::run_tool_app<ExtractApp>(
        {"extract", "-i", in_arg, "-o", test_support::path_to_utf8(out_pos), "--prompt",
         "vibrant dramatic action scene"});
    if (!FrameScorer::is_gpu_available()) {
        EXPECT_EQ(rc_pos, 1);
        EXPECT_FALSE(has_any_files_recursively(out_pos));
        EXPECT_TRUE(video_snap.is_unchanged());
        GTEST_SKIP() << "NVIDIA CUDA GPU (SM >= 8.0) unavailable; fail-fast exit=1 verified";
    }
    ASSERT_EQ(rc_pos, 0);
    expect_no_stray_temp_dirs(out_pos);

    const fs::path pos_detect = out_pos / video.stem() / "detect";
    const auto pos_striking = collect_verified_striking_frames(pos_detect, src_size);
    std::string cfg_hex_pos;
    EXPECT_FALSE(
        read_verified_configured_detect_hash(pos_detect, pos_striking.size(), cfg_hex_pos).empty());
    EXPECT_EQ(cfg_hex_pos.size(), kSha256HexLength);

    // 2. --negative-prompt standalone implies --image-detect with a distinct __config__ hash.
    const fs::path out_neg = sandbox.child("neg_only");
    ASSERT_EQ(test_support::run_tool_app<ExtractApp>(
                  {"extract", "-i", in_arg, "-o", test_support::path_to_utf8(out_neg),
                   "--negative-prompt", "pause menu inventory blurry fade"}),
              0);
    expect_no_stray_temp_dirs(out_neg);

    const fs::path neg_detect = out_neg / video.stem() / "detect";
    const auto neg_striking = collect_verified_striking_frames(neg_detect, src_size);
    std::string cfg_hex_neg;
    EXPECT_FALSE(
        read_verified_configured_detect_hash(neg_detect, neg_striking.size(), cfg_hex_neg).empty());
    EXPECT_NE(cfg_hex_neg, cfg_hex_pos);

    // 3. --prompt + --negative-prompt + --mosaic 2 1 downstream consumer parity (1920x1080 JPEG).
    const fs::path out_both = sandbox.child("pos_neg_mosaic");
    ASSERT_EQ(test_support::run_tool_app<ExtractApp>(
                  {"extract", "-i", in_arg, "-o", test_support::path_to_utf8(out_both), "--prompt",
                   "vibrant dramatic action scene", "--negative-prompt",
                   "pause menu inventory blurry fade", "--mosaic", "2", "1"}),
              0);
    expect_no_stray_temp_dirs(out_both);

    const fs::path both_stem = out_both / video.stem();
    const fs::path both_detect = both_stem / "detect";
    const auto both_striking = collect_verified_striking_frames(both_detect, src_size);
    ASSERT_GE(both_striking.size(), 2u);
    std::string cfg_hex_both;
    EXPECT_FALSE(read_verified_configured_detect_hash(
                     both_detect, both_striking.size(), cfg_hex_both)
                     .empty());
    EXPECT_NE(cfg_hex_both, cfg_hex_pos);
    EXPECT_NE(cfg_hex_both, cfg_hex_neg);

    const fs::path both_mosaics = both_stem / "mosaics";
    EXPECT_EQ(test_support::list_all_entries(both_mosaics).size(), kExpectedMosaicEntries);
    const cv::Mat mosaic = decode_verified_mosaic(both_mosaics / "mosaic.jpg");
    EXPECT_FALSE(mosaic.empty());
    EXPECT_FALSE(read_non_empty_cache_file(both_mosaics / ".mosaic_hash").empty());

    // 4. --model <valid_ffms_v2> overrides embedded model and updates __config__:<64hex>.
    const fs::path custom_model =
        sandbox.write_bytes("custom_override.ffms", build_custom_cli_ffms_v2_bundle());
    const fs::path out_default_short = sandbox.child("short_default_prompt");
    const fs::path out_custom_short = sandbox.child("short_custom_model");
    const std::string short_in_s = test_support::path_to_utf8(short_clip);

    ASSERT_EQ(test_support::run_tool_app<ExtractApp>(
                  {"extract", "-i", short_in_s, "-o",
                   test_support::path_to_utf8(out_default_short), "--prompt", "boss"}),
              0);
    ASSERT_EQ(test_support::run_tool_app<ExtractApp>(
                  {"extract", "-i", short_in_s, "-o",
                   test_support::path_to_utf8(out_custom_short), "--prompt", "boss", "--model",
                   test_support::path_to_utf8(custom_model)}),
              0);

    const fs::path def_short_detect = out_default_short / short_clip.stem() / "detect";
    const fs::path cus_short_detect = out_custom_short / short_clip.stem() / "detect";
    const auto def_short_striking =
        collect_verified_striking_frames(def_short_detect, short_size);
    const auto cus_short_striking =
        collect_verified_striking_frames(cus_short_detect, short_size);
    std::string cfg_def_short;
    std::string cfg_cus_short;
    EXPECT_FALSE(read_verified_configured_detect_hash(
                     def_short_detect, def_short_striking.size(), cfg_def_short)
                     .empty());
    EXPECT_FALSE(read_verified_configured_detect_hash(
                     cus_short_detect, cus_short_striking.size(), cfg_cus_short)
                     .empty());
    EXPECT_NE(cfg_cus_short, cfg_def_short);

    EXPECT_TRUE(video_snap.is_unchanged());
    EXPECT_TRUE(short_snap.is_unchanged());
}

TEST(ExtractAppTest, SparseNonMonotonicDetectHashInvalidationAndReplayLifecycle) {
    const fs::path video = test_support::require_fixture(test_support::kFixtureMainVideo);
    ASSERT_TRUE(fs::is_regular_file(video));

    const av::MediaInfo src_info = av::probe(video);
    ASSERT_TRUE(src_info.ok);
    ASSERT_EQ(src_info.width, kMosaicWidth);
    ASSERT_EQ(src_info.height, kMosaicHeight);
    const cv::Size src_size{src_info.width, src_info.height};

    const test_support::FileSnapshot video_snap(video);
    const test_support::ScopedTempDir sandbox("extract_sparse_detect_cache");
    const fs::path out_dir = sandbox.child("output");
    const std::string in_arg = test_support::path_to_utf8(video);
    const std::string out_arg = test_support::path_to_utf8(out_dir);

    const fs::path stem_dir = out_dir / video.stem();
    const fs::path detect_dir = stem_dir / "detect";
    const fs::path detect_hash_file = detect_dir / ".detect_hash";
    const fs::path mosaic_file = stem_dir / "mosaics" / "mosaic.jpg";

    const auto pin_all = [&](std::span<const fs::path> frames) {
        std::vector<PinnedFile> pinned;
        pinned.reserve(frames.size() + 1u);
        for (const auto& f : frames) {
            const auto mtime = test_support::pin_mtime_in_past(f, kPinnedMtimeAge);
            pinned.push_back(PinnedFile{f, mtime, test_support::FileSnapshot(f)});
        }
        const auto m_mtime = test_support::pin_mtime_in_past(mosaic_file, kPinnedMtimeAge);
        pinned.push_back(PinnedFile{mosaic_file, m_mtime, test_support::FileSnapshot(mosaic_file)});
        return pinned;
    };

    // Step 1: Miss (default --image-detect) -> N lines in .detect_hash (no __config__:).
    const int rc1 = test_support::run_tool_app<ExtractApp>(
        {"extract", "-i", in_arg, "-o", out_arg, "--image-detect", "--mosaic", "2"});
    if (!FrameScorer::is_gpu_available()) {
        EXPECT_EQ(rc1, 1);
        EXPECT_FALSE(has_any_files_recursively(out_dir));
        GTEST_SKIP() << "NVIDIA CUDA GPU (SM >= 8.0) unavailable; fail-fast exit=1 verified";
    }
    ASSERT_EQ(rc1, 0);
    const auto striking_def_1 = collect_verified_striking_frames(detect_dir, src_size);
    ASSERT_GE(striking_def_1.size(), 2u);
    ASSERT_FALSE(decode_verified_mosaic(mosaic_file).empty());
    const std::string hash_def_1 =
        read_verified_dir_fingerprint_file(detect_hash_file, striking_def_1.size());
    EXPECT_FALSE(hash_def_1.starts_with("__config__:"));

    // Step 2: Hit (default --image-detect) -> zero rewrites, pinned mtimes & digests preserved.
    const auto pinned_def = pin_all(striking_def_1);
    ASSERT_EQ(test_support::run_tool_app<ExtractApp>(
                  {"extract", "-i", in_arg, "-o", out_arg, "--image-detect", "--mosaic", "2"}),
              0);
    verify_pinned_files_untouched(pinned_def, "Step 2: Hit (default)");
    EXPECT_EQ(read_verified_dir_fingerprint_file(detect_hash_file, striking_def_1.size()),
              hash_def_1);

    // Step 3: Miss (--prompt A) -> invalidates default cache, writes N_A + 1 lines with __config__.
    const auto hash_mtime_before_a = test_support::pin_mtime_in_past(detect_hash_file, kPinnedMtimeAge);
    ASSERT_EQ(test_support::run_tool_app<ExtractApp>(
                  {"extract", "-i", in_arg, "-o", out_arg, "--prompt",
                   "bright colorful action hero", "--mosaic", "2"}),
              0);
    EXPECT_NE(fs::last_write_time(detect_hash_file), hash_mtime_before_a);
    const auto striking_a = collect_verified_striking_frames(detect_dir, src_size);
    ASSERT_GE(striking_a.size(), 2u);
    ASSERT_FALSE(decode_verified_mosaic(mosaic_file).empty());
    std::string cfg_hex_a;
    const std::string hash_a =
        read_verified_configured_detect_hash(detect_dir, striking_a.size(), cfg_hex_a);
    EXPECT_FALSE(hash_a.empty());
    EXPECT_NE(fs::last_write_time(striking_a.front()), pinned_def.front().pinned_mtime);

    // Step 4: Hit (--prompt A) -> zero rewrites, pinned mtimes & digests preserved.
    const auto pinned_a = pin_all(striking_a);
    ASSERT_EQ(test_support::run_tool_app<ExtractApp>(
                  {"extract", "-i", in_arg, "-o", out_arg, "--prompt",
                   "bright colorful action hero", "--mosaic", "2"}),
              0);
    verify_pinned_files_untouched(pinned_a, "Step 4: Hit (--prompt A)");
    std::string cfg_hex_a_hit;
    EXPECT_EQ(read_verified_configured_detect_hash(detect_dir, striking_a.size(), cfg_hex_a_hit),
              hash_a);
    EXPECT_EQ(cfg_hex_a_hit, cfg_hex_a);

    // Step 5: Miss (--prompt B) -> invalidates --prompt A cache, writes distinct __config__ hex_B.
    ASSERT_EQ(test_support::run_tool_app<ExtractApp>(
                  {"extract", "-i", in_arg, "-o", out_arg, "--prompt",
                   "dark moody night shadow", "--mosaic", "2"}),
              0);
    const auto striking_b = collect_verified_striking_frames(detect_dir, src_size);
    ASSERT_GE(striking_b.size(), 2u);
    ASSERT_FALSE(decode_verified_mosaic(mosaic_file).empty());
    std::string cfg_hex_b;
    const std::string hash_b =
        read_verified_configured_detect_hash(detect_dir, striking_b.size(), cfg_hex_b);
    EXPECT_FALSE(hash_b.empty());
    EXPECT_NE(cfg_hex_b, cfg_hex_a);
    EXPECT_NE(fs::last_write_time(striking_b.front()), pinned_a.front().pinned_mtime);

    // Step 6: Miss (return to default --image-detect) -> strips __config__ line back to N lines.
    const auto pinned_b = pin_all(striking_b);
    ASSERT_EQ(test_support::run_tool_app<ExtractApp>(
                  {"extract", "-i", in_arg, "-o", out_arg, "--image-detect", "--mosaic", "2"}),
              0);
    const auto striking_def_2 = collect_verified_striking_frames(detect_dir, src_size);
    EXPECT_EQ(striking_def_2.size(), striking_def_1.size());
    EXPECT_NE(fs::last_write_time(striking_def_2.front()), pinned_b.front().pinned_mtime);
    const std::string hash_def_2 =
        read_verified_dir_fingerprint_file(detect_hash_file, striking_def_2.size());
    EXPECT_FALSE(hash_def_2.starts_with("__config__:"));

    expect_no_stray_temp_dirs(out_dir);
    EXPECT_TRUE(video_snap.is_unchanged());
}

TEST(ExtractAppTest, NvdecScannerAv1HardwareDecodeAndKeyframeTimestampSnapping) {
    constexpr int kAv1Width = 256;
    constexpr int kAv1Height = 144;
    constexpr double kAv1Fps = 15.0;
    constexpr double kAv1TargetDurationSec = 3.2;
    constexpr double kSnapRadiusSec = 0.22;
    constexpr double kKeyframeQuantTolSec = 0.04;
    constexpr double kMinAscendingGapSec = 1.0e-3;
    constexpr double kMinNonBlackMean = 8.0;
    constexpr std::uint8_t kMinPeakLuma = 25u;

    const fs::path src_clip = test_support::require_fixture(test_support::kFixtureUniformClip1);
    ASSERT_TRUE(fs::is_regular_file(src_clip));
    ASSERT_TRUE(av::can_use_encoder("libsvtav1"))
        << "Required bundled libsvtav1 encoder unavailable";

    const test_support::FileSnapshot src_snap(src_clip);
    const test_support::ScopedTempDir sandbox("extract_nvdec_av1_snap");
    const fs::path av1_clip = sandbox.child("synthetic_gop15_av1.mp4");

    // Encode a smooth 3.2s (48 frames @ 15fps) 256x144 YUV420P AV1 .mp4 with keyint=15
    // so indexed keyframes fall at 0.0s (frame 0), 1.0s (frame 15), 2.0s (frame 30), 3.0s (frame 45).
    av::TranscodeRequest tx_req;
    tx_req.inputs = {src_clip};
    tx_req.output = av1_clip;
    tx_req.filter_description =
        "[in0v]setpts=1.6*PTS,fps=15/1,scale=256:144,format=yuv420p[outv]";
    tx_req.video_encoder = "libsvtav1";
    tx_req.video_options = {
        {"crf", "30"},
        {"preset", "8"},
        {"svtav1-params", "keyint=15"},
    };
    tx_req.audio_copy = false;
    NullProgressReporter progress;
    ASSERT_TRUE(av::transcode(tx_req, progress, kAv1TargetDurationSec));
    EXPECT_TRUE(src_snap.is_unchanged());

    const av::MediaInfo av1_info = av::probe(av1_clip);
    ASSERT_TRUE(av1_info.ok);
    EXPECT_EQ(av1_info.video_codec, "av1");
    EXPECT_EQ(av1_info.width, kAv1Width);
    EXPECT_EQ(av1_info.height, kAv1Height);
    EXPECT_NEAR(av1_info.duration_sec, kAv1TargetDurationSec, 0.35);

    extract::gpu::NvdecScanner scanner;
    const std::array<double, 4> unsnapped_probe{{0.18, 0.92, 1.88, 2.50}};
    if (!extract::gpu::is_gpu_available()) {
        EXPECT_FALSE(scanner.open(av1_clip));
        EXPECT_FALSE(scanner.is_open());
        EXPECT_FALSE(scanner.is_hwaccel_active());
        const auto passthrough = scanner.snap_coarse_timestamps(
            std::span<const double>{unsnapped_probe}, kSnapRadiusSec);
        EXPECT_EQ(passthrough,
                  std::vector<double>(unsnapped_probe.begin(), unsnapped_probe.end()));
        GTEST_SKIP() << "NVIDIA CUDA GPU (SM >= 8.0) unavailable; NvdecScanner fail-fast verified";
    }

    const auto* drv = extract::gpu::CudaDriver::instance();
    ASSERT_NE(drv, nullptr);
    const auto& dev_info = drv->device_info();
    const bool sm_supports_av1_nvdec =
        (dev_info.compute_major > 8) ||
        (dev_info.compute_major == 8 && dev_info.compute_minor >= 6);

    ASSERT_TRUE(scanner.open(av1_clip));
    EXPECT_TRUE(scanner.is_open());
    EXPECT_EQ(scanner.width(), kAv1Width);
    EXPECT_EQ(scanner.height(), kAv1Height);
    EXPECT_NEAR(scanner.nominal_fps(), kAv1Fps, 0.5);
    EXPECT_NEAR(scanner.duration_sec(), av1_info.duration_sec, 0.35);
    if (sm_supports_av1_nvdec) {
        EXPECT_TRUE(scanner.is_hwaccel_active())
            << "Expected zero-copy av1_nvdec hardware decoder on SM "
            << dev_info.compute_major << "." << dev_info.compute_minor << " (" << dev_info.name
            << "), not CPU libaom-av1";
    }

    // 1. snap_coarse_timestamps: empty span and radius <= 0.0 return desired timestamps unchanged.
    const std::span<const double> empty_ts{};
    EXPECT_TRUE(scanner.snap_coarse_timestamps(empty_ts, kSnapRadiusSec).empty());

    const std::vector<double> expected_unsnapped(unsnapped_probe.begin(), unsnapped_probe.end());
    EXPECT_EQ(scanner.snap_coarse_timestamps(std::span<const double>{unsnapped_probe}, 0.0),
              expected_unsnapped);
    EXPECT_EQ(scanner.snap_coarse_timestamps(std::span<const double>{unsnapped_probe}, -0.25),
              expected_unsnapped);

    // 2. snap_coarse_timestamps (radius = 0.22s against keyframes at 0.0s, 1.0s, 2.0s, 3.0s):
    //   0.12 -> snaps to 0.0s
    //   0.88 -> snaps to 1.0s
    //   1.09 -> also snaps to 1.0s and deduplicates
    //   1.50 -> outside [k - 0.22, k + 0.22] -> preserved at 1.50s
    //   2.14 -> snaps to 2.0s
    const std::array<double, 5> desired_coarse{{0.12, 0.88, 1.09, 1.50, 2.14}};
    const std::vector<double> snapped = scanner.snap_coarse_timestamps(
        std::span<const double>{desired_coarse}, kSnapRadiusSec);
    ASSERT_EQ(snapped.size(), 4u);
    for (std::size_t i = 0; i < snapped.size(); ++i) {
        SCOPED_TRACE(i);
        EXPECT_GE(snapped[i], 0.0);
        EXPECT_LT(snapped[i], scanner.duration_sec());
        if (i > 0u) {
            EXPECT_GT(snapped[i], snapped[i - 1u] + kMinAscendingGapSec);
        }
        const bool within_some_desired = std::ranges::any_of(
            desired_coarse, [&](double req_t) noexcept {
                return std::abs(snapped[i] - req_t) <= (kSnapRadiusSec + 1.0e-6);
            });
        EXPECT_TRUE(within_some_desired);
    }
    EXPECT_NEAR(snapped[0], 0.0, kKeyframeQuantTolSec);
    EXPECT_NEAR(snapped[1], 1.0, kKeyframeQuantTolSec);
    EXPECT_DOUBLE_EQ(snapped[2], 1.50);
    EXPECT_NEAR(snapped[3], 2.0, kKeyframeQuantTolSec);

    // 3. sample_timestamps_gpu: decodes valid non-black VRAM surfaces across all snapped timestamps.
    std::size_t gpu_callback_count = 0;
    const std::size_t gpu_decoded = scanner.sample_timestamps_gpu(
        std::span<const double>{snapped},
        [&](std::size_t sample_idx, const extract::gpu::GpuFrameView& view) {
            SCOPED_TRACE(sample_idx);
            ++gpu_callback_count;
            EXPECT_LT(sample_idx, snapped.size());
            EXPECT_TRUE(view.valid());
            EXPECT_EQ(view.width, kAv1Width);
            EXPECT_EQ(view.height, kAv1Height);
            EXPECT_GE(view.pitch_y, kAv1Width);
            if (!view.valid()) {
                return;
            }

            extract::gpu::CudaDriver::ScopedContext ctx(*drv);
            EXPECT_TRUE(ctx.ok());
            if (!ctx.ok()) {
                return;
            }
            const std::size_t copy_bytes =
                (static_cast<std::size_t>(view.height - 1) *
                 static_cast<std::size_t>(view.pitch_y)) +
                static_cast<std::size_t>(view.width);
            std::vector<std::uint8_t> host_plane(copy_bytes, 0u);
            const bool copied =
                drv->memcpy_dtoh(host_plane.data(), view.plane_y_or_packed, copy_bytes);
            const bool synced = drv->synchronize_stream();
            EXPECT_TRUE(copied);
            EXPECT_TRUE(synced);
            if (!copied || !synced) {
                return;
            }

            double sum_luma = 0.0;
            std::uint8_t max_luma = 0u;
            for (int r = 0; r < view.height; ++r) {
                const std::size_t row_off =
                    static_cast<std::size_t>(r) * static_cast<std::size_t>(view.pitch_y);
                for (int c = 0; c < view.width; ++c) {
                    const std::uint8_t px = host_plane[row_off + static_cast<std::size_t>(c)];
                    sum_luma += static_cast<double>(px);
                    max_luma = std::max(max_luma, px);
                }
            }
            const double mean_luma =
                sum_luma / static_cast<double>(view.width * view.height);
            EXPECT_GT(mean_luma, kMinNonBlackMean);
            EXPECT_GT(max_luma, kMinPeakLuma);
        });
    EXPECT_EQ(gpu_decoded, snapped.size());
    EXPECT_EQ(gpu_callback_count, snapped.size());

    // 4. Exercise scan_window_gpu [0.80, 2.20] before decode_bgr24_timestamps on the same open
    //    NvdecScanner so Stage 1 -> Stage 2 -> Stage 3 seek/PTS state transitions stay consistent.
    std::size_t window_count = 0;
    const std::size_t scanned = scanner.scan_window_gpu(
        0.80, 2.20, 32u, [&](const extract::gpu::GpuFrameView& view) {
            ++window_count;
            EXPECT_TRUE(view.valid());
            EXPECT_GE(view.timestamp_sec, 0.72);
            EXPECT_LE(view.timestamp_sec, 2.28);
        });
    EXPECT_GE(scanned, 15u);
    EXPECT_EQ(scanned, window_count);

    // 5. decode_bgr24_timestamps on the same open NvdecScanner returns valid non-black BGR24 frames
    //    at each requested timestamp (never repeating the stale scan_window_gpu end frame).
    std::size_t bgr_callback_count = 0;
    const std::size_t bgr_decoded = scanner.decode_bgr24_timestamps(
        std::span<const double>{snapped},
        [&](std::size_t sample_idx, av::FrameBuffer&& fb) {
            SCOPED_TRACE(sample_idx);
            ++bgr_callback_count;
            EXPECT_LT(sample_idx, snapped.size());
            EXPECT_FALSE(fb.empty());
            EXPECT_EQ(fb.width, kAv1Width);
            EXPECT_EQ(fb.height, kAv1Height);
            EXPECT_EQ(fb.stride, kAv1Width * 3);
            EXPECT_EQ(fb.bgr24.size(),
                      static_cast<std::size_t>(kAv1Width * kAv1Height * 3));
            if (sample_idx < snapped.size()) {
                EXPECT_NEAR(fb.timestamp_sec, snapped[sample_idx], 0.14);
            }
            if (fb.empty()) {
                return;
            }
            const cv::Mat bgr(fb.height, fb.width, CV_8UC3, fb.bgr24.data(),
                              static_cast<std::size_t>(fb.stride));
            const cv::Scalar mean_bgr = cv::mean(bgr);
            const double avg_intensity = (mean_bgr[0] + mean_bgr[1] + mean_bgr[2]) / 3.0;
            EXPECT_GT(avg_intensity, kMinNonBlackMean);
            EXPECT_GT(max_channel_stddev(bgr), kMinImageStdDev);
        });
    EXPECT_EQ(bgr_decoded, snapped.size());
    EXPECT_EQ(bgr_callback_count, snapped.size());

    scanner.close();
    EXPECT_FALSE(scanner.is_open());
}

TEST(ExtractAppTest, PromptModeTopRankedMosaicPaginationAndDetectHashInvariance) {
    const fs::path video = test_support::require_fixture(test_support::kFixtureMainVideo);
    ASSERT_TRUE(fs::is_regular_file(video));

    const av::MediaInfo src_info = av::probe(video);
    ASSERT_TRUE(src_info.ok);
    ASSERT_EQ(src_info.width, kMosaicWidth);
    ASSERT_EQ(src_info.height, kMosaicHeight);
    const cv::Size src_size{src_info.width, src_info.height};

    const test_support::FileSnapshot video_snap(video);
    const test_support::ScopedTempDir sandbox("extract_prompt_pagination");
    const fs::path out_dir = sandbox.child("output");
    const std::string in_arg = test_support::path_to_utf8(video);
    const std::string out_arg = test_support::path_to_utf8(out_dir);

    const int rc1 = test_support::run_tool_app<ExtractApp>(
        {"extract", "-i", in_arg, "-o", out_arg, "--prompt",
         "vibrant dramatic action scene", "--mosaic", "2", "1"});
    if (!FrameScorer::is_gpu_available()) {
        EXPECT_EQ(rc1, 1);
        EXPECT_FALSE(has_any_files_recursively(out_dir));
        EXPECT_TRUE(video_snap.is_unchanged());
        GTEST_SKIP() << "NVIDIA CUDA GPU (SM >= 8.0) unavailable; fail-fast exit=1 verified";
    }
    ASSERT_EQ(rc1, 0);

    const fs::path stem_dir = out_dir / video.stem();
    const fs::path detect_dir = stem_dir / "detect";
    const fs::path detect_hash_file = detect_dir / ".detect_hash";
    const fs::path mosaic_file = stem_dir / "mosaics" / "mosaic.jpg";
    const fs::path mosaic_hash_file = stem_dir / "mosaics" / ".mosaic_hash";

    const auto striking = collect_verified_striking_frames(detect_dir, src_size);
    ASSERT_GE(striking.size(), 3u);
    ASSERT_LE(striking.size(), 32u);

    std::string cfg_hex_v2;
    const std::string detect_hash_v2 =
        read_verified_configured_detect_hash(detect_dir, striking.size(), cfg_hex_v2);
    ASSERT_FALSE(detect_hash_v2.empty());

    // Verify TopRanked contiguous slicing: --mosaic 2 1 renders striking[0] | striking[1]
    // (NOT striking[0] | striking[N-1] as UniformSpread would when N >= 3).
    const cv::Mat mosaic_p1 = decode_verified_mosaic(mosaic_file);
    ASSERT_FALSE(mosaic_p1.empty());
    const cv::Mat frame_1 = cv::imread(striking[0].string());
    const cv::Mat frame_2 = cv::imread(striking[1].string());
    const cv::Mat frame_3 = cv::imread(striking[2].string());
    const cv::Mat frame_last = cv::imread(striking.back().string());
    ASSERT_FALSE(frame_1.empty());
    ASSERT_FALSE(frame_2.empty());
    ASSERT_FALSE(frame_3.empty());
    ASSERT_FALSE(frame_last.empty());

    cv::Mat expected_right_rank2;
    cv::Mat spread_right_last;
    cv::resize(frame_2, expected_right_rank2, cv::Size(kMosaicWidth / 2, kMosaicHeight));
    cv::resize(frame_last, spread_right_last, cv::Size(kMosaicWidth / 2, kMosaicHeight));
    const cv::Mat actual_right_p1 =
        mosaic_p1(cv::Rect(kMosaicWidth / 2, 0, kMosaicWidth / 2, kMosaicHeight));
    const double err_vs_rank2 =
        cv::norm(actual_right_p1, expected_right_rank2, cv::NORM_L1) /
        static_cast<double>(actual_right_p1.total() * 3u);
    EXPECT_LT(err_vs_rank2, 6.0)
        << "Prompt-mode --mosaic 2 1 right half must match rank #2 (striking_0002.jpg)";
    if (cv::norm(expected_right_rank2, spread_right_last, cv::NORM_L1) > 50'000.0) {
        const double err_vs_last =
            cv::norm(actual_right_p1, spread_right_last, cv::NORM_L1) /
            static_cast<double>(actual_right_p1.total() * 3u);
        EXPECT_LT(err_vs_rank2, err_vs_last);
    }

    // Changing --mosaic to page "2 2" must HIT .detect_hash (zero rewrites in detect/)
    // while regenerating mosaics/mosaic.jpg from striking[1] | striking[2].
    std::vector<PinnedFile> pinned_detect;
    pinned_detect.reserve(striking.size() + 1u);
    for (const auto& f : striking) {
        const auto mtime = test_support::pin_mtime_in_past(f, kPinnedMtimeAge);
        pinned_detect.push_back(PinnedFile{f, mtime, test_support::FileSnapshot(f)});
    }
    const auto dh_mtime = test_support::pin_mtime_in_past(detect_hash_file, kPinnedMtimeAge);
    pinned_detect.push_back(
        PinnedFile{detect_hash_file, dh_mtime, test_support::FileSnapshot(detect_hash_file)});
    const auto mosaic_p1_mtime = test_support::pin_mtime_in_past(mosaic_file, kPinnedMtimeAge);

    ASSERT_EQ(test_support::run_tool_app<ExtractApp>(
                  {"extract", "-i", in_arg, "-o", out_arg, "--prompt",
                   "vibrant dramatic action scene", "--mosaic", "2", "2"}),
              0);
    verify_pinned_files_untouched(pinned_detect, "Detect cache invariant across --mosaic 2 2");
    EXPECT_NE(fs::last_write_time(mosaic_file), mosaic_p1_mtime);

    const cv::Mat mosaic_p2 = decode_verified_mosaic(mosaic_file);
    ASSERT_FALSE(mosaic_p2.empty());
    cv::Mat expected_right_rank3;
    cv::resize(frame_3, expected_right_rank3, cv::Size(kMosaicWidth / 2, kMosaicHeight));
    const cv::Mat actual_right_p2 =
        mosaic_p2(cv::Rect(kMosaicWidth / 2, 0, kMosaicWidth / 2, kMosaicHeight));
    const double err_vs_rank3 =
        cv::norm(actual_right_p2, expected_right_rank3, cv::NORM_L1) /
        static_cast<double>(actual_right_p2.total() * 3u);
    EXPECT_LT(err_vs_rank3, 6.0)
        << "Prompt-mode --mosaic 2 2 right half must match rank #3 (striking_0003.jpg)";
    EXPECT_FALSE(read_non_empty_cache_file(mosaic_hash_file).empty());

    // Seeding a stale v1 __config__ digest (missing "v2\n" prefix) forces detect cache invalidation.
    const std::size_t first_nl = detect_hash_v2.find('\n');
    ASSERT_NE(first_nl, std::string::npos);
    const std::string stale_v1_hash =
        "__config__:0000000000000000000000000000000000000000000000000000000000000000" +
        detect_hash_v2.substr(first_nl);
    FingerprintCache::save(detect_hash_file, stale_v1_hash);
    const auto stale_frame_mtime = test_support::pin_mtime_in_past(striking[0], kPinnedMtimeAge);
    ASSERT_EQ(test_support::run_tool_app<ExtractApp>(
                  {"extract", "-i", in_arg, "-o", out_arg, "--prompt",
                   "vibrant dramatic action scene", "--mosaic", "2", "2"}),
              0);
    EXPECT_NE(fs::last_write_time(striking[0]), stale_frame_mtime);
    std::string cfg_hex_restored;
    EXPECT_EQ(read_verified_configured_detect_hash(detect_dir, striking.size(), cfg_hex_restored),
              detect_hash_v2);
    EXPECT_EQ(cfg_hex_restored, cfg_hex_v2);

    expect_no_stray_temp_dirs(out_dir);
    EXPECT_TRUE(video_snap.is_unchanged());
}

namespace {

[[nodiscard]] fs::path current_extract_test_bin_dir() {
#ifdef _WIN32
    std::wstring buf(1024, L'\0');
    const DWORD len = ::GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (len == 0 || len >= buf.size()) {
        return fs::current_path();
    }
    buf.resize(len);
    return fs::path(buf).parent_path();
#else
    std::error_code ec;
    const fs::path self = fs::read_symlink("/proc/self/exe", ec);
    return (!ec && !self.empty()) ? self.parent_path() : fs::current_path();
#endif
}

void draw_ct_cjk_glyph(cv::Mat& canvas,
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

    switch (glyph_id & 7) {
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
        case 2:  // 東
            seg(4, 5, 20, 5);
            box(5, 8, 19, 15);
            seg(5, 11, 19, 11);
            seg(12, 2, 12, 22);
            seg(11, 15, 3, 21);
            seg(13, 15, 21, 21);
            break;
        case 3:  // 京
            seg(12, 2, 12, 5);
            seg(3, 5, 21, 5);
            box(6, 8, 18, 13);
            seg(12, 13, 12, 21);
            seg(7, 16, 4, 21);
            seg(17, 16, 20, 21);
            break;
        case 4:  // 山
            seg(12, 3, 12, 20);
            seg(4, 8, 4, 20);
            seg(4, 20, 20, 20);
            seg(20, 8, 20, 20);
            break;
        case 5:  // 川
            seg(6, 4, 5, 21);
            seg(12, 4, 12, 20);
            seg(18, 3, 18, 22);
            break;
        case 6:  // 田
            box(4, 4, 20, 20);
            seg(12, 4, 12, 20);
            seg(4, 12, 20, 12);
            break;
        default:  // 王
            seg(4, 4, 20, 4);
            seg(5, 12, 19, 12);
            seg(3, 20, 21, 20);
            seg(12, 4, 12, 20);
            break;
    }
}

[[nodiscard]] bool encode_ct_frames_to_mp4(
    const test_support::ScopedTempDir& sandbox,
    std::string_view tag,
    std::span<const cv::Mat> frames,
    int fps,
    const fs::path& dst_mp4) {
    if (frames.empty() || fps <= 0) {
        return false;
    }
    const int width = frames.front().cols;
    const int height = frames.front().rows;
    const fs::path frames_dir = sandbox.create_subdir(std::string(tag) + "_bmp");
    std::vector<std::uint8_t> bmp_bytes;
    for (std::size_t idx = 0; idx < frames.size(); ++idx) {
        const cv::Mat& bgr = frames[idx];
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
    const bool ok = av::transcode(
        req, progress, static_cast<double>(frames.size()) / static_cast<double>(fps));
    std::error_code ec;
    fs::remove_all(frames_dir, ec);
    return ok;
}

}  // namespace

TEST(ExtractAppTest, BilingualNeuralExtractTextAndExplicitModelOverrideParity) {
    constexpr int kFps = 10;
    constexpr int kWidth = 640;
    constexpr int kHeight = 360;

    const test_support::ScopedTempDir sandbox("extract_bilingual_ct");
    std::vector<cv::Mat> frames;
    frames.reserve(52);

    // Sparse non-monotonic topology across 5 1-second windows (sampled at 0.5, 1.5, 2.5, 3.5, 4.5s):
    //   [0] t=0.5s: pure foliage/brick texture (Miss)
    //   [1] t=1.5s: EN subtitle "SYSTEM ONLINE 2026" over moving diagonal sky (Hit #1)
    //   [2] t=2.5s: SAME EN subtitle "SYSTEM ONLINE 2026" over moving concentric rings (Dedup!)
    //   [3] t=3.5s: VN dialogue box JP Line 1 + vertical tategaki JP column (Hits #2, #3)
    //   [4] t=4.5s: SAME VN dialogue box with distinct JP Line 2 (Distinct Hit #4!)
    for (int f = 0; f < 52; ++f) {
        cv::Mat img(kHeight, kWidth, CV_8UC3);
        if (f < 10) {
            img.setTo(cv::Scalar(42, 86, 40));
            for (int r = 12; r < kHeight; r += 26) {
                cv::line(img, cv::Point(0, r), cv::Point(kWidth, r), cv::Scalar(34, 70, 32), 2);
            }
        } else if (f < 30) {
            for (int r = 0; r < kHeight; ++r) {
                auto* row = img.ptr<cv::Vec3b>(r);
                for (int c = 0; c < kWidth; ++c) {
                    if (f < 20) {
                        const int stripe = ((r + c + f * 7) / 16) % 2;
                        row[c] = stripe ? cv::Vec3b(40, 80, 180) : cv::Vec3b(80, 145, 220);
                    } else {
                        const double dx = static_cast<double>(c - 300 + (f - 25) * 12);
                        const double dy = static_cast<double>(r - 150);
                        const int ring = static_cast<int>(std::hypot(dx, dy) / 24.0) % 2;
                        row[c] = ring ? cv::Vec3b(180, 100, 35) : cv::Vec3b(90, 175, 80);
                    }
                }
            }
            cv::putText(img, "SYSTEM ONLINE 2026", cv::Point(96, 314),
                        cv::FONT_HERSHEY_DUPLEX, 1.15, cv::Scalar(12, 12, 14), 6, cv::LINE_AA);
            cv::putText(img, "SYSTEM ONLINE 2026", cv::Point(96, 314),
                        cv::FONT_HERSHEY_DUPLEX, 1.15, cv::Scalar(248, 248, 248), 2, cv::LINE_AA);
        } else {
            img.setTo(cv::Scalar(50, 46, 60));
            cv::rectangle(img, cv::Rect(44, 248, 468, 86), cv::Scalar(246, 246, 248), cv::FILLED);
            cv::rectangle(img, cv::Rect(44, 248, 468, 86), cv::Scalar(32, 32, 42), 2);
            if (f < 40) {
                constexpr std::array<int, 8> kLine1{{2, 3, 0, 1, 2, 3, 0, 1}};
                for (std::size_t i = 0; i < kLine1.size(); ++i) {
                    draw_ct_cjk_glyph(
                        img, kLine1[i], cv::Point(68 + static_cast<int>(i) * 50, 274),
                        34, cv::Scalar(16, 16, 20), 2);
                }
                cv::rectangle(img, cv::Rect(546, 26, 56, 236), cv::Scalar(246, 246, 248), cv::FILLED);
                constexpr std::array<int, 6> kVert{{0, 1, 2, 3, 6, 7}};
                for (std::size_t i = 0; i < kVert.size(); ++i) {
                    draw_ct_cjk_glyph(
                        img, kVert[i], cv::Point(558, 38 + static_cast<int>(i) * 36),
                        30, cv::Scalar(16, 16, 20), 2);
                }
            } else {
                constexpr std::array<int, 8> kLine2{{4, 5, 6, 7, 4, 5, 6, 7}};
                for (std::size_t i = 0; i < kLine2.size(); ++i) {
                    draw_ct_cjk_glyph(
                        img, kLine2[i], cv::Point(68 + static_cast<int>(i) * 50, 274),
                        34, cv::Scalar(16, 16, 20), 2);
                }
            }
        }
        frames.push_back(std::move(img));
    }

    const fs::path video = sandbox.child("bilingual_scene.mp4");
    ASSERT_TRUE(encode_ct_frames_to_mp4(sandbox, "bilingual_ct", frames, kFps, video));
    const test_support::FileSnapshot video_snap(video);

    const fs::path default_out = sandbox.child("out_default");
    ASSERT_EQ(test_support::run_tool_app<ExtractApp>({
                  "extract",
                  "-i", test_support::path_to_utf8(video),
                  "-o", test_support::path_to_utf8(default_out),
                  "--extract-text",
              }),
              0);
    EXPECT_TRUE(video_snap.is_unchanged());
    expect_no_stray_temp_dirs(default_out);

    const fs::path default_text_dir = default_out / video.stem() / "text";
    const auto default_crops = test_support::list_regular_files(default_text_dir, ".jpg", "text_");
    EXPECT_EQ(test_support::list_all_entries(default_text_dir).size(), default_crops.size());
    ASSERT_GE(default_crops.size(), 3u);
    EXPECT_LE(default_crops.size(), 5u);

    bool found_vertical = false;
    for (const auto& crop_path : default_crops) {
        const cv::Mat crop = decode_verified_jpeg(crop_path);
        ASSERT_FALSE(crop.empty());
        EXPECT_LE(crop.cols, kWidth);
        EXPECT_LE(crop.rows, kHeight);
        EXPECT_GT(max_channel_stddev(crop), 0.0);
        if (crop.rows > crop.cols) {
            found_vertical = true;
        }
    }
    EXPECT_TRUE(found_vertical) << "Expected vertical Japanese tategaki crop via public ExtractApp";

    // Explicit --neural-model <valid_copy> must produce identical crop count parity.
    const fs::path staged_ffnv = current_extract_test_bin_dir() / "test_vision_bundle.ffnv";
    ASSERT_TRUE(fs::is_regular_file(staged_ffnv))
        << "Expected staged test_vision_bundle.ffnv in test bin dir: "
        << test_support::path_to_utf8(staged_ffnv);
    const fs::path custom_ffnv = sandbox.copy_in(staged_ffnv, "custom_vision_copy.ffnv");
    const test_support::FileSnapshot model_snap(custom_ffnv);

    const fs::path explicit_out = sandbox.child("out_explicit_model");
    ASSERT_EQ(test_support::run_tool_app<ExtractApp>({
                  "extract",
                  "-i", test_support::path_to_utf8(video),
                  "-o", test_support::path_to_utf8(explicit_out),
                  "--extract-text",
                  "--neural-model", test_support::path_to_utf8(custom_ffnv),
              }),
              0);
    EXPECT_TRUE(model_snap.is_unchanged());
    EXPECT_TRUE(video_snap.is_unchanged());

    const auto explicit_crops = test_support::list_regular_files(
        explicit_out / video.stem() / "text", ".jpg", "text_");
    EXPECT_EQ(explicit_crops.size(), default_crops.size());
}

TEST(ExtractAppTest, PromptSemanticRetrievalAndNegativePromptSuppressionAcrossDistinctScenes) {
    constexpr int kFps = 10;
    constexpr int kWidth = 640;
    constexpr int kHeight = 360;

    const test_support::ScopedTempDir sandbox("extract_prompt_semantic_ct");
    std::vector<cv::Mat> frames;
    frames.reserve(60);

    // Sparse non-monotonic multi-scene clip (6.0s @ 10fps = 60 frames, >= 16 coarse samples @ 0.25s):
    //   [0..14]  t=0.0..1.5s: dark starry night sky with glowing white full moon disc at (320, 128, r=58)
    //   [15..29] t=1.5..3.0s: bright sunny blue sky over green meadow & pine trees
    //   [30..44] t=3.0..4.5s: intense blazing red-orange fire flames on dark hearth
    //   [45..59] t=4.5..6.0s: second night-sky moon hold (tests duplicate-scene suppression too)
    for (int f = 0; f < 60; ++f) {
        cv::Mat img(kHeight, kWidth, CV_8UC3);
        const bool is_moon_scene = (f < 15) || (f >= 45);
        const bool is_meadow_scene = (f >= 15) && (f < 30);

        if (is_moon_scene) {
            img.setTo(cv::Scalar(24, 14, 10));
            for (int s = 0; s < 45; ++s) {
                const int sx = (s * 137 + 29) % kWidth;
                const int sy = (s * 83 + 17) % (kHeight - 90);
                cv::circle(img, cv::Point(sx, sy), (s % 3 == 0) ? 2 : 1,
                           cv::Scalar(235, 235, 245), cv::FILLED, cv::LINE_AA);
            }
            cv::circle(img, cv::Point(320, 128), 72, cv::Scalar(70, 65, 55), cv::FILLED, cv::LINE_AA);
            cv::circle(img, cv::Point(320, 128), 58, cv::Scalar(242, 248, 252), cv::FILLED, cv::LINE_AA);
            cv::circle(img, cv::Point(304, 114), 10, cv::Scalar(212, 218, 224), cv::FILLED, cv::LINE_AA);
            cv::circle(img, cv::Point(338, 142), 8, cv::Scalar(216, 220, 226), cv::FILLED, cv::LINE_AA);
            // Dark tree horizon silhouette
            cv::rectangle(img, cv::Rect(0, 292, kWidth, 68), cv::Scalar(8, 8, 8), cv::FILLED);
        } else if (is_meadow_scene) {
            // Daytime blue sky + sunny green hills & trees
            cv::rectangle(img, cv::Rect(0, 0, kWidth, 195), cv::Scalar(235, 185, 95), cv::FILLED);
            cv::rectangle(img, cv::Rect(0, 195, kWidth, 165), cv::Scalar(55, 165, 65), cv::FILLED);
            for (int t = 0; t < 7; ++t) {
                const int tx = 55 + t * 88;
                const std::array<cv::Point, 3> crown{{
                    cv::Point(tx, 120),
                    cv::Point(tx - 34, 225),
                    cv::Point(tx + 34, 225),
                }};
                cv::fillConvexPoly(img, crown.data(), 3, cv::Scalar(36, 125, 42), cv::LINE_AA);
            }
        } else {
            // Blazing red/orange/yellow fire scene
            img.setTo(cv::Scalar(16, 24, 110));
            for (int k = 0; k < 11; ++k) {
                const int fx = 50 + k * 54 + ((f + k) % 3) * 4;
                const int fh = 85 + ((k * 37 + f * 5) % 95);
                const std::array<cv::Point, 3> outer_flame{{
                    cv::Point(fx, kHeight - 20 - fh),
                    cv::Point(fx - 44, kHeight - 10),
                    cv::Point(fx + 44, kHeight - 10),
                }};
                cv::fillConvexPoly(img, outer_flame.data(), 3, cv::Scalar(20, 75, 245), cv::LINE_AA);
                const std::array<cv::Point, 3> inner_flame{{
                    cv::Point(fx, kHeight - 15 - (fh * 2) / 3),
                    cv::Point(fx - 24, kHeight - 10),
                    cv::Point(fx + 24, kHeight - 10),
                }};
                cv::fillConvexPoly(img, inner_flame.data(), 3, cv::Scalar(45, 205, 255), cv::LINE_AA);
            }
        }
        frames.push_back(std::move(img));
    }

    const fs::path video = sandbox.child("multi_scene_prompt_ct.mp4");
    ASSERT_TRUE(encode_ct_frames_to_mp4(sandbox, "prompt_semantic_ct", frames, kFps, video));
    const test_support::FileSnapshot video_snap(video);
    const std::string in_arg = test_support::path_to_utf8(video);
    const cv::Size expected_size{kWidth, kHeight};

    const auto is_moon_rank1 = [](const cv::Mat& bgr) noexcept {
        const cv::Scalar moon_center = cv::mean(bgr(cv::Rect(285, 93, 70, 70)));
        const cv::Scalar night_corner = cv::mean(bgr(cv::Rect(16, 16, 80, 80)));
        const double center_luma = (moon_center[0] + moon_center[1] + moon_center[2]) / 3.0;
        const double corner_luma = (night_corner[0] + night_corner[1] + night_corner[2]) / 3.0;
        return center_luma > 180.0 && corner_luma < 65.0;
    };
    const auto is_meadow_rank1 = [](const cv::Mat& bgr) noexcept {
        const cv::Scalar sky = cv::mean(bgr(cv::Rect(40, 25, 160, 80)));
        const cv::Scalar grass = cv::mean(bgr(cv::Rect(40, 245, 560, 90)));
        return sky[0] > 170.0 && sky[0] > sky[2] + 60.0 && grass[1] > 110.0 && grass[1] > grass[2] + 35.0;
    };

    // 1. Positive prompt targeting the glowing full moon ranks the night-sky moon scene #1.
    const fs::path out_moon = sandbox.child("out_moon");
    const int rc_moon = test_support::run_tool_app<ExtractApp>({
        "extract",
        "-i", in_arg,
        "-o", test_support::path_to_utf8(out_moon),
        "--prompt", "glowing white full moon in dark night sky",
        "--mosaic", "2", "1",
    });
    if (!FrameScorer::is_gpu_available()) {
        EXPECT_EQ(rc_moon, 1);
        EXPECT_FALSE(has_any_files_recursively(out_moon));
        EXPECT_TRUE(video_snap.is_unchanged());
        GTEST_SKIP() << "NVIDIA CUDA GPU (SM >= 8.0) unavailable; fail-fast exit=1 verified";
    }
    ASSERT_EQ(rc_moon, 0);
    const auto moon_striking =
        collect_verified_striking_frames(out_moon / video.stem() / "detect", expected_size);
    ASSERT_GE(moon_striking.size(), 2u);
    const cv::Mat moon_top1 = decode_verified_jpeg(moon_striking.front(), expected_size);
    ASSERT_FALSE(moon_top1.empty());
    EXPECT_TRUE(is_moon_rank1(moon_top1))
        << "Expected --prompt 'glowing white full moon in dark night sky' to rank moon scene #1";

    // 2. Positive prompt targeting green meadow & blue sky switches rank #1 to the meadow scene.
    const fs::path out_meadow = sandbox.child("out_meadow");
    ASSERT_EQ(test_support::run_tool_app<ExtractApp>({
                  "extract",
                  "-i", in_arg,
                  "-o", test_support::path_to_utf8(out_meadow),
                  "--prompt", "green grass meadow and pine trees under blue daytime sky",
              }),
              0);
    const auto meadow_striking =
        collect_verified_striking_frames(out_meadow / video.stem() / "detect", expected_size);
    ASSERT_GE(meadow_striking.size(), 2u);
    const cv::Mat meadow_top1 = decode_verified_jpeg(meadow_striking.front(), expected_size);
    ASSERT_FALSE(meadow_top1.empty());
    EXPECT_TRUE(is_meadow_rank1(meadow_top1))
        << "Expected --prompt 'green grass meadow and pine trees under blue daytime sky' to rank meadow #1";

    // 3. Negative prompt "--negative-prompt 'glowing white full moon in dark night sky'" suppresses
    //    the moon scene out of rank #1 even when unprompted/broadly prompted.
    const fs::path out_neg_moon = sandbox.child("out_neg_moon");
    ASSERT_EQ(test_support::run_tool_app<ExtractApp>({
                  "extract",
                  "-i", in_arg,
                  "-o", test_support::path_to_utf8(out_neg_moon),
                  "--negative-prompt", "glowing white full moon in dark night sky",
              }),
              0);
    const auto neg_moon_striking =
        collect_verified_striking_frames(out_neg_moon / video.stem() / "detect", expected_size);
    ASSERT_GE(neg_moon_striking.size(), 2u);
    // In --negative-prompt standalone (unprompted ordering is chronological), or with a broad prompt:
    // verify with broad positive prompt + negative moon prompt that rank #1 is NOT the moon scene!
    const fs::path out_broad_minus_moon = sandbox.child("out_broad_minus_moon");
    ASSERT_EQ(test_support::run_tool_app<ExtractApp>({
                  "extract",
                  "-i", in_arg,
                  "-o", test_support::path_to_utf8(out_broad_minus_moon),
                  "--prompt", "outdoor nature sky or fire landscape",
                  "--negative-prompt", "glowing white full moon in dark night sky",
              }),
              0);
    const auto suppressed_striking = collect_verified_striking_frames(
        out_broad_minus_moon / video.stem() / "detect", expected_size);
    ASSERT_GE(suppressed_striking.size(), 2u);
    const cv::Mat suppressed_top1 = decode_verified_jpeg(suppressed_striking.front(), expected_size);
    ASSERT_FALSE(suppressed_top1.empty());
    EXPECT_FALSE(is_moon_rank1(suppressed_top1))
        << "Expected --negative-prompt 'glowing white full moon in dark night sky' to demote moon scene out of rank #1";

    expect_no_stray_temp_dirs(out_moon);
    expect_no_stray_temp_dirs(out_meadow);
    expect_no_stray_temp_dirs(out_neg_moon);
    expect_no_stray_temp_dirs(out_broad_minus_moon);
    EXPECT_TRUE(video_snap.is_unchanged());
}
