#include "tool_paths.hpp"

#include "support/cli_runner.hpp"
#include "support/media_assertions.hpp"
#include "support/test_sandbox.hpp"

#include "av/frame_grabber.h"
#include "av/media_probe.h"
#include "av/transcoder.h"
#include "ffmpeg/progress_reporter.h"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <initializer_list>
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

constexpr int kMainVideoWidth = 1920;
constexpr int kMainVideoHeight = 1080;
constexpr double kExpectedFps = 30.0;
constexpr double kFpsTolerance = 1.0;

constexpr double kSplitFirstSec = 3.0;
constexpr double kSplitSecondRelSec = 5.0;
constexpr double kSplitCumulativeSec = kSplitFirstSec + kSplitSecondRelSec;
constexpr double kSplitSecondMinSec = 3.5;
constexpr double kSplitPartTolSec = 1.5;
constexpr double kSplitSumMatchTolSec = 1.0;
constexpr double kSplitRoundTripTolSec = 2.0;
constexpr std::size_t kExpectedSplitPartCount = 3u;

constexpr double kUnicodeSplitFirstSec = 4.0;
constexpr double kUnicodeSplitSecondSec = 10.0;
constexpr double kUnicodeSplitPartTolSec = 2.0;
constexpr double kUnicodeRoundTripTolSec = 2.5;
constexpr double kUnicodeCutRemovedSec = 3.0;
constexpr double kUnicodeCutMinShortenSec = 1.0;
constexpr std::size_t kUnicodeInputCount = 2u;

constexpr double kFrameProbeStartSec = 0.5;
constexpr double kFrameProbeEndMarginSec = 1.0;

constexpr double kCutMinDurationSec = 9.5;
constexpr double kCutMaxDurationSec = 14.5;
constexpr double kCutRemovedTotalSec = 4.0;
constexpr double kCutDurationTolSec = 2.0;
constexpr double kCutProbeStartSec = 1.0;

constexpr double kBlurDurationTolSec = 0.5;
constexpr double kBlurSampleSec = 1.0;

constexpr std::size_t kExtractImageCount = 3u;
constexpr std::size_t kExtractMosaicMinStriking = 2u;
constexpr std::size_t kMaxStrikingFrames = 100u;
constexpr std::size_t kMosaicDirExpectedEntries = 2u;
constexpr std::size_t kSha256HexLength = 64u;
constexpr double kMosaicMinStdDev = 1.0;

constexpr double kTranscodeExpectedDurationSec = 4.0;
constexpr double kTranscodeDurationTolSec = 0.6;
constexpr std::size_t kTranscodeMinInputClips = 2u;
constexpr std::size_t kTranscodeExtractCount = 4u;
constexpr std::size_t kSilentExtractImageCount = 3u;
constexpr std::size_t kMismatchInputCount = 2u;

constexpr int kExpectedSuccessExitCode = 0;
constexpr int kExpectedFailureExitCode = 1;
constexpr std::uintmax_t kMaxSlimExtractBytes = 80ULL * 1024ULL * 1024ULL;

constexpr std::array<std::string_view, 2> kForbiddenTempDirNames{{
    "_temp_candidates",
    "_temp_text",
}};

constexpr std::array<std::string_view, 7> kStreamMismatchDiagnosticTerms{{
    "mismatch",
    "incompatible",
    "codec",
    "resolution",
    "dimension",
    "hevc",
    "h264",
}};

enum class ToolId : std::size_t {
    kConcat = 0,
    kTranscode = 1,
    kCut = 2,
    kSplit = 3,
    kExtract = 4,
};

struct ToolContract {
    ToolId id;
    std::string_view name;
    std::string_view target_path;
    std::array<std::string_view, 11> required_help_flags;
};

constexpr std::array<ToolContract, 5> kToolContracts{{
    {ToolId::kConcat,
     "concat_videos",
     test_support::tool_paths::kConcat,
     {{"--input", "--output", "--help", "", "", "", "", "", "", "", ""}}},
    {ToolId::kTranscode,
     "transcode",
     test_support::tool_paths::kTranscode,
     {{"--input", "--output", "--crf", "--encoder", "--preset", "--help", "", "", "", "", ""}}},
    {ToolId::kCut,
     "cut",
     test_support::tool_paths::kCut,
     {{"--input",
       "--output",
       "--start",
       "--end",
       "--blur",
       "--blur-region",
       "--auto-dead-air",
       "--min-dead-air",
       "--neural-model",
       "--sound-off",
       "--help"}}},
    {ToolId::kSplit,
     "split",
     test_support::tool_paths::kSplit,
     {{"--input",
       "--output",
       "--points",
       "--relative",
       "--auto-scenes",
       "--auto-chapters",
       "--min-part-sec",
       "--neural-model",
       "--help",
       "",
       ""}}},
    {ToolId::kExtract,
     "extract",
     test_support::tool_paths::kExtract,
     {{"--input",
       "--output",
       "--image",
       "--image-detect",
       "--mosaic",
       "--extract-text",
       "--neural-model",
       "--prompt",
       "--negative-prompt",
       "--model",
       "--help"}}},
}};

[[nodiscard]] bool host_has_sm80_nvidia_gpu() noexcept {
#ifdef _WIN32
    class ScopedModule {
    public:
        explicit ScopedModule(HMODULE h) noexcept : h_(h) {}
        ~ScopedModule() noexcept {
            if (h_ != nullptr) {
                ::FreeLibrary(h_);
            }
        }
        ScopedModule(const ScopedModule&) = delete;
        ScopedModule& operator=(const ScopedModule&) = delete;
        [[nodiscard]] HMODULE get() const noexcept { return h_; }

    private:
        HMODULE h_ = nullptr;
    };

    const ScopedModule nvcuda(::LoadLibraryW(L"nvcuda.dll"));
    if (nvcuda.get() == nullptr) {
        return false;
    }

    using CuInitFn = int (*)(unsigned int);
    using CuDeviceGetCountFn = int (*)(int*);
    using CuDeviceGetFn = int (*)(int*, int);
    using CuDeviceGetAttributeFn = int (*)(int*, int, int);

    const auto cu_init = reinterpret_cast<CuInitFn>(
        reinterpret_cast<void*>(::GetProcAddress(nvcuda.get(), "cuInit")));
    const auto cu_count = reinterpret_cast<CuDeviceGetCountFn>(
        reinterpret_cast<void*>(::GetProcAddress(nvcuda.get(), "cuDeviceGetCount")));
    const auto cu_get = reinterpret_cast<CuDeviceGetFn>(
        reinterpret_cast<void*>(::GetProcAddress(nvcuda.get(), "cuDeviceGet")));
    const auto cu_attr = reinterpret_cast<CuDeviceGetAttributeFn>(
        reinterpret_cast<void*>(::GetProcAddress(nvcuda.get(), "cuDeviceGetAttribute")));
    if (cu_init == nullptr || cu_count == nullptr || cu_get == nullptr || cu_attr == nullptr) {
        return false;
    }
    if (cu_init(0u) != 0) {
        return false;
    }
    int count = 0;
    if (cu_count(&count) != 0 || count <= 0) {
        return false;
    }
    constexpr int kCuDeviceAttrComputeCapabilityMajor = 75;
    constexpr int kMinRequiredMajor = 8;
    for (int idx = 0; idx < count; ++idx) {
        int dev = 0;
        int major = 0;
        if (cu_get(&dev, idx) == 0 &&
            cu_attr(&major, kCuDeviceAttrComputeCapabilityMajor, dev) == 0 &&
            major >= kMinRequiredMajor) {
            return true;
        }
    }
    return false;
#else
    return false;
#endif
}

[[nodiscard]] constexpr const ToolContract& contract_for(ToolId id) noexcept {
    return kToolContracts[static_cast<std::size_t>(id)];
}

[[nodiscard]] test_support::ProcessOptions isolated_process_options(const fs::path& cwd) {
    test_support::ProcessOptions opts;
    opts.working_dir = cwd;
    opts.clear_path = true;
    return opts;
}

[[nodiscard]] std::string format_process_diagnostics(
    std::string_view tool_name, const test_support::ProcessResult& res) {
    return std::format(
        "tool={} exit_code={} timed_out={}\n--- stdout ---\n{}\n--- stderr ---\n{}",
        tool_name, res.exit_code, res.timed_out, res.stdout_text, res.stderr_text);
}

[[nodiscard]] std::string format_missing_tool_diagnostic(
    std::string_view tool_name, const fs::path& resolved_path) {
    const auto env_dir = test_support::get_env_var("FFMPEG_TOOLS_BIN_DIR");
    return std::format(
        "Required CLI executable missing for '{}' at '{}' (FFMPEG_TOOLS_BIN_DIR={})",
        tool_name, test_support::path_to_utf8(resolved_path), env_dir ? *env_dir : "<unset>");
}

[[nodiscard]] std::string_view trim_ascii(std::string_view text) noexcept {
    constexpr std::string_view kWhitespace = " \t\r\n";
    const auto first = text.find_first_not_of(kWhitespace);
    if (first == std::string_view::npos) {
        return {};
    }
    const auto last = text.find_last_not_of(kWhitespace);
    return text.substr(first, last - first + 1u);
}

[[nodiscard]] constexpr bool is_hex_digit(char ch) noexcept {
    return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F');
}

[[nodiscard]] bool contains_case_insensitive(std::string_view haystack, std::string_view needle) {
    if (needle.empty()) {
        return true;
    }
    const auto equal_ci = [](char a, char b) {
        return std::tolower(static_cast<unsigned char>(a)) ==
               std::tolower(static_cast<unsigned char>(b));
    };
    return !std::ranges::search(haystack, needle, equal_ci).empty();
}

[[nodiscard]] bool contains_any_case_insensitive(
    std::string_view haystack, std::span<const std::string_view> needles) {
    return std::ranges::any_of(needles, [haystack](std::string_view needle) {
        return contains_case_insensitive(haystack, needle);
    });
}

[[nodiscard]] bool is_valid_dir_fingerprint(
    std::string_view text, std::size_t expected_entries) noexcept {
    std::size_t count = 0;
    std::size_t pos = 0;
    while (pos <= text.size()) {
        const auto nl = text.find('\n', pos);
        const auto line = trim_ascii(
            nl == std::string_view::npos ? text.substr(pos) : text.substr(pos, nl - pos));
        if (!line.empty()) {
            const auto colon = line.rfind(':');
            if (colon == std::string_view::npos || colon == 0) {
                return false;
            }
            const auto hex = line.substr(colon + 1);
            if (hex.size() != kSha256HexLength || !std::ranges::all_of(hex, is_hex_digit)) {
                return false;
            }
            ++count;
        }
        if (nl == std::string_view::npos) {
            break;
        }
        pos = nl + 1;
    }
    return count == expected_entries;
}

[[nodiscard]] test_support::MediaExpectation make_lossless_main_expectation(
    std::optional<double> expected_duration = std::nullopt,
    double duration_tol = kSplitPartTolSec) {
    test_support::MediaExpectation exp;
    exp.video_codec = "hevc";
    exp.audio_codec = "aac";
    exp.width = kMainVideoWidth;
    exp.height = kMainVideoHeight;
    exp.has_video = true;
    exp.has_audio = true;
    exp.expected_fps = kExpectedFps;
    exp.fps_tolerance = kFpsTolerance;
    exp.expected_duration_sec = expected_duration;
    exp.duration_tolerance_sec = duration_tol;
    return exp;
}

[[nodiscard]] cv::Mat decode_and_verify_jpeg(
    const fs::path& jpg_path, int expected_width, int expected_height) {
    const std::string display = test_support::path_to_utf8(jpg_path);
    EXPECT_TRUE(fs::is_regular_file(jpg_path)) << "Missing JPEG: " << display;
    if (!fs::is_regular_file(jpg_path)) {
        return {};
    }
    const std::vector<std::byte> raw = test_support::read_file_bytes(jpg_path);
    EXPECT_FALSE(raw.empty()) << "Empty JPEG file: " << display;
    if (raw.empty()) {
        return {};
    }
    std::vector<std::uint8_t> encoded(raw.size());
    std::ranges::transform(raw, encoded.begin(), [](std::byte b) noexcept {
        return std::to_integer<std::uint8_t>(b);
    });
    const cv::Mat img = cv::imdecode(encoded, cv::IMREAD_COLOR);
    EXPECT_FALSE(img.empty()) << "Failed to decode JPEG: " << display;
    if (!img.empty()) {
        EXPECT_EQ(img.cols, expected_width) << "JPEG width mismatch: " << display;
        EXPECT_EQ(img.rows, expected_height) << "JPEG height mismatch: " << display;
    }
    return img;
}

void verify_all_jpegs_match_dimensions(
    std::span<const fs::path> jpg_files, int expected_width, int expected_height) {
    for (const auto& jpg : jpg_files) {
        SCOPED_TRACE(test_support::path_to_utf8(jpg));
        const cv::Mat decoded = decode_and_verify_jpeg(jpg, expected_width, expected_height);
        EXPECT_FALSE(decoded.empty());
    }
}

void verify_extract_image_detect_mosaic(
    const fs::path& stem_dir,
    int expected_width,
    int expected_height,
    std::size_t expected_image_count) {
    const fs::path image_dir = stem_dir / "image";
    const fs::path detect_dir = stem_dir / "detect";
    const fs::path mosaics_dir = stem_dir / "mosaics";

    EXPECT_EQ(test_support::list_all_entries(image_dir).size(), expected_image_count);
    const auto image_files = test_support::list_regular_files(image_dir, ".jpg", "frame_");
    ASSERT_EQ(image_files.size(), expected_image_count);
    verify_all_jpegs_match_dimensions(image_files, expected_width, expected_height);

    const auto striking_files = test_support::list_regular_files(detect_dir, ".jpg", "striking_");
    ASSERT_GE(striking_files.size(), kExtractMosaicMinStriking);
    ASSERT_LE(striking_files.size(), kMaxStrikingFrames);
    verify_all_jpegs_match_dimensions(striking_files, expected_width, expected_height);

    const fs::path detect_hash_file = detect_dir / ".detect_hash";
    ASSERT_TRUE(fs::is_regular_file(detect_hash_file));
    EXPECT_TRUE(is_valid_dir_fingerprint(
        test_support::read_file_text(detect_hash_file), striking_files.size()));
    EXPECT_EQ(test_support::list_all_entries(detect_dir).size(), striking_files.size() + 1u);

    const fs::path mosaic_jpg = mosaics_dir / "mosaic.jpg";
    const fs::path mosaic_hash_file = mosaics_dir / ".mosaic_hash";
    EXPECT_EQ(test_support::list_all_entries(mosaics_dir).size(), kMosaicDirExpectedEntries);
    ASSERT_TRUE(fs::is_regular_file(mosaic_hash_file));
    EXPECT_FALSE(trim_ascii(test_support::read_file_text(mosaic_hash_file)).empty());

    const cv::Mat mosaic = decode_and_verify_jpeg(mosaic_jpg, kMainVideoWidth, kMainVideoHeight);
    ASSERT_FALSE(mosaic.empty());
    cv::Scalar mean_val;
    cv::Scalar stddev_val;
    cv::meanStdDev(mosaic, mean_val, stddev_val);
    const double max_channel_stddev = std::max({stddev_val[0], stddev_val[1], stddev_val[2]});
    EXPECT_GT(max_channel_stddev, kMosaicMinStdDev)
        << "Mosaic image must contain non-uniform rendered frame content";
}

void assert_no_temp_dirs_recursive(const fs::path& root) {
    if (!fs::exists(root)) {
        return;
    }
    for (const auto& entry : fs::recursive_directory_iterator(root)) {
        if (!entry.is_directory()) {
            continue;
        }
        const std::string name = test_support::path_to_utf8(entry.path().filename());
        const bool is_forbidden = std::ranges::any_of(
            kForbiddenTempDirNames,
            [&name](std::string_view forbidden) noexcept { return name == forbidden; });
        EXPECT_FALSE(is_forbidden)
            << "Leftover temporary directory found: " << test_support::path_to_utf8(entry.path());
    }
}

[[nodiscard]] av::MediaInfo generate_silent_clip(const fs::path& src, const fs::path& dst) {
    const av::TranscodeRequest req{
        .inputs = {src},
        .output = dst,
        .filter_description = "[in0v]null[outv]",
        .video_encoder = "libx264",
        .video_options = {{"crf", "28"}, {"preset", "ultrafast"}},
        .audio_copy = false,
    };
    NullProgressReporter reporter;
    const bool ok = av::transcode(req, reporter, 0.0);
    EXPECT_TRUE(ok) << "Failed to generate silent clip from "
                    << test_support::path_to_utf8(src) << " to "
                    << test_support::path_to_utf8(dst);

    test_support::MediaExpectation silent_exp;
    silent_exp.video_codec = "h264";
    silent_exp.has_video = true;
    silent_exp.has_audio = false;
    const av::MediaInfo info = test_support::probe_valid_media(dst, silent_exp);
    EXPECT_TRUE(info.audio_codec.empty())
        << "Expected empty audio_codec for silent clip: " << test_support::path_to_utf8(dst);
    return info;
}

[[nodiscard]] std::vector<test_support::FileSnapshot> copy_directory_mp4s(
    const fs::path& src_dir, const fs::path& dst_dir) {
    const auto sources = test_support::list_regular_files(src_dir, ".mp4");
    std::vector<test_support::FileSnapshot> snaps;
    snaps.reserve(sources.size());
    for (const auto& src : sources) {
        const fs::path dst = dst_dir / src.filename();
        fs::copy_file(src, dst, fs::copy_options::overwrite_existing);
        snaps.emplace_back(dst);
    }
    return snaps;
}

void assert_all_unchanged(std::span<const test_support::FileSnapshot> snaps) {
    for (const auto& snap : snaps) {
        EXPECT_TRUE(snap.is_unchanged())
            << "Input file was unexpectedly modified: " << test_support::path_to_utf8(snap.path());
    }
}

struct PinnedArtifact {
    fs::path path;
    fs::file_time_type pinned_mtime{};
    test_support::ContentDigest digest{};
};

[[nodiscard]] PinnedArtifact pin_artifact(const fs::path& file) {
    return PinnedArtifact{
        .path = file,
        .pinned_mtime = test_support::pin_mtime_in_past(file),
        .digest = test_support::digest_file(file),
    };
}

class SystemTest : public ::testing::Test {
protected:
    [[nodiscard]] fs::path resolve_tool(ToolId id) const {
        const auto& contract = contract_for(id);
        return test_support::resolve_tool_executable(contract.name, contract.target_path);
    }

    [[nodiscard]] test_support::ProcessResult run_tool(
        ToolId id, std::initializer_list<std::string> args, const fs::path& cwd) const {
        const auto& contract = contract_for(id);
        const fs::path exe = resolve_tool(id);
        EXPECT_TRUE(fs::is_regular_file(exe))
            << format_missing_tool_diagnostic(contract.name, exe);
        const std::vector<std::string> owned(args.begin(), args.end());
        return test_support::run_process(
            exe, std::span<const std::string>{owned}, isolated_process_options(cwd));
    }
};

TEST_F(SystemTest, PackagedStandaloneExecutablesAndCliContract) {
    const test_support::ScopedTempDir sandbox("st_cli_contract");
    const auto is_non_empty = [](std::string_view sv) noexcept { return !sv.empty(); };

    for (const auto& contract : kToolContracts) {
        SCOPED_TRACE(std::string(contract.name));

        const fs::path exe = resolve_tool(contract.id);
        const std::string exe_display = test_support::path_to_utf8(exe);
        ASSERT_TRUE(fs::is_regular_file(exe))
            << format_missing_tool_diagnostic(contract.name, exe);
        EXPECT_GT(fs::file_size(exe), 0u) << "Executable is empty: " << exe_display;

        const fs::path bin_dir = exe.parent_path();
        EXPECT_FALSE(fs::exists(bin_dir / "ffmpeg"))
            << "External ffmpeg binary must not be shipped alongside " << exe_display;
        EXPECT_FALSE(fs::exists(bin_dir / "ffmpeg.exe"))
            << "External ffmpeg.exe binary must not be shipped alongside " << exe_display;

        if (contract.id == ToolId::kCut || contract.id == ToolId::kSplit ||
            contract.id == ToolId::kExtract) {
            constexpr std::uintmax_t kMinVisionCompanionBytes = 512ULL * 1024ULL;
#ifdef _WIN32
            const fs::path neural_dll = bin_dir / "neural_models.dll";
            ASSERT_TRUE(fs::is_regular_file(neural_dll))
                << "Companion neural_models.dll missing alongside " << exe_display;
            EXPECT_GT(fs::file_size(neural_dll), kMinVisionCompanionBytes)
                << "Companion neural_models.dll is unexpectedly small: "
                << test_support::path_to_utf8(neural_dll);
#else
            const fs::path neural_ffnv = bin_dir / "neural_models.ffnv";
            ASSERT_TRUE(fs::is_regular_file(neural_ffnv))
                << "Companion neural_models.ffnv missing alongside " << exe_display;
            EXPECT_GT(fs::file_size(neural_ffnv), kMinVisionCompanionBytes)
                << "Companion neural_models.ffnv is unexpectedly small: "
                << test_support::path_to_utf8(neural_ffnv);
#endif
        }

        if (contract.id == ToolId::kExtract) {
            EXPECT_LT(fs::file_size(exe), kMaxSlimExtractBytes)
                << "extract executable must not embed ~153 MiB model weights directly: "
                << exe_display;
#ifdef _WIN32
            constexpr std::uintmax_t kMinCompanionModelDllBytes = 80ULL * 1024ULL * 1024ULL;
            const fs::path model_dll = bin_dir / "strikemamba_model.dll";
            ASSERT_TRUE(fs::is_regular_file(model_dll))
                << "Companion strikemamba_model.dll missing alongside " << exe_display;
            EXPECT_GT(fs::file_size(model_dll), kMinCompanionModelDllBytes)
                << "Companion strikemamba_model.dll is unexpectedly small: "
                << test_support::path_to_utf8(model_dll);
#else
            EXPECT_FALSE(fs::exists(bin_dir / "strikemamba_model.dll"));
            EXPECT_FALSE(fs::exists(bin_dir / "libstrikemamba_model.so"));
#endif
        }

        const auto res = run_tool(contract.id, {"--help"}, sandbox.path());
        ASSERT_FALSE(res.timed_out) << format_process_diagnostics(contract.name, res);
        ASSERT_EQ(res.exit_code, kExpectedSuccessExitCode)
            << format_process_diagnostics(contract.name, res);
        EXPECT_TRUE(res.stderr_text.empty())
            << "Unexpected stderr on --help: " << format_process_diagnostics(contract.name, res);

        for (const auto flag : contract.required_help_flags | std::views::filter(is_non_empty)) {
            EXPECT_NE(res.stdout_text.find(flag), std::string::npos)
                << "Missing documented option '" << flag << "' in " << contract.name
                << " --help output:\n"
                << res.stdout_text;
        }
    }
}

TEST_F(SystemTest, SplitToConcatLosslessRoundTripPipeline) {
    const fs::path fixture = test_support::require_fixture(test_support::kFixtureMainVideo);
    ASSERT_TRUE(fs::is_regular_file(fixture));

    const test_support::ScopedTempDir sandbox("st_split_concat");
    const fs::path src_dir = sandbox.create_subdir("source");
    const fs::path parts_dir = sandbox.create_subdir("parts");
    const fs::path joined_dir = sandbox.create_subdir("joined");
    const test_support::ScopedTempDir frame_scratch("st_split_concat_frames");

    const fs::path main_copy = src_dir / fixture.filename();
    fs::copy_file(fixture, main_copy, fs::copy_options::overwrite_existing);
    const test_support::FileSnapshot main_snap(main_copy);

    const av::MediaInfo src_info =
        test_support::probe_valid_media(main_copy, make_lossless_main_expectation());
    ASSERT_TRUE(src_info.ok);
    ASSERT_GT(src_info.duration_sec, kSplitCumulativeSec + kSplitPartTolSec);

    const auto split_res = run_tool(
        ToolId::kSplit,
        {"-i", test_support::path_to_utf8(main_copy),
         "-o", test_support::path_to_utf8(parts_dir),
         "-p", "3", "5", "-r"},
        sandbox.path());
    ASSERT_FALSE(split_res.timed_out) << format_process_diagnostics("split", split_res);
    ASSERT_EQ(split_res.exit_code, kExpectedSuccessExitCode)
        << format_process_diagnostics("split", split_res);

    EXPECT_EQ(test_support::list_all_entries(parts_dir).size(), kExpectedSplitPartCount);
    const auto parts = test_support::list_regular_files(parts_dir, ".mp4");
    ASSERT_EQ(parts.size(), kExpectedSplitPartCount);

    const std::array<double, kExpectedSplitPartCount> expected_part_durations{{
        kSplitFirstSec,
        kSplitSecondRelSec,
        src_info.duration_sec - kSplitCumulativeSec,
    }};

    double sum_part_durations = 0.0;
    std::vector<test_support::FileSnapshot> part_snaps;
    part_snaps.reserve(parts.size());

    for (std::size_t idx = 0; idx < parts.size(); ++idx) {
        const auto& part = parts[idx];
        SCOPED_TRACE(test_support::path_to_utf8(part));

        const std::string expected_prefix = std::format(
            "{}_part{}_", test_support::path_to_utf8(main_copy.stem()), idx + 1u);
        const std::string part_filename = test_support::path_to_utf8(part.filename());
        EXPECT_TRUE(part_filename.starts_with(expected_prefix))
            << "Unexpected split part filename: " << part_filename;

        const av::MediaInfo part_info = test_support::probe_valid_media(
            part,
            make_lossless_main_expectation(expected_part_durations[idx], kSplitPartTolSec));
        ASSERT_TRUE(part_info.ok);

        if (idx == 1u) {
            EXPECT_GT(part_info.duration_sec, kSplitSecondMinSec)
                << "Part 2 duration indicates -r relative accumulation did not apply";
        }

        sum_part_durations += part_info.duration_sec;
        part_snaps.emplace_back(part);
    }

    const auto concat_res = run_tool(
        ToolId::kConcat,
        {"-i", test_support::path_to_utf8(parts_dir),
         "-o", test_support::path_to_utf8(joined_dir)},
        sandbox.path());
    ASSERT_FALSE(concat_res.timed_out) << format_process_diagnostics("concat_videos", concat_res);
    ASSERT_EQ(concat_res.exit_code, kExpectedSuccessExitCode)
        << format_process_diagnostics("concat_videos", concat_res);

    EXPECT_EQ(test_support::list_all_entries(joined_dir).size(), 1u);
    const auto joined_files = test_support::list_regular_files(joined_dir, ".mp4", "concatenated_");
    ASSERT_EQ(joined_files.size(), 1u);

    const fs::path& joined_video = joined_files.front();
    const av::MediaInfo joined_info = test_support::probe_valid_media(
        joined_video,
        make_lossless_main_expectation(src_info.duration_sec, kSplitRoundTripTolSec));
    ASSERT_TRUE(joined_info.ok);
    EXPECT_NEAR(joined_info.duration_sec, sum_part_durations, kSplitSumMatchTolSec);

    const double mid_ts = joined_info.duration_sec * 0.5;
    const double end_ts = std::max(kFrameProbeStartSec,
                                   joined_info.duration_sec - kFrameProbeEndMarginSec);
    ASSERT_NO_FATAL_FAILURE(test_support::verify_decodable_frame_at(
        joined_video, kFrameProbeStartSec, frame_scratch, "joined_start.jpg"));
    ASSERT_NO_FATAL_FAILURE(test_support::verify_decodable_frame_at(
        joined_video, mid_ts, frame_scratch, "joined_mid.jpg"));
    ASSERT_NO_FATAL_FAILURE(test_support::verify_decodable_frame_at(
        joined_video, end_ts, frame_scratch, "joined_end.jpg"));

    EXPECT_TRUE(main_snap.is_unchanged());
    EXPECT_EQ(test_support::list_all_entries(parts_dir).size(), kExpectedSplitPartCount);
    assert_all_unchanged(part_snaps);
}

TEST_F(SystemTest, CutBlurAndStreamCopyToExtractPipeline) {
    const fs::path main_fixture = test_support::require_fixture(test_support::kFixtureMainVideo);
    const fs::path clip_fixture = test_support::require_fixture(test_support::kFixtureUniformClip1);
    ASSERT_TRUE(fs::is_regular_file(main_fixture));
    ASSERT_TRUE(fs::is_regular_file(clip_fixture));

    const test_support::ScopedTempDir sandbox("st_cut_extract");
    const fs::path src_main_dir = sandbox.create_subdir("src_main");
    const fs::path cut_out_dir = sandbox.create_subdir("cut_out");
    const fs::path src_clip_dir = sandbox.create_subdir("src_clip");
    const fs::path blur_out_dir = sandbox.create_subdir("blur_out");
    const fs::path extract_out_dir = sandbox.create_subdir("extract_out");
    const test_support::ScopedTempDir frame_scratch("st_cut_frames");

    const fs::path main_copy = src_main_dir / main_fixture.filename();
    fs::copy_file(main_fixture, main_copy, fs::copy_options::overwrite_existing);
    const test_support::FileSnapshot main_snap(main_copy);
    const av::MediaInfo main_info = test_support::probe_valid_media(main_copy);
    ASSERT_TRUE(main_info.ok);

    const fs::path cut_output = cut_out_dir / "trimmed.mp4";
    const auto cut_res = run_tool(
        ToolId::kCut,
        {"-i", test_support::path_to_utf8(main_copy),
         "-o", test_support::path_to_utf8(cut_output),
         "-s", "2", "9", "-e", "4", "11"},
        sandbox.path());
    ASSERT_FALSE(cut_res.timed_out) << format_process_diagnostics("cut", cut_res);
    ASSERT_EQ(cut_res.exit_code, kExpectedSuccessExitCode)
        << format_process_diagnostics("cut", cut_res);

    EXPECT_EQ(test_support::list_all_entries(cut_out_dir).size(), 1u);
    EXPECT_EQ(test_support::list_all_entries(src_main_dir).size(), 1u);
    EXPECT_TRUE(main_snap.is_unchanged());

    auto cut_expected = make_lossless_main_expectation(
        main_info.duration_sec - kCutRemovedTotalSec, kCutDurationTolSec);
    cut_expected.expected_fps = std::nullopt;
    const av::MediaInfo cut_info = test_support::probe_valid_media(cut_output, cut_expected);
    ASSERT_TRUE(cut_info.ok);
    EXPECT_GT(cut_info.duration_sec, kCutMinDurationSec);
    EXPECT_LT(cut_info.duration_sec, kCutMaxDurationSec);
    ASSERT_NO_FATAL_FAILURE(test_support::verify_decodable_frame_at(
        cut_output, kCutProbeStartSec, frame_scratch, "cut_start.jpg"));

    const fs::path clip_copy = src_clip_dir / clip_fixture.filename();
    fs::copy_file(clip_fixture, clip_copy, fs::copy_options::overwrite_existing);
    const test_support::FileSnapshot clip_snap(clip_copy);
    const av::MediaInfo clip_info = test_support::probe_valid_media(clip_copy);
    ASSERT_TRUE(clip_info.ok);
    ASSERT_GT(clip_info.width, 0);
    ASSERT_GT(clip_info.height, 0);

    const fs::path blur_output = blur_out_dir / "blurred.mp4";
    const auto blur_res = run_tool(
        ToolId::kCut,
        {"-i", test_support::path_to_utf8(clip_copy),
         "-o", test_support::path_to_utf8(blur_output),
         "-s", "0.5", "-e", "1.5", "--blur", "--sound-off"},
        sandbox.path());
    ASSERT_FALSE(blur_res.timed_out) << format_process_diagnostics("cut --blur", blur_res);
    ASSERT_EQ(blur_res.exit_code, kExpectedSuccessExitCode)
        << format_process_diagnostics("cut --blur", blur_res);

    EXPECT_EQ(test_support::list_all_entries(blur_out_dir).size(), 1u);
    EXPECT_TRUE(clip_snap.is_unchanged());

    test_support::MediaExpectation blur_expected;
    blur_expected.video_codec = "h264";
    blur_expected.width = clip_info.width;
    blur_expected.height = clip_info.height;
    blur_expected.has_video = true;
    blur_expected.has_audio = true;
    blur_expected.expected_duration_sec = clip_info.duration_sec;
    blur_expected.duration_tolerance_sec = kBlurDurationTolSec;
    const av::MediaInfo blur_info = test_support::probe_valid_media(blur_output, blur_expected);
    ASSERT_TRUE(blur_info.ok);
    EXPECT_FALSE(blur_info.audio_codec.empty());

    const fs::path src_frame_path = frame_scratch.child("blur_src_frame.jpg");
    const fs::path blurred_frame_path = frame_scratch.child("blur_out_frame.jpg");
    ASSERT_TRUE(av::grab_frame(clip_copy, src_frame_path, kBlurSampleSec));
    ASSERT_TRUE(av::grab_frame(blur_output, blurred_frame_path, kBlurSampleSec));

    const cv::Mat src_frame =
        decode_and_verify_jpeg(src_frame_path, clip_info.width, clip_info.height);
    const cv::Mat blurred_frame =
        decode_and_verify_jpeg(blurred_frame_path, clip_info.width, clip_info.height);
    ASSERT_FALSE(src_frame.empty());
    ASSERT_FALSE(blurred_frame.empty());
    ASSERT_EQ(src_frame.size(), blurred_frame.size());
    ASSERT_EQ(src_frame.type(), blurred_frame.type());
    EXPECT_GT(cv::norm(src_frame, blurred_frame, cv::NORM_L2), 0.0)
        << "Blurred frame inside [0.5, 1.5] must differ visually from the unblurred source frame";

    const test_support::FileSnapshot cut_snap(cut_output);
    if (host_has_sm80_nvidia_gpu()) {
        const auto extract_res = run_tool(
            ToolId::kExtract,
            {"-i", test_support::path_to_utf8(cut_output),
             "-o", test_support::path_to_utf8(extract_out_dir),
             "--image", "3", "--image-detect", "--mosaic", "2"},
            sandbox.path());
        ASSERT_FALSE(extract_res.timed_out) << format_process_diagnostics("extract", extract_res);
        ASSERT_EQ(extract_res.exit_code, kExpectedSuccessExitCode)
            << format_process_diagnostics("extract", extract_res);
        EXPECT_TRUE(cut_snap.is_unchanged());

        const fs::path stem_dir = extract_out_dir / cut_output.stem();
        ASSERT_NO_FATAL_FAILURE(verify_extract_image_detect_mosaic(
            stem_dir, kMainVideoWidth, kMainVideoHeight, kExtractImageCount));
    } else {
        const auto extract_res = run_tool(
            ToolId::kExtract,
            {"-i", test_support::path_to_utf8(cut_output),
             "-o", test_support::path_to_utf8(extract_out_dir),
             "--image", "3"},
            sandbox.path());
        ASSERT_FALSE(extract_res.timed_out) << format_process_diagnostics("extract", extract_res);
        ASSERT_EQ(extract_res.exit_code, kExpectedSuccessExitCode)
            << format_process_diagnostics("extract", extract_res);
        EXPECT_TRUE(cut_snap.is_unchanged());

        const fs::path image_dir = extract_out_dir / cut_output.stem() / "image";
        const auto image_files = test_support::list_regular_files(image_dir, ".jpg", "frame_");
        ASSERT_EQ(image_files.size(), kExtractImageCount);
        verify_all_jpegs_match_dimensions(image_files, kMainVideoWidth, kMainVideoHeight);
    }
}

TEST_F(SystemTest, TranscodeMixedFpsToExtractPipeline) {
    const fs::path mixed_fixture = test_support::require_fixture(test_support::kFixtureMixedFpsDir);
    ASSERT_TRUE(fs::is_directory(mixed_fixture));

    const test_support::ScopedTempDir sandbox("st_transcode_extract");
    const fs::path mixed_in_dir = sandbox.create_subdir("mixed_in");
    const fs::path transcode_out_dir = sandbox.create_subdir("transcode_out");
    const fs::path frames_out_dir = sandbox.create_subdir("frames_out");

    const auto source_snaps = copy_directory_mp4s(mixed_fixture, mixed_in_dir);
    ASSERT_GE(source_snaps.size(), kTranscodeMinInputClips);

    const auto tx_res = run_tool(
        ToolId::kTranscode,
        {"-i", test_support::path_to_utf8(mixed_in_dir),
         "-o", test_support::path_to_utf8(transcode_out_dir),
         "-e", "libx264", "-p", "ultrafast", "-q", "28"},
        sandbox.path());
    ASSERT_FALSE(tx_res.timed_out) << format_process_diagnostics("transcode", tx_res);
    ASSERT_EQ(tx_res.exit_code, kExpectedSuccessExitCode)
        << format_process_diagnostics("transcode", tx_res);

    EXPECT_EQ(test_support::list_all_entries(transcode_out_dir).size(), 1u);
    const auto tx_files =
        test_support::list_regular_files(transcode_out_dir, ".mp4", "transcoded_");
    ASSERT_EQ(tx_files.size(), 1u);

    const fs::path& transcoded_video = tx_files.front();
    test_support::MediaExpectation tx_expected;
    tx_expected.video_codec = "h264";
    tx_expected.audio_codec = "aac";
    tx_expected.has_video = true;
    tx_expected.has_audio = true;
    tx_expected.expected_fps = kExpectedFps;
    tx_expected.fps_tolerance = kFpsTolerance;
    tx_expected.expected_duration_sec = kTranscodeExpectedDurationSec;
    tx_expected.duration_tolerance_sec = kTranscodeDurationTolSec;
    const av::MediaInfo tx_info = test_support::probe_valid_media(transcoded_video, tx_expected);
    ASSERT_TRUE(tx_info.ok);
    ASSERT_GT(tx_info.width, 0);
    ASSERT_GT(tx_info.height, 0);

    EXPECT_EQ(test_support::list_all_entries(mixed_in_dir).size(), source_snaps.size());
    assert_all_unchanged(source_snaps);

    const test_support::FileSnapshot tx_snap(transcoded_video);
    const auto extract_res = run_tool(
        ToolId::kExtract,
        {"-i", test_support::path_to_utf8(transcoded_video),
         "-o", test_support::path_to_utf8(frames_out_dir),
         "--image", "4"},
        sandbox.path());
    ASSERT_FALSE(extract_res.timed_out) << format_process_diagnostics("extract", extract_res);
    ASSERT_EQ(extract_res.exit_code, kExpectedSuccessExitCode)
        << format_process_diagnostics("extract", extract_res);
    EXPECT_TRUE(tx_snap.is_unchanged());

    const fs::path image_dir = frames_out_dir / transcoded_video.stem() / "image";
    EXPECT_EQ(test_support::list_all_entries(image_dir).size(), kTranscodeExtractCount);
    const auto extracted_frames = test_support::list_regular_files(image_dir, ".jpg", "frame_");
    ASSERT_EQ(extracted_frames.size(), kTranscodeExtractCount);
    verify_all_jpegs_match_dimensions(extracted_frames, tx_info.width, tx_info.height);
}

TEST_F(SystemTest, RepeatRunIdempotenceAndFailureHygiene) {
    const fs::path main_fixture = test_support::require_fixture(test_support::kFixtureMainVideo);
    const fs::path clip_fixture = test_support::require_fixture(test_support::kFixtureUniformClip1);
    ASSERT_TRUE(fs::is_regular_file(main_fixture));
    ASSERT_TRUE(fs::is_regular_file(clip_fixture));

    const test_support::ScopedTempDir sandbox("st_idempotence_hygiene");
    const fs::path idemp_in_dir = sandbox.create_subdir("idemp_in");
    const fs::path idemp_out_dir = sandbox.create_subdir("idemp_out");

    const fs::path video_copy = idemp_in_dir / "capture.mp4";
    fs::copy_file(main_fixture, video_copy, fs::copy_options::overwrite_existing);
    const test_support::FileSnapshot video_snap(video_copy);

    const auto run1 = run_tool(
        ToolId::kExtract,
        {"-i", test_support::path_to_utf8(video_copy),
         "-o", test_support::path_to_utf8(idemp_out_dir),
         "--image-detect", "--mosaic", "2"},
        sandbox.path());
    ASSERT_FALSE(run1.timed_out) << format_process_diagnostics("extract (run 1)", run1);
    if (!host_has_sm80_nvidia_gpu()) {
        EXPECT_EQ(run1.exit_code, kExpectedFailureExitCode)
            << format_process_diagnostics("extract (no-gpu fail-fast)", run1);
        EXPECT_FALSE((run1.stdout_text + run1.stderr_text).empty());
        EXPECT_TRUE(test_support::list_all_entries(idemp_out_dir).empty());
        EXPECT_TRUE(video_snap.is_unchanged());
    } else {
        ASSERT_EQ(run1.exit_code, kExpectedSuccessExitCode)
            << format_process_diagnostics("extract (run 1)", run1);

        const fs::path detect_dir = idemp_out_dir / video_copy.stem() / "detect";
        const fs::path mosaics_dir = idemp_out_dir / video_copy.stem() / "mosaics";
        const auto striking_run1 = test_support::list_regular_files(detect_dir, ".jpg", "striking_");
        ASSERT_GE(striking_run1.size(), kExtractMosaicMinStriking);

        const fs::path mosaic_jpg = mosaics_dir / "mosaic.jpg";
        ASSERT_TRUE(fs::is_regular_file(mosaic_jpg));

        std::vector<PinnedArtifact> pinned;
        pinned.reserve(striking_run1.size() + 1u);
        for (const auto& frame : striking_run1) {
            pinned.push_back(pin_artifact(frame));
        }
        pinned.push_back(pin_artifact(mosaic_jpg));

        const std::string detect_hash_before =
            test_support::read_file_text(detect_dir / ".detect_hash");
        const std::string mosaic_hash_before =
            test_support::read_file_text(mosaics_dir / ".mosaic_hash");

        const auto run2 = run_tool(
            ToolId::kExtract,
            {"-i", test_support::path_to_utf8(video_copy),
             "-o", test_support::path_to_utf8(idemp_out_dir),
             "--image-detect", "--mosaic", "2"},
            sandbox.path());
        ASSERT_FALSE(run2.timed_out) << format_process_diagnostics("extract (run 2)", run2);
        ASSERT_EQ(run2.exit_code, kExpectedSuccessExitCode)
            << format_process_diagnostics("extract (run 2)", run2);

        const auto striking_run2 = test_support::list_regular_files(detect_dir, ".jpg", "striking_");
        EXPECT_EQ(striking_run2.size(), striking_run1.size());
        EXPECT_EQ(test_support::read_file_text(detect_dir / ".detect_hash"), detect_hash_before);
        EXPECT_EQ(test_support::read_file_text(mosaics_dir / ".mosaic_hash"), mosaic_hash_before);
        EXPECT_TRUE(video_snap.is_unchanged());

        for (const auto& artifact : pinned) {
            SCOPED_TRACE(test_support::path_to_utf8(artifact.path));
            ASSERT_TRUE(fs::is_regular_file(artifact.path));
            EXPECT_EQ(fs::last_write_time(artifact.path), artifact.pinned_mtime)
                << "Cached artifact was rewritten on identical repeat run";
            EXPECT_EQ(test_support::digest_file(artifact.path), artifact.digest)
                << "Cached artifact content changed on identical repeat run";
        }
    }

    const fs::path single_clip_dir = sandbox.create_subdir("single_clip");
    const fs::path concat_fail_out = sandbox.create_subdir("concat_fail_out");
    const fs::path single_clip = single_clip_dir / clip_fixture.filename();
    fs::copy_file(clip_fixture, single_clip, fs::copy_options::overwrite_existing);
    const test_support::FileSnapshot single_clip_snap(single_clip);

    const auto concat_fail = run_tool(
        ToolId::kConcat,
        {"-i", test_support::path_to_utf8(single_clip_dir),
         "-o", test_support::path_to_utf8(concat_fail_out)},
        sandbox.path());
    ASSERT_FALSE(concat_fail.timed_out) << format_process_diagnostics("concat_videos", concat_fail);
    EXPECT_EQ(concat_fail.exit_code, kExpectedFailureExitCode)
        << format_process_diagnostics("concat_videos", concat_fail);
    EXPECT_FALSE((concat_fail.stdout_text + concat_fail.stderr_text).empty())
        << "Failed concat_videos invocation must emit diagnostic output";
    EXPECT_TRUE(test_support::list_all_entries(concat_fail_out).empty())
        << "Failed concat_videos invocation must not create partial outputs";
    EXPECT_TRUE(single_clip_snap.is_unchanged());

    const fs::path cut_fail_out = sandbox.create_subdir("cut_fail_out");
    const fs::path missing_input = sandbox.child("nonexistent_input.mp4");
    const fs::path blocked_output = cut_fail_out / "should_not_exist.mp4";

    const auto cut_fail = run_tool(
        ToolId::kCut,
        {"-i", test_support::path_to_utf8(missing_input),
         "-o", test_support::path_to_utf8(blocked_output),
         "-s", "1", "-e", "2"},
        sandbox.path());
    ASSERT_FALSE(cut_fail.timed_out) << format_process_diagnostics("cut", cut_fail);
    EXPECT_EQ(cut_fail.exit_code, kExpectedFailureExitCode)
        << format_process_diagnostics("cut", cut_fail);
    EXPECT_FALSE((cut_fail.stdout_text + cut_fail.stderr_text).empty())
        << "Failed cut invocation must emit diagnostic output";
    EXPECT_TRUE(test_support::list_all_entries(cut_fail_out).empty())
        << "Failed cut invocation must not create partial outputs";
}

TEST_F(SystemTest, UnicodeNonAsciiPathsEndToEndPipeline) {
    const fs::path main_fixture = test_support::require_fixture(test_support::kFixtureMainVideo);
    const fs::path short_fixture = test_support::require_fixture(test_support::kFixtureUniformClip1);
    ASSERT_TRUE(fs::is_regular_file(main_fixture));
    ASSERT_TRUE(fs::is_regular_file(short_fixture));

    const test_support::ScopedTempDir sandbox("st_unicode_e2e");
    const test_support::ScopedTempDir frame_scratch("st_unicode_frames");
    const fs::path in_dir = sandbox.create_subdir(u8"in_café_動画");
    const fs::path parts_dir = sandbox.create_subdir(u8"parts_café_動画");
    const fs::path joined_dir = sandbox.create_subdir(u8"joined_café_動画");
    const fs::path cut_dir = sandbox.create_subdir(u8"cut_café_動画");
    const fs::path tx_dir = sandbox.create_subdir(u8"tx_café_動画");
    const fs::path ext_dir = sandbox.create_subdir(u8"ext_café_動画");

    const fs::path main_unicode =
        sandbox.copy_in(main_fixture, u8"in_café_動画/café_動画_2026-01-01 00-00-00.mp4");
    const fs::path short_unicode =
        sandbox.copy_in(short_fixture, u8"in_café_動画/café_short_動画.mp4");
    const std::array<test_support::FileSnapshot, kUnicodeInputCount> input_snaps{{
        test_support::FileSnapshot(main_unicode),
        test_support::FileSnapshot(short_unicode),
    }};

    const av::MediaInfo main_info =
        test_support::probe_valid_media(main_unicode, make_lossless_main_expectation());
    ASSERT_TRUE(main_info.ok);
    ASSERT_GT(main_info.duration_sec, kUnicodeSplitSecondSec + kUnicodeSplitPartTolSec);

    const av::MediaInfo short_info = test_support::probe_valid_media(short_unicode);
    ASSERT_TRUE(short_info.ok);
    ASSERT_GT(short_info.width, 0);
    ASSERT_GT(short_info.height, 0);
    ASSERT_GT(short_info.duration_sec, 0.0);

    const auto split_res = run_tool(
        ToolId::kSplit,
        {"-i", test_support::path_to_utf8(main_unicode),
         "-o", test_support::path_to_utf8(parts_dir),
         "-p", "4", "10"},
        sandbox.path());
    ASSERT_FALSE(split_res.timed_out) << format_process_diagnostics("split", split_res);
    ASSERT_EQ(split_res.exit_code, kExpectedSuccessExitCode)
        << format_process_diagnostics("split", split_res);

    EXPECT_EQ(test_support::list_all_entries(parts_dir).size(), kExpectedSplitPartCount);
    const auto parts = test_support::list_regular_files(parts_dir, ".mp4");
    ASSERT_EQ(parts.size(), kExpectedSplitPartCount);

    const std::array<double, kExpectedSplitPartCount> expected_part_durations{{
        kUnicodeSplitFirstSec,
        kUnicodeSplitSecondSec - kUnicodeSplitFirstSec,
        main_info.duration_sec - kUnicodeSplitSecondSec,
    }};

    double sum_part_durations = 0.0;
    std::vector<test_support::FileSnapshot> part_snaps;
    part_snaps.reserve(parts.size());

    for (std::size_t idx = 0; idx < parts.size(); ++idx) {
        const auto& part = parts[idx];
        SCOPED_TRACE(test_support::path_to_utf8(part));

        const std::string expected_prefix = std::format(
            "{}_part{}_", test_support::path_to_utf8(main_unicode.stem()), idx + 1u);
        const std::string part_filename = test_support::path_to_utf8(part.filename());
        EXPECT_TRUE(part_filename.starts_with(expected_prefix))
            << "Unexpected Unicode split part filename: " << part_filename;

        const av::MediaInfo part_info = test_support::probe_valid_media(
            part,
            make_lossless_main_expectation(expected_part_durations[idx], kUnicodeSplitPartTolSec));
        ASSERT_TRUE(part_info.ok);

        sum_part_durations += part_info.duration_sec;
        part_snaps.emplace_back(part);
    }

    const auto concat_res = run_tool(
        ToolId::kConcat,
        {"-i", test_support::path_to_utf8(parts_dir),
         "-o", test_support::path_to_utf8(joined_dir)},
        sandbox.path());
    ASSERT_FALSE(concat_res.timed_out) << format_process_diagnostics("concat_videos", concat_res);
    ASSERT_EQ(concat_res.exit_code, kExpectedSuccessExitCode)
        << format_process_diagnostics("concat_videos", concat_res);

    EXPECT_EQ(test_support::list_all_entries(joined_dir).size(), 1u);
    const auto joined_files = test_support::list_regular_files(joined_dir, ".mp4", "concatenated_");
    ASSERT_EQ(joined_files.size(), 1u);

    const fs::path& joined_video = joined_files.front();
    const av::MediaInfo joined_info = test_support::probe_valid_media(
        joined_video,
        make_lossless_main_expectation(main_info.duration_sec, kUnicodeRoundTripTolSec));
    ASSERT_TRUE(joined_info.ok);
    EXPECT_NEAR(joined_info.duration_sec, sum_part_durations, kSplitSumMatchTolSec);
    ASSERT_NO_FATAL_FAILURE(test_support::verify_decodable_frame_at(
        joined_video, kFrameProbeStartSec, frame_scratch, "unicode_joined.jpg"));
    assert_all_unchanged(part_snaps);

    const fs::path cut_output = cut_dir / test_support::path_from_u8(u8"結果_café.mp4");
    const auto cut_res = run_tool(
        ToolId::kCut,
        {"-i", test_support::path_to_utf8(main_unicode),
         "-o", test_support::path_to_utf8(cut_output),
         "-s", "2", "-e", "5"},
        sandbox.path());
    ASSERT_FALSE(cut_res.timed_out) << format_process_diagnostics("cut", cut_res);
    ASSERT_EQ(cut_res.exit_code, kExpectedSuccessExitCode)
        << format_process_diagnostics("cut", cut_res);

    EXPECT_EQ(test_support::list_all_entries(cut_dir).size(), 1u);
    auto cut_expected = make_lossless_main_expectation(
        main_info.duration_sec - kUnicodeCutRemovedSec, kCutDurationTolSec);
    cut_expected.expected_fps = std::nullopt;
    const av::MediaInfo cut_info = test_support::probe_valid_media(cut_output, cut_expected);
    ASSERT_TRUE(cut_info.ok);
    EXPECT_LT(cut_info.duration_sec, main_info.duration_sec - kUnicodeCutMinShortenSec);
    ASSERT_NO_FATAL_FAILURE(test_support::verify_decodable_frame_at(
        cut_output, kCutProbeStartSec, frame_scratch, "unicode_cut.jpg"));

    const auto tx_res = run_tool(
        ToolId::kTranscode,
        {"-i", test_support::path_to_utf8(short_unicode),
         "-o", test_support::path_to_utf8(tx_dir),
         "-e", "libx264", "-p", "ultrafast", "-q", "28"},
        sandbox.path());
    ASSERT_FALSE(tx_res.timed_out) << format_process_diagnostics("transcode", tx_res);
    ASSERT_EQ(tx_res.exit_code, kExpectedSuccessExitCode)
        << format_process_diagnostics("transcode", tx_res);

    EXPECT_EQ(test_support::list_all_entries(tx_dir).size(), 1u);
    const auto tx_files = test_support::list_regular_files(tx_dir, ".mp4", "transcoded_");
    ASSERT_EQ(tx_files.size(), 1u);

    test_support::MediaExpectation tx_expected;
    tx_expected.video_codec = "h264";
    tx_expected.audio_codec = "aac";
    tx_expected.width = short_info.width;
    tx_expected.height = short_info.height;
    tx_expected.has_video = true;
    tx_expected.has_audio = true;
    tx_expected.expected_duration_sec = short_info.duration_sec;
    tx_expected.duration_tolerance_sec = kTranscodeDurationTolSec;
    const av::MediaInfo tx_info = test_support::probe_valid_media(tx_files.front(), tx_expected);
    ASSERT_TRUE(tx_info.ok);
    ASSERT_NO_FATAL_FAILURE(test_support::verify_decodable_frame_at(
        tx_files.front(), kFrameProbeStartSec, frame_scratch, "unicode_tx.jpg"));

    if (host_has_sm80_nvidia_gpu()) {
        const auto ext_res = run_tool(
            ToolId::kExtract,
            {"-i", test_support::path_to_utf8(main_unicode),
             "-o", test_support::path_to_utf8(ext_dir),
             "--image", "3", "--image-detect", "--mosaic", "2"},
            sandbox.path());
        ASSERT_FALSE(ext_res.timed_out) << format_process_diagnostics("extract", ext_res);
        ASSERT_EQ(ext_res.exit_code, kExpectedSuccessExitCode)
            << format_process_diagnostics("extract", ext_res);

        const fs::path stem_dir = ext_dir / main_unicode.stem();
        ASSERT_NO_FATAL_FAILURE(verify_extract_image_detect_mosaic(
            stem_dir, kMainVideoWidth, kMainVideoHeight, kExtractImageCount));
        assert_no_temp_dirs_recursive(ext_dir);
    } else {
        const auto ext_res = run_tool(
            ToolId::kExtract,
            {"-i", test_support::path_to_utf8(main_unicode),
             "-o", test_support::path_to_utf8(ext_dir),
             "--image", "3"},
            sandbox.path());
        ASSERT_FALSE(ext_res.timed_out) << format_process_diagnostics("extract", ext_res);
        ASSERT_EQ(ext_res.exit_code, kExpectedSuccessExitCode)
            << format_process_diagnostics("extract", ext_res);

        const fs::path image_dir = ext_dir / main_unicode.stem() / "image";
        const auto image_files = test_support::list_regular_files(image_dir, ".jpg", "frame_");
        ASSERT_EQ(image_files.size(), kExtractImageCount);
        verify_all_jpegs_match_dimensions(image_files, kMainVideoWidth, kMainVideoHeight);
        assert_no_temp_dirs_recursive(ext_dir);
    }

    EXPECT_EQ(test_support::list_all_entries(in_dir).size(), input_snaps.size());
    assert_all_unchanged(input_snaps);
}

TEST_F(SystemTest, AudioLessTranscodeEndToEndPipeline) {
    const fs::path mixed_fixture = test_support::require_fixture(test_support::kFixtureMixedFpsDir);
    ASSERT_TRUE(fs::is_directory(mixed_fixture));

    const auto mixed_sources = test_support::list_regular_files(mixed_fixture, ".mp4");
    ASSERT_GE(mixed_sources.size(), kTranscodeMinInputClips);

    const test_support::ScopedTempDir sandbox("st_audioless_transcode");
    const test_support::ScopedTempDir frame_scratch("st_audioless_frames");
    const fs::path silent_in_dir = sandbox.create_subdir("silent_in");
    const fs::path single_out_dir = sandbox.create_subdir("single_out");
    const fs::path multi_out_dir = sandbox.create_subdir("multi_out");
    const fs::path extract_out_dir = sandbox.create_subdir("extract_out");

    std::vector<fs::path> silent_clips;
    std::vector<av::MediaInfo> silent_infos;
    std::vector<test_support::FileSnapshot> silent_snaps;
    silent_clips.reserve(mixed_sources.size());
    silent_infos.reserve(mixed_sources.size());
    silent_snaps.reserve(mixed_sources.size());

    for (const auto& src : mixed_sources) {
        const fs::path dst = silent_in_dir / src.filename();
        const av::MediaInfo info = generate_silent_clip(src, dst);
        ASSERT_TRUE(info.ok);
        ASSERT_TRUE(info.has_video);
        ASSERT_FALSE(info.has_audio);
        ASSERT_TRUE(info.audio_codec.empty());
        ASSERT_GT(info.width, 0);
        ASSERT_GT(info.height, 0);
        silent_clips.push_back(dst);
        silent_infos.push_back(info);
        silent_snaps.emplace_back(dst);
    }

    const fs::path& first_silent = silent_clips.front();
    const av::MediaInfo& first_silent_info = silent_infos.front();

    const auto single_res = run_tool(
        ToolId::kTranscode,
        {"-i", test_support::path_to_utf8(first_silent),
         "-o", test_support::path_to_utf8(single_out_dir),
         "-e", "libx264", "-p", "ultrafast", "-q", "28"},
        sandbox.path());
    ASSERT_FALSE(single_res.timed_out) << format_process_diagnostics("transcode (single silent)", single_res);
    ASSERT_EQ(single_res.exit_code, kExpectedSuccessExitCode)
        << format_process_diagnostics("transcode (single silent)", single_res);

    EXPECT_EQ(test_support::list_all_entries(single_out_dir).size(), 1u);
    const auto single_files =
        test_support::list_regular_files(single_out_dir, ".mp4", "transcoded_");
    ASSERT_EQ(single_files.size(), 1u);

    test_support::MediaExpectation single_expected;
    single_expected.video_codec = "h264";
    single_expected.width = first_silent_info.width;
    single_expected.height = first_silent_info.height;
    single_expected.has_video = true;
    single_expected.has_audio = false;
    single_expected.expected_duration_sec = first_silent_info.duration_sec;
    single_expected.duration_tolerance_sec = kTranscodeDurationTolSec;
    const av::MediaInfo single_info =
        test_support::probe_valid_media(single_files.front(), single_expected);
    ASSERT_TRUE(single_info.ok);
    EXPECT_TRUE(single_info.audio_codec.empty());
    ASSERT_NO_FATAL_FAILURE(test_support::verify_decodable_frame_at(
        single_files.front(), kFrameProbeStartSec, frame_scratch, "silent_single.jpg"));

    const auto multi_res = run_tool(
        ToolId::kTranscode,
        {"-i", test_support::path_to_utf8(silent_in_dir),
         "-o", test_support::path_to_utf8(multi_out_dir),
         "-e", "libx264", "-p", "ultrafast", "-q", "28"},
        sandbox.path());
    ASSERT_FALSE(multi_res.timed_out) << format_process_diagnostics("transcode (multi silent)", multi_res);
    ASSERT_EQ(multi_res.exit_code, kExpectedSuccessExitCode)
        << format_process_diagnostics("transcode (multi silent)", multi_res);

    EXPECT_EQ(test_support::list_all_entries(multi_out_dir).size(), 1u);
    const auto multi_files =
        test_support::list_regular_files(multi_out_dir, ".mp4", "transcoded_");
    ASSERT_EQ(multi_files.size(), 1u);

    const fs::path& silent_multi_video = multi_files.front();
    test_support::MediaExpectation multi_expected;
    multi_expected.video_codec = "h264";
    multi_expected.width = first_silent_info.width;
    multi_expected.height = first_silent_info.height;
    multi_expected.has_video = true;
    multi_expected.has_audio = false;
    multi_expected.expected_fps = kExpectedFps;
    multi_expected.fps_tolerance = kFpsTolerance;
    multi_expected.expected_duration_sec = kTranscodeExpectedDurationSec;
    multi_expected.duration_tolerance_sec = kTranscodeDurationTolSec;
    const av::MediaInfo multi_info =
        test_support::probe_valid_media(silent_multi_video, multi_expected);
    ASSERT_TRUE(multi_info.ok);
    EXPECT_TRUE(multi_info.audio_codec.empty());

    const double late_ts =
        std::max(kFrameProbeStartSec, multi_info.duration_sec - kFrameProbeEndMarginSec);
    ASSERT_NO_FATAL_FAILURE(test_support::verify_decodable_frame_at(
        silent_multi_video, kFrameProbeStartSec, frame_scratch, "silent_multi_start.jpg"));
    ASSERT_NO_FATAL_FAILURE(test_support::verify_decodable_frame_at(
        silent_multi_video, late_ts, frame_scratch, "silent_multi_end.jpg"));

    const test_support::FileSnapshot multi_snap(silent_multi_video);
    const auto extract_res = run_tool(
        ToolId::kExtract,
        {"-i", test_support::path_to_utf8(silent_multi_video),
         "-o", test_support::path_to_utf8(extract_out_dir),
         "--image", "3"},
        sandbox.path());
    ASSERT_FALSE(extract_res.timed_out) << format_process_diagnostics("extract (silent)", extract_res);
    ASSERT_EQ(extract_res.exit_code, kExpectedSuccessExitCode)
        << format_process_diagnostics("extract (silent)", extract_res);
    EXPECT_TRUE(multi_snap.is_unchanged());

    const fs::path image_dir = extract_out_dir / silent_multi_video.stem() / "image";
    EXPECT_EQ(test_support::list_all_entries(image_dir).size(), kSilentExtractImageCount);
    const auto extracted_frames = test_support::list_regular_files(image_dir, ".jpg", "frame_");
    ASSERT_EQ(extracted_frames.size(), kSilentExtractImageCount);
    verify_all_jpegs_match_dimensions(extracted_frames, multi_info.width, multi_info.height);

    EXPECT_EQ(test_support::list_all_entries(silent_in_dir).size(), silent_snaps.size());
    assert_all_unchanged(silent_snaps);
}

TEST_F(SystemTest, ConcatMismatchedStreamsFailsCleanlyWithDiagnostic) {
    const fs::path hevc_fixture = test_support::require_fixture(test_support::kFixtureMainVideo);
    const fs::path h264_fixture = test_support::require_fixture(test_support::kFixtureUniformClip1);
    ASSERT_TRUE(fs::is_regular_file(hevc_fixture));
    ASSERT_TRUE(fs::is_regular_file(h264_fixture));

    const test_support::ScopedTempDir sandbox("st_concat_mismatch");
    const fs::path in_dir = sandbox.create_subdir("in");
    const fs::path out_dir = sandbox.create_subdir("out");

    const fs::path first_clip = sandbox.copy_in(hevc_fixture, "in/2026-01-01 00-00-00.mp4");
    const fs::path second_clip = sandbox.copy_in(h264_fixture, "in/2026-01-02 00-00-00.mp4");
    const std::array<test_support::FileSnapshot, kMismatchInputCount> input_snaps{{
        test_support::FileSnapshot(first_clip),
        test_support::FileSnapshot(second_clip),
    }};

    const av::MediaInfo first_info = test_support::probe_valid_media(first_clip);
    const av::MediaInfo second_info = test_support::probe_valid_media(second_clip);
    ASSERT_TRUE(first_info.ok);
    ASSERT_TRUE(second_info.ok);
    ASSERT_NE(first_info.video_codec, second_info.video_codec)
        << "Precondition failed: mismatch fixtures must carry distinct video codecs";

    const auto res = run_tool(
        ToolId::kConcat,
        {"-i", test_support::path_to_utf8(in_dir),
         "-o", test_support::path_to_utf8(out_dir)},
        sandbox.path());
    ASSERT_FALSE(res.timed_out) << format_process_diagnostics("concat_videos", res);
    EXPECT_EQ(res.exit_code, kExpectedFailureExitCode)
        << format_process_diagnostics("concat_videos", res);
    EXPECT_TRUE(!res.stderr_text.empty() || !res.stdout_text.empty())
        << "Failed concat_videos invocation must emit diagnostic output";

    const std::string combined_output = res.stdout_text + "\n" + res.stderr_text;
    EXPECT_TRUE(contains_any_case_insensitive(combined_output, kStreamMismatchDiagnosticTerms))
        << "Expected stream incompatibility diagnostic in concat_videos output:\n"
        << format_process_diagnostics("concat_videos", res);
    EXPECT_TRUE(test_support::list_all_entries(out_dir).empty())
        << "Failed concat_videos invocation must not leave partial output files";
    EXPECT_EQ(test_support::list_all_entries(in_dir).size(), input_snaps.size());
    assert_all_unchanged(input_snaps);
}

TEST_F(SystemTest, ExtractPromptAndMosaicEndToEndAndReplayIdempotency) {
    const fs::path main_fixture = test_support::require_fixture(test_support::kFixtureMainVideo);
    ASSERT_TRUE(fs::is_regular_file(main_fixture));

    const test_support::ScopedTempDir sandbox("st_extract_prompt_mosaic");
    const fs::path in_dir = sandbox.create_subdir("in");
    const fs::path out_dir = sandbox.create_subdir("out");
    const fs::path bad_out_dir = sandbox.create_subdir("bad_out");

    const fs::path video_copy = in_dir / "gameplay_capture.mp4";
    fs::copy_file(main_fixture, video_copy, fs::copy_options::overwrite_existing);
    const test_support::FileSnapshot video_snap(video_copy);

    const av::MediaInfo src_info =
        test_support::probe_valid_media(video_copy, make_lossless_main_expectation());
    ASSERT_TRUE(src_info.ok);

    // Shipped binary validation guard: whitespace-only --prompt fails fast with exit 1 and 0 files.
    const auto bad_prompt_res = run_tool(
        ToolId::kExtract,
        {"-i", test_support::path_to_utf8(video_copy),
         "-o", test_support::path_to_utf8(bad_out_dir),
         "--prompt", "   \t  "},
        sandbox.path());
    ASSERT_FALSE(bad_prompt_res.timed_out)
        << format_process_diagnostics("extract (blank prompt)", bad_prompt_res);
    EXPECT_EQ(bad_prompt_res.exit_code, kExpectedFailureExitCode)
        << format_process_diagnostics("extract (blank prompt)", bad_prompt_res);
    EXPECT_FALSE((bad_prompt_res.stdout_text + bad_prompt_res.stderr_text).empty());
    EXPECT_TRUE(test_support::list_all_entries(bad_out_dir).empty());
    EXPECT_TRUE(video_snap.is_unchanged());

    const auto run1 = run_tool(
        ToolId::kExtract,
        {"-i", test_support::path_to_utf8(video_copy),
         "-o", test_support::path_to_utf8(out_dir),
         "--prompt", "vibrant dramatic action scene",
         "--negative-prompt", "pause menu inventory blurry screen",
         "--mosaic", "2", "1"},
        sandbox.path());
    ASSERT_FALSE(run1.timed_out)
        << format_process_diagnostics("extract (--prompt --mosaic run 1)", run1);

    if (!host_has_sm80_nvidia_gpu()) {
        EXPECT_EQ(run1.exit_code, kExpectedFailureExitCode)
            << format_process_diagnostics("extract (no-gpu fail-fast)", run1);
        EXPECT_FALSE((run1.stdout_text + run1.stderr_text).empty());
        EXPECT_TRUE(test_support::list_all_entries(out_dir).empty());
        EXPECT_TRUE(video_snap.is_unchanged());
        GTEST_SKIP() << "Skipping live GPU StrikeMamba-XL ST: Windows NVIDIA CUDA GPU (SM >= 8.0) "
                        "not present on host (fail-fast exit=1 verified)";
    }

    ASSERT_EQ(run1.exit_code, kExpectedSuccessExitCode)
        << format_process_diagnostics("extract (--prompt --mosaic run 1)", run1);
    assert_no_temp_dirs_recursive(out_dir);
    EXPECT_TRUE(video_snap.is_unchanged());

    const fs::path stem_dir = out_dir / video_copy.stem();
    const fs::path detect_dir = stem_dir / "detect";
    const fs::path mosaics_dir = stem_dir / "mosaics";
    const fs::path detect_hash_file = detect_dir / ".detect_hash";
    const fs::path mosaic_jpg = mosaics_dir / "mosaic.jpg";
    const fs::path mosaic_hash_file = mosaics_dir / ".mosaic_hash";

    // Sweep 100% of emitted striking_*.jpg frames against JPEG SOI + 1920x1080 BGR invariants.
    const auto striking_run1 = test_support::list_regular_files(detect_dir, ".jpg", "striking_");
    ASSERT_GE(striking_run1.size(), kExtractMosaicMinStriking);
    ASSERT_LE(striking_run1.size(), kMaxStrikingFrames);
    EXPECT_EQ(test_support::list_all_entries(detect_dir).size(), striking_run1.size() + 1u);
    for (const auto& jpg : striking_run1) {
        SCOPED_TRACE(test_support::path_to_utf8(jpg));
        const auto raw = test_support::read_file_bytes(jpg);
        ASSERT_GE(raw.size(), 4u);
        EXPECT_EQ(std::to_integer<unsigned>(raw[0]), 0xFFu);
        EXPECT_EQ(std::to_integer<unsigned>(raw[1]), 0xD8u);
        const cv::Mat img = decode_and_verify_jpeg(jpg, src_info.width, src_info.height);
        ASSERT_FALSE(img.empty());
        cv::Scalar mean_v;
        cv::Scalar std_v;
        cv::meanStdDev(img, mean_v, std_v);
        EXPECT_GT(std::max({std_v[0], std_v[1], std_v[2]}), 0.0);
    }

    // Configured .detect_hash must contain N + 1 valid lines starting with __config__:<64hex>.
    ASSERT_TRUE(fs::is_regular_file(detect_hash_file));
    const std::string detect_hash_text = test_support::read_file_text(detect_hash_file);
    EXPECT_TRUE(is_valid_dir_fingerprint(detect_hash_text, striking_run1.size() + 1u))
        << "Invalid configured .detect_hash:\n"
        << detect_hash_text;
    EXPECT_TRUE(trim_ascii(detect_hash_text).starts_with("__config__:"))
        << "Expected __config__: prefix in .detect_hash:\n"
        << detect_hash_text;

    // Verify 1920x1080 mosaic.jpg & .mosaic_hash.
    EXPECT_EQ(test_support::list_all_entries(mosaics_dir).size(), kMosaicDirExpectedEntries);
    ASSERT_TRUE(fs::is_regular_file(mosaic_hash_file));
    const std::string mosaic_hash_text = test_support::read_file_text(mosaic_hash_file);
    EXPECT_FALSE(trim_ascii(mosaic_hash_text).empty());
    const cv::Mat mosaic = decode_and_verify_jpeg(mosaic_jpg, kMainVideoWidth, kMainVideoHeight);
    ASSERT_FALSE(mosaic.empty());
    cv::Scalar m_mean;
    cv::Scalar m_std;
    cv::meanStdDev(mosaic, m_mean, m_std);
    EXPECT_GT(std::max({m_std[0], m_std[1], m_std[2]}), kMosaicMinStdDev);

    // Immediate second run must achieve 0-rework replay idempotency across 100% of artifacts.
    std::vector<PinnedArtifact> pinned;
    pinned.reserve(striking_run1.size() + 1u);
    for (const auto& frame : striking_run1) {
        pinned.push_back(pin_artifact(frame));
    }
    pinned.push_back(pin_artifact(mosaic_jpg));

    const auto run2 = run_tool(
        ToolId::kExtract,
        {"-i", test_support::path_to_utf8(video_copy),
         "-o", test_support::path_to_utf8(out_dir),
         "--prompt", "vibrant dramatic action scene",
         "--negative-prompt", "pause menu inventory blurry screen",
         "--mosaic", "2", "1"},
        sandbox.path());
    ASSERT_FALSE(run2.timed_out)
        << format_process_diagnostics("extract (--prompt --mosaic run 2)", run2);
    ASSERT_EQ(run2.exit_code, kExpectedSuccessExitCode)
        << format_process_diagnostics("extract (--prompt --mosaic run 2)", run2);

    EXPECT_EQ(test_support::list_regular_files(detect_dir, ".jpg", "striking_"), striking_run1);
    EXPECT_EQ(test_support::read_file_text(detect_hash_file), detect_hash_text);
    EXPECT_EQ(test_support::read_file_text(mosaic_hash_file), mosaic_hash_text);
    EXPECT_TRUE(video_snap.is_unchanged());

    for (const auto& artifact : pinned) {
        SCOPED_TRACE(test_support::path_to_utf8(artifact.path));
        ASSERT_TRUE(fs::is_regular_file(artifact.path));
        EXPECT_EQ(fs::last_write_time(artifact.path), artifact.pinned_mtime)
            << "Artifact rewritten on identical --prompt --mosaic replay";
        EXPECT_EQ(test_support::digest_file(artifact.path), artifact.digest)
            << "Artifact bytes changed on identical --prompt --mosaic replay";
    }
}

#ifdef _WIN32
TEST_F(SystemTest, ExtractCompanionModelDllIsolationAndMissingDllFailFast) {
    constexpr std::size_t kIsolatedImageCount = 2u;

    const fs::path main_fixture = test_support::require_fixture(test_support::kFixtureMainVideo);
    ASSERT_TRUE(fs::is_regular_file(main_fixture));

    const fs::path packaged_extract = resolve_tool(ToolId::kExtract);
    ASSERT_TRUE(fs::is_regular_file(packaged_extract))
        << format_missing_tool_diagnostic("extract", packaged_extract);
    EXPECT_LT(fs::file_size(packaged_extract), kMaxSlimExtractBytes);
    ASSERT_TRUE(fs::is_regular_file(packaged_extract.parent_path() / "strikemamba_model.dll"));

    const test_support::ScopedTempDir sandbox("st_extract_dll_isolation");
    const fs::path isolated_bin_dir = sandbox.create_subdir("isolated_bin");
    const fs::path in_dir = sandbox.create_subdir("in");
    const fs::path image_out_dir = sandbox.create_subdir("image_out");
    const fs::path detect_out_dir = sandbox.create_subdir("detect_out");

    // Copy ONLY extract.exe without strikemamba_model.dll (with PATH cleared at spawn)
    // to prove zero static PE import dependency and graceful lazy-load failure.
    const fs::path isolated_extract = isolated_bin_dir / "extract.exe";
    fs::copy_file(packaged_extract, isolated_extract, fs::copy_options::overwrite_existing);
    ASSERT_FALSE(fs::exists(isolated_bin_dir / "strikemamba_model.dll"));

    const fs::path video_copy = in_dir / "clip.mp4";
    fs::copy_file(main_fixture, video_copy, fs::copy_options::overwrite_existing);
    const test_support::FileSnapshot video_snap(video_copy);

    const av::MediaInfo src_info =
        test_support::probe_valid_media(video_copy, make_lossless_main_expectation());
    ASSERT_TRUE(src_info.ok);

    // (a) Non-neural --image 2 succeeds without strikemamba_model.dll and emits valid JPEGs.
    const std::array<std::string, 6> image_args{{
        "-i",
        test_support::path_to_utf8(video_copy),
        "-o",
        test_support::path_to_utf8(image_out_dir),
        "--image",
        "2",
    }};
    const auto image_res = test_support::run_process(
        isolated_extract,
        std::span<const std::string>{image_args},
        isolated_process_options(sandbox.path()));
    ASSERT_FALSE(image_res.timed_out)
        << format_process_diagnostics("isolated extract --image 2", image_res);
    ASSERT_EQ(image_res.exit_code, kExpectedSuccessExitCode)
        << format_process_diagnostics("isolated extract --image 2", image_res);
    EXPECT_TRUE(video_snap.is_unchanged());
    assert_no_temp_dirs_recursive(image_out_dir);

    const fs::path extracted_image_dir = image_out_dir / video_copy.stem() / "image";
    EXPECT_EQ(test_support::list_all_entries(extracted_image_dir).size(), kIsolatedImageCount);
    const auto image_files =
        test_support::list_regular_files(extracted_image_dir, ".jpg", "frame_");
    ASSERT_EQ(image_files.size(), kIsolatedImageCount);
    for (const auto& jpg : image_files) {
        SCOPED_TRACE(test_support::path_to_utf8(jpg));
        const auto raw = test_support::read_file_bytes(jpg);
        ASSERT_GE(raw.size(), 4u);
        EXPECT_EQ(std::to_integer<unsigned>(raw[0]), 0xFFu);
        EXPECT_EQ(std::to_integer<unsigned>(raw[1]), 0xD8u);
        const cv::Mat decoded = decode_and_verify_jpeg(jpg, src_info.width, src_info.height);
        ASSERT_FALSE(decoded.empty());
        cv::Scalar mean_v;
        cv::Scalar std_v;
        cv::meanStdDev(decoded, mean_v, std_v);
        EXPECT_GT(std::max({std_v[0], std_v[1], std_v[2]}), 0.0);
    }

    // (b) Default --image-detect without strikemamba_model.dll fails fast (exit 1)
    // with a clear error diagnostic and zero detect/ directory or frames created.
    const std::array<std::string, 5> detect_args{{
        "-i",
        test_support::path_to_utf8(video_copy),
        "-o",
        test_support::path_to_utf8(detect_out_dir),
        "--image-detect",
    }};
    const auto detect_res = test_support::run_process(
        isolated_extract,
        std::span<const std::string>{detect_args},
        isolated_process_options(sandbox.path()));
    ASSERT_FALSE(detect_res.timed_out)
        << format_process_diagnostics("isolated extract --image-detect", detect_res);
    EXPECT_EQ(detect_res.exit_code, kExpectedFailureExitCode)
        << format_process_diagnostics("isolated extract --image-detect", detect_res);
    EXPECT_TRUE(video_snap.is_unchanged());

    const std::string combined_diag = detect_res.stdout_text + "\n" + detect_res.stderr_text;
    EXPECT_FALSE(trim_ascii(combined_diag).empty());
    EXPECT_TRUE(contains_case_insensitive(combined_diag, "StrikeMamba-XL"))
        << format_process_diagnostics("isolated extract --image-detect", detect_res);

    const fs::path detect_subdir = detect_out_dir / video_copy.stem() / "detect";
    EXPECT_FALSE(fs::exists(detect_subdir))
        << "Missing strikemamba_model.dll must not create detect/ output directory: "
        << test_support::path_to_utf8(detect_subdir);

    if (host_has_sm80_nvidia_gpu()) {
        EXPECT_TRUE(contains_case_insensitive(combined_diag, "strikemamba_model.dll"))
            << "Expected missing strikemamba_model.dll diagnostic on SM >= 8.0 GPU:\n"
            << format_process_diagnostics("isolated extract --image-detect", detect_res);
        EXPECT_TRUE(test_support::list_all_entries(detect_out_dir / video_copy.stem()).empty());
    } else {
        EXPECT_TRUE(test_support::list_all_entries(detect_out_dir).empty());
    }
}
#endif

[[nodiscard]] bool encode_st_frames_to_mp4(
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
        {"crf", "16"},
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

void draw_st_cjk_glyph(cv::Mat& canvas,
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

    switch (glyph_id & 3) {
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
        default:  // 京
            seg(12, 2, 12, 5);
            seg(3, 5, 21, 5);
            box(6, 8, 18, 13);
            seg(12, 13, 12, 21);
            seg(7, 16, 4, 21);
            seg(17, 16, 20, 21);
            break;
    }
}

TEST_F(SystemTest, NeuralVisionEndToEndCutSplitAndBilingualExtractPipeline) {
    constexpr int kFps = 10;
    constexpr int kWidth = 640;
    constexpr int kHeight = 360;
    const cv::Rect kCrispCheckerRoi(16, 16, 112, 96);
    const cv::Rect kTextBannerRoi(110, 270, 420, 58);

    const test_support::ScopedTempDir sandbox("st_neural_vision_e2e");
    const test_support::ScopedTempDir frame_scratch("st_neural_vision_frames");

    // Build a 10.0s (100 frames @ 10 fps) multi-purpose clip:
    //   [0.0..3.0s): Warm red/gold moving scene + crisp top-left checker + EN text "STAGE ONE"
    //   [3.0..5.0s): Pure black dead-air transition [2.0s]
    //   [5.0..7.5s): Ocean blue moving scene + crisp top-left checker + EN text "STAGE ONE" (dedup!)
    //   [7.5..10.0s): Emerald green moving scene + crisp top-left checker + JP Kanji banner
    std::vector<cv::Mat> frames;
    frames.reserve(100);
    for (int f = 0; f < 100; ++f) {
        const double t = static_cast<double>(f) / static_cast<double>(kFps);
        cv::Mat img(kHeight, kWidth, CV_8UC3);
        if (t >= 3.0 && t < 5.0) {
            img.setTo(cv::Scalar(2, 2, 2));
        } else {
            for (int r = 0; r < kHeight; ++r) {
                auto* row = img.ptr<cv::Vec3b>(r);
                for (int c = 0; c < kWidth; ++c) {
                    if (t < 3.0) {
                        const bool b = (((r + c + f * 11) / 20) % 2) == 0;
                        row[c] = b ? cv::Vec3b(30, 70, 230) : cv::Vec3b(40, 195, 250);
                    } else if (t < 7.5) {
                        const bool b = (((c + f * 13) / 18) % 2) == 0;
                        row[c] = b ? cv::Vec3b(230, 85, 25) : cv::Vec3b(245, 210, 50);
                    } else {
                        const bool b = (((r + f * 9) / 20) % 2) == 0;
                        row[c] = b ? cv::Vec3b(62, 48, 72) : cv::Vec3b(42, 34, 52);
                    }
                }
            }
            for (int r = kCrispCheckerRoi.y; r < kCrispCheckerRoi.y + kCrispCheckerRoi.height; ++r) {
                auto* row = img.ptr<cv::Vec3b>(r);
                for (int c = kCrispCheckerRoi.x;
                     c < kCrispCheckerRoi.x + kCrispCheckerRoi.width;
                     ++c) {
                    const bool even = (((r / 16) + (c / 16)) % 2) == 0;
                    row[c] = even ? cv::Vec3b(25, 25, 235) : cv::Vec3b(235, 235, 25);
                }
            }
            if (t < 7.5) {
                cv::putText(img, "STAGE ONE 2026", cv::Point(132, 312),
                            cv::FONT_HERSHEY_DUPLEX, 1.15, cv::Scalar(12, 12, 14), 6, cv::LINE_AA);
                cv::putText(img, "STAGE ONE 2026", cv::Point(132, 312),
                            cv::FONT_HERSHEY_DUPLEX, 1.15, cv::Scalar(248, 248, 250), 2, cv::LINE_AA);
            } else {
                cv::rectangle(img, kTextBannerRoi, cv::Scalar(246, 246, 248), cv::FILLED);
                cv::rectangle(img, kTextBannerRoi, cv::Scalar(32, 32, 42), 2);
                cv::putText(img, "CHAPTER TWO: FINALE", cv::Point(124, 308),
                            cv::FONT_HERSHEY_DUPLEX, 0.95, cv::Scalar(16, 16, 20), 2, cv::LINE_AA);
                cv::rectangle(img, cv::Rect(546, 26, 56, 236), cv::Scalar(246, 246, 248), cv::FILLED);
                constexpr std::array<int, 6> kVertKanji{{0, 1, 2, 3, 1, 2}};
                for (std::size_t k = 0; k < kVertKanji.size(); ++k) {
                    draw_st_cjk_glyph(
                        img, kVertKanji[k], cv::Point(558, 38 + static_cast<int>(k) * 36),
                        30, cv::Scalar(16, 16, 20), 2);
                }
            }
        }
        frames.push_back(std::move(img));
    }

    const fs::path src_dir = sandbox.create_subdir("src");
    const fs::path src_video = src_dir / "neural_e2e.mp4";
    ASSERT_TRUE(encode_st_frames_to_mp4(sandbox, "neural_e2e", frames, kFps, src_video));
    const test_support::FileSnapshot src_snap(src_video);
    const av::MediaInfo src_info = test_support::probe_valid_media(src_video);
    ASSERT_TRUE(src_info.ok);

    // 1. Shipped validation guard: corrupt --neural-model fails fast across cut/split/extract.
    const fs::path corrupt_model = sandbox.write_text("corrupt.ffnv", "FFNZ_invalid_payload");
    const fs::path bad_out_dir = sandbox.create_subdir("bad_out");
    const auto bad_cut = run_tool(
        ToolId::kCut,
        {"-i", test_support::path_to_utf8(src_video),
         "-o", test_support::path_to_utf8(bad_out_dir / "bad.mp4"),
         "--auto-dead-air",
         "--neural-model", test_support::path_to_utf8(corrupt_model)},
        sandbox.path());
    ASSERT_FALSE(bad_cut.timed_out) << format_process_diagnostics("cut (bad model)", bad_cut);
    EXPECT_EQ(bad_cut.exit_code, kExpectedFailureExitCode);
    EXPECT_TRUE(test_support::list_all_entries(bad_out_dir).empty());

    // 2. Packaged cut --auto-dead-air removes the 2.0s black span losslessly.
    const fs::path dead_air_out = sandbox.create_subdir("dead_air_out") / "trimmed.mp4";
    const auto da_res = run_tool(
        ToolId::kCut,
        {"-i", test_support::path_to_utf8(src_video),
         "-o", test_support::path_to_utf8(dead_air_out),
         "--auto-dead-air", "--min-dead-air", "0.8"},
        sandbox.path());
    ASSERT_FALSE(da_res.timed_out) << format_process_diagnostics("cut --auto-dead-air", da_res);
    ASSERT_EQ(da_res.exit_code, kExpectedSuccessExitCode)
        << format_process_diagnostics("cut --auto-dead-air", da_res);
    const av::MediaInfo da_info = test_support::probe_valid_media(dead_air_out);
    ASSERT_TRUE(da_info.ok);
    EXPECT_EQ(da_info.video_codec, "h264");
    EXPECT_LT(da_info.duration_sec, src_info.duration_sec - 1.0);

    // 3. Packaged cut --blur-region text pixelizes the text banner while keeping checker crisp.
    const fs::path reg_blur_out = sandbox.create_subdir("reg_blur_out") / "redacted.mp4";
    const auto rb_res = run_tool(
        ToolId::kCut,
        {"-i", test_support::path_to_utf8(src_video),
         "-o", test_support::path_to_utf8(reg_blur_out),
         "-s", "0.5", "-e", "2.5",
         "--blur-region", "text", "--blur-strength", "28"},
        sandbox.path());
    ASSERT_FALSE(rb_res.timed_out) << format_process_diagnostics("cut --blur-region", rb_res);
    ASSERT_EQ(rb_res.exit_code, kExpectedSuccessExitCode)
        << format_process_diagnostics("cut --blur-region", rb_res);
    const fs::path src_sample_jpg = frame_scratch.child("rb_src.jpg");
    const fs::path out_sample_jpg = frame_scratch.child("rb_out.jpg");
    ASSERT_TRUE(av::grab_frame(src_video, src_sample_jpg, 1.5));
    ASSERT_TRUE(av::grab_frame(reg_blur_out, out_sample_jpg, 1.5));
    const cv::Mat rb_src = decode_and_verify_jpeg(src_sample_jpg, kWidth, kHeight);
    const cv::Mat rb_out = decode_and_verify_jpeg(out_sample_jpg, kWidth, kHeight);
    ASSERT_FALSE(rb_src.empty());
    ASSERT_FALSE(rb_out.empty());
    const double banner_l1 = cv::norm(rb_src(kTextBannerRoi), rb_out(kTextBannerRoi), cv::NORM_L1) /
                             static_cast<double>(kTextBannerRoi.area() * 3);
    const double checker_l1 =
        cv::norm(rb_src(kCrispCheckerRoi), rb_out(kCrispCheckerRoi), cv::NORM_L1) /
        static_cast<double>(kCrispCheckerRoi.area() * 3);
    EXPECT_GT(banner_l1, 4.0);
    EXPECT_LT(checker_l1, 4.5);
    EXPECT_GT(banner_l1, checker_l1 * 2.5);

    // 4. Packaged split --auto-scenes -> concat_videos lossless round-trip.
    const fs::path split_out_dir = sandbox.create_subdir("split_scenes");
    const auto sp_res = run_tool(
        ToolId::kSplit,
        {"-i", test_support::path_to_utf8(src_video),
         "-o", test_support::path_to_utf8(split_out_dir),
         "--auto-scenes", "--min-part-sec", "1.8"},
        sandbox.path());
    ASSERT_FALSE(sp_res.timed_out) << format_process_diagnostics("split --auto-scenes", sp_res);
    ASSERT_EQ(sp_res.exit_code, kExpectedSuccessExitCode)
        << format_process_diagnostics("split --auto-scenes", sp_res);
    const auto sp_parts = test_support::list_regular_files(split_out_dir, ".mp4");
    ASSERT_GE(sp_parts.size(), 2u);

    const fs::path joined_dir = sandbox.create_subdir("split_joined");
    const auto cc_res = run_tool(
        ToolId::kConcat,
        {"-i", test_support::path_to_utf8(split_out_dir),
         "-o", test_support::path_to_utf8(joined_dir)},
        sandbox.path());
    ASSERT_FALSE(cc_res.timed_out) << format_process_diagnostics("concat_videos", cc_res);
    ASSERT_EQ(cc_res.exit_code, kExpectedSuccessExitCode)
        << format_process_diagnostics("concat_videos", cc_res);
    const auto joined_mp4s = test_support::list_regular_files(joined_dir, ".mp4", "concatenated_");
    ASSERT_EQ(joined_mp4s.size(), 1u);
    const av::MediaInfo joined_info = test_support::probe_valid_media(joined_mp4s.front());
    EXPECT_TRUE(joined_info.ok);
    EXPECT_NEAR(joined_info.duration_sec, src_info.duration_sec, 2.0);

    // 5. Packaged extract --extract-text sweeps 100% of emitted crops.
    const fs::path extract_out = sandbox.create_subdir("extract_text_out");
    const auto ex_res = run_tool(
        ToolId::kExtract,
        {"-i", test_support::path_to_utf8(src_video),
         "-o", test_support::path_to_utf8(extract_out),
         "--extract-text"},
        sandbox.path());
    ASSERT_FALSE(ex_res.timed_out) << format_process_diagnostics("extract --extract-text", ex_res);
    ASSERT_EQ(ex_res.exit_code, kExpectedSuccessExitCode)
        << format_process_diagnostics("extract --extract-text", ex_res);
    const fs::path text_dir = extract_out / src_video.stem() / "text";
    const auto text_crops = test_support::list_regular_files(text_dir, ".jpg", "text_");
    ASSERT_GE(text_crops.size(), 2u) << format_process_diagnostics("extract --extract-text", ex_res);
    for (const auto& crop_jpg : text_crops) {
        SCOPED_TRACE(test_support::path_to_utf8(crop_jpg));
        const auto raw = test_support::read_file_bytes(crop_jpg);
        ASSERT_GE(raw.size(), 4u);
        EXPECT_EQ(std::to_integer<unsigned>(raw[0]), 0xFFu);
        EXPECT_EQ(std::to_integer<unsigned>(raw[1]), 0xD8u);
        std::vector<std::uint8_t> buf(raw.size());
        std::ranges::transform(raw, buf.begin(), [](std::byte b) noexcept {
            return std::to_integer<std::uint8_t>(b);
        });
        const cv::Mat img = cv::imdecode(buf, cv::IMREAD_COLOR);
        ASSERT_FALSE(img.empty());
        EXPECT_LE(img.cols, kWidth);
        EXPECT_LE(img.rows, kHeight);
    }

    // 6. Isolated binary without companion neural_models (.dll/.ffnv):
    //    - extract --extract-text gracefully falls back to classical MSER and succeeds;
    //    - cut --auto-dead-air fails fast cleanly (exit 1) with zero partial outputs.
    const fs::path isolated_bin = sandbox.create_subdir("isolated_neural_bin");
    const fs::path packaged_extract = resolve_tool(ToolId::kExtract);
    const fs::path packaged_cut = resolve_tool(ToolId::kCut);
    const fs::path iso_extract = isolated_bin / packaged_extract.filename();
    const fs::path iso_cut = isolated_bin / packaged_cut.filename();
    fs::copy_file(packaged_extract, iso_extract, fs::copy_options::overwrite_existing);
    fs::copy_file(packaged_cut, iso_cut, fs::copy_options::overwrite_existing);

    const fs::path fallback_out = sandbox.create_subdir("fallback_extract_out");
    const std::array<std::string, 5> fb_args{{
        "-i", test_support::path_to_utf8(src_video),
        "-o", test_support::path_to_utf8(fallback_out),
        "--extract-text",
    }};
    const auto fb_res = test_support::run_process(
        iso_extract, std::span<const std::string>{fb_args}, isolated_process_options(sandbox.path()));
    ASSERT_FALSE(fb_res.timed_out)
        << format_process_diagnostics("isolated extract --extract-text", fb_res);
    EXPECT_EQ(fb_res.exit_code, kExpectedSuccessExitCode)
        << format_process_diagnostics("isolated extract --extract-text", fb_res);
    EXPECT_GE(test_support::list_regular_files(
                  fallback_out / src_video.stem() / "text", ".jpg", "text_")
                  .size(),
              1u);

    const fs::path iso_cut_out = sandbox.create_subdir("isolated_cut_out");
    const std::array<std::string, 5> ic_args{{
        "-i", test_support::path_to_utf8(src_video),
        "-o", test_support::path_to_utf8(iso_cut_out / "blocked.mp4"),
        "--auto-dead-air",
    }};
    const auto ic_res = test_support::run_process(
        iso_cut, std::span<const std::string>{ic_args}, isolated_process_options(sandbox.path()));
    ASSERT_FALSE(ic_res.timed_out)
        << format_process_diagnostics("isolated cut --auto-dead-air", ic_res);
    EXPECT_EQ(ic_res.exit_code, kExpectedFailureExitCode);
    EXPECT_FALSE(trim_ascii(ic_res.stdout_text + "\n" + ic_res.stderr_text).empty());
    EXPECT_TRUE(test_support::list_all_entries(iso_cut_out).empty());
    EXPECT_TRUE(src_snap.is_unchanged());
}

}  // namespace
