#include "split/split.h"

#include "av/media_probe.h"
#include "av/transcoder.h"
#include "concat/concat.h"
#include "core/scoped_handle.h"
#include "ffmpeg/progress_reporter.h"
#include "support/cli_runner.hpp"
#include "support/media_assertions.hpp"
#include "support/test_sandbox.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

extern "C" {
#include <libavcodec/packet.h>
#include <libavformat/avformat.h>
#include <libavutil/mathematics.h>
}

namespace {

namespace fs = std::filesystem;

using test_support::FileSnapshot;
using test_support::MediaExpectation;
using test_support::ScopedTempDir;
using test_support::kFixtureMainVideo;
using test_support::kFixtureUniformClip1;
using test_support::list_all_entries;
using test_support::list_regular_files;
using test_support::path_to_utf8;
using test_support::probe_valid_media;
using test_support::require_fixture;
using test_support::run_tool_app;
using test_support::u8_to_utf8;
using test_support::verify_decodable_frame_at;

constexpr double kFpsTolerance = 1.0;
constexpr double kPartDurationToleranceSec = 2.0;
constexpr double kSumDurationToleranceSec = 2.5;
constexpr double kRoundTripDurationToleranceSec = 2.5;
constexpr double kAbsPoint1Sec = 4.0;
constexpr double kAbsPoint2Sec = 10.0;
constexpr double kAbsPart1MinSec = 2.0;
constexpr double kAbsPart2MinSec = 4.0;
constexpr double kAbsPart3MinSec = 4.0;
constexpr double kRelPoint1Sec = 3.0;
constexpr double kRelPoint2DeltaSec = 5.0;
constexpr double kRelPart1MinSec = 1.0;
constexpr double kRelPart2MinSec = 3.5;
constexpr double kRelPart3MinSec = 6.0;
constexpr double kSingleSplitPointSec = 8.0;
constexpr double kProbeOffsetSec = 0.5;
constexpr double kSeam1ProbeSec = 4.2;
constexpr double kSeam2ProbeSec = 10.2;
constexpr double kEndMarginSec = 0.5;
constexpr std::size_t kMaxFaultArgs = 6;
constexpr std::size_t kExpectedSingleEntry = 1;
constexpr std::size_t kExpectedThreeParts = 3;
constexpr int kPartIndex1 = 1;
constexpr int kPartIndex2 = 2;
constexpr int kPartIndex3 = 3;
constexpr std::u8string_view kUnicodeInDir = u8"in_café_動画";
constexpr std::u8string_view kUnicodeOutDir = u8"out_café_動画";
constexpr std::u8string_view kUnicodeClipRel = u8"in_café_動画/café_動画_clip.mp4";
constexpr std::u8string_view kUnicodeClipStem = u8"café_動画_clip";

struct SplitFaultCase {
    std::string_view label;
    bool use_existing_input;
    std::array<std::string_view, kMaxFaultArgs> extra_args;
    std::size_t arg_count;
};

constexpr std::array<SplitFaultCase, 7> kSplitFaultCases{{
    {"NonexistentInput", false, {{"-p", "1"}}, 2},
    {"NegativePoint", true, {{"--points=-2"}}, 1},
    {"ZeroPoint", true, {{"-p", "0"}}, 2},
    {"NonAscendingAbsolutePoints", true, {{"-p", "1.5", "0.5"}}, 3},
    {"DuplicateAbsolutePoints", true, {{"-p", "1", "1"}}, 3},
    {"OutOfRangePoint", true, {{"-p", "999"}}, 2},
    {"RelativeCumulativeOverflow", true, {{"-p", "10", "10", "-r"}}, 4},
}};

[[nodiscard]] fs::path find_single_part(
    const fs::path& dir, std::string_view stem, int part_index) {
    const std::string prefix = std::string(stem) + "_part" + std::to_string(part_index) + "_";
    const auto matches = list_regular_files(dir, ".mp4", prefix);
    EXPECT_EQ(1u, matches.size())
        << "Expected exactly 1 file matching " << prefix << "*.mp4 in " << path_to_utf8(dir);
    return matches.empty() ? fs::path{} : matches.front();
}

TEST(SplitComponentTest, MultiPointAbsoluteSplitPreservesStreamsAndSliceDurations) {
    const fs::path fixture = require_fixture(kFixtureMainVideo);
    ASSERT_TRUE(fs::is_regular_file(fixture));

    ScopedTempDir sandbox("split_abs");
    const fs::path in_dir = sandbox.create_subdir("in");
    const fs::path out_dir = sandbox.create_subdir("out");
    ScopedTempDir scratch("split_abs_frames");

    const fs::path input_copy = sandbox.copy_in(fixture, "in/lecture.mp4");
    const FileSnapshot input_snap(input_copy);
    const av::MediaInfo src_info = probe_valid_media(input_copy);
    ASSERT_TRUE(src_info.ok);

    const int rc = run_tool_app<SplitApp>({
        "split",
        "-i", input_copy.string(),
        "-o", out_dir.string(),
        "-p", "4", "10",
    });
    ASSERT_EQ(0, rc);
    EXPECT_TRUE(input_snap.is_unchanged());
    EXPECT_EQ(1u, list_all_entries(in_dir).size());
    ASSERT_EQ(3u, list_all_entries(out_dir).size())
        << "Expected exact 3 split parts with zero stray files";

    const fs::path part1 = find_single_part(out_dir, "lecture", 1);
    const fs::path part2 = find_single_part(out_dir, "lecture", 2);
    const fs::path part3 = find_single_part(out_dir, "lecture", 3);
    ASSERT_FALSE(part1.empty());
    ASSERT_FALSE(part2.empty());
    ASSERT_FALSE(part3.empty());

    const MediaExpectation stream_parity{
        .video_codec = "hevc",
        .audio_codec = "aac",
        .width = src_info.width,
        .height = src_info.height,
        .has_video = true,
        .has_audio = true,
        .expected_fps = src_info.frame_rate.value(),
        .fps_tolerance = kFpsTolerance,
    };

    const av::MediaInfo p1 = probe_valid_media(part1, stream_parity);
    const av::MediaInfo p2 = probe_valid_media(part2, stream_parity);
    const av::MediaInfo p3 = probe_valid_media(part3, stream_parity);
    ASSERT_TRUE(p1.ok && p2.ok && p3.ok);

    EXPECT_GT(p1.duration_sec, kAbsPart1MinSec);
    EXPECT_NEAR(p1.duration_sec, kAbsPoint1Sec, kPartDurationToleranceSec);
    EXPECT_GT(p2.duration_sec, kAbsPart2MinSec);
    EXPECT_NEAR(p2.duration_sec, kAbsPoint2Sec - kAbsPoint1Sec, kPartDurationToleranceSec);
    EXPECT_GT(p3.duration_sec, kAbsPart3MinSec);
    EXPECT_NEAR(p3.duration_sec, src_info.duration_sec - kAbsPoint2Sec, kPartDurationToleranceSec);
    EXPECT_NEAR(p1.duration_sec + p2.duration_sec + p3.duration_sec,
                src_info.duration_sec,
                kSumDurationToleranceSec);

    verify_decodable_frame_at(part1, kProbeOffsetSec, scratch, "abs_p1.jpg");
    verify_decodable_frame_at(part2, kProbeOffsetSec, scratch, "abs_p2.jpg");
    verify_decodable_frame_at(part3, kProbeOffsetSec, scratch, "abs_p3.jpg");
}

TEST(SplitComponentTest, MultiPointRelativeSplitAccumulatesOffsets) {
    const fs::path fixture = require_fixture(kFixtureMainVideo);
    ASSERT_TRUE(fs::is_regular_file(fixture));

    ScopedTempDir sandbox("split_rel");
    const fs::path out_dir = sandbox.create_subdir("out");
    ScopedTempDir scratch("split_rel_frames");

    const fs::path input_copy = sandbox.copy_in(fixture, "in/relative.mp4");
    const FileSnapshot input_snap(input_copy);
    const av::MediaInfo src_info = probe_valid_media(input_copy);
    ASSERT_TRUE(src_info.ok);

    // Relative -p 3 5 splits at 3s and 8s (3 + 5), yielding a ~5s middle part rather than 2s.
    const int rc = run_tool_app<SplitApp>({
        "split",
        "-i", input_copy.string(),
        "-o", out_dir.string(),
        "-p", "3", "5",
        "-r",
    });
    ASSERT_EQ(0, rc);
    EXPECT_TRUE(input_snap.is_unchanged());
    ASSERT_EQ(3u, list_all_entries(out_dir).size());

    const fs::path part1 = find_single_part(out_dir, "relative", 1);
    const fs::path part2 = find_single_part(out_dir, "relative", 2);
    const fs::path part3 = find_single_part(out_dir, "relative", 3);
    ASSERT_FALSE(part1.empty());
    ASSERT_FALSE(part2.empty());
    ASSERT_FALSE(part3.empty());

    const MediaExpectation stream_parity{
        .video_codec = "hevc",
        .audio_codec = "aac",
        .width = src_info.width,
        .height = src_info.height,
        .has_video = true,
        .has_audio = true,
        .expected_fps = src_info.frame_rate.value(),
        .fps_tolerance = kFpsTolerance,
    };

    const av::MediaInfo p1 = probe_valid_media(part1, stream_parity);
    const av::MediaInfo p2 = probe_valid_media(part2, stream_parity);
    const av::MediaInfo p3 = probe_valid_media(part3, stream_parity);
    ASSERT_TRUE(p1.ok && p2.ok && p3.ok);

    EXPECT_GT(p1.duration_sec, kRelPart1MinSec);
    EXPECT_NEAR(p1.duration_sec, kRelPoint1Sec, kPartDurationToleranceSec);
    EXPECT_GT(p2.duration_sec, kRelPart2MinSec)
        << "Relative mode -p 3 5 -r must accumulate to 8s (5s part2), not cut at absolute 5s";
    EXPECT_NEAR(p2.duration_sec, kRelPoint2DeltaSec, kPartDurationToleranceSec);
    EXPECT_GT(p3.duration_sec, kRelPart3MinSec);
    EXPECT_NEAR(p3.duration_sec,
                src_info.duration_sec - (kRelPoint1Sec + kRelPoint2DeltaSec),
                kPartDurationToleranceSec);
    EXPECT_NEAR(p1.duration_sec + p2.duration_sec + p3.duration_sec,
                src_info.duration_sec,
                kSumDurationToleranceSec);

    verify_decodable_frame_at(part1, kProbeOffsetSec, scratch, "rel_p1.jpg");
    verify_decodable_frame_at(part2, kProbeOffsetSec, scratch, "rel_p2.jpg");
    verify_decodable_frame_at(part3, kProbeOffsetSec, scratch, "rel_p3.jpg");
}

TEST(SplitComponentTest, SplitToConcatProducerConsumerRoundTrip) {
    const fs::path fixture = require_fixture(kFixtureMainVideo);
    ASSERT_TRUE(fs::is_regular_file(fixture));

    ScopedTempDir sandbox("split_concat_rt");
    const fs::path parts_dir = sandbox.create_subdir("parts");
    const fs::path joined_dir = sandbox.create_subdir("joined");
    ScopedTempDir scratch("split_concat_frames");

    const fs::path input_copy = sandbox.copy_in(fixture, "in/source.mp4");
    const FileSnapshot source_snap(input_copy);
    const av::MediaInfo src_info = probe_valid_media(input_copy);
    ASSERT_TRUE(src_info.ok);

    const int rc_split = run_tool_app<SplitApp>({
        "split",
        "-i", input_copy.string(),
        "-o", parts_dir.string(),
        "-p", "4", "10",
    });
    ASSERT_EQ(0, rc_split);
    ASSERT_EQ(3u, list_all_entries(parts_dir).size());

    const auto part_files = list_regular_files(parts_dir, ".mp4");
    ASSERT_EQ(3u, part_files.size());
    std::vector<FileSnapshot> part_snaps;
    part_snaps.reserve(part_files.size());
    for (const auto& part : part_files) {
        part_snaps.emplace_back(part);
    }

    const int rc_concat = run_tool_app<ConcatApp>({
        "concat_videos",
        "-i", parts_dir.string(),
        "-o", joined_dir.string(),
    });
    ASSERT_EQ(0, rc_concat);

    ASSERT_EQ(1u, list_all_entries(joined_dir).size());
    const auto joined_outputs = list_regular_files(joined_dir, ".mp4", "concatenated_");
    ASSERT_EQ(1u, joined_outputs.size());

    const av::MediaInfo joined_info = probe_valid_media(
        joined_outputs.front(),
        MediaExpectation{
            .video_codec = "hevc",
            .audio_codec = "aac",
            .width = src_info.width,
            .height = src_info.height,
            .has_video = true,
            .has_audio = true,
            .expected_fps = src_info.frame_rate.value(),
            .fps_tolerance = kFpsTolerance,
            .expected_duration_sec = src_info.duration_sec,
            .duration_tolerance_sec = kRoundTripDurationToleranceSec,
        });
    ASSERT_TRUE(joined_info.ok);

    verify_decodable_frame_at(joined_outputs.front(), kProbeOffsetSec, scratch, "rt_start.jpg");
    verify_decodable_frame_at(joined_outputs.front(), kSeam1ProbeSec, scratch, "rt_seam1.jpg");
    verify_decodable_frame_at(joined_outputs.front(), kSeam2ProbeSec, scratch, "rt_seam2.jpg");
    verify_decodable_frame_at(
        joined_outputs.front(), joined_info.duration_sec - kEndMarginSec, scratch, "rt_end.jpg");

    EXPECT_TRUE(source_snap.is_unchanged());
    EXPECT_TRUE(std::ranges::all_of(part_snaps, &FileSnapshot::is_unchanged));
    EXPECT_EQ(3u, list_all_entries(parts_dir).size());
}

TEST(SplitComponentTest, SameInputOutputDirPreservesOriginalAlongsideParts) {
    const fs::path fixture = require_fixture(kFixtureMainVideo);
    ASSERT_TRUE(fs::is_regular_file(fixture));

    ScopedTempDir sandbox("split_same_dir");
    const fs::path same_dir = sandbox.create_subdir("same");
    ScopedTempDir scratch("split_same_frames");

    const fs::path input_copy = sandbox.copy_in(fixture, "same/meeting.mp4");
    const FileSnapshot input_snap(input_copy);
    const av::MediaInfo src_info = probe_valid_media(input_copy);
    ASSERT_TRUE(src_info.ok);

    // Omitting -o writes split parts directly alongside the input video.
    const int rc = run_tool_app<SplitApp>({
        "split",
        "-i", input_copy.string(),
        "-p", "8",
    });
    ASSERT_EQ(0, rc);
    EXPECT_TRUE(input_snap.is_unchanged()) << "Original file was altered during in-place split";

    ASSERT_EQ(3u, list_all_entries(same_dir).size())
        << "Expected original plus 2 split parts with zero stray files";

    const fs::path part1 = find_single_part(same_dir, "meeting", 1);
    const fs::path part2 = find_single_part(same_dir, "meeting", 2);
    ASSERT_FALSE(part1.empty());
    ASSERT_FALSE(part2.empty());

    const MediaExpectation stream_parity{
        .video_codec = "hevc",
        .audio_codec = "aac",
        .width = src_info.width,
        .height = src_info.height,
        .has_video = true,
        .has_audio = true,
        .expected_fps = src_info.frame_rate.value(),
        .fps_tolerance = kFpsTolerance,
    };

    const av::MediaInfo p1 = probe_valid_media(part1, stream_parity);
    const av::MediaInfo p2 = probe_valid_media(part2, stream_parity);
    ASSERT_TRUE(p1.ok && p2.ok);
    EXPECT_NEAR(p1.duration_sec, kSingleSplitPointSec, kPartDurationToleranceSec);
    EXPECT_NEAR(p2.duration_sec, src_info.duration_sec - kSingleSplitPointSec, kPartDurationToleranceSec);
    EXPECT_NEAR(p1.duration_sec + p2.duration_sec, src_info.duration_sec, kSumDurationToleranceSec);

    verify_decodable_frame_at(part1, kProbeOffsetSec, scratch, "same_p1.jpg");
    verify_decodable_frame_at(part2, kProbeOffsetSec, scratch, "same_p2.jpg");
}

TEST(SplitComponentTest, InvalidInputsAndPointsFailWithoutPartialOutputs) {
    const fs::path fixture = require_fixture(kFixtureUniformClip1);
    ASSERT_TRUE(fs::is_regular_file(fixture));

    ScopedTempDir sandbox("split_faults");
    const fs::path in_dir = sandbox.create_subdir("in");
    const fs::path input_copy = sandbox.copy_in(fixture, "in/short_clip.mp4");
    const FileSnapshot input_snap(input_copy);

    for (const auto& tc : kSplitFaultCases) {
        SCOPED_TRACE(tc.label);
        const fs::path out_dir = sandbox.create_subdir(std::string("out_") + std::string(tc.label));
        const fs::path input_arg = tc.use_existing_input
            ? input_copy
            : sandbox.child("missing_split_video.mp4");

        std::vector<std::string> args = {
            "split",
            "-i", input_arg.string(),
            "-o", out_dir.string(),
        };
        for (const auto extra : std::span{tc.extra_args}.first(tc.arg_count)) {
            args.emplace_back(extra);
        }

        const int rc = run_tool_app<SplitApp>(std::span<const std::string>{args});
        EXPECT_EQ(1, rc);
        EXPECT_TRUE(list_all_entries(out_dir).empty())
            << "Failed split invocation left stray/partial files in " << path_to_utf8(out_dir);
    }

    EXPECT_TRUE(input_snap.is_unchanged());
    EXPECT_EQ(1u, list_all_entries(in_dir).size());
}

TEST(SplitComponentTest, UnicodeNonAsciiPathsSplitIntoThreeValidParts) {
    const fs::path fixture = require_fixture(kFixtureMainVideo);
    ASSERT_TRUE(fs::is_regular_file(fixture));

    ScopedTempDir sandbox("split_unicode");
    const fs::path in_dir = sandbox.create_subdir(kUnicodeInDir);
    const fs::path out_dir = sandbox.create_subdir(kUnicodeOutDir);
    ScopedTempDir scratch("split_unicode_frames");

    const fs::path input_copy = sandbox.copy_in(fixture, kUnicodeClipRel);
    const FileSnapshot input_snap(input_copy);
    const av::MediaInfo src_info = probe_valid_media(input_copy);
    ASSERT_TRUE(src_info.ok);

    const std::string in_arg = path_to_utf8(input_copy);
    const std::string out_arg = path_to_utf8(out_dir);
    const int rc = run_tool_app<SplitApp>({
        "split",
        "-i", in_arg,
        "-o", out_arg,
        "-p", "4", "10",
    });
    ASSERT_EQ(0, rc);
    EXPECT_TRUE(input_snap.is_unchanged());
    EXPECT_EQ(kExpectedSingleEntry, list_all_entries(in_dir).size());
    ASSERT_EQ(kExpectedThreeParts, list_all_entries(out_dir).size())
        << "Expected exact 3 split parts with zero stray files";

    const std::string utf8_stem = u8_to_utf8(kUnicodeClipStem);
    const fs::path part1 = find_single_part(out_dir, utf8_stem, kPartIndex1);
    const fs::path part2 = find_single_part(out_dir, utf8_stem, kPartIndex2);
    const fs::path part3 = find_single_part(out_dir, utf8_stem, kPartIndex3);
    ASSERT_FALSE(part1.empty());
    ASSERT_FALSE(part2.empty());
    ASSERT_FALSE(part3.empty());

    const MediaExpectation stream_parity{
        .video_codec = "hevc",
        .audio_codec = "aac",
        .width = src_info.width,
        .height = src_info.height,
        .has_video = true,
        .has_audio = true,
        .expected_fps = src_info.frame_rate.value(),
        .fps_tolerance = kFpsTolerance,
    };

    const av::MediaInfo p1 = probe_valid_media(part1, stream_parity);
    const av::MediaInfo p2 = probe_valid_media(part2, stream_parity);
    const av::MediaInfo p3 = probe_valid_media(part3, stream_parity);
    ASSERT_TRUE(p1.ok && p2.ok && p3.ok);

    EXPECT_GT(p1.duration_sec, kAbsPart1MinSec);
    EXPECT_NEAR(p1.duration_sec, kAbsPoint1Sec, kPartDurationToleranceSec);
    EXPECT_GT(p2.duration_sec, kAbsPart2MinSec);
    EXPECT_NEAR(p2.duration_sec, kAbsPoint2Sec - kAbsPoint1Sec, kPartDurationToleranceSec);
    EXPECT_GT(p3.duration_sec, kAbsPart3MinSec);
    EXPECT_NEAR(p3.duration_sec, src_info.duration_sec - kAbsPoint2Sec, kPartDurationToleranceSec);
    EXPECT_NEAR(p1.duration_sec + p2.duration_sec + p3.duration_sec,
                src_info.duration_sec,
                kSumDurationToleranceSec);

    verify_decodable_frame_at(part1, kProbeOffsetSec, scratch, "unicode_p1.jpg");
    verify_decodable_frame_at(part2, kProbeOffsetSec, scratch, "unicode_p2.jpg");
    verify_decodable_frame_at(part3, kProbeOffsetSec, scratch, "unicode_p3.jpg");
}

[[nodiscard]] fs::path current_split_test_bin_dir() {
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

[[nodiscard]] cv::Mat render_split_scene_frame(int scene_id, int frame_idx, int width, int height) {
    cv::Mat img(height, width, CV_8UC3);
    for (int r = 0; r < height; ++r) {
        auto* row = img.ptr<cv::Vec3b>(r);
        for (int c = 0; c < width; ++c) {
            switch (scene_id) {
                case 0: {  // Warm crimson / gold diagonal motion
                    const bool band = (((r + c + frame_idx * 11) / 22) % 2) == 0;
                    row[c] = band ? cv::Vec3b(25, 65, 235) : cv::Vec3b(35, 195, 250);
                    break;
                }
                case 1: {  // Deep ocean blue / cyan vertical pillars
                    const bool col = (((c + frame_idx * 13) / 18) % 2) == 0;
                    row[c] = col ? cv::Vec3b(230, 85, 20) : cv::Vec3b(245, 215, 45);
                    break;
                }
                case 2: {  // Lush emerald green / lime horizontal waves
                    const bool wave = (((r + frame_idx * 9) / 16) % 2) == 0;
                    row[c] = wave ? cv::Vec3b(35, 175, 45) : cv::Vec3b(85, 235, 140);
                    break;
                }
                default: {  // Violet / magenta geometric checkerboard
                    const bool tile =
                        ((((r + frame_idx * 7) / 20) + ((c - frame_idx * 7 + 800) / 20)) % 2) == 0;
                    row[c] = tile ? cv::Vec3b(210, 40, 195) : cv::Vec3b(120, 20, 85);
                    break;
                }
            }
        }
    }
    return img;
}

struct SplitMp4MuxOutDeleter {
    void operator()(AVFormatContext* fmt) const noexcept {
        if (!fmt) {
            return;
        }
        if (fmt->pb && fmt->oformat && !(fmt->oformat->flags & AVFMT_NOFILE)) {
            avio_closep(&fmt->pb);
        }
        avformat_free_context(fmt);
    }
};

[[nodiscard]] bool mux_split_video_with_donor_audio(
    const fs::path& video_mp4,
    const fs::path& audio_donor_mp4,
    const fs::path& dst_mp4,
    double max_duration_sec) {
    using AvInputPtr = core::UniqueHandle<AVFormatContext, avformat_close_input>;
    using AvOutputPtr = std::unique_ptr<AVFormatContext, SplitMp4MuxOutDeleter>;
    using AvPacketPtr = core::UniqueHandle<AVPacket, av_packet_free>;

    const std::string v_u8 = path_to_utf8(video_mp4);
    const std::string a_u8 = path_to_utf8(audio_donor_mp4);
    const std::string out_u8 = path_to_utf8(dst_mp4);

    AvInputPtr v_fmt;
    if (avformat_open_input(core::out_ptr(v_fmt), v_u8.c_str(), nullptr, nullptr) < 0) {
        return false;
    }
    if (!v_fmt || avformat_find_stream_info(v_fmt.get(), nullptr) < 0) {
        return false;
    }
    const int v_idx = av_find_best_stream(v_fmt.get(), AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (v_idx < 0) {
        return false;
    }

    AvInputPtr a_fmt;
    if (avformat_open_input(core::out_ptr(a_fmt), a_u8.c_str(), nullptr, nullptr) < 0) {
        return false;
    }
    if (!a_fmt || avformat_find_stream_info(a_fmt.get(), nullptr) < 0) {
        return false;
    }
    const int a_idx = av_find_best_stream(a_fmt.get(), AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
    if (a_idx < 0) {
        return false;
    }

    if (dst_mp4.has_parent_path()) {
        std::error_code ec_dir;
        fs::create_directories(dst_mp4.parent_path(), ec_dir);
    }
    AVFormatContext* raw_out = nullptr;
    if (avformat_alloc_output_context2(&raw_out, nullptr, "mp4", out_u8.c_str()) < 0 || !raw_out) {
        return false;
    }
    AvOutputPtr out_fmt(raw_out);

    const AVStream* v_in = v_fmt->streams[v_idx];
    AVStream* v_out = avformat_new_stream(out_fmt.get(), nullptr);
    if (!v_out || avcodec_parameters_copy(v_out->codecpar, v_in->codecpar) < 0) {
        return false;
    }
    v_out->codecpar->codec_tag = 0;
    v_out->time_base = v_in->time_base;
    v_out->avg_frame_rate = v_in->avg_frame_rate;
    v_out->r_frame_rate = v_in->r_frame_rate;

    const AVStream* a_in = a_fmt->streams[a_idx];
    AVStream* a_out = avformat_new_stream(out_fmt.get(), nullptr);
    if (!a_out || avcodec_parameters_copy(a_out->codecpar, a_in->codecpar) < 0) {
        return false;
    }
    a_out->codecpar->codec_tag = 0;
    a_out->time_base = a_in->time_base;

    if (!(out_fmt->oformat->flags & AVFMT_NOFILE)) {
        if (avio_open(&out_fmt->pb, out_u8.c_str(), AVIO_FLAG_WRITE) < 0) {
            return false;
        }
    }
    if (avformat_write_header(out_fmt.get(), nullptr) < 0) {
        return false;
    }

    AvPacketPtr pkt{av_packet_alloc()};
    if (!pkt) {
        return false;
    }
    while (av_read_frame(v_fmt.get(), pkt.get()) >= 0) {
        if (pkt->stream_index == v_idx) {
            pkt->stream_index = 0;
            pkt->pos = -1;
            av_packet_rescale_ts(pkt.get(), v_in->time_base, v_out->time_base);
            if (av_interleaved_write_frame(out_fmt.get(), pkt.get()) < 0) {
                av_packet_unref(pkt.get());
                return false;
            }
        } else {
            av_packet_unref(pkt.get());
        }
    }

    std::int64_t a_origin_dts = AV_NOPTS_VALUE;
    std::int64_t last_out_dts = AV_NOPTS_VALUE;
    const std::int64_t max_a_span = av_rescale_q(
        static_cast<std::int64_t>(max_duration_sec * 1000000.0),
        AVRational{1, 1000000},
        a_in->time_base);
    while (av_read_frame(a_fmt.get(), pkt.get()) >= 0) {
        if (pkt->stream_index != a_idx) {
            av_packet_unref(pkt.get());
            continue;
        }
        const std::int64_t raw_dts = (pkt->dts != AV_NOPTS_VALUE) ? pkt->dts : pkt->pts;
        if (raw_dts == AV_NOPTS_VALUE) {
            av_packet_unref(pkt.get());
            continue;
        }
        if (a_origin_dts == AV_NOPTS_VALUE) {
            a_origin_dts = raw_dts;
        }
        const std::int64_t rel_dts = raw_dts - a_origin_dts;
        if (rel_dts < 0) {
            av_packet_unref(pkt.get());
            continue;
        }
        if (rel_dts >= max_a_span) {
            av_packet_unref(pkt.get());
            break;
        }
        pkt->dts = rel_dts;
        pkt->pts = (pkt->pts != AV_NOPTS_VALUE)
                       ? std::max<std::int64_t>(rel_dts, pkt->pts - a_origin_dts)
                       : rel_dts;
        pkt->stream_index = 1;
        pkt->pos = -1;
        av_packet_rescale_ts(pkt.get(), a_in->time_base, a_out->time_base);
        if (last_out_dts != AV_NOPTS_VALUE && pkt->dts <= last_out_dts) {
            pkt->dts = last_out_dts + 1;
            if (pkt->pts < pkt->dts) {
                pkt->pts = pkt->dts;
            }
        }
        last_out_dts = pkt->dts;
        if (av_interleaved_write_frame(out_fmt.get(), pkt.get()) < 0) {
            av_packet_unref(pkt.get());
            return false;
        }
    }

    return av_write_trailer(out_fmt.get()) == 0;
}

[[nodiscard]] bool encode_split_frames_to_mp4(
    const ScopedTempDir& sandbox,
    std::string_view tag,
    std::span<const cv::Mat> frames,
    int fps,
    const fs::path& dst_mp4,
    const fs::path& optional_audio_donor = {}) {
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

    const double total_sec = static_cast<double>(frames.size()) / static_cast<double>(fps);
    const fs::path video_target =
        optional_audio_donor.empty() ? dst_mp4 : sandbox.child(std::string(tag) + "_vid_only.mp4");

    av::TranscodeRequest req;
    req.inputs = {frames_dir / "frame_%04d.bmp"};
    req.output = video_target;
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
    bool ok = av::transcode(req, progress, total_sec);

    std::error_code ec_bmp;
    fs::remove_all(frames_dir, ec_bmp);

    if (ok && !optional_audio_donor.empty()) {
        ok = mux_split_video_with_donor_audio(video_target, optional_audio_donor, dst_mp4, total_sec);
        std::error_code ec_vid;
        fs::remove(video_target, ec_vid);
    }
    return ok;
}

TEST(SplitComponentTest, NeuralSplitCliFaultsAndZeroBoundaryClipFailCleanly) {
    const fs::path fixture = require_fixture(kFixtureUniformClip1);
    ASSERT_TRUE(fs::is_regular_file(fixture));

    ScopedTempDir sandbox("split_neural_faults");
    const fs::path in_dir = sandbox.create_subdir("in");
    const fs::path valid_clip = sandbox.copy_in(fixture, "in/short.mp4");
    const FileSnapshot valid_snap(valid_clip);

    const fs::path missing_model = sandbox.child("missing_vision.ffnv");
    const fs::path corrupt_model = sandbox.write_text("corrupt_vision.ffnv", "FFNZ_bad_stream");

    struct NeuralSplitFaultCase {
        std::string_view label;
        std::vector<std::string> extra_args;
    };
    const std::vector<NeuralSplitFaultCase> fault_cases{
        {"missing_points_and_auto_flags", {}},
        {"both_auto_scenes_and_auto_chapters", {"--auto-scenes", "--auto-chapters"}},
        {"auto_scenes_with_manual_points", {"--auto-scenes", "-p", "1"}},
        {"auto_chapters_with_relative_flag", {"--auto-chapters", "-r"}},
        {"min_part_sec_without_auto_mode", {"-p", "1", "--min-part-sec", "0.5"}},
        {"zero_min_part_sec", {"--auto-scenes", "--min-part-sec", "0"}},
        {"negative_min_part_sec", {"--auto-chapters", "--min-part-sec=-1.5"}},
        {"neural_model_without_auto_mode",
         {"-p", "1", "--neural-model", path_to_utf8(corrupt_model)}},
        {"whitespace_neural_model", {"--auto-scenes", "--neural-model", "  \t "}},
        {"missing_neural_model", {"--auto-scenes", "--neural-model", path_to_utf8(missing_model)}},
        {"corrupt_neural_model",
         {"--auto-chapters", "--neural-model", path_to_utf8(corrupt_model)}},
    };

    for (const auto& tc : fault_cases) {
        SCOPED_TRACE(std::string(tc.label));
        const fs::path out_dir = sandbox.create_subdir(std::string("bad_") + std::string(tc.label));
        std::vector<std::string> args{
            "split",
            "-i", path_to_utf8(valid_clip),
            "-o", path_to_utf8(out_dir),
        };
        args.insert(args.end(), tc.extra_args.begin(), tc.extra_args.end());
        EXPECT_EQ(run_tool_app<SplitApp>(std::span<const std::string>{args}), 1);
        EXPECT_TRUE(list_all_entries(out_dir).empty());
    }

    // Continuous single-shot clip with 0 scene or chapter transitions fails cleanly with 0 files.
    std::vector<cv::Mat> uniform_shot;
    uniform_shot.reserve(50);
    for (int f = 0; f < 50; ++f) {
        uniform_shot.push_back(render_split_scene_frame(0, f, 640, 360));
    }
    const fs::path single_shot = sandbox.child("in/single_shot.mp4");
    ASSERT_TRUE(encode_split_frames_to_mp4(sandbox, "single_shot", uniform_shot, 10, single_shot));

    const fs::path no_cut_out = sandbox.create_subdir("out_no_cuts");
    EXPECT_EQ(run_tool_app<SplitApp>({
                  "split",
                  "-i", path_to_utf8(single_shot),
                  "-o", path_to_utf8(no_cut_out),
                  "--auto-scenes",
              }),
              1);
    EXPECT_TRUE(list_all_entries(no_cut_out).empty());
    EXPECT_TRUE(valid_snap.is_unchanged());
}

TEST(SplitComponentTest, AutoScenesAndAutoChaptersLosslessStreamCopyAndConcatRoundTrip) {
    // 14.4s (144 frames @ 10 fps) multi-shot video:
    //   - Shot 0 [0.0..3.5s): warm crimson/gold motion
    //   - Hard cut at 3.5s -> Shot 1 [3.5..6.4s): ocean blue/cyan pillars
    //   - Chapter fade-out [6.4..6.8s) + CHAPTER 2 card hold [6.8..7.8s) + fade-in [7.8..8.2s)
    //   - Shot 2 [8.2..11.2s): emerald green
    //   - Gradual 0.6s cross-dissolve [11.2..11.8s) -> Shot 3 [11.8..14.4s): violet checkerboard
    constexpr int kFps = 10;
    constexpr int kWidth = 640;
    constexpr int kHeight = 360;

    ScopedTempDir sandbox("split_neural_scenes");
    ScopedTempDir scratch("split_neural_frames");
    std::vector<cv::Mat> frames;
    frames.reserve(144);

    cv::Mat chapter_card(kHeight, kWidth, CV_8UC3, cv::Scalar(22, 14, 12));
    cv::putText(chapter_card, "CHAPTER 2", cv::Point(155, 196),
                cv::FONT_HERSHEY_DUPLEX, 1.55, cv::Scalar(0, 0, 0), 5, cv::LINE_AA);
    cv::putText(chapter_card, "CHAPTER 2", cv::Point(155, 196),
                cv::FONT_HERSHEY_DUPLEX, 1.55, cv::Scalar(250, 245, 245), 2, cv::LINE_AA);

    for (int f = 0; f < 144; ++f) {
        const double t = static_cast<double>(f) / static_cast<double>(kFps);
        cv::Mat img;
        if (t < 3.5) {
            img = render_split_scene_frame(0, f, kWidth, kHeight);
        } else if (t < 6.4) {
            img = render_split_scene_frame(1, f, kWidth, kHeight);
        } else if (t < 6.8) {
            const double alpha = (t - 6.35) / 0.50;
            const cv::Mat prev_shot = render_split_scene_frame(1, 63, kWidth, kHeight);
            cv::addWeighted(prev_shot, 1.0 - alpha, chapter_card, alpha, 0.0, img);
        } else if (t < 7.8) {
            img = chapter_card.clone();
        } else if (t < 8.2) {
            const double alpha = (t - 7.75) / 0.50;
            const cv::Mat next_shot = render_split_scene_frame(2, f, kWidth, kHeight);
            cv::addWeighted(chapter_card, 1.0 - alpha, next_shot, alpha, 0.0, img);
        } else if (t < 11.2) {
            img = render_split_scene_frame(2, f, kWidth, kHeight);
        } else if (t < 11.8) {
            const double alpha = (t - 11.2) / 0.6;
            const cv::Mat a = render_split_scene_frame(2, f, kWidth, kHeight);
            const cv::Mat b = render_split_scene_frame(3, f, kWidth, kHeight);
            cv::addWeighted(a, 1.0 - alpha, b, alpha, 0.0, img);
        } else {
            img = render_split_scene_frame(3, f, kWidth, kHeight);
        }
        frames.push_back(std::move(img));
    }

    const fs::path main_fixture = require_fixture(kFixtureMainVideo);
    const fs::path src_video = sandbox.child("in/episode.mp4");
    fs::create_directories(src_video.parent_path());
    ASSERT_TRUE(encode_split_frames_to_mp4(
        sandbox, "episode", frames, kFps, src_video, main_fixture));
    const FileSnapshot src_snap(src_video);
    const av::MediaInfo src_info = probe_valid_media(src_video);
    ASSERT_TRUE(src_info.ok);

    // 1. --auto-scenes splits into >= 3 lossless stream-copy parts and round-trips via ConcatApp.
    const fs::path scenes_dir = sandbox.create_subdir("scenes_out");
    ASSERT_EQ(run_tool_app<SplitApp>({
                  "split",
                  "-i", path_to_utf8(src_video),
                  "-o", path_to_utf8(scenes_dir),
                  "--auto-scenes",
                  "--min-part-sec", "2.0",
              }),
              0);
    EXPECT_TRUE(src_snap.is_unchanged());

    const auto scene_parts = list_regular_files(scenes_dir, ".mp4", "episode_part");
    EXPECT_EQ(list_all_entries(scenes_dir).size(), scene_parts.size());
    ASSERT_GE(scene_parts.size(), 3u)
        << "Expected >= 3 parts (hard cut + chapter transition + dissolve)";

    const MediaExpectation stream_parity{
        .video_codec = "h264",
        .audio_codec = "aac",
        .width = kWidth,
        .height = kHeight,
        .has_video = true,
        .has_audio = true,
        .expected_fps = static_cast<double>(kFps),
        .fps_tolerance = 1.0,
    };

    double sum_scene_durations = 0.0;
    for (std::size_t idx = 0; idx < scene_parts.size(); ++idx) {
        const av::MediaInfo p_info = probe_valid_media(scene_parts[idx], stream_parity);
        ASSERT_TRUE(p_info.ok);
        EXPECT_GT(p_info.duration_sec, 1.4);
        sum_scene_durations += p_info.duration_sec;
        verify_decodable_frame_at(
            scene_parts[idx], 0.3, scratch, std::format("scene_p{}.jpg", idx + 1));
    }
    EXPECT_NEAR(sum_scene_durations, src_info.duration_sec, 2.0);

    // Producer -> Consumer parity: ConcatApp reassembles --auto-scenes parts losslessly.
    const fs::path joined_dir = sandbox.create_subdir("scenes_joined");
    ASSERT_EQ(run_tool_app<ConcatApp>({
                  "concat_videos",
                  "-i", path_to_utf8(scenes_dir),
                  "-o", path_to_utf8(joined_dir),
              }),
              0);
    const auto joined_files = list_regular_files(joined_dir, ".mp4", "concatenated_");
    ASSERT_EQ(joined_files.size(), 1u);
    const av::MediaInfo joined_info = probe_valid_media(
        joined_files.front(),
        MediaExpectation{
            .video_codec = "h264",
            .audio_codec = "aac",
            .width = kWidth,
            .height = kHeight,
            .has_video = true,
            .has_audio = true,
            .expected_duration_sec = src_info.duration_sec,
            .duration_tolerance_sec = 2.0,
        });
    EXPECT_TRUE(joined_info.ok);

    // 2. --auto-chapters + explicit --neural-model splits at major chapter transition(s).
    const fs::path staged_ffnv = current_split_test_bin_dir() / "test_vision_bundle.ffnv";
    ASSERT_TRUE(fs::is_regular_file(staged_ffnv));
    const fs::path custom_ffnv = sandbox.copy_in(staged_ffnv, "custom_vision.ffnv");
    const fs::path chapters_dir = sandbox.create_subdir("chapters_out");
    ASSERT_EQ(run_tool_app<SplitApp>({
                  "split",
                  "-i", path_to_utf8(src_video),
                  "-o", path_to_utf8(chapters_dir),
                  "--auto-chapters",
                  "--min-part-sec", "2.5",
                  "--neural-model", path_to_utf8(custom_ffnv),
              }),
              0);
    const auto chapter_parts = list_regular_files(chapters_dir, ".mp4", "episode_part");
    ASSERT_GE(chapter_parts.size(), 2u);
    EXPECT_LE(chapter_parts.size(), scene_parts.size())
        << "--auto-chapters must be at least as selective as --auto-scenes";
    for (const auto& cp : chapter_parts) {
        EXPECT_TRUE(probe_valid_media(cp, stream_parity).ok);
    }
    EXPECT_TRUE(src_snap.is_unchanged());
}

}  // namespace
