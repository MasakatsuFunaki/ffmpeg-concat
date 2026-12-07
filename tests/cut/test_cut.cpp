#include "cut/cut.h"

#include "av/frame_grabber.h"
#include "av/media_probe.h"
#include "av/transcoder.h"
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
using test_support::digest_file;
using test_support::kFixtureMainVideo;
using test_support::kFixtureUniformClip1;
using test_support::list_all_entries;
using test_support::list_regular_files;
using test_support::path_to_utf8;
using test_support::probe_valid_media;
using test_support::read_file_bytes;
using test_support::require_fixture;
using test_support::run_tool_app;
using test_support::u8_to_utf8;
using test_support::verify_decodable_frame_at;

constexpr double kFpsTolerance = 1.0;
constexpr double kMultiCutRemovedSec = 4.0;
constexpr double kMultiCutDurationToleranceSec = 2.5;
constexpr double kMultiCutMinDurationSec = 9.5;
constexpr double kMultiCutMaxDurationSec = 14.5;
constexpr double kSingleCutMinDurationSec = 9.0;
constexpr double kSingleCutMinReductionSec = 0.5;
constexpr double kRepeatDurationToleranceSec = 0.2;
constexpr double kBlurDurationToleranceSec = 0.4;
constexpr double kBlurInsideProbeSec = 1.0;
constexpr double kBlurOutsideProbeSec = 0.1;
constexpr double kMinBlurPixelDiff = 2.0;
constexpr double kStartProbeSec = 0.5;
constexpr double kEndMarginSec = 0.5;
constexpr std::size_t kMaxFaultArgs = 8;
constexpr std::size_t kExpectedSingleEntry = 1;
constexpr std::u8string_view kUnicodeInDir = u8"in_café_動画";
constexpr std::u8string_view kUnicodeOutDir = u8"out_café_動画";
constexpr std::u8string_view kUnicodeSourceRel = u8"in_café_動画/café_動画_source.mp4";
constexpr std::u8string_view kUnicodeOutputRel = u8"out_café_動画/結果_café.mp4";
constexpr std::u8string_view kUnicodeDecodedFrameName = u8"café_動画_frame.jpg";

struct CutFaultCase {
    std::string_view label;
    bool use_existing_input;
    std::array<std::string_view, kMaxFaultArgs> extra_args;
    std::size_t arg_count;
};

constexpr std::array<CutFaultCase, 6> kCutFaultCases{{
    {"NonexistentInput", false, {{"-s", "1", "-e", "3"}}, 4},
    {"MismatchedStartEndCounts", true, {{"-s", "1", "5", "-e", "3"}}, 5},
    {"InvertedInterval", true, {{"-s", "5", "-e", "2"}}, 4},
    {"ZeroLengthInterval", true, {{"-s", "3", "-e", "3"}}, 4},
    {"NegativeStart", true, {{"--start=-1", "-e", "3"}}, 3},
    {"OverlappingIntervals", true, {{"-s", "2", "4", "-e", "6", "8"}}, 6},
}};

[[nodiscard]] cv::Mat decode_frame_bgr(
    const fs::path& video_file, double timestamp_sec, const ScopedTempDir& scratch,
    std::string_view filename) {
    const fs::path frame_path = scratch.child(filename);
    EXPECT_TRUE(av::grab_frame(video_file, frame_path, timestamp_sec))
        << "Failed to grab frame at t=" << timestamp_sec << "s from "
        << path_to_utf8(video_file);
    if (!fs::is_regular_file(frame_path)) {
        return {};
    }
    const auto bytes = read_file_bytes(frame_path);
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

[[nodiscard]] double mean_abs_pixel_diff(const cv::Mat& a, const cv::Mat& b) {
    if (a.empty() || b.empty() || a.size() != b.size() || a.type() != b.type()) {
        return -1.0;
    }
    const double total_samples =
        static_cast<double>(a.total()) * static_cast<double>(a.channels());
    return cv::norm(a, b, cv::NORM_L1) / total_samples;
}

TEST(CutComponentTest, MultiIntervalLosslessStreamCopyCutPreservesStreamsAndShortensDuration) {
    const fs::path fixture = require_fixture(kFixtureMainVideo);
    ASSERT_TRUE(fs::exists(fixture));

    ScopedTempDir sandbox("cut_multi");
    const fs::path in_dir = sandbox.create_subdir("in");
    const fs::path out_dir = sandbox.create_subdir("out");
    ScopedTempDir scratch("cut_multi_frames");

    const fs::path input_copy = sandbox.copy_in(fixture, "in/source.mp4");
    const FileSnapshot input_snap(input_copy);
    const av::MediaInfo src_info = probe_valid_media(input_copy);
    ASSERT_TRUE(src_info.ok);

    const fs::path out_file = out_dir / "multi_cut.mp4";
    const int rc = run_tool_app<CutApp>({
        "cut",
        "-i", input_copy.string(),
        "-o", out_file.string(),
        "-s", "2", "9",
        "-e", "4", "11",
    });
    ASSERT_EQ(0, rc);

    const auto out_entries = list_all_entries(out_dir);
    ASSERT_EQ(1u, out_entries.size()) << "Expected exact single output with zero stray temp files";
    EXPECT_EQ(out_file, out_entries.front());
    EXPECT_EQ(1u, list_all_entries(in_dir).size()) << "Input directory must remain free of temp files";
    EXPECT_TRUE(input_snap.is_unchanged()) << "Input media was modified in place";

    const av::MediaInfo out_info = probe_valid_media(
        out_file,
        MediaExpectation{
            .video_codec = "hevc",
            .audio_codec = "aac",
            .width = src_info.width,
            .height = src_info.height,
            .has_video = true,
            .has_audio = true,
            .expected_fps = src_info.frame_rate.value(),
            .fps_tolerance = kFpsTolerance,
            .expected_duration_sec = src_info.duration_sec - kMultiCutRemovedSec,
            .duration_tolerance_sec = kMultiCutDurationToleranceSec,
        });
    ASSERT_TRUE(out_info.ok);
    EXPECT_GT(out_info.duration_sec, kMultiCutMinDurationSec);
    EXPECT_LT(out_info.duration_sec, kMultiCutMaxDurationSec);

    verify_decodable_frame_at(out_file, kStartProbeSec, scratch, "start.jpg");
    verify_decodable_frame_at(out_file, out_info.duration_sec * 0.5, scratch, "mid.jpg");
    verify_decodable_frame_at(out_file, out_info.duration_sec - kEndMarginSec, scratch, "end.jpg");
}

TEST(CutComponentTest, DefaultOmittedOutputAndRepeatOverwriteIdempotence) {
    const fs::path fixture = require_fixture(kFixtureMainVideo);
    ASSERT_TRUE(fs::exists(fixture));

    ScopedTempDir sandbox("cut_default_repeat");
    const fs::path same_dir = sandbox.create_subdir("same");
    const fs::path repeat_dir = sandbox.create_subdir("repeat");
    ScopedTempDir scratch("cut_default_frames");

    const fs::path input_copy = sandbox.copy_in(fixture, "same/recording.mp4");
    const FileSnapshot input_snap(input_copy);
    const av::MediaInfo src_info = probe_valid_media(input_copy);
    ASSERT_TRUE(src_info.ok);

    const int rc_default = run_tool_app<CutApp>({
        "cut",
        "-i", input_copy.string(),
        "-s", "2",
        "-e", "5",
    });
    ASSERT_EQ(0, rc_default);
    EXPECT_TRUE(input_snap.is_unchanged());

    const auto same_entries = list_all_entries(same_dir);
    ASSERT_EQ(2u, same_entries.size()) << "Expected original plus default cut output with zero temp files";
    const auto generated = list_regular_files(same_dir, ".mp4", "recording_cut_");
    ASSERT_EQ(1u, generated.size()) << "Expected <stem>_cut_<ts>.mp4 alongside input";

    const av::MediaInfo default_info = probe_valid_media(
        generated.front(),
        MediaExpectation{
            .video_codec = src_info.video_codec,
            .audio_codec = src_info.audio_codec,
            .width = src_info.width,
            .height = src_info.height,
            .has_video = true,
            .has_audio = true,
            .expected_fps = src_info.frame_rate.value(),
            .fps_tolerance = kFpsTolerance,
        });
    ASSERT_TRUE(default_info.ok);
    EXPECT_GT(default_info.duration_sec, kSingleCutMinDurationSec);
    EXPECT_LT(default_info.duration_sec, src_info.duration_sec - kSingleCutMinReductionSec);
    verify_decodable_frame_at(generated.front(), kStartProbeSec, scratch, "default_start.jpg");

    const fs::path explicit_out = repeat_dir / "overwrite_target.mp4";
    const int rc_first = run_tool_app<CutApp>({
        "cut",
        "-i", input_copy.string(),
        "-o", explicit_out.string(),
        "-s", "2",
        "-e", "5",
    });
    ASSERT_EQ(0, rc_first);
    ASSERT_EQ(1u, list_all_entries(repeat_dir).size());
    const av::MediaInfo first_info = probe_valid_media(explicit_out);
    ASSERT_TRUE(first_info.ok);

    const int rc_second = run_tool_app<CutApp>({
        "cut",
        "-i", input_copy.string(),
        "-o", explicit_out.string(),
        "-s", "2",
        "-e", "5",
    });
    ASSERT_EQ(0, rc_second);
    ASSERT_EQ(1u, list_all_entries(repeat_dir).size()) << "Overwrite run leaked stray temp files";
    EXPECT_TRUE(input_snap.is_unchanged());

    const av::MediaInfo second_info = probe_valid_media(
        explicit_out,
        MediaExpectation{
            .video_codec = src_info.video_codec,
            .audio_codec = src_info.audio_codec,
            .width = src_info.width,
            .height = src_info.height,
            .has_video = true,
            .has_audio = true,
            .expected_fps = src_info.frame_rate.value(),
            .fps_tolerance = kFpsTolerance,
            .expected_duration_sec = first_info.duration_sec,
            .duration_tolerance_sec = kRepeatDurationToleranceSec,
        });
    ASSERT_TRUE(second_info.ok);
    verify_decodable_frame_at(explicit_out, kStartProbeSec, scratch, "repeat_start.jpg");
}

TEST(CutComponentTest, BlurAndSoundOffPreserveDurationAndAlterPixelsInsideWindow) {
    const fs::path fixture = require_fixture(kFixtureUniformClip1);
    ASSERT_TRUE(fs::exists(fixture));

    ScopedTempDir sandbox("cut_blur");
    const fs::path blur_dir = sandbox.create_subdir("blur_in");
    const fs::path muted_dir = sandbox.create_subdir("muted_out");
    ScopedTempDir scratch("cut_blur_frames");

    const fs::path input_copy = sandbox.copy_in(fixture, "blur_in/clip.mp4");
    const FileSnapshot input_snap(input_copy);
    const av::MediaInfo src_info = probe_valid_media(input_copy);
    ASSERT_TRUE(src_info.ok);

    const int rc_blur = run_tool_app<CutApp>({
        "cut",
        "-i", input_copy.string(),
        "-s", "0.5",
        "-e", "1.5",
        "--blur",
    });
    ASSERT_EQ(0, rc_blur);
    EXPECT_TRUE(input_snap.is_unchanged());

    ASSERT_EQ(2u, list_all_entries(blur_dir).size()) << "Expected original plus default blur output";
    const auto blur_outputs = list_regular_files(blur_dir, ".mp4", "clip_blur_");
    ASSERT_EQ(1u, blur_outputs.size()) << "Expected <stem>_blur_<ts>.mp4 alongside input";
    const fs::path blur_file = blur_outputs.front();

    const av::MediaInfo blur_info = probe_valid_media(
        blur_file,
        MediaExpectation{
            .video_codec = "h264",
            .audio_codec = src_info.audio_codec,
            .width = src_info.width,
            .height = src_info.height,
            .has_video = true,
            .has_audio = true,
            .expected_duration_sec = src_info.duration_sec,
            .duration_tolerance_sec = kBlurDurationToleranceSec,
        });
    ASSERT_TRUE(blur_info.ok);

    const cv::Mat src_inside = decode_frame_bgr(input_copy, kBlurInsideProbeSec, scratch, "src_in.jpg");
    const cv::Mat blur_inside = decode_frame_bgr(blur_file, kBlurInsideProbeSec, scratch, "blur_in.jpg");
    const cv::Mat src_outside = decode_frame_bgr(input_copy, kBlurOutsideProbeSec, scratch, "src_out.jpg");
    const cv::Mat blur_outside = decode_frame_bgr(blur_file, kBlurOutsideProbeSec, scratch, "blur_out.jpg");

    ASSERT_FALSE(src_inside.empty());
    ASSERT_FALSE(blur_inside.empty());
    ASSERT_FALSE(src_outside.empty());
    ASSERT_FALSE(blur_outside.empty());

    EXPECT_EQ(src_info.width, blur_inside.cols);
    EXPECT_EQ(src_info.height, blur_inside.rows);
    EXPECT_EQ(src_info.width, blur_outside.cols);
    EXPECT_EQ(src_info.height, blur_outside.rows);

    const double inside_diff = mean_abs_pixel_diff(src_inside, blur_inside);
    const double outside_diff = mean_abs_pixel_diff(src_outside, blur_outside);
    EXPECT_GT(inside_diff, kMinBlurPixelDiff)
        << "Blurred frame inside [0.5, 1.5] did not diverge measurably from source";
    EXPECT_GT(inside_diff, outside_diff)
        << "Blur effect inside [0.5, 1.5] should exceed unblurred frame delta outside window";

    const fs::path muted_file = muted_dir / "clip_blur_muted.mp4";
    const int rc_muted = run_tool_app<CutApp>({
        "cut",
        "-i", input_copy.string(),
        "-o", muted_file.string(),
        "-s", "0.5",
        "-e", "1.5",
        "--blur",
        "--sound-off",
    });
    ASSERT_EQ(0, rc_muted);
    EXPECT_TRUE(input_snap.is_unchanged());
    ASSERT_EQ(1u, list_all_entries(muted_dir).size());

    const av::MediaInfo muted_info = probe_valid_media(
        muted_file,
        MediaExpectation{
            .video_codec = "h264",
            .audio_codec = "aac",
            .width = src_info.width,
            .height = src_info.height,
            .has_video = true,
            .has_audio = true,
            .expected_duration_sec = src_info.duration_sec,
            .duration_tolerance_sec = kBlurDurationToleranceSec,
        });
    ASSERT_TRUE(muted_info.ok);

    const cv::Mat muted_inside =
        decode_frame_bgr(muted_file, kBlurInsideProbeSec, scratch, "muted_in.jpg");
    ASSERT_FALSE(muted_inside.empty());
    EXPECT_EQ(src_info.width, muted_inside.cols);
    EXPECT_EQ(src_info.height, muted_inside.rows);
    EXPECT_GT(mean_abs_pixel_diff(src_inside, muted_inside), kMinBlurPixelDiff);
    EXPECT_NE(digest_file(muted_file), digest_file(blur_file))
        << "--blur --sound-off output should differ from non-muted --blur output";
}

TEST(CutComponentTest, InvalidInputsAndIntervalsFailWithoutPartialOutputs) {
    const fs::path fixture = require_fixture(kFixtureUniformClip1);
    ASSERT_TRUE(fs::exists(fixture));

    ScopedTempDir sandbox("cut_faults");
    const fs::path in_dir = sandbox.create_subdir("in");
    const fs::path input_copy = sandbox.copy_in(fixture, "in/valid.mp4");
    const FileSnapshot input_snap(input_copy);

    for (const auto& tc : kCutFaultCases) {
        SCOPED_TRACE(tc.label);
        const fs::path out_dir = sandbox.create_subdir(std::string("out_") + std::string(tc.label));
        const fs::path out_file = out_dir / "should_not_exist.mp4";
        const fs::path input_arg = tc.use_existing_input
            ? input_copy
            : (sandbox.child("missing_video_file.mp4"));

        std::vector<std::string> args = {
            "cut",
            "-i", input_arg.string(),
            "-o", out_file.string(),
        };
        for (const auto extra : std::span{tc.extra_args}.first(tc.arg_count)) {
            args.emplace_back(extra);
        }

        const int rc = run_tool_app<CutApp>(std::span<const std::string>{args});
        EXPECT_EQ(1, rc);
        EXPECT_TRUE(list_all_entries(out_dir).empty())
            << "Failed cut invocation left partial/stray files in " << path_to_utf8(out_dir);
    }

    EXPECT_TRUE(input_snap.is_unchanged());
    EXPECT_EQ(1u, list_all_entries(in_dir).size());
}

TEST(CutComponentTest, UnicodeNonAsciiPathsCutLosslesslyAndPreserveInput) {
    const fs::path fixture = require_fixture(kFixtureMainVideo);
    ASSERT_TRUE(fs::is_regular_file(fixture));

    ScopedTempDir sandbox("cut_unicode");
    const fs::path in_dir = sandbox.create_subdir(kUnicodeInDir);
    const fs::path out_dir = sandbox.create_subdir(kUnicodeOutDir);
    ScopedTempDir scratch("cut_unicode_frames");

    const fs::path input_copy = sandbox.copy_in(fixture, kUnicodeSourceRel);
    const FileSnapshot input_snap(input_copy);
    const av::MediaInfo src_info = probe_valid_media(input_copy);
    ASSERT_TRUE(src_info.ok);

    const fs::path out_file = sandbox.child(kUnicodeOutputRel);
    const std::string in_arg = path_to_utf8(input_copy);
    const std::string out_arg = path_to_utf8(out_file);
    const int rc = run_tool_app<CutApp>({
        "cut",
        "-i", in_arg,
        "-o", out_arg,
        "-s", "2",
        "-e", "5",
    });
    ASSERT_EQ(0, rc);

    const auto out_entries = list_all_entries(out_dir);
    ASSERT_EQ(kExpectedSingleEntry, out_entries.size())
        << "Expected exact single output with zero stray temp files";
    EXPECT_EQ(out_file, out_entries.front());
    EXPECT_EQ(kExpectedSingleEntry, list_all_entries(in_dir).size())
        << "Input directory must remain free of temp files";
    EXPECT_TRUE(input_snap.is_unchanged()) << "Input media was modified in place";

    const av::MediaInfo out_info = probe_valid_media(
        out_file,
        MediaExpectation{
            .video_codec = "hevc",
            .audio_codec = "aac",
            .width = src_info.width,
            .height = src_info.height,
            .has_video = true,
            .has_audio = true,
            .expected_fps = src_info.frame_rate.value(),
            .fps_tolerance = kFpsTolerance,
        });
    ASSERT_TRUE(out_info.ok);
    EXPECT_GT(out_info.duration_sec, kSingleCutMinDurationSec);
    EXPECT_LT(out_info.duration_sec, src_info.duration_sec - kSingleCutMinReductionSec);

    verify_decodable_frame_at(out_file, kStartProbeSec, scratch, "unicode_start.jpg");
    const cv::Mat end_frame = decode_frame_bgr(
        out_file, out_info.duration_sec - kEndMarginSec, scratch,
        u8_to_utf8(kUnicodeDecodedFrameName));
    ASSERT_FALSE(end_frame.empty());
    EXPECT_EQ(src_info.width, end_frame.cols);
    EXPECT_EQ(src_info.height, end_frame.rows);
}

[[nodiscard]] fs::path current_cut_test_bin_dir() {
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

struct Mp4MuxOutDeleter {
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

[[nodiscard]] bool mux_video_with_donor_audio(
    const fs::path& video_mp4,
    const fs::path& audio_donor_mp4,
    const fs::path& dst_mp4,
    double max_duration_sec) {
    using AvInputPtr = core::UniqueHandle<AVFormatContext, avformat_close_input>;
    using AvOutputPtr = std::unique_ptr<AVFormatContext, Mp4MuxOutDeleter>;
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

[[nodiscard]] bool encode_cut_frames_to_mp4(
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
        {"crf", "15"},
        {"preset", "ultrafast"},
        {"x264-params", "keyint=5:min-keyint=1"},
    };
    req.audio_copy = false;
    NullProgressReporter progress;
    bool ok = av::transcode(req, progress, total_sec);

    std::error_code ec_bmp;
    fs::remove_all(frames_dir, ec_bmp);

    if (ok && !optional_audio_donor.empty()) {
        ok = mux_video_with_donor_audio(video_target, optional_audio_donor, dst_mp4, total_sec);
        std::error_code ec_vid;
        fs::remove(video_target, ec_vid);
    }
    return ok;
}

TEST(CutComponentTest, NeuralCutCliFaultsZeroDeadAirAndAllDeadAirFailCleanly) {
    const fs::path fixture = require_fixture(kFixtureUniformClip1);
    ASSERT_TRUE(fs::is_regular_file(fixture));

    ScopedTempDir sandbox("cut_neural_faults");
    const fs::path in_dir = sandbox.create_subdir("in");
    const fs::path valid_clip = sandbox.copy_in(fixture, "in/valid.mp4");
    const FileSnapshot valid_snap(valid_clip);

    const fs::path missing_model = sandbox.child("missing_vision.ffnv");
    const fs::path corrupt_model = sandbox.write_text("corrupt_vision.ffnv", "FFNZ_corrupt");

    struct NeuralFaultCase {
        std::string_view label;
        std::vector<std::string> extra_args;
    };
    const std::vector<NeuralFaultCase> fault_cases{
        {"missing_all_mode_flags", {}},
        {"start_without_end", {"-s", "0.5"}},
        {"end_without_start", {"-e", "1.5"}},
        {"auto_dead_air_with_manual_start_end", {"--auto-dead-air", "-s", "0.2", "-e", "1.0"}},
        {"min_dead_air_without_auto_dead_air", {"-s", "0.2", "-e", "1.0", "--min-dead-air", "0.5"}},
        {"zero_min_dead_air", {"--auto-dead-air", "--min-dead-air", "0"}},
        {"negative_min_dead_air", {"--auto-dead-air", "--min-dead-air=-0.5"}},
        {"invalid_blur_region_target", {"--blur-region", "vehicles"}},
        {"empty_blur_region_target", {"--blur-region", ""}},
        {"neural_model_without_neural_mode",
         {"-s", "0.2", "-e", "1.0", "--neural-model", path_to_utf8(corrupt_model)}},
        {"whitespace_neural_model", {"--auto-dead-air", "--neural-model", "   "}},
        {"missing_neural_model_auto_dead_air",
         {"--auto-dead-air", "--neural-model", path_to_utf8(missing_model)}},
        {"corrupt_neural_model_blur_region",
         {"--blur-region", "text", "--neural-model", path_to_utf8(corrupt_model)}},
    };

    for (const auto& tc : fault_cases) {
        SCOPED_TRACE(std::string(tc.label));
        const fs::path out_dir = sandbox.create_subdir(std::string("bad_") + std::string(tc.label));
        const fs::path out_file = out_dir / "blocked.mp4";
        std::vector<std::string> args{
            "cut",
            "-i", path_to_utf8(valid_clip),
            "-o", path_to_utf8(out_file),
        };
        args.insert(args.end(), tc.extra_args.begin(), tc.extra_args.end());
        EXPECT_EQ(run_tool_app<CutApp>(std::span<const std::string>{args}), 1);
        EXPECT_TRUE(list_all_entries(out_dir).empty());
    }

    // Synthesize (a) a 3.0s continuous high-motion clip (0 dead air) and (b) a 3.0s 100% black clip.
    constexpr int kFps = 10;
    std::vector<cv::Mat> active_only_frames;
    std::vector<cv::Mat> all_black_frames;
    active_only_frames.reserve(30);
    all_black_frames.reserve(30);
    for (int f = 0; f < 30; ++f) {
        cv::Mat active(360, 640, CV_8UC3);
        for (int r = 0; r < active.rows; ++r) {
            auto* row = active.ptr<cv::Vec3b>(r);
            for (int c = 0; c < active.cols; ++c) {
                const bool tile = (((r + f * 17) / 20) + ((c + f * 23) / 20)) % 2 == 0;
                row[c] = tile ? cv::Vec3b(30, 180, 240) : cv::Vec3b(210, 60, 110);
            }
        }
        active_only_frames.push_back(std::move(active));
        all_black_frames.emplace_back(360, 640, CV_8UC3, cv::Scalar(0, 0, 0));
    }

    const fs::path active_clip = sandbox.child("in/active_only.mp4");
    const fs::path black_clip = sandbox.child("in/all_black.mp4");
    ASSERT_TRUE(encode_cut_frames_to_mp4(sandbox, "active_only", active_only_frames, kFps, active_clip));
    ASSERT_TRUE(encode_cut_frames_to_mp4(sandbox, "all_black", all_black_frames, kFps, black_clip));

    const fs::path zero_da_dir = sandbox.create_subdir("out_zero_dead_air");
    EXPECT_EQ(run_tool_app<CutApp>({
                  "cut",
                  "-i", path_to_utf8(active_clip),
                  "-o", path_to_utf8(zero_da_dir / "out.mp4"),
                  "--auto-dead-air",
              }),
              1);
    EXPECT_TRUE(list_all_entries(zero_da_dir).empty());

    const fs::path full_da_dir = sandbox.create_subdir("out_all_dead_air");
    EXPECT_EQ(run_tool_app<CutApp>({
                  "cut",
                  "-i", path_to_utf8(black_clip),
                  "-o", path_to_utf8(full_da_dir / "out.mp4"),
                  "--auto-dead-air",
              }),
              1);
    EXPECT_TRUE(list_all_entries(full_da_dir).empty());
    EXPECT_TRUE(valid_snap.is_unchanged());
}

TEST(CutComponentTest, AutoDeadAirCutsInterleavedBlackAndStaticSpansLosslessly) {
    // Sparse non-monotonic [Active1 (0..2.5s), Black (2.5..4.5s), Active2 (4.5..7.0s),
    // Black/Loading (7.0..8.5s), Active3 (8.5..11.0s)] = 11.0s total (~3.5s dead air).
    constexpr int kFps = 10;
    constexpr int kWidth = 640;
    constexpr int kHeight = 360;

    ScopedTempDir sandbox("cut_auto_dead_air");
    ScopedTempDir scratch("cut_auto_dead_air_frames");
    std::vector<cv::Mat> frames;
    frames.reserve(110);

    for (int f = 0; f < 110; ++f) {
        const double t = static_cast<double>(f) / static_cast<double>(kFps);
        const bool is_dead_air = (t >= 2.5 && t < 4.5) || (t >= 7.0 && t < 8.5);
        cv::Mat img(kHeight, kWidth, CV_8UC3);
        if (is_dead_air) {
            img.setTo(cv::Scalar(2, 2, 2));
        } else {
            for (int r = 0; r < kHeight; ++r) {
                auto* row = img.ptr<cv::Vec3b>(r);
                for (int c = 0; c < kWidth; ++c) {
                    const bool band = (((r + f * 15) / 24) + ((c + f * 19) / 24)) % 2 == 0;
                    row[c] = band ? cv::Vec3b(45, 200, 245) : cv::Vec3b(225, 90, 55);
                }
            }
        }
        frames.push_back(std::move(img));
    }

    const fs::path main_fixture = require_fixture(kFixtureMainVideo);
    const fs::path src_video = sandbox.child("source_dead_air.mp4");
    ASSERT_TRUE(encode_cut_frames_to_mp4(
        sandbox, "dead_air_src", frames, kFps, src_video, main_fixture));
    const FileSnapshot src_snap(src_video);
    const av::MediaInfo src_info = probe_valid_media(src_video);
    ASSERT_TRUE(src_info.ok);

    const fs::path cut_dir = sandbox.create_subdir("cut_out");
    const fs::path cut_file = cut_dir / "cleaned.mp4";
    ASSERT_EQ(run_tool_app<CutApp>({
                  "cut",
                  "-i", path_to_utf8(src_video),
                  "-o", path_to_utf8(cut_file),
                  "--auto-dead-air",
                  "--min-dead-air", "0.8",
              }),
              0);
    EXPECT_TRUE(src_snap.is_unchanged());
    ASSERT_EQ(list_all_entries(cut_dir).size(), 1u)
        << "Expected exact single output file with zero leftover _cut_part_* temp files";

    const av::MediaInfo cut_info = probe_valid_media(
        cut_file,
        MediaExpectation{
            .video_codec = "h264",
            .audio_codec = "aac",
            .width = kWidth,
            .height = kHeight,
            .has_video = true,
            .has_audio = true,
        });
    ASSERT_TRUE(cut_info.ok);
    EXPECT_GT(cut_info.duration_sec, 5.0);
    EXPECT_LT(cut_info.duration_sec, src_info.duration_sec - 2.0)
        << "Auto-dead-air cut should remove ~3.5s of dead-air intervals";

    // Sampled frames across the reassembled video must be bright active scenes, not black.
    const cv::Mat mid_frame =
        decode_frame_bgr(cut_file, cut_info.duration_sec * 0.5, scratch, "clean_mid.jpg");
    ASSERT_FALSE(mid_frame.empty());
    const cv::Scalar mid_mean = cv::mean(mid_frame);
    EXPECT_GT((mid_mean[0] + mid_mean[1] + mid_mean[2]) / 3.0, 40.0);

    // Also verify --auto-dead-air --blur + explicit --neural-model preserves full duration.
    const fs::path staged_ffnv = current_cut_test_bin_dir() / "test_vision_bundle.ffnv";
    ASSERT_TRUE(fs::is_regular_file(staged_ffnv));
    const fs::path custom_ffnv = sandbox.copy_in(staged_ffnv, "custom_vision.ffnv");
    const fs::path blur_dir = sandbox.create_subdir("blur_out");
    const fs::path blur_file = blur_dir / "dead_air_blurred.mp4";
    ASSERT_EQ(run_tool_app<CutApp>({
                  "cut",
                  "-i", path_to_utf8(src_video),
                  "-o", path_to_utf8(blur_file),
                  "--auto-dead-air",
                  "--blur",
                  "--neural-model", path_to_utf8(custom_ffnv),
              }),
              0);
    const av::MediaInfo blur_info = probe_valid_media(
        blur_file,
        MediaExpectation{
            .video_codec = "h264",
            .audio_codec = "aac",
            .width = kWidth,
            .height = kHeight,
            .has_video = true,
            .has_audio = true,
            .expected_duration_sec = src_info.duration_sec,
            .duration_tolerance_sec = 0.6,
        });
    EXPECT_TRUE(blur_info.ok);
    EXPECT_TRUE(src_snap.is_unchanged());
}

TEST(CutComponentTest, BlurRegionPixelizesTargetBoxesWhilePreservingCrispBackground) {
    constexpr int kFps = 10;
    constexpr int kWidth = 640;
    constexpr int kHeight = 360;
    const cv::Rect kCrispCheckerRoi(16, 16, 112, 96);
    const cv::Rect kSubtitleBannerRoi(120, 272, 400, 56);

    ScopedTempDir sandbox("cut_blur_region");
    ScopedTempDir scratch("cut_blur_region_frames");

    std::vector<cv::Mat> frames;
    frames.reserve(40);
    for (int f = 0; f < 40; ++f) {
        cv::Mat img(kHeight, kWidth, CV_8UC3, cv::Scalar(68, 82, 96));

        // 1. Crisp 16x16 macroblock-aligned reference checkerboard in top-left background.
        for (int r = kCrispCheckerRoi.y; r < kCrispCheckerRoi.y + kCrispCheckerRoi.height; ++r) {
            auto* row = img.ptr<cv::Vec3b>(r);
            for (int c = kCrispCheckerRoi.x; c < kCrispCheckerRoi.x + kCrispCheckerRoi.width; ++c) {
                const bool even = (((r / 16) + (c / 16)) % 2) == 0;
                row[c] = even ? cv::Vec3b(25, 25, 235) : cv::Vec3b(235, 235, 25);
            }
        }

        // 2. Bold English text banner at bottom.
        cv::rectangle(img, kSubtitleBannerRoi, cv::Scalar(248, 248, 250), cv::FILLED);
        cv::putText(img, "SECRET KEY 8492", cv::Point(138, 312),
                    cv::FONT_HERSHEY_DUPLEX, 1.15, cv::Scalar(12, 12, 16), 4, cv::LINE_AA);

        frames.push_back(std::move(img));
    }

    const fs::path main_fixture = require_fixture(kFixtureMainVideo);
    const fs::path src_video = sandbox.child("region_source.mp4");
    ASSERT_TRUE(encode_cut_frames_to_mp4(
        sandbox, "region_src", frames, kFps, src_video, main_fixture));
    const FileSnapshot src_snap(src_video);
    const av::MediaInfo src_info = probe_valid_media(src_video);
    ASSERT_TRUE(src_info.ok);

    // Case A: Full-timeline --blur-region text (omitted -s/-e implies [0, duration] + blur mode).
    const fs::path full_out = sandbox.child("out_full/text_redacted.mp4");
    ASSERT_EQ(run_tool_app<CutApp>({
                  "cut",
                  "-i", path_to_utf8(src_video),
                  "-o", path_to_utf8(full_out),
                  "--blur-region", "text",
                  "--blur-strength", "28",
              }),
              0);
    EXPECT_TRUE(src_snap.is_unchanged());

    const av::MediaInfo full_info = probe_valid_media(
        full_out,
        MediaExpectation{
            .video_codec = "h264",
            .audio_codec = "aac",
            .width = kWidth,
            .height = kHeight,
            .has_video = true,
            .has_audio = true,
            .expected_duration_sec = src_info.duration_sec,
            .duration_tolerance_sec = 0.5,
        });
    ASSERT_TRUE(full_info.ok);

    const cv::Mat src_mid = decode_frame_bgr(src_video, 2.0, scratch, "reg_src_mid.jpg");
    const cv::Mat out_mid = decode_frame_bgr(full_out, 2.0, scratch, "reg_out_mid.jpg");
    ASSERT_FALSE(src_mid.empty());
    ASSERT_FALSE(out_mid.empty());

    const double text_roi_diff =
        mean_abs_pixel_diff(src_mid(kSubtitleBannerRoi), out_mid(kSubtitleBannerRoi));
    const double bg_checker_diff =
        mean_abs_pixel_diff(src_mid(kCrispCheckerRoi), out_mid(kCrispCheckerRoi));
    EXPECT_GT(text_roi_diff, 4.0)
        << "Detected text banner ROI was not pixelized by --blur-region text";
    EXPECT_LT(bg_checker_diff, 4.5)
        << "Unblurred background checkerboard degraded unexpectedly under --blur-region text";
    EXPECT_GT(text_roi_diff, bg_checker_diff * 2.5)
        << "--blur-region must pixelize ONLY detected target boxes, not the whole frame";

    // Case B: Windowed -s 1.5 -e 3.5 --blur-region all --sound-off leaves t=0.4s text crisp.
    const fs::path win_out = sandbox.child("out_win/windowed_redacted.mp4");
    ASSERT_EQ(run_tool_app<CutApp>({
                  "cut",
                  "-i", path_to_utf8(src_video),
                  "-o", path_to_utf8(win_out),
                  "-s", "1.5",
                  "-e", "3.5",
                  "--blur-region", "all",
                  "--blur-strength", "28",
                  "--sound-off",
              }),
              0);
    const av::MediaInfo win_info = probe_valid_media(
        win_out,
        MediaExpectation{
            .video_codec = "h264",
            .audio_codec = "aac",
            .width = kWidth,
            .height = kHeight,
            .has_video = true,
            .has_audio = true,
            .expected_duration_sec = src_info.duration_sec,
            .duration_tolerance_sec = 0.5,
        });
    ASSERT_TRUE(win_info.ok);

    const cv::Mat src_early = decode_frame_bgr(src_video, 0.4, scratch, "reg_src_early.jpg");
    const cv::Mat win_early = decode_frame_bgr(win_out, 0.4, scratch, "reg_win_early.jpg");
    const cv::Mat win_inside = decode_frame_bgr(win_out, 2.5, scratch, "reg_win_inside.jpg");
    ASSERT_FALSE(src_early.empty());
    ASSERT_FALSE(win_early.empty());
    ASSERT_FALSE(win_inside.empty());

    const double early_text_diff =
        mean_abs_pixel_diff(src_early(kSubtitleBannerRoi), win_early(kSubtitleBannerRoi));
    const double inside_text_diff =
        mean_abs_pixel_diff(src_mid(kSubtitleBannerRoi), win_inside(kSubtitleBannerRoi));
    EXPECT_GT(inside_text_diff, 4.0);
    EXPECT_LT(early_text_diff, 4.5)
        << "Text ROI outside [-s 1.5, -e 3.5] must remain unblurred at t=0.4s";
    EXPECT_GT(inside_text_diff, early_text_diff * 2.5);
    EXPECT_TRUE(src_snap.is_unchanged());
}

}  // namespace
