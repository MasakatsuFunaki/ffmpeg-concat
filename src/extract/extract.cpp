#include "extract.h"

#include "core/path_util.h"
#include "core/profiler.h"
#include "extract/equally_spaced_extractor.h"
#include "extract/frame_extractor.h"
#include "extract/frame_scorer.h"
#include "extract/striking_frame_extractor.h"
#include "extract/text_crop_extractor.h"

#include <algorithm>
#include <cstddef>
#include <format>
#include <memory>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <boost/program_options.hpp>

namespace po = boost::program_options;

namespace {

constexpr std::size_t kMaxMosaicArgs = 2;
constexpr int kMinMosaicCount = 1;
constexpr int kMinMosaicStart = 1;
constexpr int kDefaultMosaicStart = 1;
constexpr std::size_t kMaxExtractors = 3;

[[nodiscard]] constexpr bool is_ascii_space(unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}

[[nodiscard]] bool is_whitespace_only(std::string_view text) noexcept {
    return text.empty() || std::ranges::all_of(text, [](char ch) noexcept {
               return is_ascii_space(static_cast<unsigned char>(ch));
           });
}

}  // namespace

std::string ExtractApp::name() const { return "Extract Frames"; }

void ExtractApp::define_options(po::options_description& desc) {
    desc.add_options()
        ("input,i",         po::value<std::string>()->required(),          "Input directory containing video files, or path to a single video file")
        ("output,o",        po::value<std::string>()->required(),          "Output directory for extracted frames")
        ("image",           po::value<int>(),                              "Extract N equally-spaced frames per video")
        ("image-detect",    "Auto-detect visually striking frames via StrikeMamba-XL on NVIDIA GPU (SM >= 8.0, max 100 per video)")
        ("prompt",          po::value<std::string>(),                      "Target frame text query for StrikeMamba-XL (implies --image-detect)")
        ("negative-prompt", po::value<std::string>(),                      "Unwanted frame text query to penalize (implies --image-detect)")
        ("model",           po::value<std::string>(),                      "Path to custom FFMS v2 (.ffms) model bundle (requires detect mode)")
        ("mosaic",          po::value<std::vector<int>>()->multitoken(),   "Create mosaic of N time-distributed striking photos (requires detect mode).\n"
                                                                           "  Usage: --mosaic <N> [P]  where P = 1-indexed start position among striking frames (default: 1)")
        ("extract-text",    "Extract unique English and Japanese (horizontal & vertical) text crops from frames")
        ("neural-model",    po::value<std::string>(),                      "Path to custom FFNZ/FFNV v1 (.ffnv) vision model bundle (requires --extract-text)")
        ("profile",         "Print per-stage profiling summary after extraction")
    ;
}

std::string ExtractApp::extra_help() const {
    return "\nModes:\n"
           "  --image N              Extract N equally-spaced frames from each video.\n"
           "  --image-detect         Auto-detect visually striking frames on NVIDIA GPU (StrikeMamba-XL, SM >= 8.0).\n"
           "  --prompt <text>        Prioritize striking frames matching <text> (implies --image-detect).\n"
           "  --negative-prompt <t>  Penalize frames matching <t> (implies --image-detect).\n"
           "  --model <path>         Override embedded StrikeMamba-XL FFMS v2 (.ffms) model bundle.\n"
           "  --mosaic N [P]         Create a mosaic of N time-distributed striking photos (requires detect mode).\n"
           "                         Optional P = 1-indexed start position among striking frames (default: 1).\n"
           "  --extract-text         Extract unique English and Japanese text crops from frames.\n"
           "  --neural-model <path>  Override companion FFNZ/FFNV v1 (.ffnv) vision model for --extract-text.\n"
           "\nAll modes can be used simultaneously.\n"
           "Input can be a directory (scanned for mp4, avi, mkv, mov, wmv, flv, webm, ts, m4v) or a path to a single video file.";
}

int ExtractApp::execute(const po::variables_map& vm) {
    const bool has_prompt = vm.count("prompt") > 0;
    const bool has_neg_prompt = vm.count("negative-prompt") > 0;
    const bool has_model = vm.count("model") > 0;
    const bool has_neural_model = vm.count("neural-model") > 0;
    const bool do_image = vm.count("image") > 0;
    const bool do_detect = (vm.count("image-detect") > 0) || has_prompt || has_neg_prompt;
    const bool do_text = vm.count("extract-text") > 0;
    const bool do_mosaic = vm.count("mosaic") > 0;
    const bool do_profile = vm.count("profile") > 0;
    const int num_samples = do_image ? vm["image"].as<int>() : 0;

    std::string prompt;
    if (has_prompt) {
        prompt = vm["prompt"].as<std::string>();
        if (is_whitespace_only(prompt)) {
            BOOST_LOG_TRIVIAL(error) << "Error: --prompt must contain non-whitespace text.";
            return 1;
        }
    }

    std::string negative_prompt;
    if (has_neg_prompt) {
        negative_prompt = vm["negative-prompt"].as<std::string>();
        if (is_whitespace_only(negative_prompt)) {
            BOOST_LOG_TRIVIAL(error)
                << "Error: --negative-prompt must contain non-whitespace text.";
            return 1;
        }
    }

    if (has_model && !do_detect) {
        BOOST_LOG_TRIVIAL(error)
            << "Error: --model requires --image-detect, --prompt, or --negative-prompt.";
        return 1;
    }

    if (has_neural_model && !do_text) {
        BOOST_LOG_TRIVIAL(error)
            << "Error: --neural-model requires --extract-text.";
        return 1;
    }

    std::optional<MosaicSpec> mosaic;
    if (do_mosaic) {
        const auto& mosaic_args = vm["mosaic"].as<std::vector<int>>();
        if (mosaic_args.empty() || mosaic_args.size() > kMaxMosaicArgs) {
            BOOST_LOG_TRIVIAL(error) << std::format(
                "Error: --mosaic expects 1 or 2 arguments: <N> [P] (got {}).",
                mosaic_args.size());
            return 1;
        }
        const int count = mosaic_args[0];
        const int start =
            (mosaic_args.size() == kMaxMosaicArgs) ? mosaic_args[1] : kDefaultMosaicStart;
        mosaic = MosaicSpec{count, start};
    }

    if (!do_image && !do_detect && !do_text) {
        BOOST_LOG_TRIVIAL(error)
            << "Error: Specify at least --image <N>, --image-detect, --prompt, --negative-prompt, or --extract-text.";
        return 1;
    }

    if (do_image && num_samples <= 0) {
        BOOST_LOG_TRIVIAL(error) << std::format(
            "Error: --image requires a positive integer (got {}).", num_samples);
        return 1;
    }

    if (mosaic && mosaic->count < kMinMosaicCount) {
        BOOST_LOG_TRIVIAL(error) << std::format(
            "Error: --mosaic requires a positive integer >= 1 (got {}).", mosaic->count);
        return 1;
    }

    if (mosaic && mosaic->start < kMinMosaicStart) {
        BOOST_LOG_TRIVIAL(error) << std::format(
            "Error: --mosaic start position P must be >= 1 (got {}).", mosaic->start);
        return 1;
    }

    if (mosaic && !do_detect) {
        BOOST_LOG_TRIVIAL(error)
            << "Error: --mosaic requires --image-detect, --prompt, or --negative-prompt.";
        return 1;
    }

    if (do_detect && !FrameScorer::is_gpu_available()) {
        if (!FrameScorer::is_platform_supported()) {
            BOOST_LOG_TRIVIAL(error)
                << "Error: StrikeMamba-XL striking-frame detection is supported only on Windows x64 with an NVIDIA GPU (SM >= 8.0).";
        } else {
            BOOST_LOG_TRIVIAL(error)
                << "Error: StrikeMamba-XL requires an NVIDIA GPU with Compute Capability >= 8.0 (CUDA Driver API nvcuda.dll); CPU fallback is disabled.";
        }
        return 1;
    }

    fs::path model_path;
    if (has_model) {
        const std::string raw_model = vm["model"].as<std::string>();
        if (is_whitespace_only(raw_model)) {
            BOOST_LOG_TRIVIAL(error) << "Error: --model requires a valid file path.";
            return 1;
        }
        model_path = fs::absolute(core::from_utf8(raw_model));
        const auto validated = FrameScorer::from_file(model_path);
        if (!validated || !validated->is_ready()) {
            BOOST_LOG_TRIVIAL(error)
                << "Error: Failed to load valid FFMS v2 model from: "
                << core::to_utf8(model_path);
            return 1;
        }
    }

    std::unique_ptr<TextCropExtractor> text_extractor;
    if (do_text) {
        fs::path neural_model_path;
        if (has_neural_model) {
            const std::string raw_neural = vm["neural-model"].as<std::string>();
            if (is_whitespace_only(raw_neural)) {
                BOOST_LOG_TRIVIAL(error) << "Error: --neural-model requires a valid file path.";
                return 1;
            }
            neural_model_path = fs::absolute(core::from_utf8(raw_neural));
        }
        text_extractor = std::make_unique<TextCropExtractor>(neural_model_path);
        if (!text_extractor->is_valid()) {
            BOOST_LOG_TRIVIAL(error)
                << "Error: Failed to load valid FFNV v1 neural vision model from: "
                << core::to_utf8(neural_model_path);
            return 1;
        }
    }

    const fs::path input_path =
        fs::absolute(core::from_utf8(vm["input"].as<std::string>()));
    const fs::path output_dir =
        fs::absolute(core::from_utf8(vm["output"].as<std::string>()));

    if (!fs::exists(input_path)) {
        BOOST_LOG_TRIVIAL(error)
            << "Error: Input path does not exist: " << core::to_utf8(input_path);
        return 1;
    }

    std::vector<fs::path> video_files;
    if (fs::is_regular_file(input_path)) {
        video_files.push_back(input_path);
    } else if (fs::is_directory(input_path)) {
        video_files = FFmpegUtils::collect_video_files(input_path);
    } else {
        BOOST_LOG_TRIVIAL(error)
            << "Error: Input is neither a file nor a directory: " << core::to_utf8(input_path);
        return 1;
    }

    if (video_files.empty()) {
        BOOST_LOG_TRIVIAL(error)
            << "Error: No video files found in " << core::to_utf8(input_path);
        return 1;
    }

    fs::create_directories(output_dir);

    BOOST_LOG_TRIVIAL(info) << std::format("Found {} video file(s):", video_files.size());
    for (const auto& f : video_files) {
        BOOST_LOG_TRIVIAL(info) << "  - " << core::to_utf8(f.filename());
    }

    // Build extraction strategies in mode order: image -> striking -> text.
    std::vector<std::unique_ptr<FrameExtractor>> extractors;
    extractors.reserve(kMaxExtractors);
    if (do_image) {
        extractors.push_back(std::make_unique<EquallySpacedExtractor>(num_samples));
    }
    if (do_detect) {
        StrikingDetectOptions detect_opts;
        detect_opts.mosaic = mosaic;
        detect_opts.query.prompt = std::move(prompt);
        detect_opts.query.negative_prompt = std::move(negative_prompt);
        detect_opts.model_path = std::move(model_path);
        extractors.push_back(std::make_unique<StrikingFrameExtractor>(std::move(detect_opts)));
    }
    if (do_text) {
        extractors.push_back(std::move(text_extractor));
    }

    std::optional<core::ScopedProfilerEnable> profile_guard;
    if (do_profile) {
        core::Profiler::global().reset();
        profile_guard.emplace(core::Profiler::global(), true);
    }

    const Ffmpeg runner;
    bool all_ok = true;

    for (const auto& video : video_files) {
        const fs::path video_out_dir = output_dir / video.stem();
        fs::create_directories(video_out_dir);

        BOOST_LOG_TRIVIAL(info) << std::format(
            "=== Processing: {} ===", core::to_utf8(video.filename()));

        // Execute every mode without short-circuiting earlier failures.
        for (const auto& ex : extractors) {
            if (!ex->run(runner, video, video_out_dir)) {
                all_ok = false;
            }
        }
    }

    if (do_profile) {
        BOOST_LOG_TRIVIAL(info) << "\n=== Extraction Profile ===\n"
                                << core::Profiler::global().format_summary();
    }

    const std::string output_utf8 = core::to_utf8(output_dir);
    if (all_ok) {
        BOOST_LOG_TRIVIAL(info) << "Success! All frames extracted to: " << output_utf8;
    } else {
        BOOST_LOG_TRIVIAL(info)
            << "Completed with some warnings. Check output in: " << output_utf8;
    }

    return all_ok ? 0 : 1;
}

#ifndef TESTING_NO_MAIN
int main(int argc, char* argv[]) {
    ExtractApp app;
    return app.run_cli(argc, argv);
}
#endif
