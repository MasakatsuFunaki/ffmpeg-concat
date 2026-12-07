#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace av { struct FrameBuffer; }

namespace neural {

inline constexpr std::size_t kGlyphEmbedDim = 128;

enum class RegionClass : std::uint8_t {
    Text = 0,
    Face = 1,
    ChatHud = 2,
};

inline constexpr std::uint8_t kMaskText    = 1U << 0U;
inline constexpr std::uint8_t kMaskFace    = 1U << 1U;
inline constexpr std::uint8_t kMaskChatHud = 1U << 2U;
inline constexpr std::uint8_t kMaskAll     = kMaskText | kMaskFace | kMaskChatHud;

struct DetectedBox {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
    float confidence = 0.0F;
    RegionClass kind = RegionClass::Text;
};

struct GlyphVerification {
    float text_prob = 0.0F;
    std::array<float, kGlyphEmbedDim> embedding{};
};

struct TemporalStepPred {
    double timestamp_sec = 0.0;
    float shot_cut_prob = 0.0F;
    float chapter_prob = 0.0F;
    float dead_air_prob = 0.0F;
};

struct TimeInterval {
    double start = 0.0;
    double end = 0.0;
};

class VisionSuite {
public:
    VisionSuite();
    ~VisionSuite();
    VisionSuite(VisionSuite&&) noexcept;
    VisionSuite& operator=(VisionSuite&&) noexcept;
    VisionSuite(const VisionSuite&) = delete;
    VisionSuite& operator=(const VisionSuite&) = delete;

    [[nodiscard]] bool load(const std::filesystem::path& model_path = {});
    [[nodiscard]] bool is_loaded() const noexcept;
    [[nodiscard]] std::string model_id() const;

    [[nodiscard]] std::vector<DetectedBox> detect_regions(
        const std::uint8_t* bgr24, int width, int height, int stride,
        std::uint8_t class_mask = kMaskAll, float score_threshold = 0.42F) const;

    [[nodiscard]] GlyphVerification verify_and_embed_crop(
        const std::uint8_t* bgr24, int width, int height, int stride) const;

    [[nodiscard]] std::vector<TemporalStepPred> analyze_timeline(
        std::span<const av::FrameBuffer> sampled_frames) const;

    [[nodiscard]] std::vector<double> detect_split_points(
        const std::filesystem::path& video_file,
        bool chapters_only,
        double min_part_sec = 2.0) const;

    [[nodiscard]] std::vector<TimeInterval> detect_dead_air_intervals(
        const std::filesystem::path& video_file,
        double min_interval_sec = 0.75) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace neural
