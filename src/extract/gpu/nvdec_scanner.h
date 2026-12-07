#pragma once

// ---------------------------------------------------------------------------
// extract/gpu/nvdec_scanner.h – Zero-copy AV_HWDEVICE_TYPE_CUDA (NVDEC) GPU
// video frame scanner for StrikeMamba-XL coarse sweeps & apex micro-bursts.
//
// Decodes NV12 / P010 surfaces directly into the shared CUDA primary context
// in VRAM (with automatic VRAM staging for codecs/resolutions outside NVDEC
// ASIC limits while an SM >= 8.0 GPU is active; fails fast when !is_gpu_available()).
// Physically insulates all FFmpeg & CUDA headers via PIMPL.
// ---------------------------------------------------------------------------

#include "av/frame_sampler.h"
#include "extract/gpu/cuda_driver.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace extract::gpu {

enum class GpuPixelFormat : std::uint8_t {
    Nv12 = 0,     // 8-bit Y plane [H, pitch_y] + interleaved UV [H/2, pitch_uv]
    P010 = 1,     // 16-bit LE MSB-aligned 10-bit Y [H, pitch_y] + UV [H/2, pitch_uv]
    Bgr24 = 2,    // 8-bit packed BGR [H, pitch_y]
    Rgb24 = 3,    // 8-bit packed RGB [H, pitch_y]
    Bgra32 = 4,   // 8-bit packed BGRA [H, pitch_y]
    Gray8 = 5,    // 8-bit single-channel grayscale [H, pitch_y]
};

enum class ColorSpaceKind : std::uint8_t {
    Bt709 = 0,
    Bt601 = 1,
    Bt2020 = 2,
};

// Non-owning view of a decoded video frame residing in CUDA device memory (VRAM),
// valid for the duration of the NvdecScanner callback invocation.
struct GpuFrameView {
    DevicePtr plane_y_or_packed = 0;   // Y plane (NV12/P010) or packed pixels (BGR/RGB/BGRA/Gray)
    DevicePtr plane_uv = 0;            // Interleaved UV plane (NV12/P010); 0 for packed formats
    int width = 0;
    int height = 0;
    int pitch_y = 0;                   // Row stride in bytes for plane 0
    int pitch_uv = 0;                  // Row stride in bytes for UV plane
    GpuPixelFormat format = GpuPixelFormat::Nv12;
    ColorSpaceKind color_space = ColorSpaceKind::Bt709;
    bool full_range = false;           // True for JPEG/PC full-range [0..255], false for MPEG [16..235]
    double timestamp_sec = 0.0;        // Presentation timestamp in seconds

    [[nodiscard]] constexpr bool valid() const noexcept {
        return plane_y_or_packed != 0 && width > 0 && height > 0 && pitch_y > 0 &&
               ((format != GpuPixelFormat::Nv12 && format != GpuPixelFormat::P010) ||
                (plane_uv != 0 && pitch_uv > 0));
    }
};

class NvdecScanner {
public:
    NvdecScanner();
    ~NvdecScanner();

    NvdecScanner(const NvdecScanner&) = delete;
    NvdecScanner& operator=(const NvdecScanner&) = delete;
    NvdecScanner(NvdecScanner&&) noexcept;
    NvdecScanner& operator=(NvdecScanner&&) noexcept;

    // Opens video_path bound to CudaDriver::instance()->primary_context() using
    // AV_HWDEVICE_TYPE_CUDA (NVDEC) when supported by the stream. Fails fast and
    // returns false when !is_gpu_available() or on invalid/audio-only media.
    [[nodiscard]] bool open(const std::filesystem::path& video_path) noexcept;
    void close() noexcept;

    [[nodiscard]] bool is_open() const noexcept;
    [[nodiscard]] bool is_hwaccel_active() const noexcept;
    [[nodiscard]] double duration_sec() const noexcept;
    [[nodiscard]] double nominal_fps() const noexcept;
    [[nodiscard]] int width() const noexcept;
    [[nodiscard]] int height() const noexcept;

    // Snaps sorted coarse timestamps onto the nearest indexed AVINDEX_KEYFRAME within
    // [t_i - max_snap_radius_sec, t_i + max_snap_radius_sec] (clamped to [0, duration_sec)),
    // deduplicating and preserving strict ascending order (> prev + 1e-3) so long high-fps
    // videos decode single-packet keyframes during coarse sweeps. Leaves timestamps unsnapped
    // when max_snap_radius_sec <= 0.0, no stream index exists, or no keyframe lies in radius.
    [[nodiscard]] std::vector<double> snap_coarse_timestamps(
        std::span<const double> desired_timestamps_sec,
        double max_snap_radius_sec) const;

    // Coarse sweep: decodes the first frame at or after each sorted timestamp in
    // timestamps_sec (up to 2,500+ samples across a video) directly in VRAM and
    // invokes callback(sample_index, GpuFrameView). Returns count of decoded frames.
    [[nodiscard]] std::size_t sample_timestamps_gpu(
        std::span<const double> timestamps_sec,
        const std::function<void(std::size_t, const GpuFrameView&)>& callback);

    // Fine apex micro-burst: decodes EVERY native video frame whose PTS falls in
    // [start_sec, end_sec] (e.g. [t_peak - 0.20, t_peak + 0.20], capped at max_frames)
    // directly in VRAM in chronological order. Returns count of decoded frames.
    [[nodiscard]] std::size_t scan_window_gpu(
        double start_sec,
        double end_sec,
        std::size_t max_frames,
        const std::function<void(const GpuFrameView&)>& callback);

    // Final export helper: decodes sorted winning timestamps into full-resolution
    // tightly-packed host BGR24 FrameBuffers (using GPU YUV->BGR24 conversion when
    // NVDEC is active) for JPEG writing. Returns count of decoded frames.
    [[nodiscard]] std::size_t decode_bgr24_timestamps(
        std::span<const double> timestamps_sec,
        const std::function<void(std::size_t, av::FrameBuffer&&)>& callback);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace extract::gpu
