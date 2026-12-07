#include "extract/gpu/nvdec_scanner.h"

#ifdef _WIN32
#include "av/av_error.h"
#include "av/av_handles.h"
#include "av/bgr_converter.h"
#include "core/path_util.h"
#include "core/profiler.h"
#include "core/scoped_handle.h"

#include <boost/log/trivial.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>

extern "C" {
#ifndef CUDA_VERSION
#define CUDA_VERSION 12000
typedef struct CUctx_st* CUcontext;
typedef struct CUstream_st* CUstream;
#endif
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>
#include <libavutil/mathematics.h>
#include <libavutil/pixfmt.h>
#include <libswscale/swscale.h>
}
#endif

namespace extract::gpu {

#ifdef _WIN32

namespace {

constexpr int kNoStreamIndex = -1;
constexpr double kMinSeekSkipSec = 0.60;
constexpr double kUnindexedForwardAdvanceSec = 0.75;
constexpr double kEofMarginSec = 0.50;
constexpr double kMaxRescaleSec = 1.0e12;
constexpr double kDefaultNominalFps = 30.0;
constexpr AVRational kAvTimeBaseRational{1, AV_TIME_BASE};

[[nodiscard]] std::int64_t extract_pts(const AVFrame* frame) noexcept {
    if (frame->best_effort_timestamp != AV_NOPTS_VALUE) {
        return frame->best_effort_timestamp;
    }
    return frame->pts;
}

[[nodiscard]] double compute_stream_duration_sec(const AVFormatContext* fmt,
                                                 const AVStream* stream) noexcept {
    double dur = 0.0;
    if (fmt->duration != AV_NOPTS_VALUE && fmt->duration > 0) {
        dur = static_cast<double>(fmt->duration) / static_cast<double>(AV_TIME_BASE);
    } else if (stream->duration != AV_NOPTS_VALUE && stream->duration > 0 &&
               stream->time_base.num > 0 && stream->time_base.den > 0) {
        dur = static_cast<double>(stream->duration) * av_q2d(stream->time_base);
    }
    return (std::isfinite(dur) && dur > 0.0) ? dur : 0.0;
}

[[nodiscard]] double compute_nominal_fps(AVFormatContext* fmt, AVStream* stream) noexcept {
    const AVRational guessed = av_guess_frame_rate(fmt, stream, nullptr);
    if (guessed.num > 0 && guessed.den > 0) {
        const double fps = av_q2d(guessed);
        if (std::isfinite(fps) && fps >= 1.0 && fps <= 1000.0) {
            return fps;
        }
    }
    if (stream->avg_frame_rate.num > 0 && stream->avg_frame_rate.den > 0) {
        const double fps = av_q2d(stream->avg_frame_rate);
        if (std::isfinite(fps) && fps >= 1.0 && fps <= 1000.0) {
            return fps;
        }
    }
    return kDefaultNominalFps;
}

[[nodiscard]] ColorSpaceKind map_color_space(AVColorSpace cs, int height) noexcept {
    switch (cs) {
        case AVCOL_SPC_BT2020_NCL:
        case AVCOL_SPC_BT2020_CL:
            return ColorSpaceKind::Bt2020;
        case AVCOL_SPC_BT470BG:
        case AVCOL_SPC_SMPTE170M:
            return ColorSpaceKind::Bt601;
        case AVCOL_SPC_BT709:
            return ColorSpaceKind::Bt709;
        default:
            return (height >= 720) ? ColorSpaceKind::Bt709 : ColorSpaceKind::Bt601;
    }
}

AVPixelFormat negotiate_cuda_format(AVCodecContext* /*ctx*/, const AVPixelFormat* pix_fmts) {
    for (const AVPixelFormat* p = pix_fmts; *p != AV_PIX_FMT_NONE; ++p) {
        if (*p == AV_PIX_FMT_CUDA) {
            return AV_PIX_FMT_CUDA;
        }
    }
    // Stream profile/dimensions unsupported by NVDEC ASIC (e.g. 4:4:4 or <128x128 clip):
    // return first native format so open() detects non-CUDA output and falls back cleanly.
    return pix_fmts[0];
}

[[nodiscard]] bool supports_cuda_hwdevice(const AVCodec* codec) noexcept {
    if (codec == nullptr) {
        return false;
    }
    for (int i = 0;; ++i) {
        const AVCodecHWConfig* cfg = avcodec_get_hw_config(codec, i);
        if (cfg == nullptr) {
            return false;
        }
        if ((cfg->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX) != 0 &&
            cfg->device_type == AV_HWDEVICE_TYPE_CUDA) {
            return true;
        }
    }
}

// Prefers a native decoder exposing AV_HWDEVICE_TYPE_CUDA (e.g. ff_av1_decoder -> av1_nvdec)
// over software-only decoders registered ahead of it (e.g. external libaom-av1).
[[nodiscard]] const AVCodec* find_cuda_preferred_decoder(AVCodecID id) noexcept {
    const AVCodec* fallback_cuvid = nullptr;
    void* iter = nullptr;
    while (const AVCodec* codec = av_codec_iterate(&iter)) {
        if (codec->id != id || !av_codec_is_decoder(codec) || !supports_cuda_hwdevice(codec)) {
            continue;
        }
        const std::string_view name = (codec->name != nullptr) ? codec->name : "";
        if (!name.ends_with("_cuvid")) {
            return codec;
        }
        if (fallback_cuvid == nullptr) {
            fallback_cuvid = codec;
        }
    }
    return fallback_cuvid;
}

}  // namespace

struct NvdecScanner::Impl {
    const CudaDriver* drv = nullptr;

    av::detail::FormatInputPtr in;
    av::detail::BufferRefPtr hw_device_ctx;
    av::detail::CodecContextPtr dec;
    av::detail::PacketPtr pkt;
    av::detail::FramePtr last_frame;
    av::detail::FramePtr sw_transfer_frame;
    av::detail::SwsContextPtr sws;

    ScopedDeviceBuffer stage_y_or_bgr;
    ScopedDeviceBuffer stage_uv;
    std::vector<std::uint8_t> host_bgr_stage;
    av::BgrConverter<> bgr_converter;

    int v_index = kNoStreamIndex;
    AVRational time_base{0, 1};
    double duration_sec = 0.0;
    double fps = kDefaultNominalFps;
    int width = 0;
    int height = 0;
    bool hwaccel_active = false;

    int sws_w = 0;
    int sws_h = 0;
    AVPixelFormat sws_src_fmt = AV_PIX_FMT_NONE;
    AVPixelFormat sws_dst_fmt = AV_PIX_FMT_NONE;

    bool has_last_frame = false;
    std::int64_t last_pts = AV_NOPTS_VALUE;
    std::int64_t last_requested_target = AV_NOPTS_VALUE;
    bool demux_eof = false;
    bool eof_reached = false;
    std::string path_utf8;

    [[nodiscard]] bool is_open() const noexcept {
        return drv != nullptr && in && dec && pkt && last_frame && v_index >= 0;
    }

    void clear_last_frame() noexcept {
        if (last_frame) {
            av_frame_unref(last_frame.get());
        }
        has_last_frame = false;
        last_pts = AV_NOPTS_VALUE;
        last_requested_target = AV_NOPTS_VALUE;
    }

    void reset() noexcept {
        sws.reset();
        sw_transfer_frame.reset();
        last_frame.reset();
        pkt.reset();
        dec.reset();
        hw_device_ctx.reset();
        in.reset();

        stage_y_or_bgr.reset();
        stage_uv.reset();
        host_bgr_stage.clear();
        bgr_converter.clear();

        drv = nullptr;
        v_index = kNoStreamIndex;
        time_base = AVRational{0, 1};
        duration_sec = 0.0;
        fps = kDefaultNominalFps;
        width = 0;
        height = 0;
        hwaccel_active = false;

        sws_w = 0;
        sws_h = 0;
        sws_src_fmt = AV_PIX_FMT_NONE;
        sws_dst_fmt = AV_PIX_FMT_NONE;

        has_last_frame = false;
        last_pts = AV_NOPTS_VALUE;
        last_requested_target = AV_NOPTS_VALUE;
        demux_eof = false;
        eof_reached = false;
        path_utf8.clear();
    }

    [[nodiscard]] OpaqueStream ffmpeg_cuda_stream() const noexcept {
        if (!hw_device_ctx || hw_device_ctx->data == nullptr) {
            return nullptr;
        }
        const auto* dev_ctx = reinterpret_cast<const AVHWDeviceContext*>(hw_device_ctx->data);
        if (dev_ctx == nullptr || dev_ctx->hwctx == nullptr) {
            return nullptr;
        }
        const auto* cuda_ctx = static_cast<const AVCUDADeviceContext*>(dev_ctx->hwctx);
        return cuda_ctx->stream;
    }

    [[nodiscard]] bool seek_to(std::int64_t target) {
        clear_last_frame();
        demux_eof = false;
        eof_reached = false;

        const int rc = av_seek_frame(in.get(), v_index, target, AVSEEK_FLAG_BACKWARD);
        avcodec_flush_buffers(dec.get());
        return rc >= 0;
    }

    [[nodiscard]] std::int64_t timestamp_sec_to_target(double ts) const noexcept {
        if (time_base.num <= 0 || time_base.den <= 0) {
            const auto target_us = static_cast<std::int64_t>(
                std::llround(ts * static_cast<double>(AV_TIME_BASE)));
            return av_rescale_q(target_us, kAvTimeBaseRational, time_base);
        }
        const double ticks = ts * static_cast<double>(time_base.den) /
                             static_cast<double>(time_base.num);
        auto target = static_cast<std::int64_t>(std::llround(ticks));
        AVStream* stream = in ? in->streams[v_index] : nullptr;
        if (stream != nullptr && avformat_index_get_entries_count(stream) > 0) {
            const int idx = av_index_search_timestamp(stream, target, 0);
            if (idx >= 0) {
                const AVIndexEntry* entry = avformat_index_get_entry(stream, idx);
                if (entry != nullptr && (entry->flags & AVINDEX_KEYFRAME) != 0 &&
                    entry->timestamp >= target && (entry->timestamp - target) <= 2) {
                    target = entry->timestamp;
                }
            }
        }
        return target;
    }

    // Pulls the next decoded video frame in decode/presentation order without target filtering.
    [[nodiscard]] bool decode_next_raw_frame() {
        clear_last_frame();
        for (;;) {
            int rc = avcodec_receive_frame(dec.get(), last_frame.get());
            if (rc == 0) {
                has_last_frame = true;
                last_pts = extract_pts(last_frame.get());
                last_requested_target = last_pts;
                return true;
            }
            if (rc == AVERROR_EOF) {
                eof_reached = true;
                return false;
            }
            if (rc != AVERROR(EAGAIN)) {
                return false;
            }
            if (demux_eof) {
                eof_reached = true;
                return false;
            }

            for (;;) {
                rc = av_read_frame(in.get(), pkt.get());
                if (rc == AVERROR_EOF) {
                    demux_eof = true;
                    const int flush_rc = avcodec_send_packet(dec.get(), nullptr);
                    if (flush_rc < 0 && flush_rc != AVERROR_EOF) {
                        return false;
                    }
                    break;
                }
                if (rc < 0) {
                    return false;
                }
                if (pkt->stream_index != v_index) {
                    av_packet_unref(pkt.get());
                    continue;
                }
                const int send_rc = avcodec_send_packet(dec.get(), pkt.get());
                av_packet_unref(pkt.get());
                if (send_rc < 0 && send_rc != AVERROR(EAGAIN)) {
                    return false;
                }
                break;
            }
        }
    }

    [[nodiscard]] bool decode_forward_until(std::int64_t target) {
        while (decode_next_raw_frame()) {
            if (last_pts == AV_NOPTS_VALUE || last_pts >= target) {
                last_requested_target = target;
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] bool should_decode_forward(double timestamp_sec, std::int64_t target) const noexcept {
        if (eof_reached || !has_last_frame || last_pts == AV_NOPTS_VALUE || target <= last_pts) {
            return false;
        }
        const double last_pts_sec = static_cast<double>(last_pts) * av_q2d(time_base);
        AVStream* stream = in->streams[v_index];
        if (stream != nullptr && avformat_index_get_entries_count(stream) > 0) {
            const int kf_idx = av_index_search_timestamp(stream, target, AVSEEK_FLAG_BACKWARD);
            if (kf_idx >= 0) {
                const AVIndexEntry* kf = avformat_index_get_entry(stream, kf_idx);
                if (kf != nullptr && (kf->flags & AVINDEX_KEYFRAME) != 0) {
                    if (kf->timestamp > last_pts) {
                        const double kf_sec = static_cast<double>(kf->timestamp) * av_q2d(time_base);
                        return (kf_sec - last_pts_sec) <= kMinSeekSkipSec;
                    }
                    return true;
                }
            }
        }
        return (timestamp_sec - last_pts_sec) <= kUnindexedForwardAdvanceSec;
    }

    [[nodiscard]] bool decode_to_target(double timestamp_sec, std::int64_t target) {
        if (!eof_reached && has_last_frame && last_pts != AV_NOPTS_VALUE) {
            if (target >= last_requested_target && last_pts >= target) {
                return true;
            }
            if (should_decode_forward(timestamp_sec, target)) {
                return decode_forward_until(target);
            }
        }
        if (!seek_to(target)) {
            return false;
        }
        return decode_forward_until(target);
    }

    [[nodiscard]] bool ensure_sws(int w, int h, AVPixelFormat src_fmt, AVPixelFormat dst_fmt) {
        if (sws && sws_w == w && sws_h == h && sws_src_fmt == src_fmt && sws_dst_fmt == dst_fmt) {
            return true;
        }
        sws.reset(sws_getContext(
            w, h, src_fmt, w, h, dst_fmt, SWS_FAST_BILINEAR, nullptr, nullptr, nullptr));
        if (!sws) {
            sws_w = 0;
            sws_h = 0;
            sws_src_fmt = AV_PIX_FMT_NONE;
            sws_dst_fmt = AV_PIX_FMT_NONE;
            return false;
        }
        sws_w = w;
        sws_h = h;
        sws_src_fmt = src_fmt;
        sws_dst_fmt = dst_fmt;
        return true;
    }

    [[nodiscard]] bool convert_sw_frame_to_bgr24(const AVFrame* src,
                                                 std::vector<std::uint8_t>& out_bgr24,
                                                 int& out_stride) {
        const int w = src->width;
        const int h = src->height;
        const auto src_fmt = static_cast<AVPixelFormat>(src->format);
        if (w <= 0 || h <= 0 || src_fmt == AV_PIX_FMT_NONE) {
            return false;
        }
        if (w > std::numeric_limits<int>::max() / 4) {
            return false;
        }
        out_stride = w * 3;
        out_bgr24.resize(static_cast<std::size_t>(out_stride) * static_cast<std::size_t>(h));

        return bgr_converter.convert(
            w, h, src_fmt == AV_PIX_FMT_YUV420P, out_bgr24,
            [this, src, w, h, src_fmt](bool to_bgra, std::uint8_t* dst, int dst_stride) -> bool {
                const AVPixelFormat dst_fmt = to_bgra ? AV_PIX_FMT_BGRA : AV_PIX_FMT_BGR24;
                if (!ensure_sws(w, h, src_fmt, dst_fmt)) {
                    return false;
                }
                std::array<std::uint8_t*, 4> dst_data{dst, nullptr, nullptr, nullptr};
                std::array<int, 4> dst_linesize{dst_stride, 0, 0, 0};
                return sws_scale(sws.get(),
                                 src->data,
                                 src->linesize,
                                 0,
                                 h,
                                 dst_data.data(),
                                 dst_linesize.data()) > 0;
            });
    }

    // Produces a VRAM-resident GpuFrameView for last_frame (zero-copy for NVDEC NV12/P010).
    [[nodiscard]] bool materialize_gpu_view(double fallback_ts, GpuFrameView& out_view) {
        if (!has_last_frame || !last_frame || drv == nullptr) {
            return false;
        }
        const int w = last_frame->width;
        const int h = last_frame->height;
        if (w <= 0 || h <= 0) {
            return false;
        }

        const double pts_sec = (last_pts != AV_NOPTS_VALUE)
                                   ? (static_cast<double>(last_pts) * av_q2d(time_base))
                                   : fallback_ts;
        const ColorSpaceKind cs = map_color_space(last_frame->colorspace, h);
        const bool full_range = (last_frame->color_range == AVCOL_RANGE_JPEG);

        CudaDriver::ScopedContext ctx(*drv);
        if (!ctx.ok()) {
            return false;
        }

        const AVFrame* sw_src = last_frame.get();
        if (last_frame->format == AV_PIX_FMT_CUDA && last_frame->hw_frames_ctx != nullptr) {
            const OpaqueStream ff_stream = ffmpeg_cuda_stream();
            if (ff_stream != nullptr) {
                (void)drv->synchronize_stream(ff_stream);
            } else {
                (void)drv->synchronize_stream(nullptr);
            }

            const auto* frames_ctx =
                reinterpret_cast<const AVHWFramesContext*>(last_frame->hw_frames_ctx->data);
            if (frames_ctx != nullptr &&
                (frames_ctx->sw_format == AV_PIX_FMT_NV12 ||
                 frames_ctx->sw_format == AV_PIX_FMT_P010LE ||
                 frames_ctx->sw_format == AV_PIX_FMT_P016LE)) {
                out_view = GpuFrameView{
                    reinterpret_cast<DevicePtr>(last_frame->data[0]),
                    reinterpret_cast<DevicePtr>(last_frame->data[1]),
                    w,
                    h,
                    last_frame->linesize[0],
                    last_frame->linesize[1],
                    (frames_ctx->sw_format == AV_PIX_FMT_NV12) ? GpuPixelFormat::Nv12
                                                               : GpuPixelFormat::P010,
                    cs,
                    full_range,
                    pts_sec,
                };
                return out_view.valid();
            }

            // Uncommon CUDA sw_format (e.g. YUV444P): transfer via FFmpeg and stage BGR24 to VRAM.
            if (!sw_transfer_frame) {
                sw_transfer_frame = av::detail::make_frame();
                if (!sw_transfer_frame) {
                    return false;
                }
            }
            av_frame_unref(sw_transfer_frame.get());
            if (av_hwframe_transfer_data(sw_transfer_frame.get(), last_frame.get(), 0) < 0) {
                return false;
            }
            sw_transfer_frame->width = w;
            sw_transfer_frame->height = h;
            sw_src = sw_transfer_frame.get();
        }

        // Non-NVDEC fallback path for streams outside NVDEC silicon limits (while SM>=8.0 GPU is active):
        // stage NV12 directly if already NV12, else convert to BGR24 and stage into VRAM.
        if (sw_src->format == AV_PIX_FMT_NV12 && sw_src->linesize[0] >= w && sw_src->linesize[1] >= w) {
            const auto y_bytes = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
            const auto uv_rows = static_cast<std::size_t>((h + 1) / 2);
            const auto uv_bytes = static_cast<std::size_t>(w) * uv_rows;
            if (!stage_y_or_bgr.resize(y_bytes) || !stage_uv.resize(uv_bytes)) {
                return false;
            }
            if (!drv->memcpy_2d_htod(stage_y_or_bgr.get(),
                                     static_cast<std::size_t>(w),
                                     sw_src->data[0],
                                     static_cast<std::size_t>(sw_src->linesize[0]),
                                     static_cast<std::size_t>(w),
                                     static_cast<std::size_t>(h)) ||
                !drv->memcpy_2d_htod(stage_uv.get(),
                                     static_cast<std::size_t>(w),
                                     sw_src->data[1],
                                     static_cast<std::size_t>(sw_src->linesize[1]),
                                     static_cast<std::size_t>(w),
                                     uv_rows)) {
                return false;
            }
            out_view = GpuFrameView{
                stage_y_or_bgr.get(),
                stage_uv.get(),
                w,
                h,
                w,
                w,
                GpuPixelFormat::Nv12,
                cs,
                full_range,
                pts_sec,
            };
            return out_view.valid();
        }

        int stride = 0;
        if (!convert_sw_frame_to_bgr24(sw_src, host_bgr_stage, stride)) {
            return false;
        }
        if (!stage_y_or_bgr.resize(host_bgr_stage.size()) ||
            !drv->memcpy_htod(stage_y_or_bgr.get(), host_bgr_stage.data(), host_bgr_stage.size())) {
            return false;
        }
        out_view = GpuFrameView{
            stage_y_or_bgr.get(),
            0,
            w,
            h,
            stride,
            0,
            GpuPixelFormat::Bgr24,
            cs,
            true,
            pts_sec,
        };
        return out_view.valid();
    }

    [[nodiscard]] std::optional<av::FrameBuffer> materialize_host_bgr24(double fallback_ts) {
        if (!has_last_frame || !last_frame) {
            return std::nullopt;
        }
        const int w = last_frame->width;
        const int h = last_frame->height;
        if (w <= 0 || h <= 0) {
            return std::nullopt;
        }

        const AVFrame* sw_src = last_frame.get();
        if (last_frame->format == AV_PIX_FMT_CUDA) {
            if (drv == nullptr) {
                return std::nullopt;
            }
            CudaDriver::ScopedContext ctx(*drv);
            if (!ctx.ok()) {
                return std::nullopt;
            }
            const OpaqueStream ff_stream = ffmpeg_cuda_stream();
            if (ff_stream != nullptr) {
                (void)drv->synchronize_stream(ff_stream);
            } else {
                (void)drv->synchronize_stream(nullptr);
            }
            if (!sw_transfer_frame) {
                sw_transfer_frame = av::detail::make_frame();
                if (!sw_transfer_frame) {
                    return std::nullopt;
                }
            }
            av_frame_unref(sw_transfer_frame.get());
            if (av_hwframe_transfer_data(sw_transfer_frame.get(), last_frame.get(), 0) < 0) {
                return std::nullopt;
            }
            sw_transfer_frame->width = w;
            sw_transfer_frame->height = h;
            sw_src = sw_transfer_frame.get();
        }

        av::FrameBuffer fb;
        fb.width = w;
        fb.height = h;
        fb.timestamp_sec = (last_pts != AV_NOPTS_VALUE)
                               ? (static_cast<double>(last_pts) * av_q2d(time_base))
                               : fallback_ts;
        if (!convert_sw_frame_to_bgr24(sw_src, fb.bgr24, fb.stride)) {
            return std::nullopt;
        }
        return fb;
    }
};

NvdecScanner::NvdecScanner() : impl_(std::make_unique<Impl>()) {}
NvdecScanner::~NvdecScanner() = default;
NvdecScanner::NvdecScanner(NvdecScanner&&) noexcept = default;
NvdecScanner& NvdecScanner::operator=(NvdecScanner&&) noexcept = default;

bool NvdecScanner::open(const std::filesystem::path& video_path) noexcept {
    core::ScopedProfile prof{"extract.gpu.nvdec_open"};
    try {
        const CudaDriver* drv = CudaDriver::instance();
        if (drv == nullptr) {
            return false;
        }
        if (!impl_) {
            impl_ = std::make_unique<Impl>();
        }
        impl_->reset();
        auto cleanup = core::make_scope_guard([this]() noexcept { impl_->reset(); });

        const std::string path_utf8 = core::to_utf8(video_path);
        if (avformat_open_input(core::out_ptr(impl_->in), path_utf8.c_str(), nullptr, nullptr) < 0) {
            return false;
        }
        if (avformat_find_stream_info(impl_->in.get(), nullptr) < 0) {
            return false;
        }

        const int v_index = av_find_best_stream(
            impl_->in.get(), AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
        if (v_index < 0 || static_cast<unsigned int>(v_index) >= impl_->in->nb_streams) {
            return false;
        }

        AVStream* stream = impl_->in->streams[v_index];
        if (stream == nullptr || stream->codecpar == nullptr ||
            (stream->disposition & AV_DISPOSITION_ATTACHED_PIC) != 0 ||
            stream->time_base.num <= 0 || stream->time_base.den <= 0) {
            return false;
        }

        const AVCodecID codec_id = stream->codecpar->codec_id;
        const AVCodec* cuda_decoder = find_cuda_preferred_decoder(codec_id);
        const AVCodec* sw_decoder = avcodec_find_decoder(codec_id);
        if (cuda_decoder == nullptr && sw_decoder == nullptr) {
            return false;
        }

        impl_->pkt = av::detail::make_packet();
        impl_->last_frame = av::detail::make_frame();
        if (!impl_->pkt || !impl_->last_frame) {
            return false;
        }

        impl_->drv = drv;
        impl_->v_index = v_index;
        impl_->time_base = stream->time_base;
        impl_->path_utf8 = path_utf8;

        const std::int64_t rewind_target =
            (stream->start_time != AV_NOPTS_VALUE && stream->start_time < 0)
                ? stream->start_time
                : 0;

        auto rewind_after_probe = [&]() noexcept {
            const int seek_rc = av_seek_frame(
                impl_->in.get(), impl_->v_index, rewind_target, AVSEEK_FLAG_BACKWARD);
            if (seek_rc >= 0) {
                impl_->clear_last_frame();
                impl_->demux_eof = false;
                impl_->eof_reached = false;
                avcodec_flush_buffers(impl_->dec.get());
                return;
            }
            // Unseekable raw bitstream: preserve the decoded first frame at target 0.
            impl_->last_requested_target =
                (impl_->last_pts != AV_NOPTS_VALUE)
                    ? std::min<std::int64_t>(0, impl_->last_pts)
                    : 0;
        };

        int probed_w = 0;
        int probed_h = 0;
        bool opened = false;

        // 1. Try hardware NVDEC (e.g. av1_nvdec / hevc_nvdec / h264_nvdec) and decode 1 probe
        //    frame to verify actual AV_PIX_FMT_CUDA surface delivery on this stream's profile/size.
        if (cuda_decoder != nullptr) {
            CudaDriver::ScopedContext ctx(*drv);
            const std::string ordinal_str = std::to_string(drv->device_ordinal());
            int hw_rc = -1;
            if (ctx.ok()) {
                hw_rc = av_hwdevice_ctx_create(core::out_ptr(impl_->hw_device_ctx),
                                               AV_HWDEVICE_TYPE_CUDA,
                                               nullptr,
                                               nullptr,
                                               AV_CUDA_USE_CURRENT_CONTEXT);
            }
            if (hw_rc < 0 || !impl_->hw_device_ctx) {
                impl_->hw_device_ctx.reset();
                hw_rc = av_hwdevice_ctx_create(core::out_ptr(impl_->hw_device_ctx),
                                               AV_HWDEVICE_TYPE_CUDA,
                                               ordinal_str.c_str(),
                                               nullptr,
                                               AV_CUDA_USE_PRIMARY_CONTEXT);
            }
            if (hw_rc >= 0 && impl_->hw_device_ctx) {
                impl_->dec.reset(avcodec_alloc_context3(cuda_decoder));
                if (impl_->dec &&
                    avcodec_parameters_to_context(impl_->dec.get(), stream->codecpar) >= 0) {
                    impl_->dec->pkt_timebase = stream->time_base;
                    impl_->dec->hw_device_ctx = av_buffer_ref(impl_->hw_device_ctx.get());
                    impl_->dec->get_format = negotiate_cuda_format;
                    impl_->dec->extra_hw_frames = 4;
                    if (avcodec_open2(impl_->dec.get(), cuda_decoder, nullptr) >= 0 &&
                        impl_->decode_next_raw_frame() &&
                        impl_->last_frame->format == AV_PIX_FMT_CUDA &&
                        impl_->last_frame->width > 0 &&
                        impl_->last_frame->height > 0) {
                        probed_w = impl_->last_frame->width;
                        probed_h = impl_->last_frame->height;
                        rewind_after_probe();
                        opened = true;
                        impl_->hwaccel_active = true;
                    }
                }
                if (!opened) {
                    impl_->clear_last_frame();
                    impl_->dec.reset();
                    impl_->hw_device_ctx.reset();
                    if (av_seek_frame(impl_->in.get(), v_index, rewind_target, AVSEEK_FLAG_BACKWARD) < 0) {
                        impl_->in.reset();
                        if (avformat_open_input(core::out_ptr(impl_->in), path_utf8.c_str(), nullptr, nullptr) < 0 ||
                            avformat_find_stream_info(impl_->in.get(), nullptr) < 0 ||
                            static_cast<unsigned int>(v_index) >= impl_->in->nb_streams) {
                            return false;
                        }
                        stream = impl_->in->streams[v_index];
                        impl_->time_base = stream->time_base;
                    }
                    impl_->demux_eof = false;
                    impl_->eof_reached = false;
                }
            }
        }

        // 2. Seamless software decode + VRAM-staging fallback (e.g. libaom-av1 on <128x128 or 4:4:4 clips).
        if (!opened) {
            if (sw_decoder == nullptr) {
                return false;
            }
            impl_->dec.reset(avcodec_alloc_context3(sw_decoder));
            if (!impl_->dec ||
                avcodec_parameters_to_context(impl_->dec.get(), stream->codecpar) < 0) {
                return false;
            }
            impl_->dec->pkt_timebase = stream->time_base;
            impl_->dec->thread_count = 0;
            impl_->dec->thread_type = FF_THREAD_FRAME | FF_THREAD_SLICE;
            if (avcodec_open2(impl_->dec.get(), sw_decoder, nullptr) < 0) {
                return false;
            }
            if (impl_->decode_next_raw_frame() &&
                impl_->last_frame->width > 0 &&
                impl_->last_frame->height > 0) {
                probed_w = impl_->last_frame->width;
                probed_h = impl_->last_frame->height;
                rewind_after_probe();
            } else {
                return false;
            }
            impl_->hwaccel_active = false;
        }

        impl_->duration_sec = compute_stream_duration_sec(impl_->in.get(), stream);
        impl_->fps = compute_nominal_fps(impl_->in.get(), stream);
        impl_->width = (probed_w > 0)
                           ? probed_w
                           : ((impl_->dec->width > 0) ? impl_->dec->width : stream->codecpar->width);
        impl_->height = (probed_h > 0)
                            ? probed_h
                            : ((impl_->dec->height > 0) ? impl_->dec->height : stream->codecpar->height);

        cleanup.dismiss();
        return true;
    } catch (...) {
        return false;
    }
}

void NvdecScanner::close() noexcept {
    if (impl_) {
        impl_->reset();
    }
}

bool NvdecScanner::is_open() const noexcept { return impl_ && impl_->is_open(); }
bool NvdecScanner::is_hwaccel_active() const noexcept { return impl_ && impl_->hwaccel_active; }
double NvdecScanner::duration_sec() const noexcept { return is_open() ? impl_->duration_sec : 0.0; }
double NvdecScanner::nominal_fps() const noexcept { return is_open() ? impl_->fps : 0.0; }
int NvdecScanner::width() const noexcept { return is_open() ? impl_->width : 0; }
int NvdecScanner::height() const noexcept { return is_open() ? impl_->height : 0; }

std::vector<double> NvdecScanner::snap_coarse_timestamps(
    std::span<const double> desired_timestamps_sec,
    double max_snap_radius_sec) const {
    if (!is_open() || desired_timestamps_sec.empty() ||
        !std::isfinite(max_snap_radius_sec) || max_snap_radius_sec <= 0.0) {
        return {desired_timestamps_sec.begin(), desired_timestamps_sec.end()};
    }

    AVStream* stream = impl_->in->streams[impl_->v_index];
    const int nb_entries = (stream != nullptr) ? avformat_index_get_entries_count(stream) : 0;
    if (nb_entries <= 0) {
        return {desired_timestamps_sec.begin(), desired_timestamps_sec.end()};
    }

    const bool has_duration = std::isfinite(impl_->duration_sec) && impl_->duration_sec > 1.0e-3;
    const double max_valid_ts =
        has_duration ? std::max(0.0, impl_->duration_sec - 1.0e-4) : kMaxRescaleSec;
    auto clamp_ts = [has_duration, max_valid_ts](double ts) noexcept -> double {
        ts = std::max(0.0, ts);
        return has_duration ? std::min(ts, max_valid_ts) : ts;
    };

    const double tb_sec = av_q2d(impl_->time_base);
    std::vector<double> keyframes_sec;
    keyframes_sec.reserve(static_cast<std::size_t>(nb_entries / 8 + 16));
    for (int i = 0; i < nb_entries; ++i) {
        const AVIndexEntry* entry = avformat_index_get_entry(stream, i);
        if (entry == nullptr || (entry->flags & AVINDEX_KEYFRAME) == 0 ||
            entry->timestamp == AV_NOPTS_VALUE) {
            continue;
        }
        const double kf_raw = static_cast<double>(entry->timestamp) * tb_sec;
        if (!std::isfinite(kf_raw) || (has_duration && kf_raw >= impl_->duration_sec)) {
            continue;
        }
        const double kf_clamped = clamp_ts(kf_raw);
        if (keyframes_sec.empty() || kf_clamped > keyframes_sec.back() + 1.0e-6) {
            keyframes_sec.push_back(kf_clamped);
        }
    }

    if (keyframes_sec.empty()) {
        return {desired_timestamps_sec.begin(), desired_timestamps_sec.end()};
    }

    constexpr double kMinAscendingGapSec = 1.0e-3;
    constexpr double kRadiusEps = 1.0e-9;

    std::vector<double> snapped;
    snapped.reserve(desired_timestamps_sec.size());
    for (const double raw_t : desired_timestamps_sec) {
        if (!std::isfinite(raw_t)) {
            continue;
        }
        const double t = clamp_ts(raw_t);
        const double win_lo = std::max(0.0, t - max_snap_radius_sec);
        const double win_hi = clamp_ts(t + max_snap_radius_sec);

        double chosen = t;
        double best_dist = std::numeric_limits<double>::infinity();
        bool found_kf = false;
        auto it = std::lower_bound(keyframes_sec.begin(), keyframes_sec.end(), win_lo - kRadiusEps);
        for (; it != keyframes_sec.end() && *it <= win_hi + kRadiusEps; ++it) {
            const double dist = std::abs(*it - t);
            if (!found_kf || dist < best_dist) {
                best_dist = dist;
                chosen = *it;
                found_kf = true;
            }
        }

        chosen = clamp_ts(chosen);
        if (snapped.empty() || chosen > snapped.back() + kMinAscendingGapSec) {
            snapped.push_back(chosen);
        }
    }
    return snapped;
}

std::size_t NvdecScanner::sample_timestamps_gpu(
    std::span<const double> timestamps_sec,
    const std::function<void(std::size_t, const GpuFrameView&)>& callback) {
    if (!is_open() || timestamps_sec.empty()) {
        return 0;
    }

    std::size_t decoded = 0;
    for (std::size_t i = 0; i < timestamps_sec.size(); ++i) {
        const double ts = timestamps_sec[i];
        if (!std::isfinite(ts) || ts < 0.0 || ts > kMaxRescaleSec) {
            continue;
        }
        if (impl_->duration_sec > 0.0 && ts > impl_->duration_sec + kEofMarginSec) {
            continue;
        }
        const std::int64_t target = impl_->timestamp_sec_to_target(ts);
        if (!impl_->decode_to_target(ts, target)) {
            continue;
        }

        GpuFrameView view;
        if (!impl_->materialize_gpu_view(ts, view)) {
            continue;
        }
        ++decoded;
        if (callback) {
            callback(i, view);
        }
    }
    return decoded;
}

std::size_t NvdecScanner::scan_window_gpu(
    double start_sec,
    double end_sec,
    std::size_t max_frames,
    const std::function<void(const GpuFrameView&)>& callback) {
    if (!is_open() || max_frames == 0 || !std::isfinite(start_sec) || !std::isfinite(end_sec)) {
        return 0;
    }
    start_sec = std::max(0.0, start_sec);
    if (end_sec < start_sec || start_sec > kMaxRescaleSec) {
        return 0;
    }

    const auto start_us = static_cast<std::int64_t>(
        std::llround(start_sec * static_cast<double>(AV_TIME_BASE)));
    const auto end_us = static_cast<std::int64_t>(
        std::llround(std::min(end_sec, kMaxRescaleSec) * static_cast<double>(AV_TIME_BASE)));
    const std::int64_t start_target = av_rescale_q(start_us, kAvTimeBaseRational, impl_->time_base);
    const std::int64_t end_target = av_rescale_q(end_us, kAvTimeBaseRational, impl_->time_base);

    if (!impl_->decode_to_target(start_sec, start_target)) {
        return 0;
    }

    std::size_t count = 0;
    for (;;) {
        if (impl_->last_pts != AV_NOPTS_VALUE && impl_->last_pts > end_target) {
            break;
        }
        const double fallback_ts =
            start_sec + static_cast<double>(count) / std::max(1.0, impl_->fps);
        GpuFrameView view;
        if (impl_->materialize_gpu_view(fallback_ts, view)) {
            if (view.timestamp_sec > end_sec + 1e-4 && count > 0) {
                break;
            }
            ++count;
            if (callback) {
                callback(view);
            }
            if (count >= max_frames) {
                break;
            }
        }
        if (!impl_->decode_next_raw_frame()) {
            break;
        }
    }
    return count;
}

std::size_t NvdecScanner::decode_bgr24_timestamps(
    std::span<const double> timestamps_sec,
    const std::function<void(std::size_t, av::FrameBuffer&&)>& callback) {
    if (!is_open() || timestamps_sec.empty()) {
        return 0;
    }

    std::size_t decoded = 0;
    for (std::size_t i = 0; i < timestamps_sec.size(); ++i) {
        const double ts = timestamps_sec[i];
        if (!std::isfinite(ts) || ts < 0.0 || ts > kMaxRescaleSec) {
            continue;
        }
        if (impl_->duration_sec > 0.0 && ts > impl_->duration_sec + kEofMarginSec) {
            continue;
        }
        const std::int64_t target = impl_->timestamp_sec_to_target(ts);
        if (!impl_->decode_to_target(ts, target)) {
            continue;
        }
        auto fb = impl_->materialize_host_bgr24(ts);
        if (!fb || fb->empty()) {
            continue;
        }
        ++decoded;
        if (callback) {
            callback(i, std::move(*fb));
        }
    }
    return decoded;
}

#else  // !_WIN32

struct NvdecScanner::Impl {};
NvdecScanner::NvdecScanner() = default;
NvdecScanner::~NvdecScanner() = default;
NvdecScanner::NvdecScanner(NvdecScanner&&) noexcept = default;
NvdecScanner& NvdecScanner::operator=(NvdecScanner&&) noexcept = default;

bool NvdecScanner::open(const std::filesystem::path&) noexcept { return false; }
void NvdecScanner::close() noexcept {}
bool NvdecScanner::is_open() const noexcept { return false; }
bool NvdecScanner::is_hwaccel_active() const noexcept { return false; }
double NvdecScanner::duration_sec() const noexcept { return 0.0; }
double NvdecScanner::nominal_fps() const noexcept { return 0.0; }
int NvdecScanner::width() const noexcept { return 0; }
int NvdecScanner::height() const noexcept { return 0; }
std::vector<double> NvdecScanner::snap_coarse_timestamps(
    std::span<const double> desired_timestamps_sec,
    double) const {
    return {desired_timestamps_sec.begin(), desired_timestamps_sec.end()};
}
std::size_t NvdecScanner::sample_timestamps_gpu(
    std::span<const double>,
    const std::function<void(std::size_t, const GpuFrameView&)>&) {
    return 0;
}
std::size_t NvdecScanner::scan_window_gpu(
    double, double, std::size_t, const std::function<void(const GpuFrameView&)>&) {
    return 0;
}
std::size_t NvdecScanner::decode_bgr24_timestamps(
    std::span<const double>,
    const std::function<void(std::size_t, av::FrameBuffer&&)>&) {
    return 0;
}

#endif  // _WIN32

}  // namespace extract::gpu
