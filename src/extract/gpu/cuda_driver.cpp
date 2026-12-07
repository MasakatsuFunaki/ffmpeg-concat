#include "extract/gpu/cuda_driver.h"

#include <boost/log/trivial.hpp>

#include <algorithm>
#include <array>
#include <cstring>
#include <mutex>
#include <string>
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

namespace extract::gpu {

#ifdef _WIN32

namespace {

using CUresult = int;
using CUdevice = int;
using CUdeviceptr = std::uint64_t;
using CUcontext = void*;
using CUstream = void*;
using CUmodule = void*;
using CUfunction = void*;

constexpr CUresult kCudaSuccess = 0;
constexpr int kAttrMultiprocessorCount = 16;
constexpr int kAttrComputeCapabilityMajor = 75;
constexpr int kAttrComputeCapabilityMinor = 76;
constexpr unsigned int kStreamNonBlocking = 1U;
constexpr int kMemoryTypeHost = 1;
constexpr int kMemoryTypeDevice = 2;

enum CUjitOption : int {
    kCuJitErrorLogBuffer = 5,
    kCuJitErrorLogBufferSizeBytes = 6,
    kCuJitOptimizationLevel = 7,
};

struct CudaMemcpy2D {
    std::size_t src_x_in_bytes = 0;
    std::size_t src_y = 0;
    int src_memory_type = 0;
    const void* src_host = nullptr;
    CUdeviceptr src_device = 0;
    void* src_array = nullptr;
    std::size_t src_pitch = 0;

    std::size_t dst_x_in_bytes = 0;
    std::size_t dst_y = 0;
    int dst_memory_type = 0;
    void* dst_host = nullptr;
    CUdeviceptr dst_device = 0;
    void* dst_array = nullptr;
    std::size_t dst_pitch = 0;

    std::size_t width_in_bytes = 0;
    std::size_t height = 0;
};

#define CUDA_DRV_CALL __stdcall

using PfnCuInit = CUresult(CUDA_DRV_CALL*)(unsigned int);
using PfnCuDeviceGetCount = CUresult(CUDA_DRV_CALL*)(int*);
using PfnCuDeviceGet = CUresult(CUDA_DRV_CALL*)(CUdevice*, int);
using PfnCuDeviceGetName = CUresult(CUDA_DRV_CALL*)(char*, int, CUdevice);
using PfnCuDeviceGetAttribute = CUresult(CUDA_DRV_CALL*)(int*, int, CUdevice);
using PfnCuDeviceTotalMem = CUresult(CUDA_DRV_CALL*)(std::size_t*, CUdevice);
using PfnCuDevicePrimaryCtxSetFlags = CUresult(CUDA_DRV_CALL*)(CUdevice, unsigned int);
using PfnCuDevicePrimaryCtxRetain = CUresult(CUDA_DRV_CALL*)(CUcontext*, CUdevice);
using PfnCuDevicePrimaryCtxRelease = CUresult(CUDA_DRV_CALL*)(CUdevice);
using PfnCuCtxPushCurrent = CUresult(CUDA_DRV_CALL*)(CUcontext);
using PfnCuCtxPopCurrent = CUresult(CUDA_DRV_CALL*)(CUcontext*);
using PfnCuMemAlloc = CUresult(CUDA_DRV_CALL*)(CUdeviceptr*, std::size_t);
using PfnCuMemFree = CUresult(CUDA_DRV_CALL*)(CUdeviceptr);
using PfnCuMemcpyHtoD = CUresult(CUDA_DRV_CALL*)(CUdeviceptr, const void*, std::size_t);
using PfnCuMemcpyHtoDAsync = CUresult(CUDA_DRV_CALL*)(CUdeviceptr, const void*, std::size_t, CUstream);
using PfnCuMemcpyDtoH = CUresult(CUDA_DRV_CALL*)(void*, CUdeviceptr, std::size_t);
using PfnCuMemcpyDtoHAsync = CUresult(CUDA_DRV_CALL*)(void*, CUdeviceptr, std::size_t, CUstream);
using PfnCuMemcpyDtoD = CUresult(CUDA_DRV_CALL*)(CUdeviceptr, CUdeviceptr, std::size_t);
using PfnCuMemcpyDtoDAsync = CUresult(CUDA_DRV_CALL*)(CUdeviceptr, CUdeviceptr, std::size_t, CUstream);
using PfnCuMemcpy2D = CUresult(CUDA_DRV_CALL*)(const CudaMemcpy2D*);
using PfnCuMemcpy2DAsync = CUresult(CUDA_DRV_CALL*)(const CudaMemcpy2D*, CUstream);
using PfnCuMemsetD8 = CUresult(CUDA_DRV_CALL*)(CUdeviceptr, unsigned char, std::size_t);
using PfnCuMemsetD8Async = CUresult(CUDA_DRV_CALL*)(CUdeviceptr, unsigned char, std::size_t, CUstream);
using PfnCuMemsetD32 = CUresult(CUDA_DRV_CALL*)(CUdeviceptr, unsigned int, std::size_t);
using PfnCuMemsetD32Async = CUresult(CUDA_DRV_CALL*)(CUdeviceptr, unsigned int, std::size_t, CUstream);
using PfnCuStreamCreate = CUresult(CUDA_DRV_CALL*)(CUstream*, unsigned int);
using PfnCuStreamDestroy = CUresult(CUDA_DRV_CALL*)(CUstream);
using PfnCuStreamSynchronize = CUresult(CUDA_DRV_CALL*)(CUstream);
using PfnCuModuleLoadData = CUresult(CUDA_DRV_CALL*)(CUmodule*, const void*);
using PfnCuModuleLoadDataEx = CUresult(CUDA_DRV_CALL*)(CUmodule*, const void*, unsigned int, int*, void**);
using PfnCuModuleUnload = CUresult(CUDA_DRV_CALL*)(CUmodule);
using PfnCuModuleGetFunction = CUresult(CUDA_DRV_CALL*)(CUfunction*, CUmodule, const char*);
using PfnCuLaunchKernel = CUresult(CUDA_DRV_CALL*)(CUfunction,
                                                   unsigned int, unsigned int, unsigned int,
                                                   unsigned int, unsigned int, unsigned int,
                                                   unsigned int, CUstream, void**, void**);
using PfnCuGetErrorString = CUresult(CUDA_DRV_CALL*)(CUresult, const char**);

struct CudaApiTable {
    HMODULE dll = nullptr;
    PfnCuInit cuInit = nullptr;
    PfnCuDeviceGetCount cuDeviceGetCount = nullptr;
    PfnCuDeviceGet cuDeviceGet = nullptr;
    PfnCuDeviceGetName cuDeviceGetName = nullptr;
    PfnCuDeviceGetAttribute cuDeviceGetAttribute = nullptr;
    PfnCuDeviceTotalMem cuDeviceTotalMem = nullptr;
    PfnCuDevicePrimaryCtxSetFlags cuDevicePrimaryCtxSetFlags = nullptr;
    PfnCuDevicePrimaryCtxRetain cuDevicePrimaryCtxRetain = nullptr;
    PfnCuDevicePrimaryCtxRelease cuDevicePrimaryCtxRelease = nullptr;
    PfnCuCtxPushCurrent cuCtxPushCurrent = nullptr;
    PfnCuCtxPopCurrent cuCtxPopCurrent = nullptr;
    PfnCuMemAlloc cuMemAlloc = nullptr;
    PfnCuMemFree cuMemFree = nullptr;
    PfnCuMemcpyHtoD cuMemcpyHtoD = nullptr;
    PfnCuMemcpyHtoDAsync cuMemcpyHtoDAsync = nullptr;
    PfnCuMemcpyDtoH cuMemcpyDtoH = nullptr;
    PfnCuMemcpyDtoHAsync cuMemcpyDtoHAsync = nullptr;
    PfnCuMemcpyDtoD cuMemcpyDtoD = nullptr;
    PfnCuMemcpyDtoDAsync cuMemcpyDtoDAsync = nullptr;
    PfnCuMemcpy2D cuMemcpy2D = nullptr;
    PfnCuMemcpy2DAsync cuMemcpy2DAsync = nullptr;
    PfnCuMemsetD8 cuMemsetD8 = nullptr;
    PfnCuMemsetD8Async cuMemsetD8Async = nullptr;
    PfnCuMemsetD32 cuMemsetD32 = nullptr;
    PfnCuMemsetD32Async cuMemsetD32Async = nullptr;
    PfnCuStreamCreate cuStreamCreate = nullptr;
    PfnCuStreamDestroy cuStreamDestroy = nullptr;
    PfnCuStreamSynchronize cuStreamSynchronize = nullptr;
    PfnCuModuleLoadData cuModuleLoadData = nullptr;
    PfnCuModuleLoadDataEx cuModuleLoadDataEx = nullptr;
    PfnCuModuleUnload cuModuleUnload = nullptr;
    PfnCuModuleGetFunction cuModuleGetFunction = nullptr;
    PfnCuLaunchKernel cuLaunchKernel = nullptr;
    PfnCuGetErrorString cuGetErrorString = nullptr;

    template <typename Fn>
    [[nodiscard]] bool load_sym(Fn& out_fn, const char* primary, const char* fallback = nullptr) noexcept {
        FARPROC sym = ::GetProcAddress(dll, primary);
        if (sym == nullptr && fallback != nullptr) {
            sym = ::GetProcAddress(dll, fallback);
        }
        if (sym == nullptr) {
            return false;
        }
        static_assert(sizeof(Fn) == sizeof(FARPROC));
        std::memcpy(&out_fn, &sym, sizeof(Fn));
        return true;
    }

    [[nodiscard]] bool load() noexcept {
        dll = ::LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (dll == nullptr) {
            return false;
        }
        return load_sym(cuInit, "cuInit") &&
               load_sym(cuDeviceGetCount, "cuDeviceGetCount") &&
               load_sym(cuDeviceGet, "cuDeviceGet") &&
               load_sym(cuDeviceGetName, "cuDeviceGetName") &&
               load_sym(cuDeviceGetAttribute, "cuDeviceGetAttribute") &&
               load_sym(cuDeviceTotalMem, "cuDeviceTotalMem_v2", "cuDeviceTotalMem") &&
               load_sym(cuDevicePrimaryCtxSetFlags, "cuDevicePrimaryCtxSetFlags_v2", "cuDevicePrimaryCtxSetFlags") &&
               load_sym(cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain") &&
               load_sym(cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease") &&
               load_sym(cuCtxPushCurrent, "cuCtxPushCurrent_v2", "cuCtxPushCurrent") &&
               load_sym(cuCtxPopCurrent, "cuCtxPopCurrent_v2", "cuCtxPopCurrent") &&
               load_sym(cuMemAlloc, "cuMemAlloc_v2", "cuMemAlloc") &&
               load_sym(cuMemFree, "cuMemFree_v2", "cuMemFree") &&
               load_sym(cuMemcpyHtoD, "cuMemcpyHtoD_v2", "cuMemcpyHtoD") &&
               load_sym(cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync") &&
               load_sym(cuMemcpyDtoH, "cuMemcpyDtoH_v2", "cuMemcpyDtoH") &&
               load_sym(cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync") &&
               load_sym(cuMemcpyDtoD, "cuMemcpyDtoD_v2", "cuMemcpyDtoD") &&
               load_sym(cuMemcpyDtoDAsync, "cuMemcpyDtoDAsync_v2", "cuMemcpyDtoDAsync") &&
               load_sym(cuMemcpy2D, "cuMemcpy2D_v2", "cuMemcpy2D") &&
               load_sym(cuMemcpy2DAsync, "cuMemcpy2DAsync_v2", "cuMemcpy2DAsync") &&
               load_sym(cuMemsetD8, "cuMemsetD8_v2", "cuMemsetD8") &&
               load_sym(cuMemsetD8Async, "cuMemsetD8Async") &&
               load_sym(cuMemsetD32, "cuMemsetD32_v2", "cuMemsetD32") &&
               load_sym(cuMemsetD32Async, "cuMemsetD32Async") &&
               load_sym(cuStreamCreate, "cuStreamCreate") &&
               load_sym(cuStreamDestroy, "cuStreamDestroy_v2", "cuStreamDestroy") &&
               load_sym(cuStreamSynchronize, "cuStreamSynchronize") &&
               load_sym(cuModuleLoadData, "cuModuleLoadData") &&
               load_sym(cuModuleLoadDataEx, "cuModuleLoadDataEx") &&
               load_sym(cuModuleUnload, "cuModuleUnload") &&
               load_sym(cuModuleGetFunction, "cuModuleGetFunction") &&
               load_sym(cuLaunchKernel, "cuLaunchKernel") &&
               load_sym(cuGetErrorString, "cuGetErrorString");
    }

    [[nodiscard]] const char* error_str(CUresult rc) const noexcept {
        const char* msg = nullptr;
        if (cuGetErrorString != nullptr && cuGetErrorString(rc, &msg) == kCudaSuccess && msg != nullptr) {
            return msg;
        }
        return "CUDA driver error";
    }
};

}  // namespace

struct CudaDriver::Impl {
    CudaApiTable api;
    GpuDeviceInfo info;
    CUdevice device = -1;
    CUcontext primary_ctx = nullptr;
};

CudaDriver::~CudaDriver() = default;

CudaDriver* CudaDriver::instance() noexcept {
    static std::once_flag s_init_flag;
    static CudaDriver* s_driver = nullptr;

    std::call_once(s_init_flag, []() noexcept {
        try {
            auto* impl = new Impl();
            if (!impl->api.load()) {
                delete impl;
                return;
            }
            if (impl->api.cuInit(0U) != kCudaSuccess) {
                delete impl;
                return;
            }

            int count = 0;
            if (impl->api.cuDeviceGetCount(&count) != kCudaSuccess || count <= 0) {
                delete impl;
                return;
            }

            GpuDeviceInfo best_info;
            CUdevice best_dev = -1;
            for (int ordinal = 0; ordinal < count; ++ordinal) {
                CUdevice dev = -1;
                if (impl->api.cuDeviceGet(&dev, ordinal) != kCudaSuccess) {
                    continue;
                }
                int major = 0;
                int minor = 0;
                int sm_count = 0;
                if (impl->api.cuDeviceGetAttribute(&major, kAttrComputeCapabilityMajor, dev) != kCudaSuccess ||
                    impl->api.cuDeviceGetAttribute(&minor, kAttrComputeCapabilityMinor, dev) != kCudaSuccess) {
                    continue;
                }
                (void)impl->api.cuDeviceGetAttribute(&sm_count, kAttrMultiprocessorCount, dev);

                std::size_t total_mem = 0;
                (void)impl->api.cuDeviceTotalMem(&total_mem, dev);

                std::array<char, 256> dev_name{};
                (void)impl->api.cuDeviceGetName(dev_name.data(), static_cast<int>(dev_name.size()), dev);

                GpuDeviceInfo candidate{
                    ordinal,
                    major,
                    minor,
                    sm_count,
                    total_mem,
                    std::string(dev_name.data()),
                };
                if (!candidate.is_supported_sm()) {
                    continue;
                }

                const auto cand_key = std::tuple{candidate.compute_major, candidate.compute_minor, candidate.total_vram_bytes};
                const auto best_key = std::tuple{best_info.compute_major, best_info.compute_minor, best_info.total_vram_bytes};
                if (best_dev < 0 || cand_key > best_key) {
                    best_info = std::move(candidate);
                    best_dev = dev;
                }
            }

            if (best_dev < 0) {
                delete impl;
                return;
            }

            // Match FFmpeg libavutil/hwcontext_cuda's CU_CTX_SCHED_BLOCKING_SYNC (0x04)
            // before retaining the primary context so AV_CUDA_USE_PRIMARY_CONTEXT shares
            // the exact same primary context with zero flag mismatch and zero spin-wait.
            constexpr unsigned int kCuCtxSchedBlockingSync = 0x04U;
            (void)impl->api.cuDevicePrimaryCtxSetFlags(best_dev, kCuCtxSchedBlockingSync);

            CUcontext ctx = nullptr;
            if (impl->api.cuDevicePrimaryCtxRetain(&ctx, best_dev) != kCudaSuccess || ctx == nullptr) {
                delete impl;
                return;
            }
            if (impl->api.cuCtxPushCurrent(ctx) != kCudaSuccess) {
                (void)impl->api.cuDevicePrimaryCtxRelease(best_dev);
                delete impl;
                return;
            }
            CUcontext popped = nullptr;
            (void)impl->api.cuCtxPopCurrent(&popped);

            impl->info = std::move(best_info);
            impl->device = best_dev;
            impl->primary_ctx = ctx;

            auto* drv = new CudaDriver();
            drv->impl_ = impl;
            s_driver = drv;

            BOOST_LOG_TRIVIAL(debug) << "StrikeMamba CUDA Driver initialized on GPU "
                                     << drv->impl_->info.device_index << ": "
                                     << drv->impl_->info.name << " (SM "
                                     << drv->impl_->info.compute_major << "."
                                     << drv->impl_->info.compute_minor << ", "
                                     << (drv->impl_->info.total_vram_bytes >> 20U) << " MiB VRAM)";
        } catch (...) {
            s_driver = nullptr;
        }
    });

    return s_driver;
}

bool is_platform_supported() noexcept {
    return true;
}

bool is_gpu_available() noexcept {
    return CudaDriver::instance() != nullptr;
}

std::optional<GpuDeviceInfo> probe_gpu_device() noexcept {
    const CudaDriver* drv = CudaDriver::instance();
    if (drv == nullptr) {
        return std::nullopt;
    }
    return drv->device_info();
}

const GpuDeviceInfo& CudaDriver::device_info() const noexcept {
    return impl_->info;
}

int CudaDriver::device_ordinal() const noexcept {
    return impl_->info.device_index;
}

OpaqueContext CudaDriver::primary_context() const noexcept {
    return impl_->primary_ctx;
}

bool CudaDriver::push_context() const noexcept {
    return impl_ != nullptr && impl_->api.cuCtxPushCurrent(impl_->primary_ctx) == kCudaSuccess;
}

void CudaDriver::pop_context() const noexcept {
    if (impl_ != nullptr) {
        CUcontext popped = nullptr;
        (void)impl_->api.cuCtxPopCurrent(&popped);
    }
}

DevicePtr CudaDriver::alloc(std::size_t byte_size) const noexcept {
    if (impl_ == nullptr || byte_size == 0) {
        return 0;
    }
    CUdeviceptr ptr = 0;
    if (impl_->api.cuMemAlloc(&ptr, byte_size) != kCudaSuccess) {
        return 0;
    }
    return ptr;
}

void CudaDriver::free(DevicePtr ptr) const noexcept {
    if (impl_ != nullptr && ptr != 0) {
        ScopedContext ctx(*this);
        if (ctx.ok()) {
            (void)impl_->api.cuMemFree(ptr);
        }
    }
}

bool CudaDriver::memcpy_htod(DevicePtr dst,
                             const void* src,
                             std::size_t byte_size,
                             OpaqueStream stream) const noexcept {
    if (byte_size == 0) {
        return true;
    }
    if (impl_ == nullptr || dst == 0 || src == nullptr) {
        return false;
    }
    if (stream != nullptr) {
        return impl_->api.cuMemcpyHtoDAsync(dst, src, byte_size, stream) == kCudaSuccess;
    }
    return impl_->api.cuMemcpyHtoD(dst, src, byte_size) == kCudaSuccess;
}

bool CudaDriver::memcpy_dtoh(void* dst,
                             DevicePtr src,
                             std::size_t byte_size,
                             OpaqueStream stream) const noexcept {
    if (byte_size == 0) {
        return true;
    }
    if (impl_ == nullptr || dst == nullptr || src == 0) {
        return false;
    }
    if (stream != nullptr) {
        return impl_->api.cuMemcpyDtoHAsync(dst, src, byte_size, stream) == kCudaSuccess;
    }
    return impl_->api.cuMemcpyDtoH(dst, src, byte_size) == kCudaSuccess;
}

bool CudaDriver::memcpy_dtod(DevicePtr dst,
                             DevicePtr src,
                             std::size_t byte_size,
                             OpaqueStream stream) const noexcept {
    if (byte_size == 0) {
        return true;
    }
    if (impl_ == nullptr || dst == 0 || src == 0) {
        return false;
    }
    if (stream != nullptr) {
        return impl_->api.cuMemcpyDtoDAsync(dst, src, byte_size, stream) == kCudaSuccess;
    }
    return impl_->api.cuMemcpyDtoD(dst, src, byte_size) == kCudaSuccess;
}

bool CudaDriver::memcpy_2d_htod(DevicePtr dst,
                                std::size_t dst_pitch,
                                const void* src,
                                std::size_t src_pitch,
                                std::size_t width_bytes,
                                std::size_t height_rows,
                                OpaqueStream stream) const noexcept {
    if (width_bytes == 0 || height_rows == 0) {
        return true;
    }
    if (impl_ == nullptr || dst == 0 || src == nullptr ||
        dst_pitch < width_bytes || src_pitch < width_bytes) {
        return false;
    }
    CudaMemcpy2D copy{};
    copy.src_memory_type = kMemoryTypeHost;
    copy.src_host = src;
    copy.src_pitch = src_pitch;
    copy.dst_memory_type = kMemoryTypeDevice;
    copy.dst_device = dst;
    copy.dst_pitch = dst_pitch;
    copy.width_in_bytes = width_bytes;
    copy.height = height_rows;

    if (stream != nullptr) {
        return impl_->api.cuMemcpy2DAsync(&copy, stream) == kCudaSuccess;
    }
    return impl_->api.cuMemcpy2D(&copy) == kCudaSuccess;
}

bool CudaDriver::memset_d8(DevicePtr dst,
                           std::uint8_t value,
                           std::size_t byte_size,
                           OpaqueStream stream) const noexcept {
    if (byte_size == 0) {
        return true;
    }
    if (impl_ == nullptr || dst == 0) {
        return false;
    }
    if (stream != nullptr) {
        return impl_->api.cuMemsetD8Async(dst, value, byte_size, stream) == kCudaSuccess;
    }
    return impl_->api.cuMemsetD8(dst, value, byte_size) == kCudaSuccess;
}

bool CudaDriver::memset_d32(DevicePtr dst,
                            std::uint32_t value,
                            std::size_t count_u32,
                            OpaqueStream stream) const noexcept {
    if (count_u32 == 0) {
        return true;
    }
    if (impl_ == nullptr || dst == 0) {
        return false;
    }
    if (stream != nullptr) {
        return impl_->api.cuMemsetD32Async(dst, value, count_u32, stream) == kCudaSuccess;
    }
    return impl_->api.cuMemsetD32(dst, value, count_u32) == kCudaSuccess;
}

OpaqueStream CudaDriver::create_stream() const noexcept {
    if (impl_ == nullptr) {
        return nullptr;
    }
    CUstream stream = nullptr;
    if (impl_->api.cuStreamCreate(&stream, kStreamNonBlocking) != kCudaSuccess) {
        return nullptr;
    }
    return stream;
}

void CudaDriver::destroy_stream(OpaqueStream stream) const noexcept {
    if (impl_ != nullptr && stream != nullptr) {
        ScopedContext ctx(*this);
        if (ctx.ok()) {
            (void)impl_->api.cuStreamDestroy(stream);
        }
    }
}

bool CudaDriver::synchronize_stream(OpaqueStream stream) const noexcept {
    return impl_ != nullptr && impl_->api.cuStreamSynchronize(stream) == kCudaSuccess;
}

OpaqueModule CudaDriver::load_ptx_module(std::string_view ptx_source,
                                         std::string* out_error_log) const noexcept {
    if (impl_ == nullptr || ptx_source.empty()) {
        return nullptr;
    }
    try {
        std::string null_terminated(ptx_source);
        std::array<char, 8192> err_buf{};
        std::array<int, 3> opts{
            kCuJitErrorLogBuffer,
            kCuJitErrorLogBufferSizeBytes,
            kCuJitOptimizationLevel,
        };
        std::array<void*, 3> vals{
            err_buf.data(),
            reinterpret_cast<void*>(static_cast<std::uintptr_t>(err_buf.size() - 1)),
            reinterpret_cast<void*>(static_cast<std::uintptr_t>(4U)),
        };

        CUmodule mod = nullptr;
        const CUresult rc = impl_->api.cuModuleLoadDataEx(
            &mod,
            null_terminated.c_str(),
            static_cast<unsigned int>(opts.size()),
            opts.data(),
            vals.data());
        if (rc != kCudaSuccess || mod == nullptr) {
            if (out_error_log != nullptr) {
                *out_error_log = std::string(impl_->api.error_str(rc)) + ": " + err_buf.data();
            }
            return nullptr;
        }
        return mod;
    } catch (...) {
        return nullptr;
    }
}

void CudaDriver::unload_module(OpaqueModule mod) const noexcept {
    if (impl_ != nullptr && mod != nullptr) {
        ScopedContext ctx(*this);
        if (ctx.ok()) {
            (void)impl_->api.cuModuleUnload(mod);
        }
    }
}

OpaqueFunction CudaDriver::get_function(OpaqueModule mod, const char* kernel_name) const noexcept {
    if (impl_ == nullptr || mod == nullptr || kernel_name == nullptr) {
        return nullptr;
    }
    CUfunction fn = nullptr;
    if (impl_->api.cuModuleGetFunction(&fn, mod, kernel_name) != kCudaSuccess) {
        return nullptr;
    }
    return fn;
}

bool CudaDriver::launch_kernel(OpaqueFunction func,
                               unsigned int grid_x,
                               unsigned int grid_y,
                               unsigned int grid_z,
                               unsigned int block_x,
                               unsigned int block_y,
                               unsigned int block_z,
                               unsigned int shared_mem_bytes,
                               OpaqueStream stream,
                               void** kernel_params) const noexcept {
    if (impl_ == nullptr || func == nullptr) {
        return false;
    }
    const CUresult rc = impl_->api.cuLaunchKernel(
        func,
        grid_x, grid_y, grid_z,
        block_x, block_y, block_z,
        shared_mem_bytes,
        stream,
        kernel_params,
        nullptr);
    if (rc != kCudaSuccess) {
        try {
            BOOST_LOG_TRIVIAL(error) << "CUDA kernel launch failed: " << impl_->api.error_str(rc);
        } catch (...) {
        }
        return false;
    }
    return true;
}

#else  // !_WIN32

struct CudaDriver::Impl {};
CudaDriver::~CudaDriver() = default;

bool is_platform_supported() noexcept { return false; }
bool is_gpu_available() noexcept { return false; }
std::optional<GpuDeviceInfo> probe_gpu_device() noexcept { return std::nullopt; }

CudaDriver* CudaDriver::instance() noexcept { return nullptr; }

const GpuDeviceInfo& CudaDriver::device_info() const noexcept {
    static const GpuDeviceInfo kEmpty{};
    return kEmpty;
}
int CudaDriver::device_ordinal() const noexcept { return -1; }
OpaqueContext CudaDriver::primary_context() const noexcept { return nullptr; }
bool CudaDriver::push_context() const noexcept { return false; }
void CudaDriver::pop_context() const noexcept {}
DevicePtr CudaDriver::alloc(std::size_t) const noexcept { return 0; }
void CudaDriver::free(DevicePtr) const noexcept {}
bool CudaDriver::memcpy_htod(DevicePtr, const void*, std::size_t, OpaqueStream) const noexcept { return false; }
bool CudaDriver::memcpy_dtoh(void*, DevicePtr, std::size_t, OpaqueStream) const noexcept { return false; }
bool CudaDriver::memcpy_dtod(DevicePtr, DevicePtr, std::size_t, OpaqueStream) const noexcept { return false; }
bool CudaDriver::memcpy_2d_htod(DevicePtr, std::size_t, const void*, std::size_t, std::size_t, std::size_t, OpaqueStream) const noexcept { return false; }
bool CudaDriver::memset_d8(DevicePtr, std::uint8_t, std::size_t, OpaqueStream) const noexcept { return false; }
bool CudaDriver::memset_d32(DevicePtr, std::uint32_t, std::size_t, OpaqueStream) const noexcept { return false; }
OpaqueStream CudaDriver::create_stream() const noexcept { return nullptr; }
void CudaDriver::destroy_stream(OpaqueStream) const noexcept {}
bool CudaDriver::synchronize_stream(OpaqueStream) const noexcept { return false; }
OpaqueModule CudaDriver::load_ptx_module(std::string_view, std::string*) const noexcept { return nullptr; }
void CudaDriver::unload_module(OpaqueModule) const noexcept {}
OpaqueFunction CudaDriver::get_function(OpaqueModule, const char*) const noexcept { return nullptr; }
bool CudaDriver::launch_kernel(OpaqueFunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, OpaqueStream, void**) const noexcept { return false; }

#endif  // _WIN32

ScopedDeviceBuffer::ScopedDeviceBuffer(std::size_t byte_size) noexcept {
    (void)resize(byte_size);
}

ScopedDeviceBuffer::~ScopedDeviceBuffer() {
    reset();
}

ScopedDeviceBuffer::ScopedDeviceBuffer(ScopedDeviceBuffer&& other) noexcept
    : ptr_(std::exchange(other.ptr_, 0)),
      size_bytes_(std::exchange(other.size_bytes_, 0)) {}

ScopedDeviceBuffer& ScopedDeviceBuffer::operator=(ScopedDeviceBuffer&& other) noexcept {
    if (this != &other) {
        reset();
        ptr_ = std::exchange(other.ptr_, 0);
        size_bytes_ = std::exchange(other.size_bytes_, 0);
    }
    return *this;
}

bool ScopedDeviceBuffer::resize(std::size_t byte_size) noexcept {
    if (byte_size == 0) {
        reset();
        return true;
    }
    if (ptr_ != 0 && size_bytes_ >= byte_size) {
        return true;
    }
    const CudaDriver* drv = CudaDriver::instance();
    if (drv == nullptr) {
        return false;
    }
    CudaDriver::ScopedContext ctx(*drv);
    if (!ctx.ok()) {
        return false;
    }
    const DevicePtr new_ptr = drv->alloc(byte_size);
    if (new_ptr == 0) {
        return false;
    }
    if (ptr_ != 0) {
        drv->free(ptr_);
    }
    ptr_ = new_ptr;
    size_bytes_ = byte_size;
    return true;
}

void ScopedDeviceBuffer::reset() noexcept {
    if (ptr_ != 0) {
        if (const CudaDriver* drv = CudaDriver::instance(); drv != nullptr) {
            drv->free(ptr_);
        }
        ptr_ = 0;
        size_bytes_ = 0;
    }
}

}  // namespace extract::gpu
