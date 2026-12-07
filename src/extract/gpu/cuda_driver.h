#pragma once

// ---------------------------------------------------------------------------
// extract/gpu/cuda_driver.h – Dynamic nvcuda.dll CUDA Driver API loader &
// primary-context manager (SM >= 8.0 Ampere/Ada/Blackwell, zero CUDA SDK DLLs).
//
// Physically insulates Win32 HMODULE and raw CUDA Driver function tables so
// callers need zero CUDA headers at compile time and zero cudart DLLs at run time.
// On non-Windows platforms, compiles cleanly as a fail-fast stub.
// ---------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace extract::gpu {

using DevicePtr = std::uint64_t;      // Matches 64-bit CUdeviceptr
using OpaqueContext = void*;          // Matches CUcontext
using OpaqueStream = void*;           // Matches CUstream
using OpaqueModule = void*;           // Matches CUmodule
using OpaqueFunction = void*;         // Matches CUfunction

inline constexpr int kMinRequiredSmMajor = 8;
inline constexpr int kMinRequiredSmMinor = 0;

struct GpuDeviceInfo {
    int device_index = -1;
    int compute_major = 0;
    int compute_minor = 0;
    int multiprocessor_count = 0;
    std::size_t total_vram_bytes = 0;
    std::string name;

    [[nodiscard]] constexpr bool is_supported_sm() const noexcept {
        return compute_major > kMinRequiredSmMajor ||
               (compute_major == kMinRequiredSmMajor && compute_minor >= kMinRequiredSmMinor);
    }
};

// True on Windows x64; false on Linux/macOS (Windows-first NVIDIA-GPU-only build).
[[nodiscard]] bool is_platform_supported() noexcept;

// True iff is_platform_supported(), nvcuda.dll loads from System32, cuInit(0)
// succeeds, at least one NVIDIA GPU has compute capability >= 8.0, and its
// primary CUDA context can be retained and made current. Never throws.
[[nodiscard]] bool is_gpu_available() noexcept;

// Returns metadata for the highest-capability SM >= 8.0 NVIDIA GPU on the host,
// or std::nullopt when !is_gpu_available(). Never throws.
[[nodiscard]] std::optional<GpuDeviceInfo> probe_gpu_device() noexcept;

// Thread-safe singleton managing the process-wide retained CUDA primary context
// on the selected SM >= 8.0 NVIDIA GPU. Shared between StrikeMambaEngine and
// NvdecScanner so NVDEC decoded surfaces reside in the exact same CUcontext.
class CudaDriver {
public:
    // Returns nullptr if !is_gpu_available(). Thread-safe lazy initialization.
    [[nodiscard]] static CudaDriver* instance() noexcept;

    CudaDriver(const CudaDriver&) = delete;
    CudaDriver& operator=(const CudaDriver&) = delete;

    [[nodiscard]] const GpuDeviceInfo& device_info() const noexcept;
    [[nodiscard]] int device_ordinal() const noexcept;
    [[nodiscard]] OpaqueContext primary_context() const noexcept;

    // Pushes the retained primary context onto the calling OS thread's context stack.
    [[nodiscard]] bool push_context() const noexcept;
    void pop_context() const noexcept;

    // RAII guard binding the primary context to the current OS thread for a scope.
    class ScopedContext {
    public:
        explicit ScopedContext(const CudaDriver& drv) noexcept
            : drv_(&drv), active_(drv.push_context()) {}
        ~ScopedContext() {
            if (active_ && drv_ != nullptr) {
                drv_->pop_context();
            }
        }
        ScopedContext(const ScopedContext&) = delete;
        ScopedContext& operator=(const ScopedContext&) = delete;
        [[nodiscard]] bool ok() const noexcept { return active_; }

    private:
        const CudaDriver* drv_ = nullptr;
        bool active_ = false;
    };

    // Device memory management & async transfers (caller must hold ScopedContext).
    [[nodiscard]] DevicePtr alloc(std::size_t byte_size) const noexcept;
    void free(DevicePtr ptr) const noexcept;

    [[nodiscard]] bool memcpy_htod(DevicePtr dst,
                                   const void* src,
                                   std::size_t byte_size,
                                   OpaqueStream stream = nullptr) const noexcept;
    [[nodiscard]] bool memcpy_dtoh(void* dst,
                                   DevicePtr src,
                                   std::size_t byte_size,
                                   OpaqueStream stream = nullptr) const noexcept;
    [[nodiscard]] bool memcpy_dtod(DevicePtr dst,
                                   DevicePtr src,
                                   std::size_t byte_size,
                                   OpaqueStream stream = nullptr) const noexcept;
    [[nodiscard]] bool memcpy_2d_htod(DevicePtr dst,
                                      std::size_t dst_pitch,
                                      const void* src,
                                      std::size_t src_pitch,
                                      std::size_t width_bytes,
                                      std::size_t height_rows,
                                      OpaqueStream stream = nullptr) const noexcept;
    [[nodiscard]] bool memset_d8(DevicePtr dst,
                                 std::uint8_t value,
                                 std::size_t byte_size,
                                 OpaqueStream stream = nullptr) const noexcept;
    [[nodiscard]] bool memset_d32(DevicePtr dst,
                                  std::uint32_t value,
                                  std::size_t count_u32,
                                  OpaqueStream stream = nullptr) const noexcept;

    // Stream lifecycle.
    [[nodiscard]] OpaqueStream create_stream() const noexcept;
    void destroy_stream(OpaqueStream stream) const noexcept;
    [[nodiscard]] bool synchronize_stream(OpaqueStream stream = nullptr) const noexcept;

    // PTX JIT compilation & kernel launch via CUDA Driver API.
    [[nodiscard]] OpaqueModule load_ptx_module(std::string_view ptx_source,
                                               std::string* out_error_log = nullptr) const noexcept;
    void unload_module(OpaqueModule mod) const noexcept;
    [[nodiscard]] OpaqueFunction get_function(OpaqueModule mod,
                                              const char* kernel_name) const noexcept;

    [[nodiscard]] bool launch_kernel(OpaqueFunction func,
                                     unsigned int grid_x,
                                     unsigned int grid_y,
                                     unsigned int grid_z,
                                     unsigned int block_x,
                                     unsigned int block_y,
                                     unsigned int block_z,
                                     unsigned int shared_mem_bytes,
                                     OpaqueStream stream,
                                     void** kernel_params) const noexcept;

private:
    CudaDriver() = default;
    ~CudaDriver();

    struct Impl;
    Impl* impl_ = nullptr;
};

// Move-only RAII wrapper for a VRAM allocation owned by CudaDriver::instance().
class ScopedDeviceBuffer {
public:
    ScopedDeviceBuffer() noexcept = default;
    explicit ScopedDeviceBuffer(std::size_t byte_size) noexcept;
    ~ScopedDeviceBuffer();

    ScopedDeviceBuffer(const ScopedDeviceBuffer&) = delete;
    ScopedDeviceBuffer& operator=(const ScopedDeviceBuffer&) = delete;
    ScopedDeviceBuffer(ScopedDeviceBuffer&& other) noexcept;
    ScopedDeviceBuffer& operator=(ScopedDeviceBuffer&& other) noexcept;

    [[nodiscard]] bool resize(std::size_t byte_size) noexcept;
    void reset() noexcept;

    [[nodiscard]] DevicePtr get() const noexcept { return ptr_; }
    [[nodiscard]] std::size_t size_bytes() const noexcept { return size_bytes_; }
    [[nodiscard]] explicit operator bool() const noexcept { return ptr_ != 0; }

private:
    DevicePtr ptr_ = 0;
    std::size_t size_bytes_ = 0;
};

}  // namespace extract::gpu
