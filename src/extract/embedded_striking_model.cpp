#include "extract/embedded_striking_model.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace extract_detail {

#ifdef _WIN32
namespace {

constexpr std::wstring_view kModelDllFilename = L"strikemamba_model.dll";
constexpr const char* kModelExportSymbol = "strikemamba_get_embedded_model";
constexpr std::size_t kInitialPathBufferChars = 512;
constexpr std::size_t kMaxPathBufferChars = 65536;

using GetEmbeddedModelFn = const unsigned char* (*)(std::uint64_t*);

class ScopedModule {
public:
    explicit ScopedModule(HMODULE handle) noexcept : handle_(handle) {}
    ~ScopedModule() noexcept {
        if (handle_ != nullptr) {
            ::FreeLibrary(handle_);
        }
    }

    ScopedModule(const ScopedModule&) = delete;
    ScopedModule& operator=(const ScopedModule&) = delete;

    [[nodiscard]] HMODULE get() const noexcept { return handle_; }
    [[nodiscard]] explicit operator bool() const noexcept { return handle_ != nullptr; }

    [[nodiscard]] HMODULE release() noexcept { return std::exchange(handle_, nullptr); }

private:
    HMODULE handle_ = nullptr;
};

[[nodiscard]] std::wstring query_executable_path() {
    std::wstring buffer(kInitialPathBufferChars, L'\0');
    while (buffer.size() <= kMaxPathBufferChars) {
        const DWORD copied =
            ::GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (copied == 0) {
            return {};
        }
        if (copied < buffer.size()) {
            buffer.resize(copied);
            return buffer;
        }
        buffer.resize(buffer.size() * 2U, L'\0');
    }
    return {};
}

[[nodiscard]] std::span<const std::byte> load_embedded_model_from_dll() noexcept {
    try {
        const std::wstring exe_path = query_executable_path();
        const std::size_t sep = exe_path.find_last_of(L"\\/");
        if (sep == std::wstring::npos) {
            return {};
        }

        std::wstring dll_path = exe_path.substr(0, sep + 1U);
        dll_path.back() = L'\\';
        dll_path.append(kModelDllFilename);

        ScopedModule module(::LoadLibraryExW(
            dll_path.c_str(),
            nullptr,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32));
        if (!module) {
            return {};
        }

        const auto get_model = reinterpret_cast<GetEmbeddedModelFn>(
            reinterpret_cast<void*>(::GetProcAddress(module.get(), kModelExportSymbol)));
        if (get_model == nullptr) {
            return {};
        }

        std::uint64_t raw_size = 0;
        const unsigned char* const raw_data = get_model(&raw_size);
        if (raw_data == nullptr || raw_size == 0 ||
            raw_size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
            return {};
        }

        // Retain the mapped read-only .rdata module for the process lifetime so the
        // returned non-owning span never dangles across callers or static teardown.
        (void)module.release();
        return std::span<const std::byte>{
            reinterpret_cast<const std::byte*>(raw_data),
            static_cast<std::size_t>(raw_size),
        };
    } catch (...) {
        return {};
    }
}

}  // namespace
#endif

std::span<const std::byte> embedded_striking_model_bytes() noexcept {
#ifdef _WIN32
    static const std::span<const std::byte> cached_bytes = load_embedded_model_from_dll();
    return cached_bytes;
#else
    return {};
#endif
}

}  // namespace extract_detail
