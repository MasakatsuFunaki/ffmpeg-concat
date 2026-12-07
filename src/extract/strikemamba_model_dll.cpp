#include <cstdint>

extern "C" {

extern const std::uint64_t ffms_embedded_model_size;
extern const unsigned char ffms_embedded_model_data[];

__declspec(dllexport) const unsigned char* strikemamba_get_embedded_model(
    std::uint64_t* out_size) noexcept;

__declspec(dllexport) const unsigned char* strikemamba_get_embedded_model(
    std::uint64_t* out_size) noexcept {
    if (out_size != nullptr) {
        *out_size = ffms_embedded_model_size;
    }
    return ffms_embedded_model_data;
}

}  // extern "C"
