#pragma once

// Internal accessor for the companion StrikeMamba-XL FFMS v2 model bundle.

#include <cstddef>
#include <span>

namespace extract_detail {

[[nodiscard]] std::span<const std::byte> embedded_striking_model_bytes() noexcept;

}  // namespace extract_detail
