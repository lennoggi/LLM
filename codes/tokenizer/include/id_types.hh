#ifndef ID_TYPES_HH
#define ID_TYPES_HH

#include <cstdint>
#include <limits>

#include "parameters.hh"


namespace id_types {

/* NOTE: include/check_parameters.hh already enforces params::max_vocab_size to
 *       lie in the range [0, std::numeric_limits<std::uint64_t>::max()], i.e.,
 *       [0, 2^64 - 1] */
constexpr auto select_id_type() {
    if constexpr (params::max_vocab_size <= std::numeric_limits<std::uint8_t>::max()) {
        return std::uint8_t{};
    } else if constexpr (params::max_vocab_size <= std::numeric_limits<std::uint16_t>::max()) {
        return std::uint16_t{};
    } else if constexpr (params::max_vocab_size <= std::numeric_limits<std::uint32_t>::max()) {
        return std::uint32_t{};
    } else {
        return std::uint64_t{};
    }
}

using id_t = decltype(select_id_type());

}  // namespace id_types


#endif  // ID_TYPES_HH
