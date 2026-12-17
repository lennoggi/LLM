#ifndef FUNCTIONS_HH
#define FUNCTIONS_HH

#include <cstdint>
#include <string>


std::string file_to_string(const std::string &filename);


// Fowler–Noll–Vo-1a hash function
inline uint64_t fnv1a(const void *data,
                      std::size_t n,
                      uint64_t    hash = 0xcbf29ce484222325ull) {
    constexpr uint64_t prime = 0x00000100000001b3ull;
    const auto *p = static_cast<const unsigned char *>(data);

    for (std::size_t i = 0; i < n; ++i) {
        hash ^= p[i];
        hash *= prime;
    }

    return hash;
}


#endif  // FUNCTIONS_HH
