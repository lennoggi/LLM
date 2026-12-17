#ifndef BIN_HEADERS
#define BIN_HEADERS

#include <cstdint>


namespace bin_headers {

struct vocab_header_t {
    char          magic[8];
    std::uint64_t signature;
    char          eow;
    id_t          unk_id;
    id_t          eot_id;
    std::uint64_t nentries;
};

struct id_shard_header_t {
    char          magic[8];
    std::uint64_t signature;
    std::uint8_t  id_nbytes;
    std::uint64_t id_count_total;
    std::uint64_t id_count_train;
    std::uint64_t id_count_val;
};

}  // namespace bin_headers


#endif  // BIN_HEADERS
