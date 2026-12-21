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

struct weights_header_t {
    char magic[8];
    std::uint64_t signature;
    std::uint64_t cw;
    std::uint64_t dim;
    std::uint64_t ffn_expansion_factor;
    std::uint8_t  weight_tying;
    std::int64_t  random_seed;
    double        learning_rate;
    double        ln_epsilon;
    double        dropout_prob;
};

}  // namespace bin_headers


#endif  // BIN_HEADERS
