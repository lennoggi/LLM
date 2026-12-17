#ifndef TOKENIZERS_HH
#define TOKENIZERS_HH

#include <vector>
#include <string>
#include <unordered_map>

#include "id_types.hh"

#include "parameters.hh"


namespace tokenizers {

/* --------------
 * Word tokenizer
 * -------------- */
class word_tokenizer_t {
    public:
        // 'Unknown' and 'end-of-text' token-ID pairs
        std::pair<std::string, id_types::id_t> unk, eot;

        /* Token-to-ID and ID-to-token vocabularies, i.e., hash maps relating
         * unique tokens from a training text to integer IDs and vice versa */
        std::unordered_map<std::string, id_types::id_t> vocab_token2id;  // Fast (O(1)) for token lookup in word_tokenizer_t::encode()
        std::unordered_map<id_types::id_t, std::string> vocab_id2token;  // Fast (O(1)) for ID    lookup in word_tokenizer_t::decode()

        // Constructor
        word_tokenizer_t(const std::vector<std::string> &filenames,
                         const std::size_t &max_vocab_size);

        // Encode (token-to-ID) method
        std::vector<id_types::id_t> encode(const std::vector<std::string> &filenames);

        // Decode (ID-to-token) method
        std::string decode(const std::vector<id_types::id_t> &ids);
};


/* ----------------------------------
 * Byte-pair encoding (BPE) tokenizer
 * ---------------------------------- */
class bpe_tokenizer_t {
    public:
        // 'Unknown' and 'end-of-text' token-ID pairs
        std::pair<std::string, id_types::id_t> unk, eot;

        // 'End-of-word' token
        char eow;

        /* Token-to-ID and ID-to-token vocabularies, i.e., hash maps relating
         * unique tokens from a training text to integer IDs and vice versa */
        std::unordered_map<std::string, id_types::id_t> vocab_token2id;
        std::unordered_map<id_types::id_t, std::string> vocab_id2token;

        // Constructor
        bpe_tokenizer_t(const std::vector<std::string> &filenames,
                        const char &eow,
                        const std::size_t &max_vocab_size);

        // Encode (token-to-ID) method
        std::vector<id_types::id_t> encode(const std::vector<std::string> &filenames);

        // Decode (ID-to-token) method
        std::string decode(const std::vector<id_types::id_t> &ids);
};


/* ------------------------------------------------------
 * Helper routine to select the tokenizer at compile time
 * ------------------------------------------------------
 * NOTE: include/check_parameters.hh already enforces params::tokenizer to equal
 *       either params::tokenizer_t::word or params::tokenizer_t::bpe */
inline auto select_tokenizer(const std::vector<std::string> &files_train) {
    if constexpr (params::tokenizer == params::tokenizer_t::word) {
        return word_tokenizer_t(files_train, params::max_vocab_size);
    } else if constexpr (params::tokenizer == params::tokenizer_t::bpe) {
        return bpe_tokenizer_t(files_train, params::bpe_end_of_word, params::max_vocab_size);
    }   
} 

}  // namespace tokenizers



#endif  // TOKENIZERS_HH
