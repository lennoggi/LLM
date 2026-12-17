#include <iostream>
#include <string>
#include <sstream>
#include <utility>
#include <unordered_map>
#include <regex>
#include <algorithm>

#include "functions.hh"
#include "messages.hh"
#include "id_types.hh"
#include "tokenizers.hh"

#include "parameters.hh"


namespace tokenizers {

/* =================================================================
 * Constructor building the token-to-ID and ID-to-token vocabularies
 * ================================================================= */
word_tokenizer_t::word_tokenizer_t(const std::vector<std::string> &filenames,
                                   const std::size_t &max_vocab_size) {
    /* This regex matches:
     * - `\s+`: any number of whitespaces (`\s` is shorthand for `\t\n\r\f\v`)
     * - `[A-Za-z0-9]+`: any words (uppercase or lowercase) and numbers
     * - `[^\sA-Za-z0-9]+`: anything not captured above (e.g., punctuation) */
    const std::regex token_re(R"(\s+|[A-Za-z0-9]+|[^\sA-Za-z0-9]+)");

    id_types::id_t id = 0;
    std::unordered_map<std::string, std::size_t> token_freq_map;

    for (const auto &filename : filenames) {
        const auto &text = file_to_string(filename);
        std::sregex_token_iterator tokens_it(text.begin(), text.end(), token_re);
        std::sregex_token_iterator end;

        while (tokens_it != end) {
            // Make all words lowercase to avoid potential duplications
            auto token = tokens_it->str();
            transform(token.begin(), token.end(), token.begin(), //std::tolower);
                      /* Wrap std::tolower in a lambda to cast the input into
                       * unsigned char to avoid undefined behavior if the input
                       * char is signed and negative (non-ASCII byte) */
                      [](unsigned char c)->char {
                          return static_cast<char>(std::tolower(c));
                      }
                     );

            ++token_freq_map[token];
            ++tokens_it;
        }
    }

    // Order the tokens (words) by their occurrence frequency
    std::vector<std::pair<std::string, std::size_t>> token_freq_map_ranked(token_freq_map.begin(), token_freq_map.end());

    std::sort(token_freq_map_ranked.begin(), token_freq_map_ranked.end(),
              [](const auto &a, const auto &b) {
                  if (a.second != b.second) {
                      return (a.second > b.second); // Sort by higher frequency first
                  } else {
                      return (a.first < b.first);   // If frequencies coincide, sort tokens (words) alphabetically
                  }
              });

    // Only keep the first `max_vocab_size` most frequent tokens (words)
    const auto vocab_size = std::min(max_vocab_size, token_freq_map_ranked.size());

    /* Try inserting the token into the token-to-ID vocabulary (O(1) for
     * token lookup in tokenizer_t::encode()); this will only succeed if
     * the token is not in the vocabulary yet, since the tokens are the
     * keys in the map and keys are unique */
    for (auto i = decltype(vocab_size){0}; i < vocab_size; ++i) {
        if ((this->vocab_token2id).emplace(token_freq_map_ranked[i].first, id).second) {
            ++id;
        } else {
            if constexpr (params::verbose) {
                std::cerr << WARN_SS << "Skipping repeated token '" << token_freq_map_ranked[i].first
                          << "' while creating the token-to-ID vocabulary" << std::endl;
            }
        }
    }


    /* Add extra IDs to handle unknown and end-of-text (useful when training
     * with multiple text sources) tokens */
    const auto original_vocab_size = (this->vocab_token2id).size();
    (this->unk) = {"<|unknown|>",     original_vocab_size};
    (this->eot) = {"<|end-of-text|>", original_vocab_size + 1};

    if (not (this->vocab_token2id).emplace(this->unk).second) {
        std::ostringstream err_ss;
        err_ss << ERR_SS << "Insertion of 'unknown' token failed";
        throw std::runtime_error(err_ss.str());
    }

    if (not (this->vocab_token2id).emplace(this->eot).second) {
        std::ostringstream err_ss;
        err_ss << ERR_SS << "Insertion of 'end-of-text' token failed";
        throw std::runtime_error(err_ss.str());
    }


    /* Build the ID-to-token vocabulary for fast (O(1)) ID lookup in
     * tokenizer_t::decode() */
    (this->vocab_id2token).reserve((this->vocab_token2id).size());

    for (const auto &[token, tid] : (this->vocab_token2id)) {
        if (not (this->vocab_id2token).emplace(tid, token).second) {
            std::ostringstream err_ss;
            err_ss << ERR_SS << "Unexpected repetition of element [" << tid << ", " << token
                   << "] in the ID-to-token vocabulary. This may happen if ID " << tid
                   << " is not unique in the token-to-ID vocabulary.";
            throw std::runtime_error(err_ss.str());
        }
    }
}



/* ============================================================================
 * Encode method using the token-to-ID vocabulary to convert an input text into
 * the corresponding set of token IDs
 * ============================================================================ */
std::vector<id_types::id_t> word_tokenizer_t::encode(const std::vector<std::string> &filenames) {
    /* This regex matches:
     * - `\s+`: any number of whitespaces (`\s` is shorthand for `\t\n\r\f\v`)
     * - `[A-Za-z0-9]+`: any words (uppercase or lowercase) and numbers
     * - `[^\sA-Za-z0-9]+`: anything not captured above (e.g., punctuation) */
    std::regex token_re(R"(\s+|[A-Za-z0-9]+|[^\sA-Za-z0-9]+)");

    std::vector<id_types::id_t> tokenIDs;

    for (const auto &filename : filenames) {
        const auto &text = file_to_string(filename);

        std::sregex_token_iterator tokens_it(text.begin(), text.end(), token_re);
        std::sregex_token_iterator end;

        const auto nmatches = static_cast<std::size_t>(std::distance(tokens_it, end));
        tokenIDs.resize(tokenIDs.size() + nmatches + 1);
        std::size_t m = 0;

        for (std::sregex_token_iterator it(text.begin(), text.end(), token_re); it != end; ++it, ++m) {
            /* Make all tokens lowercase to avoid duplicating them if the same
             * word appears multiple times with different cases */
            auto token = it->str();
            std::transform(token.begin(), token.end(), token.begin(), //::tolower);
                           /* Wrap ::tolower in a lambda to cast the input into
                            * unsigned char to avoid undefined behavior if the input
                            * char is signed and negative (non-ASCII byte) */
                           [](unsigned char c)->char {
                               return static_cast<char>(std::tolower(c));
                           }
                          );

            /* Convert the token into the ID if found in the vocabulary, otherwise
             * set the ID to 'unknown' */
            try {
                /* NOTE: the at() method on the RHS throws an exception if the token
                 *       is not in the token-to-ID vocabulary */
                tokenIDs[m] = (this->vocab_token2id).at(token);
            } catch (const std::exception &e) {
                tokenIDs[m] = (this->unk).second;
                if constexpr (params::verbose) {
                    std::cerr << WARN_SS << "Unknown token '" << token << "': setting ID to 'unknown' token ID "
                              << (this->unk).second << " (exception: \"" << e.what() << "\")" << std::endl;
                }
            }
        }

        /* Append the end-of-text token as the last word in the current file
         * NOTE: using the last value of `m` from the loop above */
        tokenIDs[m] = (this->eot).second;
    }

    return tokenIDs;
}



/* ========================================================================
 * Decode method using the ID-to-token vocabulary to convert a set of input
 * token IDs into the corresponding text tokens
 * ========================================================================= */
std::string word_tokenizer_t::decode(const std::vector<id_types::id_t> &ids) {
    std::ostringstream decoded_text_ss;

    for (const auto &id : ids) {
        try {
            // NOTE: extra space to separate tokens
            decoded_text_ss << (this->vocab_id2token).at(id) << " ";
        } catch (const std::exception &e) {
            std::ostringstream err_ss;
            err_ss << ERR_SS << "Unknown token ID " << id
                   << ": this should never happen because the 'unknown' token should be part of the dictionary. Please check the code's correctness (exception: \""
                   << e.what() << "\")";
            throw std::runtime_error(err_ss.str());
            return std::string();  // Not reached
        }
    }

    return decoded_text_ss.str();
}

}  // namespace tokenizers
