#include <cassert>
#include <iostream>
#include <vector>
#include <string>
#include <sstream>
#include <utility>
#include <unordered_map>
#include <regex>
#include <algorithm>

#include "messages.hh"
#include "types.hh"
#include "functions.hh"
#include "parameters.hh"


/* =================================================================
 * Constructor building the token-to-ID and ID-to-token vocabularies
 * ================================================================= */
bpe_tokenizer_t::bpe_tokenizer_t(const std::vector<std::string> &filenames,
                                 const char   &eow,
                                 const size_t &max_vocab_size) {
    /* This regex matches:
     * - `\s+`: any number of whitespaces (`\s` is shorthand for `\t\n\r\f\v`)
     * - `[A-Za-z0-9]+`: any words (uppercase or lowercase) and numbers
     * - `[^\sA-Za-z0-9]+`: anything not captured above (e.g., punctuation) */
    std::regex word_re(R"(\s+|[A-Za-z0-9]+|[^\sA-Za-z0-9]+)");

    /* -----------------------------------------------------------------------
     * 1. Build a lowercase word->occurences map over scanning all input files
     * ----------------------------------------------------------------------- */
    std::unordered_map<std::string, size_t> word_counts;

    for (const auto &filename : filenames) {
        const auto &text = file_to_string(filename);

        if (text.find(eow) != std::string::npos) {
            std::ostringstream err_ss;
            err_ss << ERR_SS << "Found end-of-word marker '" << eow
                   << "' in the training (=> tokenized) part of the text. Please change the end-of-word marker to something not occurring in the training text (e.g., the ASCII separator).";
            throw std::runtime_error(err_ss.str());
        }

        std::sregex_token_iterator words_it(text.begin(), text.end(), word_re);
        std::sregex_token_iterator end;

        while (words_it != end) {
            // Make all words lowercase to avoid potential duplications
            auto word = words_it->str();
            std::transform(word.begin(), word.end(), word.begin(), //std::tolower);
                           /* Wrap ::tolower in a lambda to cast the input into
                            * unsigned char to avoid undefined behavior if the input
                            * char is signed and negative (non-ASCII byte) */
                           [](unsigned char c)->char {
                               return static_cast<char>(std::tolower(c));
                           }
                          );

            ++word_counts[word];
            ++words_it;
        }
    }


    /* ------------------------------------------------------------------------
     * 2. Same map as above, but each word's character is now replaced by the
     *    full word and the end-of-word character is appended at the end of the
     *    word
     * ------------------------------------------------------------------------ */
    if (word_counts.empty()) {
        std::ostringstream err_ss;
        err_ss << ERR_SS << "Need at least one word across all files";
        throw std::runtime_error(err_ss.str());
    }

    std::vector<std::pair<std::vector<std::string>, size_t>> words_list;
    words_list.reserve(word_counts.size());

    for (const auto &[word, count] : word_counts) {
        const auto word_size = word.size();

        if (word_size < 1) {
            std::ostringstream err_ss;
            err_ss << ERR_SS << "Found word '" << word << "' with invalid length. This should never happen, check the code for bugs.";
            throw std::runtime_error(err_ss.str());
        }

        std::vector<std::string> word_strvec(word_size);

        for (auto i = decltype(word_size){0}; i < word_size; ++i) {
            word_strvec[i] = word[i];
        }

        word_strvec[word_size - 1] += eow;

        // Equivalent `words_list[i] = {word_strvec, count}`, but avoids the copy
        words_list.emplace_back(std::move(word_strvec), count);
    }


    /* -------------------------------------------
     * 3. Build the initial token-to-ID vocabulary
     * ------------------------------------------- */
    size_t id = 0;

    for (const auto &[word_strvec, count] : words_list) {
        for (const auto &token : word_strvec) {
            /* Try inserting the token into the token-to-ID vocabulary (O(1)
             * for token lookup in bpe_tokenizer_t::encode()); this will only
             * succeed if the token is not in the vocabulary yet, since the
             * tokens are the keys in the map and keys are unique */
            if ((this->vocab_token2id).emplace(token, id).second) {
                ++id;
            } else {
                if constexpr (VERBOSE) {
                    std::cerr << WARN_SS << "Skipping repeated token '" << token
                              << "' while creating the token-to-ID vocabulary" << std::endl;
                }
            }
        }
    }

    if ((this->vocab_token2id).size() > max_vocab_size) {
        std::ostringstream err_ss;
        err_ss << ERR_SS << "Initial vocabulary size (" << (this->vocab_token2id).size()
               << ") larger than maximum allowed vocabulary size (" << max_vocab_size
               << "). Please increase the maximum allowed vocabulary size to at least "
               << (this->vocab_token2id).size() << ".";
        throw std::runtime_error(err_ss.str());
    }


    /* -------------------------------------------------------------------------
     * 4. Symbol merge loop: for each word in the text, loop over all symbol
     *    pairs (initially symbol=character, then characters will be iteratively
     *    merged into subwords) in the word and build a temporary map of
     *    symbol-pairs->frequency. Then, find the symbol pair that occurs
     *    the most, replace its separate symbols in the words list with that
     *    symbol pair (a single string), and add the merged pair to the
     *    token-to-ID vocabulary. Repeat until the token-to-ID vocabulary
     *    reaches the maximum, user-specified, size.
     * --------------------------------------------------------------------- */
    while ((this->vocab_token2id).size() < max_vocab_size) {
        std::unordered_map<std::string, size_t> symbolpairs_freq;

        for (const auto &[word_strvec, count] : words_list) {
            for (auto i = decltype(word_strvec.size()){0}; i < word_strvec.size()-1; ++i) {
                const std::string symbol_pair = word_strvec[i] + word_strvec[i+1];
                symbolpairs_freq[symbol_pair] += count;  // NOTE: creates the key if it's not there yet
            }
        }

        const auto iterator_maxcounts = std::max_element(symbolpairs_freq.begin(), symbolpairs_freq.end(),
                                                         [](const auto &a, const auto &b){
                                                            return (a.second < b.second);
                                                        });
        const auto &most_common_symbolpair      = iterator_maxcounts->first;
        const auto &most_common_symbolpair_freq = iterator_maxcounts->second;

        assert(most_common_symbolpair_freq > 0);

        if (most_common_symbolpair_freq == 1) {
            std::cerr << WARN_SS << "No other symbol merges are possible. Current vocabulary size: "
                      << (this->vocab_token2id).size() << std::endl;
                      //<< " (maximum allowed vocabulary size: " << max_vocab_size
                      //<< ") because no other merges are possible" << std::endl
                      //<< "*****************************" << std::endl;
            break;
        } else {
            // Update the words list for the next iteration
            for (auto &[word_strvec, count] : words_list) {
                for (auto i = decltype(word_strvec.size()){0}; i < word_strvec.size()-1; ++i) {
                    const std::string symbol_pair = word_strvec[i] + word_strvec[i+1];
                    if (symbol_pair == most_common_symbolpair) {
                        word_strvec[i]   = most_common_symbolpair;
                        word_strvec[i+1] = "";
                    }
                }

                /* Delete empty strings (empty because they have been merged
                 * above) from the "word" (list of symbols) */
                word_strvec.erase(std::remove(word_strvec.begin(), word_strvec.end(), ""), word_strvec.end());
            }
        }

        // Add the most common symbol pair to the token-to-ID vocabulary
        if ((this->vocab_token2id).emplace(most_common_symbolpair, id).second) {
            ++id;
        } else {
            if constexpr (VERBOSE) {
                std::cerr << WARN_SS << "Skipping repeated token '" << most_common_symbolpair 
                          << "' while creating the token-to-ID vocabulary" << std::endl;
            }
        }
    }


    /* ----------
     * 5. Wrap up
     * ---------- */
    /* Add extra IDs to the token-to-ID vocabulary to handle unknown and
     * end-of-text (useful when training with multiple text sources) tokens */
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
     * bpe_tokenizer_t::decode() */
    (this->vocab_id2token).reserve((this->vocab_token2id).size());

    for (const auto &[token, id] : (this->vocab_token2id)) {
        if (not (this->vocab_id2token).emplace(id, token).second) {
            std::ostringstream err_ss;
            err_ss << ERR_SS << "Unexpected repetition of element [" << id << ", " << token
                         << "] in the ID-to-token vocabulary. This may happen if ID " << id
                         << " is not unique in the token-to-ID vocabulary.";
            throw std::runtime_error(err_ss.str());
        }
    }

    // Initialize the internal end-of-word string for the encode() method
    (this->eow) = eow;
}



/* ============================================================================
 * Encode method using the token-to-ID vocabulary to convert an input text into
 * the corresponding set of token IDs
 * ============================================================================ */
std::vector<size_t> bpe_tokenizer_t::encode(const std::vector<std::string> &filenames) {
    /* This regex matches:
     * - `\s+`: any number of whitespaces (`\s` is shorthand for `\t\n\r\f\v`)
     * - `[A-Za-z0-9]+`: any words (uppercase or lowercase) and numbers
     * - `[^\sA-Za-z0-9]+`: anything not captured above (e.g., punctuation) */
    std::regex word_re(R"(\s+|[A-Za-z0-9]+|[^\sA-Za-z0-9]+)");

    /* ---------------------------------------------------------------------
     * 1. Build a list of all the words in the text as vectors of individual
     *    characters
     * --------------------------------------------------------------------- */
    std::vector<std::vector<std::string>> words_list;

    for (const auto &filename : filenames) {
        const auto &text = file_to_string(filename);

        if (text.find(eow) != std::string::npos) {
            std::ostringstream err_ss;
            err_ss << ERR_SS << "Found end-of-word marker '" << eow
                   << "' in the text. Please change the end-of-word marker to something not occurring in the training text (e.g., the ASCII separator '\x1f').";
            throw std::runtime_error(err_ss.str());
            return std::vector<size_t>();  // Not reached
        }

        std::sregex_token_iterator words_it(text.begin(), text.end(), word_re);
        std::sregex_token_iterator end;

        while (words_it != end) {
            // Make all words lowercase to avoid potential duplications
            auto word = words_it->str();
            std::transform(word.begin(), word.end(), word.begin(), //std::tolower);
                           /* Wrap ::tolower in a lambda to cast the input into
                            * unsigned char to avoid undefined behavior if the input
                            * char is signed and negative (non-ASCII byte) */
                           [](unsigned char c)->char {
                               return static_cast<char>(std::tolower(c));
                           }
                          );

            /* Convert the word into a vector of strings (for now just individual
             * characters, then these will be iteratively replaced with strings
             * of multiple characters) */
            const auto word_size = word.size();
            std::vector<std::string> word_strvec(word_size);

            for (auto i = decltype(word_size){0}; i < word_size; ++i) {
                word_strvec[i] = word[i];
            }

            // Append the end-of-word character to the last character in the word
            word_strvec[word_size - 1] += (this->eow);

            /* Insert the word into the word list
             * NOTE: insert repeated words as well, since we are encoding a text,
             *       not building a vocabulary */
            words_list.emplace_back(word_strvec);

            ++words_it;
        }

        /* Append the end-of-text token as the last word in the current file
         * NOTE: `{(this->eot).first}` means adding an std::vector with a single
         *   std::string element which is `(this->eot).first`, i.e., the literal
         *   string "<|end-of-text|>". In other words, we are appending the
         *   end-of-text string to the end of the current text as a single symbol. */
        words_list.emplace_back(std::vector<std::string>{(this->eot).first});
    }


    /* -------------------------------------------------------------------------
     * 2. For each word in the text, loop over all symbol pairs (initially
     *    symbol=character, then characters will be iteratively merged into
     *    subwords) in the word. For each word:
     *      a. If at least one pair is part of the token-to-ID vocabulary, then
     *         choose the pair with lowest ID (i.e., the pair that was added to
     *         the token-to-ID vocabulary first) and replace the leftmost
     *         occurrence of that pair in the word with the merged symbol.
     *      b. Repeat step (a) until no pairs are found in the token-to-ID
     *         vocabulary.
     * -------------------------------------------------------------------------*/
    const auto nwords = words_list.size();
    
    if (nwords < 1) {
        std::ostringstream err_ss;
        err_ss << ERR_SS << "Need at least one word in the text";
        throw std::runtime_error(err_ss.str());
        return std::vector<size_t>();  // Not reached
    }

    for (auto &word_strvec : words_list) {
        bool symbol_merges_possible = true;

        while (symbol_merges_possible) {
            auto        i_symbolpair_replace = word_strvec.size();  // Invalid (too large) index within the word
            std::string   symbolpair_replace = "";

            for (auto i = decltype(word_strvec.size()){0}; i < word_strvec.size() - 1; ++i) {
                const std::string symbol_pair = word_strvec[i] + word_strvec[i+1];
                try {
                    const auto id_symbol_pair = (this->vocab_token2id).at(symbol_pair);  // Throws an exception if 'symbol_pair' is not found in the token-to-ID vocabulary
                    i_symbolpair_replace = i;
                      symbolpair_replace = symbol_pair;
                } catch (const std::exception &e) {
                    if constexpr (VERBOSE) {
                        std::cerr << WARN_SS << "Skipping unknown symbol pair '" << symbol_pair
                                  << "' while encoding the text (exception: \"" << e.what() << "\")" << std::endl;
                    }
                }
            }
    
            if (i_symbolpair_replace < word_strvec.size()) {
                assert(i_symbolpair_replace < word_strvec.size() - 1);  // Actually
                word_strvec[i_symbolpair_replace] = symbolpair_replace;
                word_strvec.erase(word_strvec.begin() + i_symbolpair_replace + 1);
            } else {
                symbol_merges_possible = false;
                if constexpr (VERBOSE) {
                    std::cerr << WARN_SS << "No tokens found for this word in the token-to-ID vocabulary (this may just mean all tokens from the vocabulary have been merged into compound tokens)" << std::endl;
                }
            }
        }
    }


    /* --------------------
     * 3. Tokenize the text
     * -------------------- */
    // Get the number of tokens in the input text
    size_t ntokens = 0;
    for (const auto &word_strvec : words_list) {
        ntokens += word_strvec.size();
    }

    std::vector<size_t> tokenIDs(ntokens);
    size_t m = 0;

    for (const auto &word_strvec : words_list) {
        for (const auto &token : word_strvec) {
            /* Convert the token into the ID if found in the vocabulary,
             * otherwise set the ID to 'unknown' */
            try {
                /* NOTE: the at() method on the RHS throws an exception if the
                 *       token is not in the token-to-ID vocabulary */
                tokenIDs[m] = (this->vocab_token2id).at(token);
            } catch (const std::exception &e) {
                tokenIDs[m] = (this->unk).second;
                std::cerr << WARN_SS << "Unknown token '" << token << "': setting ID to 'unknown' token ID "
                          << (this->unk).second << " (exception: \"" << e.what() << "\")" << std::endl;
            }

            ++m;
        }
    }

    return tokenIDs;
}



/* ========================================================================
 * Decode method using the ID-to-token vocabulary to convert a set of input
 * token IDs into the corresponding text tokens
 * ========================================================================= */
std::string bpe_tokenizer_t::decode(const std::vector<size_t> &ids) {
    std::ostringstream decoded_text_ss;

    for (const auto &id : ids) {
        try {
            // NOTE: no extra space separating tokens
            decoded_text_ss << (this->vocab_id2token).at(id);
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
