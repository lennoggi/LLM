#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <chrono>
#include <sys/stat.h>

#include "check_parameters.hh"
#include "functions.hh"
#include "id_types.hh"
#include "tokenizers.hh"
#include "bin_headers.hh"

#include "parameters.hh"


int main() {
    /* ---------------
     * Print some info
     * --------------- */
    std::cout << "INFO: List of input files" << std::endl;

    for (const auto &file : params::input_files) {
        std::cout << "  - " << file << std::endl;
    }

    std::cout << "INFO: The token-to-ID vocabulary will be written to '" << params::vocab_filename    << "'" << std::endl;
    std::cout << "INFO: Token IDs will be written to '"                  << params::id_shard_filename << "'" << std::endl;

    std::cout << "INFO: Using the "
              << ( (params::tokenizer == params::tokenizer_t::word) ?
                   "word-by-word" : "byte-pair encoding (BPE)" )
              << " tokenizer" << std::endl
              << "INFO: Max vocabulary size: " << params::max_vocab_size  << std::endl
              << "  => Token IDs will be dumped to file as " << sizeof(id_types::id_t) << "-byte integers" << std::endl;

    if constexpr (params::tokenizer == params::tokenizer_t::bpe) {
        std::cout << "INFO: BPE end-of-word character: " << params::bpe_end_of_word << std::endl;
    }

    std::cout << "INFO: Fraction of the input files that will be reserved to validating the training: "
              << params::validation_fraction << std::endl;


    /* ----------------------------------------------------------------
     * Reserve a fraction of the input files to validating the training
     * ---------------------------------------------------------------- */
    // Use file byte count as a proxy for token count before tokenizing
    std::size_t total_tokens_estimate = 0;

    for (const auto &file : params::input_files) {
        total_tokens_estimate += file_to_string(file).size();
    }

    const std::size_t target_val_tokens  = static_cast<std::size_t>(params::validation_fraction * total_tokens_estimate);
          std::size_t running_val_tokens = 0;

    std::vector<std::string> files_train, files_val;

    for (const auto &file : params::input_files) {
        if (running_val_tokens < target_val_tokens) {
            files_val.push_back(file);
            running_val_tokens += file_to_string(file).size();
        } else {
            files_train.push_back(file);
        }
    }

    std::cout << "INFO: List of files reserved to training:" << std::endl;
    for (const auto &file : files_train) {
        std::cout << "  - " << file  << std::endl;
    }

    std::cout << "INFO: List of files reserved to validating the training:" << std::endl;
    for (const auto &file : files_val) {
        std::cout << "  - " << file  << std::endl;
    }


    /* ------------------------
     * Tokenize the input files
     * ------------------------ */
    const auto tokenizer_start = std::chrono::steady_clock::now();

    auto tokenizer = tokenizers::select_tokenizer(files_train);
    const auto nv  = tokenizer.vocab_token2id.size();

    const auto tokenizer_stop = std::chrono::steady_clock::now();
    const std::chrono::duration<double> tokenizer_time_s = tokenizer_stop - tokenizer_start;

    std::cout << "INFO: Tokenizer took " << tokenizer_time_s.count() << " s" << std::endl;
    std::cout << "INFO: The vocabulary contains " << nv << " token-ID pairs" << std::endl;

    /* NOTE: the validation files are encoded with the same tokenizer that was
     *       built from the training files */
    const auto &ids_train = tokenizer.encode(files_train);
    const auto &ids_val   = tokenizer.encode(files_val);

    const auto nids_train = ids_train.size();
    const auto nids_val   = ids_val.size();
    const auto nids_total = nids_train + nids_val;

    std::cout << "INFO: The input files consist of " << nids_train << " training tokens and "
              << nids_val << " validation tokens (total: " << nids_total << " tokens)" << std::endl;


    /* -----------------------------------------
     * Dump the vocabulary and token IDs to file
     * ----------------------------------------- */
    /* The signature is a unique hash shared by the vocabulary and ID shard
     * files and determined by:
     * 1. The input files used and their training/validation split. We avoid
     *    checking the files bytewise (too expensive) and only check their
     *    names, size, and modification time.
     * 2. The tokenizer parameters */
    std::uint64_t hash = 0xcbf29ce484222325ull;  // Fowler–Noll–Vo (FNV-1a) 64-bit hash offset basis

    for (const auto &file : files_train) {
        struct stat st{};
        if (stat(file.c_str(), &st) == 0) {
            hash = fnv1a( file.data(), file.size(),         hash);
            hash = fnv1a(&st.st_size,  sizeof(st.st_size),  hash);
            hash = fnv1a(&st.st_mtime, sizeof(st.st_mtime), hash);
        } else {
            throw std::runtime_error("Cannot stat '" + file + "'");
            return 1;  // Not reached
        }
    }

    for (const auto &file : files_val) {
        struct stat st{};
        if (stat(file.c_str(), &st) == 0) {
            hash = fnv1a( file.data(), file.size(),         hash);
            hash = fnv1a(&st.st_size,  sizeof(st.st_size),  hash);
            hash = fnv1a(&st.st_mtime, sizeof(st.st_mtime), hash);
        } else {
            throw std::runtime_error("Cannot stat '" + file + "'");
            return 1;  // Not reached
        }
    }

    /* NOTE: not hashing params::validation_fraction because what matters in the
     *       end is just which files are being reserved to training and which
     *       to validating the training */
    hash = fnv1a(&params::tokenizer,       sizeof(params::tokenizer),       hash);
    hash = fnv1a(&params::max_vocab_size,  sizeof(params::max_vocab_size),  hash);
    hash = fnv1a(&params::bpe_end_of_word, sizeof(params::bpe_end_of_word), hash);

    std::cout << "INFO: Tokenizer signature = " << hash << ". Invalidate by:" << std::endl
              << "  - Touching any of the input files" << std::endl
              << "  - Swapping the order of the input files" << std::endl
              << "  - Changing the tokenizer" << std::endl
              << "  - Changing the maximum allowed vocabulary size" << std::endl
              << "  - Changing the BPE end-of-word character" << std::endl
              << "  - Changing the validation fraction so that the training/validation files split changes" << std::endl;


    // ***** Write the vocabulary file *****
    bin_headers::vocab_header_t vocab_header;

    std::memcpy(vocab_header.magic, "TFVOCV01", 8);  // "TransFormer VOCabulary Version 01"
    vocab_header.signature = hash;
    vocab_header.eow       = (params::tokenizer == params::tokenizer_t::bpe) ? tokenizer.eow : 0;
    vocab_header.unk_id    = tokenizer.unk.second;
    vocab_header.eot_id    = tokenizer.eot.second;
    vocab_header.nentries  = tokenizer.vocab_token2id.size();

    std::ofstream vocab_file(params::vocab_filename, std::ios::binary);

    if (not vocab_file.is_open()) {
        std::string err_str = "Failed to open vocabulary file '";
        err_str += params::vocab_filename;
        err_str += "' for writing";
        throw std::runtime_error(err_str);
        return 1;  // Not reached
    }

    vocab_file.write(reinterpret_cast<const char *>(&vocab_header), sizeof(vocab_header));

    for (const auto &[token, id] : tokenizer.vocab_token2id) {
        const uint64_t len = token.size();
        vocab_file.write(reinterpret_cast<const char *>(&len), sizeof(len));
        vocab_file.write(token.data(), len);
        vocab_file.write(reinterpret_cast<const char *>(&id), sizeof(id));
    }

    std::cout << "INFO: Vocabulary written to file '" << params::vocab_filename << "'" << std::endl;


    // ***** Write the ID shard file *****
    // TODO: Support writing multiple token ID shards (needed for large corpora)
    bin_headers::id_shard_header_t id_shard_header;

    std::memcpy(id_shard_header.magic, "TFIDSV01", 8);  // "TransFormer IDS Version 01"
    id_shard_header.signature      = hash;
    id_shard_header.id_nbytes      = sizeof(id_types::id_t);
    id_shard_header.id_count_total = nids_total;
    id_shard_header.id_count_train = nids_train;
    id_shard_header.id_count_val   = nids_val;

    std::ofstream id_shard_file(params::id_shard_filename, std::ios::binary);

    if (not id_shard_file.is_open()) {
        std::string err_str = "Failed to open ID file '";
        err_str += params::id_shard_filename;
        err_str += "' for writing";
        throw std::runtime_error(err_str);
        return 1;  // Not reached
    }

    id_shard_file.write(reinterpret_cast<const char *>(&id_shard_header), sizeof(id_shard_header));
    id_shard_file.write(reinterpret_cast<const char *>(ids_train.data()), ids_train.size()*sizeof(id_types::id_t));
    id_shard_file.write(reinterpret_cast<const char *>(  ids_val.data()),   ids_val.size()*sizeof(id_types::id_t));

    std::cout << "INFO: Token IDs written to file '" << params::id_shard_filename << "'" << std::endl;

    return 0;
}
