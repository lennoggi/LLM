#include <cstdint>
#include <iostream>
#include <fstream>
#include <stdexcept>

#include <cblas.h>

#include "bin_headers.hh"
#include "check_parameters.hh"
#include "functions.hh"

#include "parameters.hh"


int main() {
    /* ---------------
     * Print some info
     * --------------- */
    std::cout << "INFO: OpenBLAS settings" << std::endl;
    const auto openblas_parallel_mode = openblas_get_parallel();

    if (openblas_parallel_mode == 0) {
        std::cout << "      - OpenBLAS parallel mode: single-threaded" << std::endl;
    } else if (openblas_parallel_mode == 1) {
        std::cout << "      - OpenBLAS parallel mode: pthreads or native OS threads" << std::endl;
    } else if (openblas_parallel_mode == 2) {
        std::cout << "      - OpenBLAS parallel mode: OpenMP threads" << std::endl;
    } else {
        std::cout << "ERROR: unexpected OpenBLAS parallel mode ("
                  << openblas_parallel_mode << ")" << std::endl;
    }   

    std::cout << "      - OpenBLAS configuration: " << openblas_get_config()      << std::endl
              << "      - Core architecture:      " << openblas_get_corename()    << std::endl
              << "      - Number of threads:      " << openblas_get_num_threads() << std::endl;

    std::cout << "INFO: Parameters" << std::endl
              << "      - Context window:              " << params::cw  << std::endl
              << "      - Embedding dimension:         " << params::dim << std::endl
              << "      - FFN expansion factor:        " << params::ffn_expansion_factor << std::endl
              << "      - Weight tying:                " << (params::weight_tying ? "Active" : "Not active") << std::endl
              << "      - Learning rate:               " << params::learning_rate << std::endl
              << "      - Layer normalization epsilon: " << params::ln_epsilon    << std::endl
              << "      - Dropout probability:         " << params::dropout_prob  << std::endl;


    /* -----------------------------------------------
     * Read the vocabulary's token IDs shard's headers
     * ----------------------------------------------- */
    // ***** Vocabulary header *****
    std::ifstream vocab_file(params::vocab_filename, std::ios::binary);

    if (not vocab_file.is_open()) {
        std::string err_str = "Failed to open vocabulary file '";
        err_str += params::id_shard_filename;
        err_str += "'";
        throw std::runtime_error(err_str);
        return 1;  // Not reached
    }

    bin_headers::vocab_header_t vocab_header;

    if (not vocab_file.read(reinterpret_cast<char*>(&vocab_header), sizeof(vocab_header))) {
        std::string err_str = "Couldn't read header from vocabulary file '";
        err_str += params::vocab_filename;
        err_str += "'";
        throw std::runtime_error(err_str);
        return 1;  // Not reached
    }

    std::cout << "INFO: Vocabulary file '" << params::vocab_filename << "' read successfully" << std::endl
              << "INFO: Vocabulary header:" << std::endl
              << "      - Magic string:          ";

    for (int i = 0; i < 8; ++i) {
        std::cout << vocab_header.magic[i];
    } std::cout << std::endl;

    std::cout << "      - Signature:             " << vocab_header.signature << "\t<- Must match the token ID shard's signature" << std::endl
              << "      - End-of-word character: " << vocab_header.eow       << std::endl
              << "      - Unknown ID:            " << vocab_header.unk_id    << std::endl
              << "      - End-of-text ID:        " << vocab_header.eot_id    << std::endl
              << "      - Number of entries:     " << vocab_header.nentries  << std::endl;


    // ***** Token ID shard header *****
    std::ifstream id_shard_file(params::id_shard_filename, std::ios::binary);

    if (not id_shard_file.is_open()) {
        std::string err_str = "Failed to open ID shard file '";
        err_str += params::id_shard_filename;
        err_str += "'";
        throw std::runtime_error(err_str);
        return 1;  // Not reached
    }

    bin_headers::id_shard_header_t id_shard_header;

    if (not id_shard_file.read(reinterpret_cast<char*>(&id_shard_header), sizeof(id_shard_header))) {
        std::string err_str = "Couldn't read header from token ID shard file '";
        err_str += params::id_shard_filename;
        err_str += "'";
        throw std::runtime_error(err_str);
        return 1;  // Not reached
    }

    std::cout << "INFO: Token ID shard file '" << params::id_shard_filename << "' read successfully" << std::endl
              << "INFO: ID shard header:" << std::endl
              << "      - Magic string:                 ";

    for (int i = 0; i < 8; ++i) {
        std::cout << id_shard_header.magic[i];
    } std::cout << std::endl;

    std::cout << "      - Signature:                    " << id_shard_header.signature << "\t<- Must match the vocabulary's signature" << std::endl
              << "      - Token ID #bytes:              " << static_cast<uint64_t>(id_shard_header.id_nbytes) << std::endl
              << "      - Token ID count - Total:       " << id_shard_header.id_count_total << std::endl
              << "      - Token ID count - Training:    " << id_shard_header.id_count_train << std::endl
              << "      - Token ID count - Validation:  " << id_shard_header.id_count_val   << std::endl;

    if (vocab_header.signature != id_shard_header.signature) {
        throw std::runtime_error("The vocabulary and token ID shard signatures don't match");
        return 1;  // Not reached
    }

    if (id_shard_header.id_count_train < params::cw or id_shard_header.id_count_val < params::cw) {
        throw std::runtime_error("The training and/or validation part of the input corpus is shorter than the context window");
        return 1;  // Not reached
    }

    if (id_shard_header.id_count_train + id_shard_header.id_count_val != id_shard_header.id_count_total) {
        throw std::runtime_error("Token ID count mismatch");
        return 1;  // Not reached
    }


    /* ---------------
     * Train the model
     * --------------- */
    switch (id_shard_header.id_nbytes) {
        case 1:
            train<uint8_t>(id_shard_file, vocab_header.nentries,
                           id_shard_header.id_count_train, id_shard_header.id_count_val,
                           id_shard_header.signature);
            break;
        case 2:
            train<uint16_t>(id_shard_file, vocab_header.nentries,
                            id_shard_header.id_count_train, id_shard_header.id_count_val,
                            id_shard_header.signature);
            break;
        case 4:
            train<uint32_t>(id_shard_file, vocab_header.nentries,
                            id_shard_header.id_count_train, id_shard_header.id_count_val,
                            id_shard_header.signature);
            break;
        case 8:
            train<uint64_t>(id_shard_file, vocab_header.nentries,
                            id_shard_header.id_count_train, id_shard_header.id_count_val,
                            id_shard_header.signature);
            break;
        default:
            std::string err_str = "Invalid number of bytes (";
            err_str += static_cast<uint64_t>(id_shard_header.id_nbytes);
            err_str += ") per token ID";
            throw std::runtime_error(err_str);
            break;     // Not reached
            return 1;  // Not reached
    }


//    // XXX XXX XXX XXX XXX XXX
//    // XXX XXX XXX XXX XXX XXX
//    // XXX XXX XXX XXX XXX XXX
//    // Predict the next token
//    //const auto last_token_idx = nx*nv - nv;  // (nx-1)*nv
//    //std::vector<double> last_logits(nv);
//    //for (auto v = decltype(nv){0}; v < nv; ++v) {
//    //    last_logits[v] = logits[last_token_idx + v];
//    //}
//    //const auto new_id    = distance(last_logits.begin(), max_element(last_logits.begin(), last_logits.end()));
//    //const auto new_token = tokenizer.decode(std::vector<size_t>{new_id});
//    //std::cout << input_text << " " << new_token << std::endl;
//    // XXX XXX XXX XXX XXX XXX
//    // XXX XXX XXX XXX XXX XXX
//    // XXX XXX XXX XXX XXX XXX
//
//
//
//    // XXX XXX XXX XXX XXX XXX
//    // XXX XXX XXX XXX XXX XXX
//    // XXX XXX XXX XXX XXX XXX
//    //for (const auto &token : tokens) {
//    //    std::cout << token << " ";
//    //} std::cout << std::endl;
//
//    //std::cout << std::endl << "***** Decoded text *****" << std::endl;
//    //const auto &input_text_decoded = tokenizer.decode(tokens);
//    //std::cout << input_text_decoded << std::endl;
//    // XXX XXX XXX XXX XXX XXX
//    // XXX XXX XXX XXX XXX XXX
//    // XXX XXX XXX XXX XXX XXX
//
//
//    // TODO: generate input-output token ID pairs (input must have size CONTEXT_SIZE)
//    //if (CONTEXT_SIZE >= nids) {
//    //    std::cerr << "Context size (" << CONTEXT_SIZE << ") must be smaller than the number of tokens in the training text (" << nids << ")" << std::endl;
//    //    return 1;
//    //} else {
//    //    const auto n_io = nids - CONTEXT_SIZE + 1;
//    //    assert(n_io > 0);
//
//    //    std::vector<array<size_t, CONTEXT_SIZE + 1>> ios(n_io);
//
//    //    for (auto n = decltype(n_io){0}; n < n_io; ++n) {
//    //        auto &io = ios[n];
//    //        output = tokens[n + CONTEXT_SIZE];
//
//    //        for (auto i = decltype(CONTEXT_SIZE){0}; i < CONTEXT_SIZE; ++i) {
//    //            io[i] = tokens[n + i];
//    //        }
//
//    //        io[CONTEXT_SIZE] = 
//    //    }
//
//    //    // XXX
//    //    //for (const auto &[input, output] : ios) {
//    //    //    for (const auto &token : input) {
//    //    //        std::cout << token << " ";
//    //    //    }
//    //    //    std::cout << "\t" << output << std::endl;
//    //    //}
//    //    // XXX
//    //}

    return 0;
}
