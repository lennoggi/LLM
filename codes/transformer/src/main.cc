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
                           id_shard_header.id_count_train, id_shard_header.id_count_val);
            break;
        case 2:
            train<uint16_t>(id_shard_file, vocab_header.nentries,
                            id_shard_header.id_count_train, id_shard_header.id_count_val);
            break;
        case 4:
            train<uint32_t>(id_shard_file, vocab_header.nentries,
                            id_shard_header.id_count_train, id_shard_header.id_count_val);
            break;
        case 8:
            train<uint64_t>(id_shard_file, vocab_header.nentries,
                            id_shard_header.id_count_train, id_shard_header.id_count_val);
            break;
        default:
            std::string err_str = "Invalid number of bytes (";
            err_str += static_cast<uint64_t>(id_shard_header.id_nbytes);
            err_str += ") per token ID";
            throw std::runtime_error(err_str);
            break;     // Not reached
            return 1;  // Not reached
    }


//    /* ========
//     * Training
//     * ======== */
//    transformer_t model(nv, gen);
//
//    /* Build vectors storing the start ids of all the training and validation
//     * sequences. Each sequence is params::cw tokens long; training sequences
//     * overlap by params::context_stride tokens, while validation sequences do
//     * not overlap. If the last sequence stops short of the end of the text, add
//     * one full-CW sequence aligned with the end of the text; note that this
//     * effectively sets a smaller stride for the last sequence, but this is not
//     * a big deal and allows using the full text.
//     * EXAMPLE: N = 20, cw = 6, stride = 6/2 = 3
//     *   Training IDs:  +  +  +  +  +  +  +  +  +  +  +  +  +  +  +  +  +  +  +  +
//     *   Indices:       0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19
//     *   Start indices: +        +        +        +        +     *
//     *                  0        1        2        3       *4*    5: extra sequence
//     *   Index of the last sequence fully fitting into the text:
//     *     (N - cw)/stride = (20-6)/3 = 4
//     *   Validation: stride = cw
//     *   Total number of sequences = 4 + 1 = 5 */
//    const std::size_t nwindows_train = (nids_train - params::cw)/params::context_stride + 1;
//    const std::size_t nwindows_val   = (nids_val - params::cw)/params::cw + 1;
//
//    // XXX: size_t must be std::uint8_t or std::uint16_t or std::uint32_t or std::uint64_t
//    std::vector<size_t> start_ids_train(nwindows_train);
//    std::vector<size_t> start_ids_val(nwindows_val);
//
//    for (size_t w = 0; w < nwindows_train; ++w) {
//        start_ids_train[w] = w*params::context_stride;
//    }
//
//    for (size_t w = 0; w < nwindows_val; ++w) {
//        start_ids_val[w] = w*params::cw;
//    }
//
//    if (start_ids_train.back() + params::cw < nids_train) {
//        start_ids_train.push_back(nids_train - params::cw);
//    }
//
//    if (start_ids_val.back() + params::cw < nids_val) {
//        start_ids_val.push_back(nids_val - params::cw);
//    }
//
//
//    /* -------------------------------------------------------------------
//     * Open a file to log the training and validation losses at each epoch
//     * ------------------------------------------------------------------- */
//    std::ofstream loss_file(params::loss_file);
//
//    if (not loss_file.is_open()) {
//        std::string err_str = "Failed to write to file '";
//        err_str += params::loss_file;
//        err_str += "'";
//        throw std::runtime_error(err_str);
//        return 1;  // Not reached
//    }   
//
//    loss_file << "# Column 1: training epoch" << std::endl
//              << "# Column 2: training loss averaged over all training sequences" << std::endl
//              << "# Column 3: validation loss averaged over all validation sequences" << std::endl;
//
//
//    /* -------------
//     * Training loop
//     * ------------- */
//    const double loss_norm_fac_epoch = 1.0/static_cast<double>((params::cw-1)*start_ids_train.size());  // Only used to log the loss
//    const auto   training_start      = std::chrono::steady_clock::now();
//
//    for (auto epoch = decltype(params::nepochs){0}; epoch < params::nepochs; ++epoch) {
//        /* Randomly shuffle the training sequences to improve the generalization
//         * capabilities of the model */
//        std::shuffle(start_ids_train.begin(), start_ids_train.end(), gen);
//
//        double loss_train = 0.0;
//        double loss_val   = 0.0;
//
//        // Calculate the training loss and update the model's parameters
//        for (const auto &start_id_train : start_ids_train) {
//            model.forward(ids_train, start_id_train);
//            const double sequence_loss_train = model.backward(ids_train, start_id_train);
//            loss_train += sequence_loss_train;
//        }
//
//        loss_train *= loss_norm_fac_epoch;
//
//        // Calculate the validation loss
//        for (const auto &start_id_val : start_ids_val) {
//            model.forward(ids_val, start_id_val);
//
//            for (size_t m = 0; m < params::cw - 1; ++m) {
//                const double *logits_m     = &model.logits[m*nv];
//                const double  logits_m_max = *std::max_element(logits_m, logits_m + nv);
//                      double sum_exp       = 0.0;
//
//                for (auto v = decltype(nv){0}; v < nv; ++v) {
//                    sum_exp += std::exp(logits_m[v] - logits_m_max);
//                }
//
//                const size_t next_token_id = ids_val[start_id_val + m + 1];
//                loss_val += -(logits_m[next_token_id] - logits_m_max) + std::log(sum_exp);
//            }
//        }
//
//        loss_val /= static_cast<double>((params::cw-1)*start_ids_val.size());
//        loss_file << epoch << "\t" << loss_train << "\t" << loss_val << std::endl;
//
//        if constexpr (params::verbose) {
//            std::cout << "INFO: Training epoch " << epoch << " completed" << std::endl;
//        }
//    }
//
//    const auto training_stop = std::chrono::steady_clock::now();
//    const std::chrono::duration<double> training_time_s = training_stop - training_start;
//
//    std::cout << "INFO: All done" << std::endl
//              << "INFO: Training took " << training_time_s.count() << " s" << std::endl
//              << "INFO: Loss function written to file '" << LOSS_FILE << "'" << std::endl;
//
//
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
