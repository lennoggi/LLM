#include <vector>
#include <iostream>
#include <fstream>
#include <sstream>
#include <random>
#include <algorithm>
#include <stdexcept>
#include <chrono>

#include <cblas.h>

#include "messages.hh"
#include "check_parameters.hh"
#include "types.hh"
#include "functions.hh"
#include "parameters.hh"


int main() {
    /* ---------------
     * Print some info
     * --------------- */
    std::cout << "INFO: Parameters" << std::endl
              << "      - Context window:             " << CONTEXT_WINDOW << std::endl
              << "      - Embedding dimension:        " << DIM << std::endl
              << "      - FFN expansion factor:       " << FFN_EXPANSION_FACTOR << std::endl
              << "      - Weight tying:               " << (WEIGHT_TYING ? "Active" : "Not active") << std::endl
              << "      - Learning rate:              " << LEARNING_RATE << std::endl
              << "      - Layer normaliztion epsilon: " << LN_EPSILON << std::endl
              << "      - Dropout probability:        " << DROPOUT_PROB << std::endl;


    /* ------------------------------------
     * Initialize a random number generator
     * ------------------------------------ */
    std::mt19937 gen;

    if constexpr (RANDOM_SEED >= 0) {
        std::cout << "INFO: Seed " << RANDOM_SEED
                  << " will be used to initialize the pseudo-random number generator. The LLM output will be reproducible." << std::endl;
        gen.seed(static_cast<std::mt19937::result_type>(RANDOM_SEED));
    } else {
        std::cout << "Machine entropy will be used to initialize the pseudo-random number generator. The LLM output will NOT be reproducible." << std::endl;
        std::random_device rd;
        gen.seed(rd());
    }


    /* ------------------------
     * Encode the training text
     * ------------------------
     * NOTE: Reserve a fraction VALIDATION_FRACTION of the text files to
     *       validating the training */
    std::shuffle(TRAINING_FILES.begin(), TRAINING_FILES.end(), gen);
    const auto nfiles = TRAINING_FILES.size();

    if (nfiles < 2) {
        std::ostringstream err_ss;
        err_ss << ERR_SS << "Need at least 2 training files for a train/validation split, have " << nfiles;
        throw std::runtime_error(err_ss.str());
        return 1;  // Not reached
    }

    // Make sure there is at least one training file and one validation file
    const size_t nfiles_val = std::clamp<size_t>(static_cast<size_t>(std::lround(VALIDATION_FRACTION * static_cast<double>(nfiles))), 1, nfiles - 1);

    std::cout << "INFO: There are " << nfiles << " files in total, of which " << nfiles - nfiles_val
              << " are reserved to training and " << nfiles_val
              << " are reserved to validating the training" << std::endl;

    const std::vector<std::string> files_val(TRAINING_FILES.begin(), TRAINING_FILES.begin() + nfiles_val);
    const std::vector<std::string> files_train(TRAINING_FILES.begin() + nfiles_val, TRAINING_FILES.end());

    const auto tokenizer_start = std::chrono::steady_clock::now();

    #if (TOKENIZER == WORD)
    std::cout << "INFO: using the word tokenizer" << std::endl;
    auto tokenizer = word_tokenizer_t(files_train);
    #elif (TOKENIZER == BPE)
    std::cout << "INFO: using the byte-pair-encoding (BPE) tokenizer (max vocabulary size: "
              << BPE_MAX_VOCAB_SIZE << ")" << std::endl;
    auto tokenizer = bpe_tokenizer_t(files_train, BPE_END_OF_WORD, BPE_MAX_VOCAB_SIZE);
    #else
    #error "ERROR: Invalid tokenizer"
    return 1;  // Not reached
    #endif

    const auto nv = tokenizer.vocab_token2id.size();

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

    std::cout << "INFO: The input files consist of " << nids_train << " training tokens and "
              << nids_val << " validation tokens (total: " << nids_train + nids_val << ")" << std::endl;

    constexpr auto cw = CONTEXT_WINDOW;  // Just a handy alias

    if (nids_train < cw or nids_val < cw) {
        throw std::runtime_error("The training and/or validation part of the full input text is shorter than CONTEXT_WINDOW");
        return 1;  // Not reached
    }


    /* ----------------------------------
     *  Print OpenBLAS configuration info
     * ---------------------------------- */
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

    std::cout << "      - OpenBLAS configuration: " << openblas_get_config()      << std::endl;
    std::cout << "      - Core architecture:      " << openblas_get_corename()    << std::endl;
    std::cout << "      - Number of threads:      " << openblas_get_num_threads() << std::endl;


    /* ========
     * Training
     * ======== */
    transformer_t model(nv, gen);

    /* Build vectors storing the start ids of all the training and validation
     * sequences. Each sequence is cw tokens long; training sequences overlap
     * by CONTEXT_STRIDE tokens, while validation sequences do not overlap. If
     * the last training sequence stops short of the end of the text, add one
     * full-CW sequence aligned with the end of the text; note that this
     * effectively sets a smaller stride for the last sequence, but this is not
     * a big deal and allows using the full training part of the text. The extra
     * sequence is only added for the training part, not for the validation
     * part: that would slightly overweight the end of the validation part of
     * the text, which is probably harmless but wrong in principle.
     * EXAMPLE: N = 20, cw = 6, stride = 6/2 = 3
     *   Training IDs:  +  +  +  +  +  +  +  +  +  +  +  +  +  +  +  +  +  +  +  +
     *   Indices:       0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19
     *   Start indices: +        +        +        +        +     *
     *                  0        1        2        3       *4*    5: extra sequence
     *   Index of the last sequence fully fitting into the text:
     *     (N - cw)/stride = (20-6)/3 = 4
     *   Validation: stride = cw
     *   Total number of sequences = 4 + 1 = 5 */
    const size_t nwindows_train = (nids_train - cw)/CONTEXT_STRIDE + 1;
    const size_t nwindows_val   = (nids_val - cw)/cw;

    std::vector<size_t> start_ids_train(nwindows_train);
    std::vector<size_t> start_ids_val(nwindows_val);

    for (size_t w = 0; w < nwindows_train; ++w) {
        start_ids_train[w] = w*CONTEXT_STRIDE;
    }

    for (size_t w = 0; w < nwindows_val; ++w) {
        start_ids_val[w] = w*cw;
    }

    if (start_ids_train.back() + cw < nids_train) {
        start_ids_train.push_back(nids_train - cw);
    }

    if (start_ids_val.back() + cw < nids_val) {
        start_ids_val.push_back(nids_val - cw);
    }


    /* -------------------------------------------------------------------
     * Open a file to log the training and validation losses at each epoch
     * ------------------------------------------------------------------- */
    std::ofstream loss_file(LOSS_FILE);

    if (not loss_file.is_open()) {
        std::ostringstream err_ss;
        err_ss << "Failed to write to file '" << LOSS_FILE << "'";
        throw std::runtime_error(err_ss.str());
        return 1;  // Not reached
    }   

    loss_file << "# Column 1: training epoch" << std::endl
              << "# Column 2: training loss averaged over all training sequences" << std::endl
              << "# Column 3: validation loss averaged over all validation sequences" << std::endl;


    /* -------------
     * Training loop
     * ------------- */
    const double loss_norm_fac_epoch = 1.0/static_cast<double>((cw-1)*start_ids_train.size());  // Only used to log the loss
    const auto   training_start      = std::chrono::steady_clock::now();

    for (auto epoch = decltype(NEPOCHS){0}; epoch < NEPOCHS; ++epoch) {
        /* Randomly shuffle the training sequences to improve the generalization
         * capabilities of the model */
        std::shuffle(start_ids_train.begin(), start_ids_train.end(), gen);

        double loss_train = 0.0;
        double loss_val   = 0.0;

        // Calculate the training loss and update the model's parameters
        for (const auto &start_id_train : start_ids_train) {
            model.forward(ids_train, start_id_train);
            const double sequence_loss_train = model.backward(ids_train, start_id_train);
            loss_train += sequence_loss_train;
        }

        loss_train *= loss_norm_fac_epoch;

        // Calculate the validation loss
        for (const auto &start_id_val : start_ids_val) {
            model.forward(ids_val, start_id_val);

            for (size_t m = 0; m < cw - 1; ++m) {
                const double *logits_m     = &model.logits[m*nv];
                const double  logits_m_max = *std::max_element(logits_m, logits_m + nv);
                      double sum_exp       = 0.0;

                for (auto v = decltype(nv){0}; v < nv; ++v) {
                    sum_exp += std::exp(logits_m[v] - logits_m_max);
                }

                const size_t next_token_id = ids_val[start_id_val + m + 1];
                loss_val += -(logits_m[next_token_id] - logits_m_max) + std::log(sum_exp);
            }
        }

        loss_val /= static_cast<double>((cw-1)*start_ids_val.size());
        loss_file << epoch << "\t" << loss_train << "\t" << loss_val << std::endl;

        if constexpr (VERBOSE) {
            std::cout << "INFO: Training epoch " << epoch << " completed" << std::endl;
        }
    }

    const auto training_stop = std::chrono::steady_clock::now();
    const std::chrono::duration<double> training_time_s = training_stop - training_start;

    std::cout << "INFO: All done" << std::endl
              << "INFO: Training took " << training_time_s.count() << " s" << std::endl
              << "INFO: Loss function written to file '" << LOSS_FILE << "'" << std::endl;


    // XXX XXX XXX XXX XXX XXX
    // XXX XXX XXX XXX XXX XXX
    // XXX XXX XXX XXX XXX XXX
    // Predict the next token
    //const auto last_token_idx = nx*nv - nv;  // (nx-1)*nv
    //std::vector<double> last_logits(nv);
    //for (auto v = decltype(nv){0}; v < nv; ++v) {
    //    last_logits[v] = logits[last_token_idx + v];
    //}
    //const auto new_id    = distance(last_logits.begin(), max_element(last_logits.begin(), last_logits.end()));
    //const auto new_token = tokenizer.decode(std::vector<size_t>{new_id});
    //std::cout << input_text << " " << new_token << std::endl;
    // XXX XXX XXX XXX XXX XXX
    // XXX XXX XXX XXX XXX XXX
    // XXX XXX XXX XXX XXX XXX



    // XXX XXX XXX XXX XXX XXX
    // XXX XXX XXX XXX XXX XXX
    // XXX XXX XXX XXX XXX XXX
    //for (const auto &token : tokens) {
    //    std::cout << token << " ";
    //} std::cout << std::endl;

    //std::cout << std::endl << "***** Decoded text *****" << std::endl;
    //const auto &input_text_decoded = tokenizer.decode(tokens);
    //std::cout << input_text_decoded << std::endl;
    // XXX XXX XXX XXX XXX XXX
    // XXX XXX XXX XXX XXX XXX
    // XXX XXX XXX XXX XXX XXX


    // TODO: generate input-output token ID pairs (input must have size CONTEXT_SIZE)
    //if (CONTEXT_SIZE >= nids) {
    //    std::cerr << "Context size (" << CONTEXT_SIZE << ") must be smaller than the number of tokens in the training text (" << nids << ")" << std::endl;
    //    return 1;
    //} else {
    //    const auto n_io = nids - CONTEXT_SIZE + 1;
    //    assert(n_io > 0);

    //    std::vector<array<size_t, CONTEXT_SIZE + 1>> ios(n_io);

    //    for (auto n = decltype(n_io){0}; n < n_io; ++n) {
    //        auto &io = ios[n];
    //        output = tokens[n + CONTEXT_SIZE];

    //        for (auto i = decltype(CONTEXT_SIZE){0}; i < CONTEXT_SIZE; ++i) {
    //            io[i] = tokens[n + i];
    //        }

    //        io[CONTEXT_SIZE] = 
    //    }

    //    // XXX
    //    //for (const auto &[input, output] : ios) {
    //    //    for (const auto &token : input) {
    //    //        std::cout << token << " ";
    //    //    }
    //    //    std::cout << "\t" << output << std::endl;
    //    //}
    //    // XXX
    //}

    return 0;
}
