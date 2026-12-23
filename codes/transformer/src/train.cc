#include <cstddef>
#include <cstdint>
#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <random>
#include <chrono>
#include <stdexcept>
#include <algorithm>

#include "bin_headers.hh"
#include "transformer.hh"

#include "parameters.hh"


template<typename T>
void train(std::ifstream &id_shard_file,
           const std::uint64_t nv,
           const std::uint64_t id_count_train,
           const std::uint64_t id_count_val,
           const std::uint64_t signature) {
    /* ----------------------------
     * Read the token IDs from file
     * ---------------------------- */
    if (not id_shard_file.is_open()) {
        std::string err_str = "ID shard file '";
        err_str += params::id_shard_filename;
        err_str += "' is closed, expected still open";
        throw std::runtime_error(err_str);
        return;  // Not reached
    }

    std::vector<T> ids_train(id_count_train);
    std::vector<T> ids_val(id_count_val);

    if (not id_shard_file.read(reinterpret_cast<char*>(ids_train.data()), id_count_train*sizeof(T))) {
        std::string err_str = "Couldn't read training tokens from token ID shard file '";
        err_str += params::id_shard_filename;
        err_str += "'";
        throw std::runtime_error(err_str);
        return;  // Not reached
    }

    if (not id_shard_file.read(reinterpret_cast<char*>(ids_val.data()), id_count_val*sizeof(T))) {
        std::string err_str = "Couldn't read validation tokens from token ID shard file '";
        err_str += params::id_shard_filename;
        err_str += "'";
        throw std::runtime_error(err_str);
        return;  // Not reached
    }


    /* ----------------------------------------------------------------------
     * Build vectors storing the start ids of all the training ano validation
     * sequences
     * ----------------------------------------------------------------------
     * Each sequence is params::cw tokens long; training sequences overlap by
     * params::context_stride tokens, while validation sequences do not overlap.
     * If the last sequence stops short of the end of the text, add one full-CW
     * sequence aligned with the end of the text; note that this effectively
     * sets a smaller stride for the last sequence, but this is not a big deal
     * and allows using the full text.
     * EXAMPLE: N = 20, cw = 6, stride = 6/2 = 3
     *   Training IDs:  +  +  +  +  +  +  +  +  +  +  +  +  +  +  +  +  +  +  +  +
     *   Indices:       0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19
     *   Start indices: +        +        +        +        +     *
     *                  0        1        2        3       *4*    5: extra sequence
     *   Index of the last sequence fully fitting into the text:
     *     (N - cw)/stride = (20-6)/3 = 4
     *   Validation: stride = cw
     *   Total number of sequences = 4 + 1 = 5 */
    const std::size_t nwindows_train = (id_count_train - params::cw)/params::context_stride + 1;
    const std::size_t nwindows_val   = (id_count_val - params::cw)/params::cw + 1;

    std::vector<std::size_t> start_indices_train(nwindows_train);
    std::vector<std::size_t> start_indices_val(nwindows_val);

    for (std::size_t w = 0; w < nwindows_train; ++w) {
        start_indices_train[w] = w*params::context_stride;
    }

    for (std::size_t w = 0; w < nwindows_val; ++w) {
        start_indices_val[w] = w*params::cw;
    }

    if (start_indices_train.back() + params::cw < id_count_train) {
        start_indices_train.push_back(id_count_train - params::cw);
    }

    if (start_indices_val.back() + params::cw < id_count_val) {
        start_indices_val.push_back(id_count_val - params::cw);
    }


    /* --------------------------
     * Initialize the transformer
     * -------------------------- */
    std::mt19937 gen;

    if constexpr (params::random_seed >= 0) {
        std::cout << "INFO: Seed " << params::random_seed
                  << " will be used to initialize the pseudo-random number generator. The LLM output will be reproducible." << std::endl;
        gen.seed(static_cast<std::mt19937::result_type>(params::random_seed));
    } else {
        std::cout << "Machine entropy will be used to initialize the pseudo-random number generator. The LLM output will NOT be reproducible." << std::endl;
        std::random_device rd; 
        gen.seed(rd());
    }   

    transformer_t model(nv, gen);


    /* -------------------------------------------------------------------
     * Open a file to log the training and validation losses at each epoch
     * ------------------------------------------------------------------- */
    std::ofstream loss_file(params::loss_filename);

    if (not loss_file.is_open()) {
        std::string err_str = "Failed to write to file '";
        err_str += params::loss_filename;
        err_str += "'";
        throw std::runtime_error(err_str);
        return;  // Not reached
    }   

    loss_file << "# Column 1: training epoch" << std::endl
              << "# Column 2: training loss averaged over all training sequences" << std::endl
              << "# Column 3: validation loss averaged over all validation sequences" << std::endl;


    /* -------------
     * Training loop
     * ------------- */
    const double loss_norm_fac_epoch = 1.0/static_cast<double>((params::cw-1)*start_indices_train.size());  // Only used to log the loss
    const auto   training_start      = std::chrono::steady_clock::now();

    for (auto epoch = decltype(params::nepochs){0}; epoch < params::nepochs; ++epoch) {
        /* Randomly shuffle the training sequences to improve the generalization
         * capabilities of the model */
        std::shuffle(start_indices_train.begin(), start_indices_train.end(), gen);

        double loss_train = 0.0;
        double loss_val   = 0.0;

        // Calculate the training loss and update the model's parameters
        for (const auto &start_id_train : start_indices_train) {
            model.forward<T>(ids_train, start_id_train);
            const double sequence_loss_train = model.backward<T>(ids_train, start_id_train);
            loss_train += sequence_loss_train;
        }

        loss_train *= loss_norm_fac_epoch;

        // Calculate the validation loss
        for (const auto &start_id_val : start_indices_val) {
            model.forward<T>(ids_val, start_id_val);

            for (size_t m = 0; m < params::cw - 1; ++m) {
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

        loss_val /= static_cast<double>((params::cw-1)*start_indices_val.size());
        loss_file << epoch << "\t" << loss_train << "\t" << loss_val << std::endl;

        if (epoch % params::dump_weights_every_epochs == 0) {
            model.dump_weights(epoch, signature);
            if constexpr (params::verbose) {
                std::cout << "INFO: Training epoch " << epoch << ": Weights file '"
                          << params::weights_filename_prefix << "_" << epoch
                          << ".bin' written to disk" << std::endl;
            }
        }

        if constexpr (params::verbose) {
            std::cout << "INFO: Training epoch " << epoch << " completed" << std::endl;
        }
    }

    const auto training_stop = std::chrono::steady_clock::now();
    const std::chrono::duration<double> training_time_s = training_stop - training_start;

    std::cout << "INFO: All done" << std::endl
              << "INFO: Training took " << training_time_s.count() << " s" << std::endl
              << "INFO: Loss function written to file '" << params::loss_filename << "'" << std::endl;

    return;
}


template
void train<std::uint8_t> (std::ifstream &id_shard_file,
                          const std::uint64_t nv,
                          const std::uint64_t id_count_train,
                          const std::uint64_t id_count_val,
                          const std::uint64_t signature);
template
void train<std::uint16_t>(std::ifstream &id_shard_file,
                          const std::uint64_t nv,
                          const std::uint64_t id_count_train,
                          const std::uint64_t id_count_val,
                          const std::uint64_t signature);
template
void train<std::uint32_t>(std::ifstream &id_shard_file,
                          const std::uint64_t nv,
                          const std::uint64_t id_count_train,
                          const std::uint64_t id_count_val,
                          const std::uint64_t signature);
template
void train<std::uint64_t>(std::ifstream &id_shard_file,
                          const std::uint64_t nv,
                          const std::uint64_t id_count_train,
                          const std::uint64_t id_count_val,
                          const std::uint64_t signature);
