#ifndef TRANSFORMER_HH
#define TRANSFORMER_HH

#include <cstdint>
#include <cstddef>
#include <vector>
#include <string>
#include <random>


class transformer_t {
    public:
        // Constructor
        transformer_t(const std::uint64_t nv,  // Vocabulary size
                      std::mt19937 &gen);

        // Forward method
        template<typename T>
        void forward(const std::vector<T> &ids,
                     const T &start_id_train);

        // Backward method
        template<typename T>
        double backward(const std::vector<T> &ids,
                        const T &start_id_train);

        // Method to dump weights to file
        void dump_weights(const std::size_t   epoch,
                          const std::uint64_t signature);

        // Logits are accessed by train()
        std::vector<double> logits;

    private:
        // ***** Internal parameters *****
        std::uint64_t nv;
        std::mt19937 gen;
        std::uniform_real_distribution<double> udist;


        // ***** Learnable parameters *****
        std::vector<double> vocab_embeddings;
        std::vector<double>   pos_embeddings;

        std::vector<double> scale1, scale2, scale3;
        std::vector<double> shift1, shift2, shift3;

        std::vector<double> Wq, Wk, Wv;

        std::vector<double> ffn_W1, ffn_W2;
        std::vector<double> ffn_b1, ffn_b2;

        std::vector<double> logits_W;  // Empty if weight tying is active
        std::vector<double> logits_b;


        // ***** Gradients *****
        std::vector<double> d_vocab_embeddings;
        std::vector<double>   d_pos_embeddings;

        std::vector<double> d_scale1, d_scale2, d_scale3;
        std::vector<double> d_shift1, d_shift2, d_shift3;

        std::vector<double> dWq, dWk, dWv;

        std::vector<double> d_ffn_W1, d_ffn_W2;
        std::vector<double> d_ffn_b1, d_ffn_b2;

        std::vector<double> d_logits_W;  // Empty if weight tying is active
        std::vector<double> d_logits_b;


        // ***** Forward workspace *****
        std::vector<double> x, x1, x2;
        std::vector<double> queries, keys, values;
        std::vector<double> attention, context;
        std::vector<double> xhat1, xhat2, xhat3;
        std::vector<double> sigmas_inv1, sigmas_inv2, sigmas_inv3;
        std::vector<double> ffn_h, ffn_h_prime, ffn_out;

        // ***** Backward workspace *****
        std::vector<double> probs, dx, dz, dA;
        std::vector<double> dQ, dK, dV;
};


extern template
void transformer_t::forward<std::uint8_t> (const std::vector<std::uint8_t> &ids,
                                           const std::uint8_t &start_id_train);
extern template
void transformer_t::forward<std::uint16_t>(const std::vector<std::uint16_t> &ids,
                                           const std::uint16_t &start_id_train);
extern template
void transformer_t::forward<std::uint32_t>(const std::vector<std::uint32_t> &ids,
                                           const std::uint32_t &start_id_train);
extern template
void transformer_t::forward<std::uint64_t>(const std::vector<std::uint64_t> &ids,
                                           const std::uint64_t &start_id_train);

extern template
double transformer_t::backward<std::uint8_t> (const std::vector<std::uint8_t> &ids,
                                              const std::uint8_t &start_id_train);
extern template
double transformer_t::backward<std::uint16_t>(const std::vector<std::uint16_t> &ids,
                                              const std::uint16_t &start_id_train);
extern template
double transformer_t::backward<std::uint32_t>(const std::vector<std::uint32_t> &ids,
                                              const std::uint32_t &start_id_train);
extern template
double transformer_t::backward<std::uint64_t>(const std::vector<std::uint64_t> &ids,
                                              const std::uint64_t &start_id_train);


#endif  // TRANSFORMER_HH
