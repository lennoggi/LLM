#ifndef FUNCTIONS_HH
#define FUNCTIONS_HH

#include <cstdint>
#include <vector>
#include <string>
#include <random>


template<typename T>
void train(std::ifstream &id_shard_file,
           const std::uint64_t nv,
           const std::uint64_t id_count_train,
           const std::uint64_t id_count_val,
           const std::uint64_t signature);

extern template
void train<std::uint8_t> (std::ifstream &id_shard_file,
                          const std::uint64_t nv,
                          const std::uint64_t id_count_train,
                          const std::uint64_t id_count_val,
                          const std::uint64_t signature);
extern template
void train<std::uint16_t>(std::ifstream &id_shard_file,
                          const std::uint64_t nv,
                          const std::uint64_t id_count_train,
                          const std::uint64_t id_count_val,
                          const std::uint64_t signature);
extern template
void train<std::uint32_t>(std::ifstream &id_shard_file,
                          const std::uint64_t nv,
                          const std::uint64_t id_count_train,
                          const std::uint64_t id_count_val,
                          const std::uint64_t signature);
extern template
void train<std::uint64_t>(std::ifstream &id_shard_file,
                          const std::uint64_t nv,
                          const std::uint64_t id_count_train,
                          const std::uint64_t id_count_val,
                          const std::uint64_t signature);


void GELU_approx(std::vector<double> &vec,
                 std::vector<double> &vec_prime);

void layer_norm(      std::vector<double> &vecs,
                const std::vector<double> &scale,
                const std::vector<double> &shift,
                      std::vector<double> &xhat,
                      std::vector<double> &sigmas_inv);

void skip_conn_dropout(std::vector<double> &vec,
                       std::vector<double> &dropout_vec,
                       std::uniform_real_distribution<double> &udist,
                       std::mt19937 &gen);

void softmax(std::vector<double> &vec);


#endif  // FUNCTIONS_HH
