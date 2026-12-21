#ifndef PARAMETERS_HH
#define PARAMETERS_HH

#include <cstddef>
#include <string>


namespace params {

/* ==============
 * I/O parameters
 * ============== */

/* -----------------------------------------------------
 * Binary files storing the vocabulary and the token IDs
 * ----------------------------------------------------- */
const inline std::string    vocab_filename = "../tokenizer/vocab.bin";
const inline std::string id_shard_filename = "../tokenizer/token_ids.bin";

/* -----------------------------
 * Input dataset to be processed
 * ----------------------------- */
// TODO: use this as the prompt
//const inline std::string INPUT_FILE = "datasets/input/TokenizerTest1.txt";
//const inline std::string INPUT_FILE = "datasets/input/TokenizerTest2.txt";
//const inline std::string INPUT_FILE = "datasets/input/LoremIpsum.txt";
//const inline std::string INPUT_FILE = "datasets/input/Trump.txt";
//const inline std::string INPUT_FILE = "datasets/input/SentenceCompletion.txt";

/* -----------------------------------------------------
 * Text file storing the loss function vs training epoch
 * ----------------------------------------------------- */
const inline std::string loss_filename = "loss.asc";

/* -------------------------------------------------------------------------
 * Prefix of the binary file(s) where the model dumps its weights at each
 * requested epoch (see `dump_weights_every_epochs` below)
 * EXAMPLE: If the prefix is "weights", then weights will be dumped to files
 *          named "weights_0001.bin", "weights_0002.bin", etc.
 * ------------------------------------------------------------------------- */
const inline std::string weights_filename_prefix = "weights";

/* -----------------------
 * Weight output frequency
 * ----------------------- */
const inline std::size_t dump_weights_every_epochs = 5;

/* ---------
 * Verbosity
 * --------- */
constexpr inline bool verbose = true;



/* =======================================
 * Model parameters and related quantities
 * ======================================= */

/* -------------------------
 * Number of training epochs
 * ------------------------- */
/* TIP: stop the training when the validation loss turns upward: overfitting
 *      starts there */
constexpr inline std::size_t nepochs = 10;

/* -----------------------------------------------------------------------------
 * Context window, i.e., the number of token IDs the model can read, process,
 * and remember at any given time. Training only sees these many tokens from the
 * training text at once.
 * -----------------------------------------------------------------------------*/
constexpr inline std::size_t cw = 1000;

/* ---------------------------------------------------------------------------
 * The context window shift by CONTEXT_STRIDE tokens through the training text
 * - context_stride = 1    : max quality, but also max cost
 * - context_stride = cw   : min quality, but also min cost
 * - context_stride = cw/2 : balanced choice
 * --------------------------------------------------------------------------- */
constexpr inline std::size_t context_stride = cw/2;


/* -------------------------
 * Token embedding dimension
 * ------------------------- */
constexpr inline std::size_t dim = 64;

/* ------------------------------------------------------------------------
 * Expansion factor for the two-layer feed-forward neural network with GELU
 * activation function used after the attention layer
 * ------------------------------------------------------------------------ */
constexpr inline std::size_t ffn_expansion_factor = 4;

/* --------------------------------------------------------------------------
 * If true, the model uses the vector embedding matrix as the logits weights.
 * TODO: comment on pros and cons
 * -------------------------------------------------------------------------- */
constexpr inline bool weight_tying = true;


/* -----------------------------------------------------------------------------
 * Seed for the pseudo-random number generator. If non-negative, the seed will
 * be used and the output of the LLM will be reproducible; if negative, the
 * machine entropy will be used instead and results won't be reproducible.
 * NOTE: the seed should be a uint32_t . If it's too long, it will be implicitly
 *   converted into a uint32_t; if it's a float/double, it will be truncated.
 * -----------------------------------------------------------------------------*/
constexpr inline long long random_seed = 123;
//constexpr inline long long random_seed = -1;

/* -------------------------------------------------------------
 * Learning rate regulating the strength of the gradient descent
 * ------------------------------------------------------------- */
constexpr inline double learning_rate = 0.05;

/* ----------------------------------------------------------------
 * Regularize the variance of a token embedding vector during layer
 * normalization
 * ---------------------------------------------------------------- */
constexpr inline double ln_epsilon = 1.e-05;

/* ----------------------------------------------------------------------------
 * Probability of dropout, i.e., of randomly setting to zero some of the
 * components of the context vectors to avoid having the model overly rely on a
 * few of these components
 * NOTE: set to a negative value to disable dropout entirely
 * ---------------------------------------------------------------------------- */
//constexpr inline double DROPOUT_PROB = -1.0;
//constexpr inline double DROPOUT_PROB = 0.1;
constexpr inline double dropout_prob = 0.0;  // XXX: keep zero for now: backpropagation not yet implemented

}  // namespace params

#endif  // PARAMETERS_HH
