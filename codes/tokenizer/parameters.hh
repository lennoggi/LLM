#ifndef PARAMETERS_HH
#define PARAMETERS_HH

#include <cstdint>
#include <vector>
#include <string>


namespace params {

/* ----------------
 * Training dataset
 * ---------------- */
const inline std::vector<std::string> input_files {
    "../../datasets/training/books/train1.txt",
    "../../datasets/training/books/train2.txt",
    "../../datasets/training/books/train3.txt",
    "../../datasets/training/books/train4.txt",
    "../../datasets/training/books/train5.txt",
    "../../datasets/training/books/train6.txt",
    "../../datasets/training/books/train7.txt",
    "../../datasets/training/books/train8.txt",
    "../../datasets/training/books/train9.txt",
    "../../datasets/training/books/train10.txt",
    "../../datasets/training/books/train11.txt",
    "../../datasets/training/books/train12.txt"
};

/* ---------------------------------
 * Vocabulary and ID shard filenames
 * --------------------------------- */
const inline std::string    vocab_filename = "vocab.bin";
const inline std::string id_shard_filename = "token_ids.bin";

/* ----------------------
 * Tokenizer
 * Choices: "WORD", "BPE"
 * --------------------- */
// ***** DON'T TOUCH *****
enum class tokenizer_t {word, bpe};
// ***********************
constexpr inline tokenizer_t tokenizer = tokenizer_t::bpe;

/* -----------------------------------------------------------------------------
 * Maximum vocabulary size
 * - Word-by-word tokenizer: words that don't fit in MAX_VOCAB_SIZE are assigned
 *   the "unknown" token
 * - Byte-pair encoding (BPE) tokenizer: MAX_VOCAB_SIZE sets the limit to symbol
 *   merges
 * -----------------------------------------------------------------------------*/
constexpr inline std::size_t max_vocab_size = 1000;

/* -------------------------------------------------------------------------
 * 'end-of-word' character to be added to each word during the BPE training
 * NOTE: '\x1f' (ASCII separator) is not printable with std::cout (printing it
 *       either produces nothing or a weird character)
 * ------------------------------------------------------------------------- */
constexpr inline char bpe_end_of_word = '\x1f';

/* -----------------------------------------------------------------------------
 * Fraction of the training text reserved to model validation rather than actual
 * training. Must lie in (0,1), but it should ideally sit in [0.05, 0.2].
 * NOTE: can't be exactly 0 nor 1: we always need both the training and the
 *       validation subsets of the original text. Also, each subset must be
 *       larger than the context window; this is enforced at runtime, once the
 *       size of the training corpus is known.
 * -----------------------------------------------------------------------------*/
constexpr inline double validation_fraction = 0.1;

/* ---------
 * Verbosity
 * --------- */
constexpr inline bool verbose = false;

}  // namespace params


#endif  // PARAMETERS_HH
