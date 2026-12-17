#ifndef CHECK_PARAMETERS_HH
#define CHECK_PARAMETERS_HH

#include <cstdint>
#include <limits>

#include "parameters.hh"

static_assert(params::tokenizer == params::tokenizer_t::word or params::tokenizer == params::tokenizer_t::bpe);
static_assert(params::max_vocab_size > 0 and params::max_vocab_size <= std::numeric_limits<std::uint64_t>::max());
static_assert(params::validation_fraction > 0.0 and params::validation_fraction < 1.0);
static_assert(params::verbose or not params::verbose);

#endif  // CHECK_PARAMETERS_HH
