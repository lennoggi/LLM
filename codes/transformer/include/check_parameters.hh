#ifndef CHECK_PARAMETERS_HH
#define CHECK_PARAMETERS_HH

#include "parameters.hh"

static_assert(params::nepochs > 0);

static_assert(params::cw > 0);
static_assert(params::context_stride > 0 and params::context_stride <= params::cw);

static_assert(params::dim > 0);  // At least 2 for the variance of each token embedding vector to be well defined
static_assert(params::ffn_expansion_factor > 0);
static_assert(params::weight_tying or not params::weight_tying);

static_assert(params::learning_rate > 0.0);
static_assert(params::ln_epsilon > 0.0 and params::ln_epsilon < 1.0);   // Should be positive, but "small"
static_assert(params::dropout_prob <= 1.0);                     // Negative means dropout is disabled

static_assert(params::verbose or not params::verbose);

#endif  // CHECK_PARAMETERS_HH
