#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Flat binary header magic ("RTRM" little-endian) and format version.
#define RTRM_CPU_MAGIC 0x5254524D
#define RTRM_CPU_VERSION 1

typedef struct rtrm_handle rtrm_handle_t;

typedef struct rtrm_spec_c {
  int32_t n_layers;
  int32_t d_model;
  int32_t n_heads;
  int32_t d_ff;
  int32_t n_num;
  int32_t n_mask;
  int32_t n_edge;
  int32_t n_rel;
  int32_t n_plr;
  int32_t n_moln;
  int32_t factor_dim;
  int32_t n_cat_vocab;
  int32_t n_owner_vocab;
  int32_t n_tod_vocab;
  int32_t n_feeds;
  int32_t use_prior;
  int32_t prior_dim;
  float sigma_min;
  float max_factor_norm;
  int32_t d_head;
} rtrm_spec_c_t;

typedef struct rtrm_inputs_c {
  int32_t n_nodes;
  int32_t n_trips;
  int32_t trip_len;
  int32_t n_edges;
  const float* x_num;              // [N, n_num]
  const float* x_mask;             // [N, n_mask]
  const int64_t* x_cat;            // [N, 3]
  const int64_t* trip_node_idx;    // [T, S]
  const float* trip_valid;         // [T, S]
  const int64_t* edge_src;         // [E]
  const int64_t* edge_dst;         // [E]
  const int64_t* edge_type;        // [E]
  const float* edge_attr;          // [E, n_edge]
  const int64_t* feed_id;          // [N]
  const float* floor_bias;         // [N]
  const float* prior_vec;          // [N, prior_dim] or NULL when use_prior == 0
  int32_t skip_plr_trig;           // 0 = compute PLR sin/cos, 1 = reuse last workspace PLR (benchmark/cached mode)
  int32_t fp16_ecsr;               // 0 = FP32 edge QKV gather, 1 = FP16 edge QKV gather (ARM64 NEON only; FP32 fallback)
} rtrm_inputs_c_t;

typedef struct rtrm_outputs_c {
  float* w0;        // [N]
  float* w_mix;     // [N, n_moln]
  float* mu;        // [N, n_moln]
  float* sigma;     // [N, n_moln]
  float* p_cancel;  // [N]
  float* factors;   // [N, factor_dim]
  float* nu;        // [1]
} rtrm_outputs_c_t;

// Loads a .rtrmbin model and initializes a persistent thread pool of n_threads workers.
// Returns NULL on failure; inspect rtrm_last_error().
rtrm_handle_t* rtrm_load(const char* model_path, int32_t n_threads);

// Releases model weights, workspace, and worker threads. Safe on NULL.
void rtrm_free(rtrm_handle_t* handle);

// Copies the loaded model spec into *out_spec. Returns 0 on success, non-zero on error.
int32_t rtrm_get_spec(const rtrm_handle_t* handle, rtrm_spec_c_t* out_spec);

// Runs full-graph forward inference using the persistent thread pool and reusable workspace.
// Returns 0 on success, non-zero on error (inspect rtrm_last_error()).
// Not concurrently re-entrant on the same handle (thread-safe across distinct handles).
int32_t rtrm_forward(rtrm_handle_t* handle,
                     const rtrm_inputs_c_t* inputs,
                     rtrm_outputs_c_t* outputs);

// Returns a thread-local NUL-terminated error message from the last failing call.
const char* rtrm_last_error(void);

#ifdef __cplusplus
}  // extern "C"
#endif
