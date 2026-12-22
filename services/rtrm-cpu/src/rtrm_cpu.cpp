#include "rtrm_cpu.h"

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#define RTRM_HAS_NEON 1
#include <arm_neon.h>
#else
#define RTRM_HAS_NEON 0
#endif

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && RTRM_HAS_NEON
#define RTRM_HAS_FP16_NEON 1
#else
#define RTRM_HAS_FP16_NEON 0
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef KTILE
#define KTILE 1024
#endif

namespace {

constexpr float kTwoPi = 6.2831853071795864769f;
constexpr float kEpsLN = 1e-5f;
constexpr float kNuMin = 3.0f;
constexpr float kNuMax = 30.0f;
constexpr int kMaxHeads = 64;
constexpr size_t kMaxFileBytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;  // 2 GiB safety cap

thread_local std::string g_last_error;

void set_error(const std::string& msg) { g_last_error = msg; }

inline size_t checked_mul(size_t a, size_t b, const char* what) {
  if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
    throw std::overflow_error(std::string("integer overflow in ") + what);
  }
  return a * b;
}

inline size_t checked_add(size_t a, size_t b, const char* what) {
  if (b > std::numeric_limits<size_t>::max() - a) {
    throw std::overflow_error(std::string("integer overflow in ") + what);
  }
  return a + b;
}

inline float fast_expf(float x) {
  if (std::isnan(x)) return x;
  x = std::clamp(x, -87.0f, 88.0f);
  constexpr float kLog2e = 1.4426950408889634f;
  constexpr float kLn2Hi = 0.693359375f;
  constexpr float kLn2Lo = -2.12194440e-4f;
  float fx = std::floor(x * kLog2e + 0.5f);
  float r = (x - fx * kLn2Hi) - fx * kLn2Lo;
  float r2 = r * r;
  float p = 1.0f + r + r2 * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.0083333338f)));
  int32_t k = static_cast<int32_t>(fx);
  uint32_t bits = static_cast<uint32_t>(k + 127) << 23;
  float pow2k;
  std::memcpy(&pow2k, &bits, 4);
  return p * pow2k;
}

inline float fast_silu(float x) { return x / (1.0f + fast_expf(-x)); }
inline float fast_sigmoid(float x) { return 1.0f / (1.0f + fast_expf(-x)); }

#if RTRM_HAS_NEON
inline float32x4_t vfast_expf(float32x4_t x) {
  x = vmaxq_f32(vdupq_n_f32(-87.0f), vminq_f32(vdupq_n_f32(88.0f), x));
  const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
  const float32x4_t ln2hi = vdupq_n_f32(0.693359375f);
  const float32x4_t ln2lo = vdupq_n_f32(-2.12194440e-4f);
  float32x4_t fx = vrndmq_f32(vmlaq_f32(vdupq_n_f32(0.5f), x, log2e));
  float32x4_t r = vmlsq_f32(vmlsq_f32(x, fx, ln2hi), fx, ln2lo);
  float32x4_t p = vdupq_n_f32(0.0083333338f);
  p = vmlaq_f32(vdupq_n_f32(0.041666668f), p, r);
  p = vmlaq_f32(vdupq_n_f32(0.16666667f), p, r);
  p = vmlaq_f32(vdupq_n_f32(0.5f), p, r);
  p = vmlaq_f32(vdupq_n_f32(1.0f), p, r);
  p = vmlaq_f32(vdupq_n_f32(1.0f), p, r);
  int32x4_t k = vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127));
  float32x4_t pow2k = vreinterpretq_f32_s32(vshlq_n_s32(k, 23));
  return vmulq_f32(p, pow2k);
}

inline float32x4_t vfast_silu(float32x4_t x) {
  return vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0f), vfast_expf(vnegq_f32(x))));
}
#endif

inline void vec_sincos(float* sv, float* cv, const float* ang, int nf) {
#ifdef __APPLE__
  vvsincosf(sv, cv, ang, &nf);
#else
  for (int i = 0; i < nf; ++i) {
    sv[i] = std::sin(ang[i]);
    cv[i] = std::cos(ang[i]);
  }
#endif
}

inline void vec_add_inplace(float* dst, const float* src, size_t n) {
  size_t i = 0;
#if RTRM_HAS_NEON
  for (; i + 4 <= n; i += 4) {
    vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
  }
#endif
  for (; i < n; ++i) dst[i] += src[i];
}

inline void vec_silu_inplace(float* x, size_t n) {
  size_t i = 0;
#if RTRM_HAS_NEON
  for (; i + 4 <= n; i += 4) {
    vst1q_f32(x + i, vfast_silu(vld1q_f32(x + i)));
  }
#endif
  for (; i < n; ++i) x[i] = fast_silu(x[i]);
}

inline void vec_add_silu_inplace(float* dst, const float* src, size_t n) {
  size_t i = 0;
#if RTRM_HAS_NEON
  for (; i + 4 <= n; i += 4) {
    vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vfast_silu(vld1q_f32(src + i))));
  }
#endif
  for (; i < n; ++i) dst[i] += fast_silu(src[i]);
}

inline void vec_silu_copy(float* dst, const float* src, size_t n) {
  size_t i = 0;
#if RTRM_HAS_NEON
  for (; i + 4 <= n; i += 4) {
    vst1q_f32(dst + i, vfast_silu(vld1q_f32(src + i)));
  }
#endif
  for (; i < n; ++i) dst[i] = fast_silu(src[i]);
}

inline void vec_swiglu_inplace(float* gate, const float* up, size_t n) {
  size_t i = 0;
#if RTRM_HAS_NEON
  for (; i + 4 <= n; i += 4) {
    vst1q_f32(gate + i, vmulq_f32(vfast_silu(vld1q_f32(gate + i)), vld1q_f32(up + i)));
  }
#endif
  for (; i < n; ++i) gate[i] = fast_silu(gate[i]) * up[i];
}

inline void linear_nt(const float* A, const float* B, float* C, int M, int N, int K,
                      const float* bias = nullptr) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.0f, A, K, B, K, 0.0f, C, N);
  if (bias != nullptr) {
    for (int i = 0; i < M; ++i) {
      vec_add_inplace(C + static_cast<size_t>(i) * N, bias, N);
    }
  }
}

inline void layer_norm_range(const float* x, const float* w, const float* b, float* y, int rows,
                             int d) {
  for (int i = 0; i < rows; ++i) {
    const float* xr = x + static_cast<size_t>(i) * d;
    float* yr = y + static_cast<size_t>(i) * d;
    float sum = 0.0f;
    int j = 0;
#if RTRM_HAS_NEON
    float32x4_t vs = vdupq_n_f32(0.0f);
    for (; j + 4 <= d; j += 4) vs = vaddq_f32(vs, vld1q_f32(xr + j));
    sum = vaddvq_f32(vs);
#endif
    for (; j < d; ++j) sum += xr[j];
    const float mean = sum / static_cast<float>(d);

    float var_sum = 0.0f;
    j = 0;
#if RTRM_HAS_NEON
    float32x4_t vm = vdupq_n_f32(mean);
    float32x4_t vv = vdupq_n_f32(0.0f);
    for (; j + 4 <= d; j += 4) {
      float32x4_t df = vsubq_f32(vld1q_f32(xr + j), vm);
      vv = vmlaq_f32(vv, df, df);
    }
    var_sum = vaddvq_f32(vv);
#endif
    for (; j < d; ++j) {
      float df = xr[j] - mean;
      var_sum += df * df;
    }
    const float inv_std = 1.0f / std::sqrt(var_sum / static_cast<float>(d) + kEpsLN);

    j = 0;
#if RTRM_HAS_NEON
    float32x4_t vis = vdupq_n_f32(inv_std);
    for (; j + 4 <= d; j += 4) {
      float32x4_t xn = vmulq_f32(vsubq_f32(vld1q_f32(xr + j), vm), vis);
      vst1q_f32(yr + j, vmlaq_f32(vld1q_f32(b + j), xn, vld1q_f32(w + j)));
    }
#endif
    for (; j < d; ++j) {
      yr[j] = (xr[j] - mean) * inv_std * w[j] + b[j];
    }
  }
}

class ThreadPool {
 public:
  explicit ThreadPool(int n_threads) : n_threads_(std::max(1, n_threads)) {
    if (n_threads_ > 1) {
      workers_.reserve(n_threads_ - 1);
      for (int t = 1; t < n_threads_; ++t) {
        workers_.emplace_back([this, t]() { worker_loop(t); });
      }
    }
  }
  ~ThreadPool() {
    if (!workers_.empty()) {
      {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
        ++gen_;
      }
      cv_start_.notify_all();
      for (auto& w : workers_) w.join();
    }
  }
  int size() const { return n_threads_; }

  template <typename Fn>
  void parallel_for(int total, Fn&& fn) {
    if (total <= 0) return;
    if (n_threads_ <= 1 || total <= 128) {
      fn(0, 0, total);
      return;
    }
    int nt = std::min(n_threads_, (total + 63) / 64);
    if (nt <= 1) {
      fn(0, 0, total);
      return;
    }
    int chunk = (total + nt - 1) / nt;
    std::exception_ptr first_exc = nullptr;
    std::mutex exc_mu;
    std::function<void(int, int, int)> wrapper = [&](int tid, int lo, int hi) {
      try {
        fn(tid, lo, hi);
      } catch (...) {
        std::lock_guard<std::mutex> elk(exc_mu);
        if (!first_exc) first_exc = std::current_exception();
      }
    };
    {
      std::lock_guard<std::mutex> lk(mu_);
      job_ = &wrapper;
      total_ = total;
      chunk_ = chunk;
      active_ = nt;
      done_.store(0, std::memory_order_release);
      ++gen_;
    }
    cv_start_.notify_all();
    int hi0 = std::min(total, chunk);
    wrapper(0, 0, hi0);
    if (done_.fetch_add(1, std::memory_order_acq_rel) + 1 < nt) {
      int spins = 0;
      while (done_.load(std::memory_order_acquire) < nt) {
        if (++spins > 2000) {
          std::unique_lock<std::mutex> lk(mu_);
          cv_done_.wait(lk, [&]() { return done_.load(std::memory_order_acquire) >= nt; });
        }
      }
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      job_ = nullptr;
    }
    if (first_exc) std::rethrow_exception(first_exc);
  }

 private:
  void worker_loop(int tid) {
    uint64_t seen = 0;
    while (true) {
      int total = 0, chunk = 0, nt = 0;
      const std::function<void(int, int, int)>* job = nullptr;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_start_.wait(lk, [&]() { return stop_ || gen_ != seen; });
        if (stop_) return;
        seen = gen_;
        job = job_;
        total = total_;
        chunk = chunk_;
        nt = active_;
      }
      if (tid < nt) {
        int lo = tid * chunk;
        int hi = std::min(total, lo + chunk);
        if (lo < hi) (*job)(tid, lo, hi);
        if (done_.fetch_add(1, std::memory_order_acq_rel) + 1 == nt) {
          std::lock_guard<std::mutex> lk(mu_);
          cv_done_.notify_one();
        }
      }
    }
  }

  int n_threads_;
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_start_, cv_done_;
  uint64_t gen_ = 0;
  bool stop_ = false;
  const std::function<void(int, int, int)>* job_ = nullptr;
  int total_ = 0, chunk_ = 0, active_ = 0;
  std::atomic<int> done_{0};
};

struct Reader {
  const uint8_t* p;
  const uint8_t* end;
  void read_floats(std::vector<float>& v, size_t count, const char* name) {
    size_t bytes = checked_mul(count, sizeof(float), name);
    if (static_cast<size_t>(end - p) < bytes) {
      throw std::runtime_error(std::string("truncated .rtrmbin reading ") + name);
    }
    v.resize(count);
    std::memcpy(v.data(), p, bytes);
    p += bytes;
  }
};

struct BlockWeights {
  std::vector<float> ta_norm_w, ta_norm_b, ta_qkv_w, ta_o_w;
  std::vector<float> eg_attn_vec, eg_norm_w, eg_norm_b;
  std::vector<float> eg_q_w, eg_k_w, eg_v_w, eg_e_w, eg_e_w_T, eg_e_b, eg_rel_emb, eg_o_w;
  std::vector<float> ffn_norm_w, ffn_norm_b, ffn_gate_w, ffn_up_w, ffn_down_w;
  std::vector<float> eg_rel_plus_eb, ffn_gu_w, eg_qkv_w;
};

struct Weights {
  rtrm_spec_c_t s{};
  std::vector<float> stem_freqs, stem_plr_w, stem_plr_b;
  std::vector<float> stem_emb_cat, stem_emb_owner, stem_emb_tod;
  std::vector<float> stem_mlp0_w, stem_mlp0_b, stem_ln_w, stem_ln_b, stem_mlp3_w, stem_mlp3_b;
  std::vector<float> prior0_w, prior0_b, prior_ln_w, prior_ln_b;
  std::vector<BlockWeights> blocks;
  std::vector<float> norm_out_w, norm_out_b;
  std::vector<float> film_emb, film0_w, film0_b, film2_w, film2_b;
  std::vector<float> delay_w, delay_b, moln_w, moln_b;
  std::vector<float> can_intr_w, can_intr_b, can_feed_w, can_feed_b, can_gate_w, can_gate_b;
  std::vector<float> fac0_w, fac0_b, fac2_w, fac2_b;
  float raw_nu = 0.0f;
};

void validate_spec(const rtrm_spec_c_t& s) {
  if (s.n_layers < 1 || s.n_layers > 64) throw std::runtime_error("invalid n_layers");
  if (s.d_model < 4 || s.d_model > 4096) throw std::runtime_error("invalid d_model");
  if (s.n_heads < 1 || s.n_heads > kMaxHeads) throw std::runtime_error("invalid n_heads");
  if (s.d_model % s.n_heads != 0) throw std::runtime_error("d_model must be divisible by n_heads");
  const int32_t dh = s.d_model / s.n_heads;
  if (dh < 2 || dh % 2 != 0) throw std::runtime_error("d_head must be even and >= 2");
  if (s.d_ff < 1 || s.d_ff > 16384) throw std::runtime_error("invalid d_ff");
  if (s.n_num < 1 || s.n_num > 4096) throw std::runtime_error("invalid n_num_features");
  if (s.n_mask < 0 || s.n_mask > 4096) throw std::runtime_error("invalid n_mask_features");
  if (s.n_edge < 1 || s.n_edge > 64) throw std::runtime_error("invalid n_edge_features");
  if (s.n_rel < 1 || s.n_rel > 64) throw std::runtime_error("invalid n_rel_types");
  if (s.n_plr < 1 || s.n_plr > 64) throw std::runtime_error("invalid n_plr_freqs");
  if (s.n_moln < 1 || s.n_moln > 32) throw std::runtime_error("invalid n_moln_components");
  if (s.factor_dim < 1 || s.factor_dim > 256) throw std::runtime_error("invalid factor_dim");
  if (s.n_cat_vocab < 1 || s.n_cat_vocab > 65536 ||
      s.n_owner_vocab < 1 || s.n_owner_vocab > 65536 ||
      s.n_tod_vocab < 1 || s.n_tod_vocab > 65536 ||
      s.n_feeds < 1 || s.n_feeds > 65536) {
    throw std::runtime_error("invalid vocab/feed size (expected 1..65536)");
  }
  if (s.use_prior != 0 && s.use_prior != 1) throw std::runtime_error("invalid use_prior flag");
  if (s.use_prior && (s.prior_dim < 1 || s.prior_dim > 1024)) {
    throw std::runtime_error("invalid prior_in_dim");
  }
  if (!std::isfinite(s.sigma_min) || s.sigma_min < 0.0f || s.sigma_min > 1.5f) {
    throw std::runtime_error("invalid sigma_min");
  }
  if (!std::isfinite(s.max_factor_norm) || s.max_factor_norm <= 0.0f) {
    throw std::runtime_error("invalid max_factor_norm");
  }
}

Weights load_weights(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open model file: " + path);
  std::streamoff tell = f.tellg();
  if (tell < static_cast<std::streamoff>(20 * sizeof(int32_t) + 2 * sizeof(float))) {
    throw std::runtime_error("model file too small: " + path);
  }
  size_t sz = static_cast<size_t>(tell);
  if (sz > kMaxFileBytes) throw std::runtime_error("model file exceeds 2 GiB safety limit");
  f.seekg(0);
  std::vector<uint8_t> buf(sz);
  if (!f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz))) {
    throw std::runtime_error("failed reading model file: " + path);
  }

  int32_t hi[20];
  float hf[2];
  std::memcpy(hi, buf.data(), sizeof(hi));
  std::memcpy(hf, buf.data() + sizeof(hi), sizeof(hf));
  if (hi[0] != RTRM_CPU_MAGIC || hi[1] != RTRM_CPU_VERSION) {
    throw std::runtime_error("invalid .rtrmbin magic or unsupported version");
  }

  Weights w;
  auto& s = w.s;
  s.n_layers = hi[2];
  s.d_model = hi[3];
  s.n_heads = hi[4];
  s.d_ff = hi[5];
  s.n_num = hi[6];
  s.n_mask = hi[7];
  s.n_edge = hi[8];
  s.n_rel = hi[9];
  s.n_plr = hi[10];
  s.n_moln = hi[11];
  s.factor_dim = hi[12];
  s.n_cat_vocab = hi[13];
  s.n_owner_vocab = hi[14];
  s.n_tod_vocab = hi[15];
  s.n_feeds = hi[16];
  s.use_prior = hi[17];
  s.prior_dim = hi[18];
  s.sigma_min = hf[0];
  s.max_factor_norm = hf[1];
  validate_spec(s);
  s.d_head = s.d_model / s.n_heads;

  Reader r{buf.data() + sizeof(hi) + sizeof(hf), buf.data() + sz};
  const size_t d = static_cast<size_t>(s.d_model);
  const size_t ff = static_cast<size_t>(s.d_ff);
  const size_t nf = checked_mul(static_cast<size_t>(s.n_num), static_cast<size_t>(s.n_plr), "nf");
  const size_t plr_dim = checked_mul(nf, 2, "plr_dim");
  const size_t enc_in = checked_add(d, static_cast<size_t>(s.n_mask) + 28, "enc_in");

  r.read_floats(w.stem_freqs, nf, "stem.freqs");
  r.read_floats(w.stem_plr_w, checked_mul(d, plr_dim, "stem.plr_proj.w"), "stem.plr_proj.w");
  r.read_floats(w.stem_plr_b, d, "stem.plr_proj.b");
  r.read_floats(w.stem_emb_cat, checked_mul(static_cast<size_t>(s.n_cat_vocab), 8, "emb_cat"), "emb_cat");
  r.read_floats(w.stem_emb_owner, checked_mul(static_cast<size_t>(s.n_owner_vocab), 16, "emb_owner"), "emb_owner");
  r.read_floats(w.stem_emb_tod, checked_mul(static_cast<size_t>(s.n_tod_vocab), 4, "emb_tod"), "emb_tod");
  r.read_floats(w.stem_mlp0_w, checked_mul(d, enc_in, "stem.mlp0.w"), "stem.mlp0.w");
  r.read_floats(w.stem_mlp0_b, d, "stem.mlp0.b");
  r.read_floats(w.stem_ln_w, d, "stem.ln.w");
  r.read_floats(w.stem_ln_b, d, "stem.ln.b");
  r.read_floats(w.stem_mlp3_w, checked_mul(d, d, "stem.mlp3.w"), "stem.mlp3.w");
  r.read_floats(w.stem_mlp3_b, d, "stem.mlp3.b");

  if (s.use_prior) {
    r.read_floats(w.prior0_w, checked_mul(d, static_cast<size_t>(s.prior_dim), "prior0.w"), "prior0.w");
    r.read_floats(w.prior0_b, d, "prior0.b");
    r.read_floats(w.prior_ln_w, d, "prior_ln.w");
    r.read_floats(w.prior_ln_b, d, "prior_ln.b");
  }

  w.blocks.resize(static_cast<size_t>(s.n_layers));
  for (int i = 0; i < s.n_layers; ++i) {
    auto& b = w.blocks[static_cast<size_t>(i)];
    r.read_floats(b.ta_norm_w, d, "ta_norm_w");
    r.read_floats(b.ta_norm_b, d, "ta_norm_b");
    r.read_floats(b.ta_qkv_w, checked_mul(3 * d, d, "ta_qkv_w"), "ta_qkv_w");
    r.read_floats(b.ta_o_w, checked_mul(d, d, "ta_o_w"), "ta_o_w");
    r.read_floats(b.eg_attn_vec, d, "eg_attn_vec");
    r.read_floats(b.eg_norm_w, d, "eg_norm_w");
    r.read_floats(b.eg_norm_b, d, "eg_norm_b");
    r.read_floats(b.eg_q_w, checked_mul(d, d, "eg_q_w"), "eg_q_w");
    r.read_floats(b.eg_k_w, checked_mul(d, d, "eg_k_w"), "eg_k_w");
    r.read_floats(b.eg_v_w, checked_mul(d, d, "eg_v_w"), "eg_v_w");
    r.read_floats(b.eg_e_w, checked_mul(d, static_cast<size_t>(s.n_edge), "eg_e_w"), "eg_e_w");
    r.read_floats(b.eg_e_b, d, "eg_e_b");
    r.read_floats(b.eg_rel_emb, checked_mul(static_cast<size_t>(s.n_rel), d, "eg_rel_emb"), "eg_rel_emb");
    r.read_floats(b.eg_o_w, checked_mul(d, d, "eg_o_w"), "eg_o_w");
    r.read_floats(b.ffn_norm_w, d, "ffn_norm_w");
    r.read_floats(b.ffn_norm_b, d, "ffn_norm_b");
    r.read_floats(b.ffn_gate_w, checked_mul(ff, d, "ffn_gate_w"), "ffn_gate_w");
    r.read_floats(b.ffn_up_w, checked_mul(ff, d, "ffn_up_w"), "ffn_up_w");
    r.read_floats(b.ffn_down_w, checked_mul(d, ff, "ffn_down_w"), "ffn_down_w");

    // Pre-transpose e_proj [d, n_edge] -> [n_edge, d] for contiguous inline L1 FMAs.
    b.eg_e_w_T.resize(static_cast<size_t>(s.n_edge) * d);
    for (size_t j = 0; j < d; ++j)
      for (int k = 0; k < s.n_edge; ++k)
        b.eg_e_w_T[static_cast<size_t>(k) * d + j] = b.eg_e_w[j * static_cast<size_t>(s.n_edge) + k];

    // Pre-fuse rel_emb + eg_e_b.
    b.eg_rel_plus_eb.resize(static_cast<size_t>(s.n_rel) * d);
    for (int rt = 0; rt < s.n_rel; ++rt)
      for (size_t j = 0; j < d; ++j)
        b.eg_rel_plus_eb[static_cast<size_t>(rt) * d + j] = b.eg_rel_emb[static_cast<size_t>(rt) * d + j] + b.eg_e_b[j];

    // Pre-pack QKV [3*d, d] and gate+up [2*ff, d].
    b.eg_qkv_w.resize(3 * d * d);
    std::memcpy(b.eg_qkv_w.data(), b.eg_q_w.data(), d * d * sizeof(float));
    std::memcpy(b.eg_qkv_w.data() + d * d, b.eg_k_w.data(), d * d * sizeof(float));
    std::memcpy(b.eg_qkv_w.data() + 2 * d * d, b.eg_v_w.data(), d * d * sizeof(float));
    b.ffn_gu_w.resize(2 * ff * d);
    std::memcpy(b.ffn_gu_w.data(), b.ffn_gate_w.data(), ff * d * sizeof(float));
    std::memcpy(b.ffn_gu_w.data() + ff * d, b.ffn_up_w.data(), ff * d * sizeof(float));
  }

  r.read_floats(w.norm_out_w, d, "norm_out_w");
  r.read_floats(w.norm_out_b, d, "norm_out_b");
  r.read_floats(w.film_emb, checked_mul(static_cast<size_t>(s.n_feeds), 8, "film_emb"), "film_emb");
  r.read_floats(w.film0_w, 16 * 9, "film0_w");
  r.read_floats(w.film0_b, 16, "film0_b");
  r.read_floats(w.film2_w, checked_mul(2 * d, 16, "film2_w"), "film2_w");
  r.read_floats(w.film2_b, 2 * d, "film2_b");
  r.read_floats(w.delay_w, checked_mul(d, d, "delay_w"), "delay_w");
  r.read_floats(w.delay_b, d, "delay_b");
  const size_t moln_out = 1 + 3 * static_cast<size_t>(s.n_moln);
  r.read_floats(w.moln_w, checked_mul(moln_out, d, "moln_w"), "moln_w");
  r.read_floats(w.moln_b, moln_out, "moln_b");
  r.read_floats(w.can_intr_w, d, "can_intr_w");
  r.read_floats(w.can_intr_b, 1, "can_intr_b");
  r.read_floats(w.can_feed_w, d, "can_feed_w");
  r.read_floats(w.can_feed_b, 1, "can_feed_b");
  r.read_floats(w.can_gate_w, d, "can_gate_w");
  r.read_floats(w.can_gate_b, 1, "can_gate_b");
  r.read_floats(w.fac0_w, checked_mul(d, d, "fac0_w"), "fac0_w");
  r.read_floats(w.fac0_b, d, "fac0_b");
  r.read_floats(w.fac2_w, checked_mul(static_cast<size_t>(s.factor_dim), d, "fac2_w"), "fac2_w");
  r.read_floats(w.fac2_b, static_cast<size_t>(s.factor_dim), "fac2_b");
  std::vector<float> nuv;
  r.read_floats(nuv, 1, "raw_nu");
  if (!std::isfinite(nuv[0])) {
    throw std::runtime_error("invalid non-finite raw_nu in .rtrmbin");
  }
  w.raw_nu = nuv[0];
  return w;
}

struct ThreadSlab {
  std::vector<float> ang, sv, cv, plr, h_num, enc_in, h_tmp, h_n, prior_h;
  std::vector<float> q_rot, k_rot, scores, gu, ff_out, dz, mr, fz, fr;
  std::vector<float> logits, weights;
  void ensure(const rtrm_spec_c_t& s) {
    if (!plr.empty()) return;
    const size_t d = static_cast<size_t>(s.d_model);
    const size_t ff = static_cast<size_t>(s.d_ff);
    const size_t nf = static_cast<size_t>(s.n_num) * static_cast<size_t>(s.n_plr);
    const size_t plr_dim = nf * 2;
    const size_t enc_d = d + static_cast<size_t>(s.n_mask) + 28;
    const size_t tile = static_cast<size_t>(KTILE);
    ang.resize(nf);
    sv.resize(nf);
    cv.resize(nf);
    plr.resize(tile * plr_dim);
    h_num.resize(tile * d);
    enc_in.resize(tile * enc_d);
    h_tmp.resize(tile * d);
    h_n.resize(tile * d);
    prior_h.resize(tile * d);
    gu.resize(tile * 2 * ff);
    ff_out.resize(tile * d);
    dz.resize(tile * d);
    mr.resize(tile * (1 + 3 * static_cast<size_t>(s.n_moln)));
    fz.resize(tile * d);
    fr.resize(tile * static_cast<size_t>(s.factor_dim));
  }
};

struct Workspace {
  std::vector<float> h, h_n, eg_qkv, eg_msg, eg_out;
#if RTRM_HAS_FP16_NEON
  std::vector<__fp16> eg_qkv_f16;
#endif
  std::vector<float> seq, qkv, ta_out, ta_proj;
  std::vector<float> rope_cos, rope_sin;
  std::vector<int32_t> row_ptr, cursor, csr_src, csr_type;
  std::vector<float> csr_attr;
  std::vector<uint8_t> trip_seen;
  std::vector<ThreadSlab> slabs;
  int plr_cached_n = -1;
  int plr_cached_nt = -1;

  void ensure(const rtrm_spec_c_t& s, int N, int T, int S, int E, int n_threads, bool want_fp16) {
    const size_t d = static_cast<size_t>(s.d_model);
    const size_t dh = static_cast<size_t>(s.d_head);
    const size_t nd = checked_mul(static_cast<size_t>(N), d, "N*d");
    if (h.size() < nd) {
      h.resize(nd);
      h_n.resize(nd);
      eg_qkv.resize(checked_mul(nd, 3, "N*3*d"));
      eg_msg.resize(nd);
      eg_out.resize(nd);
    }
#if RTRM_HAS_FP16_NEON
    if (want_fp16 && eg_qkv_f16.size() < nd * 3) {
      eg_qkv_f16.resize(nd * 3);
    }
#else
    (void)want_fp16;
#endif
    const size_t tsd = checked_mul(checked_mul(static_cast<size_t>(T), static_cast<size_t>(S), "T*S"), d, "T*S*d");
    if (tsd > 0 && seq.size() < tsd) {
      seq.resize(tsd);
      qkv.resize(checked_mul(tsd, 3, "T*S*3*d"));
      ta_out.resize(tsd);
      ta_proj.resize(tsd);
    }
    const size_t np1 = static_cast<size_t>(N) + 1;
    if (row_ptr.size() < np1) {
      row_ptr.resize(np1);
      cursor.resize(np1);
    }
    const size_t ee = static_cast<size_t>(E);
    const size_t e_attr = checked_mul(ee, static_cast<size_t>(s.n_edge), "E*n_edge");
    if (csr_src.size() < ee) {
      csr_src.resize(ee);
      csr_type.resize(ee);
      csr_attr.resize(e_attr);
    }
    if (trip_seen.size() < static_cast<size_t>(N)) {
      trip_seen.resize(static_cast<size_t>(N));
    }
    const size_t half = dh / 2;
    const size_t rope_sz = checked_mul(static_cast<size_t>(S), half, "S*half");
    if (T > 0 && S > 0 && rope_cos.size() != rope_sz) {
      rope_cos.resize(rope_sz);
      rope_sin.resize(rope_sz);
      for (int pos = 0; pos < S; ++pos) {
        for (size_t k = 0; k < half; ++k) {
          float ang = static_cast<float>(pos) * std::pow(10000.0f, -static_cast<float>(k) / static_cast<float>(half));
          rope_cos[static_cast<size_t>(pos) * half + k] = std::cos(ang);
          rope_sin[static_cast<size_t>(pos) * half + k] = std::sin(ang);
        }
      }
    }
    if (static_cast<int>(slabs.size()) < n_threads) slabs.resize(n_threads);
    for (int t = 0; t < n_threads; ++t) slabs[t].ensure(s);
  }
};

}  // namespace

struct rtrm_handle {
  Weights weights;
  ThreadPool pool;
  Workspace ws;
  explicit rtrm_handle(Weights w, int n_threads) : weights(std::move(w)), pool(n_threads) {}
};

extern "C" {

rtrm_handle_t* rtrm_load(const char* model_path, int32_t n_threads) {
  if (model_path == nullptr || model_path[0] == '\0') {
    set_error("model_path is empty");
    return nullptr;
  }
  try {
    Weights w = load_weights(model_path);
    int nt = n_threads < 1 ? 1 : std::min(n_threads, 64);
    return new rtrm_handle(std::move(w), nt);
  } catch (const std::exception& e) {
    set_error(e.what());
    return nullptr;
  }
}

void rtrm_free(rtrm_handle_t* handle) { delete handle; }

int32_t rtrm_get_spec(const rtrm_handle_t* handle, rtrm_spec_c_t* out_spec) {
  if (handle == nullptr || out_spec == nullptr) {
    set_error("null handle or out_spec");
    return -1;
  }
  *out_spec = handle->weights.s;
  return 0;
}

const char* rtrm_last_error(void) { return g_last_error.c_str(); }

int32_t rtrm_forward(rtrm_handle_t* handle, const rtrm_inputs_c_t* in, rtrm_outputs_c_t* out) {
  if (handle == nullptr || in == nullptr || out == nullptr) {
    set_error("null handle, inputs, or outputs");
    return -1;
  }
  try {
    const auto& w = handle->weights;
    const auto& s = w.s;
    const int N = in->n_nodes;
    const int T = in->n_trips;
    const int S = in->trip_len;
    const int E = in->n_edges;
    if (N < 0 || T < 0 || S < 0 || E < 0) {
      set_error("negative graph dimensions");
      return -2;
    }
    if (out->nu == nullptr) {
      set_error("outputs->nu is null");
      return -3;
    }
    if (N == 0) {
      out->nu[0] = kNuMin + (kNuMax - kNuMin) * fast_sigmoid(w.raw_nu);
      return 0;
    }
    if (!in->x_num || !in->x_mask || !in->x_cat || !in->feed_id || !in->floor_bias) {
      set_error("missing required node input pointer");
      return -3;
    }
    if (s.use_prior && !in->prior_vec) {
      set_error("model requires prior_vec when use_prior == 1");
      return -3;
    }
    if (T > 0 && S > 0 && (!in->trip_node_idx || !in->trip_valid)) {
      set_error("missing trip_node_idx or trip_valid");
      return -3;
    }
    if (E > 0 && (!in->edge_src || !in->edge_dst || !in->edge_type || !in->edge_attr)) {
      set_error("missing edge input pointer");
      return -3;
    }
    if (!out->w0 || !out->w_mix || !out->mu || !out->sigma || !out->p_cancel || !out->factors) {
      set_error("missing required output pointer");
      return -3;
    }

    const int d = s.d_model;
    const int ff = s.d_ff;
    const int hh = s.n_heads;
    const int dh = s.d_head;
    const int nf = s.n_num * s.n_plr;
    const int plr_dim = nf * 2;
    const int enc_d = d + s.n_mask + 28;
    const int n_ef = s.n_edge;
    const int half = dh / 2;
    const bool use_fp16 = (in->fp16_ecsr != 0) && (RTRM_HAS_FP16_NEON != 0);
    auto& ws = handle->ws;
    auto& pool = handle->pool;
    // Only honor skip_plr_trig when every slab was previously populated for the exact same (N, n_threads).
    const bool skip_plr_trig = (in->skip_plr_trig != 0) && (N <= KTILE) &&
                               (ws.plr_cached_n == N) && (ws.plr_cached_nt == pool.size());
    ws.ensure(s, N, T, S, E, pool.size(), use_fp16);

    // Validate trip indices and detect whether trips are node-disjoint (safe for parallel write).
    bool trip_disjoint = true;
    if (T > 0 && S > 0) {
      std::memset(ws.trip_seen.data(), 0, static_cast<size_t>(N));
      const size_t total_ts = static_cast<size_t>(T) * static_cast<size_t>(S);
      for (size_t idx = 0; idx < total_ts; ++idx) {
        int64_t ni = in->trip_node_idx[idx];
        if (ni < 0 || ni >= N) {
          set_error("trip_node_idx out of bounds [0, N)");
          return -4;
        }
        if (in->trip_valid[idx] > 0.0f) {
          if (ws.trip_seen[static_cast<size_t>(ni)]) {
            trip_disjoint = false;
          } else {
            ws.trip_seen[static_cast<size_t>(ni)] = 1;
          }
        }
      }
    }

    // Build CSR sorted by destination (with bounds check on edge endpoints).
    std::memset(ws.row_ptr.data(), 0, (static_cast<size_t>(N) + 1) * sizeof(int32_t));
    for (int i = 0; i < E; ++i) {
      int64_t src = in->edge_src[i];
      int64_t dst = in->edge_dst[i];
      if (src < 0 || src >= N || dst < 0 || dst >= N) {
        set_error("edge_src/edge_dst out of bounds [0, N)");
        return -5;
      }
      ws.row_ptr[static_cast<size_t>(dst) + 1]++;
    }
    for (int i = 0; i < N; ++i) ws.row_ptr[static_cast<size_t>(i) + 1] += ws.row_ptr[static_cast<size_t>(i)];
    std::memcpy(ws.cursor.data(), ws.row_ptr.data(), (static_cast<size_t>(N) + 1) * sizeof(int32_t));
    for (int i = 0; i < E; ++i) {
      int32_t pos = ws.cursor[static_cast<size_t>(in->edge_dst[i])]++;
      ws.csr_src[static_cast<size_t>(pos)] = static_cast<int32_t>(in->edge_src[i]);
      ws.csr_type[static_cast<size_t>(pos)] = static_cast<int32_t>(std::clamp<int64_t>(in->edge_type[i], 0, s.n_rel - 1));
      std::memcpy(&ws.csr_attr[static_cast<size_t>(pos) * n_ef],
                  &in->edge_attr[static_cast<size_t>(i) * n_ef],
                  static_cast<size_t>(n_ef) * sizeof(float));
    }

    // 1. Tiled fused PLR stem + optional GBDT prior injection.
    pool.parallel_for(N, [&](int tid, int lo, int hi) {
      auto& sl = ws.slabs[tid];
      for (int base = lo; base < hi; base += KTILE) {
        int m = std::min(KTILE, hi - base);
        if (!skip_plr_trig) {
          for (int r = 0; r < m; ++r) {
            int i = base + r;
            const float* xr = in->x_num + static_cast<size_t>(i) * s.n_num;
            float* pr = sl.plr.data() + static_cast<size_t>(r) * plr_dim;
            int idx = 0;
            for (int j = 0; j < s.n_num; ++j) {
              float xv = std::clamp(xr[j], -10.0f, 10.0f) * kTwoPi;
              const float* fr = w.stem_freqs.data() + j * s.n_plr;
              for (int k = 0; k < s.n_plr; ++k) sl.ang[idx++] = xv * fr[k];
            }
            vec_sincos(sl.sv.data(), sl.cv.data(), sl.ang.data(), nf);
            for (int j = 0; j < s.n_num; ++j) {
              std::memcpy(pr + j * (2 * s.n_plr), sl.sv.data() + j * s.n_plr, static_cast<size_t>(s.n_plr) * sizeof(float));
              std::memcpy(pr + j * (2 * s.n_plr) + s.n_plr, sl.cv.data() + j * s.n_plr, static_cast<size_t>(s.n_plr) * sizeof(float));
            }
          }
        }
        linear_nt(sl.plr.data(), w.stem_plr_w.data(), sl.h_num.data(), m, d, plr_dim, w.stem_plr_b.data());
        for (int r = 0; r < m; ++r) {
          int i = base + r;
          const float* hr = sl.h_num.data() + static_cast<size_t>(r) * d;
          float* er = sl.enc_in.data() + static_cast<size_t>(r) * enc_d;
          vec_silu_copy(er, hr, d);
          if (s.n_mask > 0) {
            std::memcpy(er + d, in->x_mask + static_cast<size_t>(i) * s.n_mask, static_cast<size_t>(s.n_mask) * sizeof(float));
          }
          int c0 = static_cast<int>(std::clamp<int64_t>(in->x_cat[static_cast<size_t>(i) * 3 + 0], 0, s.n_cat_vocab - 1));
          int c1 = static_cast<int>(std::clamp<int64_t>(in->x_cat[static_cast<size_t>(i) * 3 + 1], 0, s.n_owner_vocab - 1));
          int c2 = static_cast<int>(std::clamp<int64_t>(in->x_cat[static_cast<size_t>(i) * 3 + 2], 0, s.n_tod_vocab - 1));
          std::memcpy(er + d + s.n_mask, w.stem_emb_cat.data() + c0 * 8, 8 * sizeof(float));
          std::memcpy(er + d + s.n_mask + 8, w.stem_emb_owner.data() + c1 * 16, 16 * sizeof(float));
          std::memcpy(er + d + s.n_mask + 24, w.stem_emb_tod.data() + c2 * 4, 4 * sizeof(float));
        }
        linear_nt(sl.enc_in.data(), w.stem_mlp0_w.data(), sl.h_tmp.data(), m, d, enc_d, w.stem_mlp0_b.data());
        layer_norm_range(sl.h_tmp.data(), w.stem_ln_w.data(), w.stem_ln_b.data(), sl.h_n.data(), m, d);
        vec_silu_inplace(sl.h_n.data(), static_cast<size_t>(m) * static_cast<size_t>(d));
        float* hdst = ws.h.data() + static_cast<size_t>(base) * d;
        linear_nt(sl.h_n.data(), w.stem_mlp3_w.data(), hdst, m, d, d, w.stem_mlp3_b.data());
        if (s.use_prior) {
          linear_nt(in->prior_vec + static_cast<size_t>(base) * s.prior_dim, w.prior0_w.data(),
                    sl.h_tmp.data(), m, d, s.prior_dim, w.prior0_b.data());
          layer_norm_range(sl.h_tmp.data(), w.prior_ln_w.data(), w.prior_ln_b.data(), sl.prior_h.data(), m, d);
          vec_add_silu_inplace(hdst, sl.prior_h.data(), static_cast<size_t>(m) * static_cast<size_t>(d));
        }
      }
    });
    if (!skip_plr_trig) {
      ws.plr_cached_n = (N <= KTILE) ? N : -1;
      ws.plr_cached_nt = pool.size();
    }

    const float ta_scale = 1.0f / std::sqrt(static_cast<float>(dh));
#if RTRM_HAS_NEON
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_slope = vdupq_n_f32(0.2f);
#endif

    // 2. DF-ST-GSN blocks.
    for (int L = 0; L < s.n_layers; ++L) {
      const auto& b = w.blocks[static_cast<size_t>(L)];

      // 2a. AxialTripTransformer.
      if (T > 0 && S > 0) {
        pool.parallel_for(N, [&](int, int lo, int hi) {
          layer_norm_range(ws.h.data() + static_cast<size_t>(lo) * d, b.ta_norm_w.data(), b.ta_norm_b.data(),
                           ws.h_n.data() + static_cast<size_t>(lo) * d, hi - lo, d);
        });
        pool.parallel_for(T, [&](int tid, int lo, int hi) {
          auto& sl = ws.slabs[tid];
          if (static_cast<int>(sl.q_rot.size()) < S * dh) {
            sl.q_rot.resize(static_cast<size_t>(S) * dh);
            sl.k_rot.resize(static_cast<size_t>(S) * dh);
            sl.scores.resize(static_cast<size_t>(S));
          }
          for (int t = lo; t < hi; ++t) {
            for (int pos = 0; pos < S; ++pos) {
              int64_t ni = in->trip_node_idx[static_cast<size_t>(t) * S + pos];
              std::memcpy(&ws.seq[(static_cast<size_t>(t) * S + pos) * d],
                          &ws.h_n[static_cast<size_t>(ni) * d], static_cast<size_t>(d) * sizeof(float));
            }
          }
          int m_rows = (hi - lo) * S;
          linear_nt(ws.seq.data() + static_cast<size_t>(lo) * S * d, b.ta_qkv_w.data(),
                    ws.qkv.data() + static_cast<size_t>(lo) * S * 3 * d, m_rows, 3 * d, d, nullptr);
          for (int t = lo; t < hi; ++t) {
            const float* bqkv = ws.qkv.data() + static_cast<size_t>(t) * S * 3 * d;
            const float* tval = in->trip_valid + static_cast<size_t>(t) * S;
            float* bout = ws.ta_out.data() + static_cast<size_t>(t) * S * d;
            for (int h_i = 0; h_i < hh; ++h_i) {
              for (int p = 0; p < S; ++p) {
                const float* qsrc = bqkv + p * 3 * d + h_i * dh;
                const float* ksrc = qsrc + d;
                const float* rc = ws.rope_cos.data() + p * half;
                const float* rs = ws.rope_sin.data() + p * half;
                float* qr = sl.q_rot.data() + p * dh;
                float* kr = sl.k_rot.data() + p * dh;
                int j = 0;
#if RTRM_HAS_NEON
                for (; j + 4 <= half; j += 4) {
                  float32x4_t q1 = vld1q_f32(qsrc + j), q2 = vld1q_f32(qsrc + half + j);
                  float32x4_t k1 = vld1q_f32(ksrc + j), k2 = vld1q_f32(ksrc + half + j);
                  float32x4_t cc = vld1q_f32(rc + j), ss = vld1q_f32(rs + j);
                  vst1q_f32(qr + j, vmlsq_f32(vmulq_f32(q1, cc), q2, ss));
                  vst1q_f32(qr + half + j, vmlaq_f32(vmulq_f32(q1, ss), q2, cc));
                  vst1q_f32(kr + j, vmlsq_f32(vmulq_f32(k1, cc), k2, ss));
                  vst1q_f32(kr + half + j, vmlaq_f32(vmulq_f32(k1, ss), k2, cc));
                }
#endif
                for (; j < half; ++j) {
                  qr[j] = qsrc[j] * rc[j] - qsrc[half + j] * rs[j];
                  qr[half + j] = qsrc[j] * rs[j] + qsrc[half + j] * rc[j];
                  kr[j] = ksrc[j] * rc[j] - ksrc[half + j] * rs[j];
                  kr[half + j] = ksrc[j] * rs[j] + ksrc[half + j] * rc[j];
                }
              }
              for (int pi = 0; pi < S; ++pi) {
                const float* qi = sl.q_rot.data() + pi * dh;
                float mx = -1e30f;
                for (int pj = 0; pj < S; ++pj) {
                  const float* kj = sl.k_rot.data() + pj * dh;
                  float dot = 0.0f;
                  int j = 0;
#if RTRM_HAS_NEON
                  float32x4_t acc = vdupq_n_f32(0.0f);
                  for (; j + 4 <= dh; j += 4) acc = vmlaq_f32(acc, vld1q_f32(qi + j), vld1q_f32(kj + j));
                  dot = vaddvq_f32(acc);
#endif
                  for (; j < dh; ++j) dot += qi[j] * kj[j];
                  float sc = dot * ta_scale + (1.0f - tval[pj]) * (-1e4f);
                  sl.scores[pj] = sc;
                  if (sc > mx) mx = sc;
                }
                float denom = 0.0f;
                int pj = 0;
#if RTRM_HAS_NEON
                float32x4_t vmx = vdupq_n_f32(mx), vd = vdupq_n_f32(0.0f);
                for (; pj + 4 <= S; pj += 4) {
                  float32x4_t ev = vfast_expf(vsubq_f32(vld1q_f32(sl.scores.data() + pj), vmx));
                  vst1q_f32(sl.scores.data() + pj, ev);
                  vd = vaddq_f32(vd, ev);
                }
                denom = vaddvq_f32(vd);
#endif
                for (; pj < S; ++pj) {
                  float ev = fast_expf(sl.scores[pj] - mx);
                  sl.scores[pj] = ev;
                  denom += ev;
                }
                const float inv_d = 1.0f / denom;
                float* dst_o = bout + pi * d + h_i * dh;
                std::memset(dst_o, 0, static_cast<size_t>(dh) * sizeof(float));
                for (int k = 0; k < S; ++k) {
                  const float wt = sl.scores[k] * inv_d;
                  const float* vj = bqkv + k * 3 * d + 2 * d + h_i * dh;
                  int j = 0;
#if RTRM_HAS_NEON
                  float32x4_t vw = vdupq_n_f32(wt);
                  for (; j + 4 <= dh; j += 4)
                    vst1q_f32(dst_o + j, vmlaq_f32(vld1q_f32(dst_o + j), vw, vld1q_f32(vj + j)));
#endif
                  for (; j < dh; ++j) dst_o[j] += wt * vj[j];
                }
              }
            }
          }
          linear_nt(ws.ta_out.data() + static_cast<size_t>(lo) * S * d, b.ta_o_w.data(),
                    ws.ta_proj.data() + static_cast<size_t>(lo) * S * d, m_rows, d, d, nullptr);
          if (trip_disjoint) {
            for (int t = lo; t < hi; ++t) {
              for (int p = 0; p < S; ++p) {
                if (in->trip_valid[static_cast<size_t>(t) * S + p] > 0.0f) {
                  float tv = in->trip_valid[static_cast<size_t>(t) * S + p];
                  int64_t ni = in->trip_node_idx[static_cast<size_t>(t) * S + p];
                  float* hr = ws.h.data() + static_cast<size_t>(ni) * d;
                  const float* pr = ws.ta_proj.data() + (static_cast<size_t>(t) * S + p) * d;
                  if (tv == 1.0f) {
                    vec_add_inplace(hr, pr, d);
                  } else {
                    for (int j = 0; j < d; ++j) hr[j] += tv * pr[j];
                  }
                }
              }
            }
          }
        });
        if (!trip_disjoint) {
          // Deterministic race-free fallback when nodes appear in multiple trips.
          for (int t = 0; t < T; ++t) {
            for (int p = 0; p < S; ++p) {
              float tv = in->trip_valid[static_cast<size_t>(t) * S + p];
              if (!(tv > 0.0f)) continue;
              int64_t ni = in->trip_node_idx[static_cast<size_t>(t) * S + p];
              float* hr = ws.h.data() + static_cast<size_t>(ni) * d;
              const float* pr = ws.ta_proj.data() + (static_cast<size_t>(t) * S + p) * d;
              for (int j = 0; j < d; ++j) hr[j] += tv * pr[j];
            }
          }
        }
      }

      // 2b. Lock-free dst-sorted CSR FactorizedEdgeGATv2 (ZERO [E, d] DRAM allocation).
      if (E > 0) {
        pool.parallel_for(N, [&](int, int lo, int hi) {
          int m = hi - lo;
          layer_norm_range(ws.h.data() + static_cast<size_t>(lo) * d, b.eg_norm_w.data(), b.eg_norm_b.data(),
                           ws.h_n.data() + static_cast<size_t>(lo) * d, m, d);
          float* dst_qkv = ws.eg_qkv.data() + static_cast<size_t>(lo) * 3 * d;
          linear_nt(ws.h_n.data() + static_cast<size_t>(lo) * d, b.eg_qkv_w.data(), dst_qkv, m, 3 * d, d, nullptr);
#if RTRM_HAS_FP16_NEON
          if (use_fp16) {
            __fp16* d16 = ws.eg_qkv_f16.data() + static_cast<size_t>(lo) * 3 * d;
            size_t total = static_cast<size_t>(m) * 3 * static_cast<size_t>(d);
            size_t i = 0;
            for (; i + 4 <= total; i += 4) vst1_f16(d16 + i, vcvt_f16_f32(vld1q_f32(dst_qkv + i)));
            for (; i < total; ++i) d16[i] = static_cast<__fp16>(dst_qkv[i]);
          }
#endif
        });

        pool.parallel_for(N, [&](int tid, int lo, int hi) {
          auto& sl = ws.slabs[tid];
          for (int dst = lo; dst < hi; ++dst) {
            int e0 = ws.row_ptr[dst], e1 = ws.row_ptr[dst + 1];
            float* msg_dst = ws.eg_msg.data() + static_cast<size_t>(dst) * d;
            std::memset(msg_dst, 0, static_cast<size_t>(d) * sizeof(float));
            int deg = e1 - e0;
            if (deg <= 0) continue;
            if (static_cast<int>(sl.logits.size()) < deg * hh) {
              sl.logits.resize(static_cast<size_t>(deg) * hh);
              sl.weights.resize(static_cast<size_t>(deg) * hh);
            }
            float mx[kMaxHeads];
            for (int h_i = 0; h_i < hh; ++h_i) mx[h_i] = -1e9f;

#if RTRM_HAS_FP16_NEON
            if (use_fp16) {
              const __fp16* qd16 = ws.eg_qkv_f16.data() + static_cast<size_t>(dst) * 3 * d;
              for (int p = 0; p < deg; ++p) {
                int ei = e0 + p;
                int src = ws.csr_src[ei];
                if (p + 1 < deg) {
                  __builtin_prefetch(ws.eg_qkv_f16.data() + static_cast<size_t>(ws.csr_src[ei + 1]) * 3 * d + d);
                }
                int rel = ws.csr_type[ei];
                const __fp16* ks16 = ws.eg_qkv_f16.data() + static_cast<size_t>(src) * 3 * d + d;
                const float* re = b.eg_rel_plus_eb.data() + static_cast<size_t>(rel) * d;
                const float* ea = ws.csr_attr.data() + static_cast<size_t>(ei) * n_ef;
                for (int h_i = 0; h_i < hh; ++h_i) {
                  int off = h_i * dh;
                  const float* av = b.eg_attn_vec.data() + off;
                  float lgt = 0.0f;
                  int j = 0;
                  float32x4_t acc = vdupq_n_f32(0.0f);
                  for (; j + 4 <= dh; j += 4) {
                    float32x4_t ee = vld1q_f32(re + off + j);
                    for (int k = 0; k < n_ef; ++k) {
                      ee = vmlaq_f32(ee, vdupq_n_f32(ea[k]), vld1q_f32(b.eg_e_w_T.data() + k * d + off + j));
                    }
                    float32x4_t z = vaddq_f32(
                        vaddq_f32(vcvt_f32_f16(vld1_f16(qd16 + off + j)),
                                  vcvt_f32_f16(vld1_f16(ks16 + off + j))),
                        ee);
                    float32x4_t lz = vbslq_f32(vcgtq_f32(z, v_zero), z, vmulq_f32(z, v_slope));
                    acc = vmlaq_f32(acc, lz, vld1q_f32(av + j));
                  }
                  lgt = vaddvq_f32(acc);
                  for (; j < dh; ++j) {
                    float ee = re[off + j];
                    for (int k = 0; k < n_ef; ++k) ee += ea[k] * b.eg_e_w_T[k * d + off + j];
                    float z = static_cast<float>(qd16[off + j]) + static_cast<float>(ks16[off + j]) + ee;
                    lgt += (z > 0.0f ? z : 0.2f * z) * av[j];
                  }
                  sl.logits[p * hh + h_i] = lgt;
                  if (lgt > mx[h_i]) mx[h_i] = lgt;
                }
              }
            } else
#endif
            {
              const float* qd = ws.eg_qkv.data() + static_cast<size_t>(dst) * 3 * d;
              for (int p = 0; p < deg; ++p) {
                int ei = e0 + p;
                int src = ws.csr_src[ei];
#if defined(__GNUC__) || defined(__clang__)
                if (p + 1 < deg) {
                  __builtin_prefetch(ws.eg_qkv.data() + static_cast<size_t>(ws.csr_src[ei + 1]) * 3 * d + d);
                }
#endif
                int rel = ws.csr_type[ei];
                const float* ks = ws.eg_qkv.data() + static_cast<size_t>(src) * 3 * d + d;
                const float* re = b.eg_rel_plus_eb.data() + static_cast<size_t>(rel) * d;
                const float* ea = ws.csr_attr.data() + static_cast<size_t>(ei) * n_ef;
                for (int h_i = 0; h_i < hh; ++h_i) {
                  int off = h_i * dh;
                  const float* av = b.eg_attn_vec.data() + off;
                  float lgt = 0.0f;
                  int j = 0;
#if RTRM_HAS_NEON
                  float32x4_t acc = vdupq_n_f32(0.0f);
                  for (; j + 4 <= dh; j += 4) {
                    float32x4_t ee = vld1q_f32(re + off + j);
                    for (int k = 0; k < n_ef; ++k) {
                      ee = vmlaq_f32(ee, vdupq_n_f32(ea[k]), vld1q_f32(b.eg_e_w_T.data() + k * d + off + j));
                    }
                    float32x4_t z = vaddq_f32(vaddq_f32(vld1q_f32(qd + off + j), vld1q_f32(ks + off + j)), ee);
                    float32x4_t lz = vbslq_f32(vcgtq_f32(z, v_zero), z, vmulq_f32(z, v_slope));
                    acc = vmlaq_f32(acc, lz, vld1q_f32(av + j));
                  }
                  lgt = vaddvq_f32(acc);
#endif
                  for (; j < dh; ++j) {
                    float ee = re[off + j];
                    for (int k = 0; k < n_ef; ++k) ee += ea[k] * b.eg_e_w_T[k * d + off + j];
                    float z = qd[off + j] + ks[off + j] + ee;
                    lgt += (z > 0.0f ? z : 0.2f * z) * av[j];
                  }
                  sl.logits[p * hh + h_i] = lgt;
                  if (lgt > mx[h_i]) mx[h_i] = lgt;
                }
              }
            }

            float inv_den[kMaxHeads];
            for (int h_i = 0; h_i < hh; ++h_i) inv_den[h_i] = 0.0f;
            for (int p = 0; p < deg; ++p) {
              for (int h_i = 0; h_i < hh; ++h_i) {
                float ew = fast_expf(std::clamp(sl.logits[p * hh + h_i] - mx[h_i], -30.0f, 20.0f));
                sl.weights[p * hh + h_i] = ew;
                inv_den[h_i] += ew;
              }
            }
            for (int h_i = 0; h_i < hh; ++h_i) inv_den[h_i] = 1.0f / (inv_den[h_i] + 1e-6f);

#if RTRM_HAS_FP16_NEON
            if (use_fp16) {
              for (int p = 0; p < deg; ++p) {
                int src = ws.csr_src[e0 + p];
                const __fp16* vs16 = ws.eg_qkv_f16.data() + static_cast<size_t>(src) * 3 * d + 2 * d;
                for (int h_i = 0; h_i < hh; ++h_i) {
                  float alpha = sl.weights[p * hh + h_i] * inv_den[h_i];
                  int off = h_i * dh;
                  int j = 0;
                  float32x4_t va = vdupq_n_f32(alpha);
                  for (; j + 4 <= dh; j += 4) {
                    vst1q_f32(msg_dst + off + j,
                              vmlaq_f32(vld1q_f32(msg_dst + off + j), va, vcvt_f32_f16(vld1_f16(vs16 + off + j))));
                  }
                  for (; j < dh; ++j) msg_dst[off + j] += alpha * static_cast<float>(vs16[off + j]);
                }
              }
            } else
#endif
            {
              for (int p = 0; p < deg; ++p) {
                int src = ws.csr_src[e0 + p];
                const float* vs = ws.eg_qkv.data() + static_cast<size_t>(src) * 3 * d + 2 * d;
                for (int h_i = 0; h_i < hh; ++h_i) {
                  float alpha = sl.weights[p * hh + h_i] * inv_den[h_i];
                  int off = h_i * dh;
                  int j = 0;
#if RTRM_HAS_NEON
                  float32x4_t va = vdupq_n_f32(alpha);
                  for (; j + 4 <= dh; j += 4) {
                    vst1q_f32(msg_dst + off + j, vmlaq_f32(vld1q_f32(msg_dst + off + j), va, vld1q_f32(vs + off + j)));
                  }
#endif
                  for (; j < dh; ++j) msg_dst[off + j] += alpha * vs[off + j];
                }
              }
            }
          }
        });

        pool.parallel_for(N, [&](int, int lo, int hi) {
          int m = hi - lo;
          linear_nt(ws.eg_msg.data() + static_cast<size_t>(lo) * d, b.eg_o_w.data(),
                    ws.eg_out.data() + static_cast<size_t>(lo) * d, m, d, d, nullptr);
          vec_add_inplace(ws.h.data() + static_cast<size_t>(lo) * d,
                          ws.eg_out.data() + static_cast<size_t>(lo) * d,
                          static_cast<size_t>(m) * static_cast<size_t>(d));
        });
      }

      // 2c. Tiled SwiGLUFFN.
      pool.parallel_for(N, [&](int tid, int lo, int hi) {
        auto& sl = ws.slabs[tid];
        for (int base = lo; base < hi; base += KTILE) {
          int m = std::min(KTILE, hi - base);
          float* hdst = ws.h.data() + static_cast<size_t>(base) * d;
          layer_norm_range(hdst, b.ffn_norm_w.data(), b.ffn_norm_b.data(), sl.h_n.data(), m, d);
          linear_nt(sl.h_n.data(), b.ffn_gu_w.data(), sl.gu.data(), m, 2 * ff, d, nullptr);
          for (int r = 0; r < m; ++r) {
            float* gp = sl.gu.data() + static_cast<size_t>(r) * 2 * ff;
            vec_swiglu_inplace(gp, gp + ff, ff);
          }
          cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, d, ff, 1.0f,
                      sl.gu.data(), 2 * ff, b.ffn_down_w.data(), ff, 0.0f, sl.ff_out.data(), d);
          vec_add_inplace(hdst, sl.ff_out.data(), static_cast<size_t>(m) * static_cast<size_t>(d));
        }
      });
    }

    // 3. Tiled final norm + FiLM + Heads.
    const int mm = s.n_moln;
    pool.parallel_for(N, [&](int tid, int lo, int hi) {
      auto& sl = ws.slabs[tid];
      float inp[9], hid[16];
      for (int base = lo; base < hi; base += KTILE) {
        int m = std::min(KTILE, hi - base);
        layer_norm_range(ws.h.data() + static_cast<size_t>(base) * d, w.norm_out_w.data(), w.norm_out_b.data(),
                         sl.h_n.data(), m, d);
        for (int r = 0; r < m; ++r) {
          int i = base + r;
          int fid = static_cast<int>(std::clamp<int64_t>(in->feed_id[i], 0, s.n_feeds - 1));
          std::memcpy(inp, w.film_emb.data() + fid * 8, 8 * sizeof(float));
          inp[8] = in->floor_bias[i];
          for (int o = 0; o < 16; ++o) {
            float acc = w.film0_b[o];
            for (int k = 0; k < 9; ++k) acc += w.film0_w[o * 9 + k] * inp[k];
            hid[o] = fast_silu(acc);
          }
          float* hr = sl.h_n.data() + static_cast<size_t>(r) * d;
          for (int j = 0; j < d; ++j) {
            float gam = w.film2_b[j], bet = w.film2_b[d + j];
            for (int k = 0; k < 16; ++k) {
              gam += w.film2_w[j * 16 + k] * hid[k];
              bet += w.film2_w[(d + j) * 16 + k] * hid[k];
            }
            hr[j] = (1.0f + gam) * hr[j] + bet;
          }
        }
        linear_nt(sl.h_n.data(), w.delay_w.data(), sl.dz.data(), m, d, d, w.delay_b.data());
        vec_silu_inplace(sl.dz.data(), static_cast<size_t>(m) * static_cast<size_t>(d));
        linear_nt(sl.dz.data(), w.moln_w.data(), sl.mr.data(), m, 1 + 3 * mm, d, w.moln_b.data());
        linear_nt(sl.h_n.data(), w.fac0_w.data(), sl.fz.data(), m, d, d, w.fac0_b.data());
        vec_silu_inplace(sl.fz.data(), static_cast<size_t>(m) * static_cast<size_t>(d));
        linear_nt(sl.fz.data(), w.fac2_w.data(), sl.fr.data(), m, s.factor_dim, d, w.fac2_b.data());

        for (int r = 0; r < m; ++r) {
          int i = base + r;
          const float* mr = sl.mr.data() + static_cast<size_t>(r) * (1 + 3 * mm);
          float w0 = fast_sigmoid(mr[0]);
          out->w0[i] = w0;
          float mx = -1e30f;
          for (int k = 0; k < mm; ++k) mx = std::max(mx, mr[1 + k]);
          float sum = 0.0f;
          for (int k = 0; k < mm; ++k) {
            float ev = fast_expf(mr[1 + k] - mx);
            out->w_mix[static_cast<size_t>(i) * mm + k] = ev;
            sum += ev;
          }
          for (int k = 0; k < mm; ++k) {
            out->w_mix[static_cast<size_t>(i) * mm + k] =
                (1.0f - w0) * (out->w_mix[static_cast<size_t>(i) * mm + k] / sum);
          }
          for (int k = 0; k < mm; ++k) {
            out->mu[static_cast<size_t>(i) * mm + k] = std::clamp(mr[1 + mm + k], -3.0f, 7.0f);
            float rs = mr[1 + 2 * mm + k];
            float sp = rs > 20.0f ? rs : std::log1p(fast_expf(rs));
            out->sigma[static_cast<size_t>(i) * mm + k] = std::clamp(sp + s.sigma_min, s.sigma_min, 1.5f);
          }
          const float* zr = sl.dz.data() + static_cast<size_t>(r) * d;
          float zi = w.can_intr_b[0], zf = w.can_feed_b[0], zg = w.can_gate_b[0];
          for (int j = 0; j < d; ++j) {
            zi += w.can_intr_w[j] * zr[j];
            zf += w.can_feed_w[j] * zr[j];
            zg += w.can_gate_w[j] * zr[j];
          }
          out->p_cancel[i] = fast_sigmoid(zi + fast_sigmoid(zg) * zf);
          const float* fr = sl.fr.data() + static_cast<size_t>(r) * s.factor_dim;
          float n2 = 1e-8f;
          for (int j = 0; j < s.factor_dim; ++j) n2 += fr[j] * fr[j];
          float sc = s.max_factor_norm / std::max(std::sqrt(n2), s.max_factor_norm);
          for (int j = 0; j < s.factor_dim; ++j) {
            out->factors[static_cast<size_t>(i) * s.factor_dim + j] = fr[j] * sc;
          }
        }
      }
    });
    out->nu[0] = kNuMin + (kNuMax - kNuMin) * fast_sigmoid(w.raw_nu);
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
    return -10;
  }
}

}  // extern "C"
