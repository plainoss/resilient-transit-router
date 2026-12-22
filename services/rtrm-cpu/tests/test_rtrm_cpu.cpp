#include "rtrm_cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

std::string temp_file(const char* name) {
  return (std::filesystem::temp_directory_path() / name).string();
}

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

void write_zero_model(const std::string& path, int use_prior, int n_layers, int d_model, int n_heads) {
  const int d_ff = d_model * 2;
  const int n_num = 4, n_mask = 2, n_edge = 3, n_rel = 2, n_plr = 2, n_moln = 2, factor_dim = 4;
  const int n_cat = 4, n_owner = 4, n_tod = 4, n_feeds = 4, prior_dim = 3;
  int32_t hi[20] = {RTRM_CPU_MAGIC, RTRM_CPU_VERSION, n_layers, d_model, n_heads, d_ff,
                    n_num, n_mask, n_edge, n_rel, n_plr, n_moln, factor_dim,
                    n_cat, n_owner, n_tod, n_feeds, use_prior, prior_dim, 0};
  float hf[2] = {0.02f, 0.98f};

  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char*>(hi), sizeof(hi));
  f.write(reinterpret_cast<const char*>(hf), sizeof(hf));

  auto wf = [&](size_t n, float val = 0.01f) {
    std::vector<float> v(n, val);
    f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(n * sizeof(float)));
  };
  const size_t d = d_model, ff = d_ff, nf = n_num * n_plr, plr_dim = nf * 2;
  const size_t enc_in = d + n_mask + 28;
  wf(nf, 0.1f); wf(d * plr_dim, 0.01f); wf(d, 0.0f);
  wf(n_cat * 8, 0.02f); wf(n_owner * 16, 0.02f); wf(n_tod * 4, 0.02f);
  wf(d * enc_in, 0.01f); wf(d, 0.0f); wf(d, 1.0f); wf(d, 0.0f); wf(d * d, 0.01f); wf(d, 0.0f);
  if (use_prior) { wf(d * prior_dim, 0.02f); wf(d, 0.0f); wf(d, 1.0f); wf(d, 0.0f); }
  for (int i = 0; i < n_layers; ++i) {
    wf(d, 1.0f); wf(d, 0.0f); wf(3 * d * d, 0.01f); wf(d * d, 0.01f);
    wf(d, 0.05f); wf(d, 1.0f); wf(d, 0.0f);
    wf(d * d, 0.01f); wf(d * d, 0.01f); wf(d * d, 0.01f);
    wf(d * n_edge, 0.02f); wf(d, 0.0f); wf(n_rel * d, 0.01f); wf(d * d, 0.01f);
    wf(d, 1.0f); wf(d, 0.0f); wf(ff * d, 0.01f); wf(ff * d, 0.01f); wf(d * ff, 0.01f);
  }
  wf(d, 1.0f); wf(d, 0.0f);
  wf(n_feeds * 8, 0.0f); wf(16 * 9, 0.0f); wf(16, 0.0f); wf(2 * d * 16, 0.0f); wf(2 * d, 0.0f);
  wf(d * d, 0.01f); wf(d, 0.0f); wf((1 + 3 * n_moln) * d, 0.01f); wf(1 + 3 * n_moln, 0.0f);
  wf(d, 0.01f); wf(1, 0.0f); wf(d, 0.01f); wf(1, 0.0f); wf(d, 0.01f); wf(1, 0.0f);
  wf(d * d, 0.01f); wf(d, 0.0f); wf(factor_dim * d, 0.01f); wf(factor_dim, 0.0f);
  wf(1, 0.0f);
}

void run_test_case(const char* name, int use_prior, bool overlapping_trips, int n_threads) {
  const std::string path = temp_file("test_rtrm_cpu_model.rtrmbin");
  // d_model=8, n_heads=2 -> d_head=4, half=2 (exercises scalar tails!)
  write_zero_model(path, use_prior, 2, 8, 2);
  rtrm_handle_t* h = rtrm_load(path.c_str(), n_threads);
  check(h != nullptr, "rtrm_load valid model failed");

  rtrm_spec_c_t s{};
  check(rtrm_get_spec(h, &s) == 0, "rtrm_get_spec failed");
  const int N = 12, T = overlapping_trips ? 3 : 2, S = 6, E = 16;
  std::vector<float> x_num(N * s.n_num, 0.3f), x_mask(N * s.n_mask, 1.0f);
  std::vector<int64_t> x_cat(N * 3, 1);
  std::vector<int64_t> trip_idx(T * S, 0);
  std::vector<float> trip_val(T * S, 1.0f);
  if (overlapping_trips) {
    // Deliberately put node 0 and node 1 in multiple trips to verify race-free fallback.
    for (int t = 0; t < T; ++t)
      for (int p = 0; p < S; ++p)
        trip_idx[t * S + p] = (t * 2 + p) % N;
  } else {
    for (int i = 0; i < N; ++i) trip_idx[i] = i;
  }
  std::vector<int64_t> es(E), ed(E), et(E);
  std::vector<float> ea(E * s.n_edge, 0.5f);
  for (int i = 0; i < E; ++i) { es[i] = i % N; ed[i] = (i * 3 + 1) % N; et[i] = i % s.n_rel; }
  std::vector<int64_t> fid(N, 0);
  std::vector<float> fb(N, 0.0f), prior(N * s.prior_dim, 0.25f);

  std::vector<float> w0(N), wmix(N * s.n_moln), mu(N * s.n_moln), sig(N * s.n_moln), pcan(N), fac(N * s.factor_dim);
  float nu = 0.0f;
  rtrm_inputs_c_t in{N, T, S, E, x_num.data(), x_mask.data(), x_cat.data(),
                     trip_idx.data(), trip_val.data(), es.data(), ed.data(), et.data(), ea.data(),
                     fid.data(), fb.data(), use_prior ? prior.data() : nullptr, 0, 0};
  rtrm_outputs_c_t out{w0.data(), wmix.data(), mu.data(), sig.data(), pcan.data(), fac.data(), &nu};
  check(rtrm_forward(h, &in, &out) == 0, "rtrm_forward failed");

  for (int i = 0; i < N; ++i) {
    check(std::isfinite(w0[i]) && w0[i] >= 0.0f && w0[i] <= 1.0f, "w0 finite/bounds");
    float sum_w = w0[i];
    for (int k = 0; k < s.n_moln; ++k) {
      check(std::isfinite(wmix[i * s.n_moln + k]) && wmix[i * s.n_moln + k] >= 0.0f, "w_mix finite");
      check(std::isfinite(mu[i * s.n_moln + k]) && mu[i * s.n_moln + k] >= -3.0f && mu[i * s.n_moln + k] <= 7.0f, "mu bounds");
      check(std::isfinite(sig[i * s.n_moln + k]) && sig[i * s.n_moln + k] >= s.sigma_min && sig[i * s.n_moln + k] <= 1.5f, "sigma bounds");
      sum_w += wmix[i * s.n_moln + k];
    }
    check(std::fabs(sum_w - 1.0f) < 1e-4f, "simplex sum == 1");
    check(std::isfinite(pcan[i]) && pcan[i] >= 0.0f && pcan[i] <= 1.0f, "p_cancel bounds");
    float n2 = 0.0f;
    for (int j = 0; j < s.factor_dim; ++j) n2 += fac[i * s.factor_dim + j] * fac[i * s.factor_dim + j];
    check(std::sqrt(n2) <= s.max_factor_norm + 1e-4f, "factor norm cap");
  }
  check(std::isfinite(nu) && std::fabs(nu - 16.5f) < 1e-4f, "nu == 16.5 for raw_nu=0");

  // Bounds-check rejection tests.
  es[0] = N;
  check(rtrm_forward(h, &in, &out) != 0, "must reject OOB edge_src");
  es[0] = 0;
  trip_idx[0] = -1;
  check(rtrm_forward(h, &in, &out) != 0, "must reject negative trip_node_idx");
  trip_idx[0] = 0;
  if (use_prior) {
    in.prior_vec = nullptr;
    check(rtrm_forward(h, &in, &out) != 0, "must reject NULL prior_vec when use_prior=1");
  }

  // N=0 edge case.
  rtrm_inputs_c_t in0{};
  in0.n_nodes = 0;
  check(rtrm_forward(h, &in0, &out) == 0, "N=0 should succeed");

  rtrm_free(h);
  std::remove(path.c_str());
  std::printf("PASS: %s\n", name);
}

}  // namespace

int main() {
  // Reject bad/truncated files cleanly.
  const std::string bad_path = temp_file("bad_rtrm.bin");
  {
    std::ofstream bad(bad_path, std::ios::binary);
    bad << "not a valid model";
  }
  check(rtrm_load(bad_path.c_str(), 2) == nullptr, "must reject truncated model");
  check(std::strlen(rtrm_last_error()) > 0, "rtrm_last_error must be populated");
  std::remove(bad_path.c_str());
  check(rtrm_load("", 2) == nullptr, "must reject empty path");

  run_test_case("no_prior_disjoint_t1", 0, false, 1);
  run_test_case("with_prior_disjoint_t4", 1, false, 4);
  run_test_case("with_prior_overlapping_t4", 1, true, 4);

  // Determinism check: t=1 vs t=4 on overlapping trips + prior must match bit-close.
  const std::string p = temp_file("test_rtrm_det.rtrmbin");
  write_zero_model(p, 1, 2, 16, 4);
  rtrm_handle_t* h1 = rtrm_load(p.c_str(), 1);
  rtrm_handle_t* h4 = rtrm_load(p.c_str(), 4);
  rtrm_spec_c_t s{};
  rtrm_get_spec(h1, &s);
  const int N = 200, T = 16, S = 16, E = 600;
  std::vector<float> x_num(N * s.n_num, 0.2f), x_mask(N * s.n_mask, 1.0f), tv(T * S, 1.0f),
      ea(E * s.n_edge, 0.4f), fb(N, 0.0f), pv(N * s.prior_dim, 0.1f);
  std::vector<int64_t> xc(N * 3, 1), ti(T * S, 0), es(E), ed(E), et(E), fid(N, 0);
  for (int t = 0; t < T; ++t) for (int k = 0; k < S; ++k) ti[t * S + k] = (t * 13 + k) % N;
  for (int i = 0; i < E; ++i) { es[i] = i % N; ed[i] = (i * 7 + 3) % N; et[i] = i % s.n_rel; }
  auto run = [&](rtrm_handle_t* h, std::vector<float>& mu_out) {
    std::vector<float> w0(N), wmix(N * s.n_moln), sig(N * s.n_moln), pcan(N), fac(N * s.factor_dim);
    float nu = 0.0f;
    mu_out.assign(N * s.n_moln, 0.0f);
    rtrm_inputs_c_t in{N, T, S, E, x_num.data(), x_mask.data(), xc.data(), ti.data(), tv.data(),
                       es.data(), ed.data(), et.data(), ea.data(), fid.data(), fb.data(), pv.data(), 0, 0};
    rtrm_outputs_c_t out{w0.data(), wmix.data(), mu_out.data(), sig.data(), pcan.data(), fac.data(), &nu};
    check(rtrm_forward(h, &in, &out) == 0, "det forward failed");
  };
  std::vector<float> m1, m4;
  run(h1, m1);
  run(h4, m4);
  for (size_t i = 0; i < m1.size(); ++i) {
    check(std::fabs(m1[i] - m4[i]) < 1e-6f, "t=1 vs t=4 determinism mismatch");
  }
  rtrm_free(h1);
  rtrm_free(h4);
  std::remove(p.c_str());
  std::printf("PASS: determinism_t1_vs_t4\nAll rtrm-cpu unit tests passed.\n");
  return 0;
}
