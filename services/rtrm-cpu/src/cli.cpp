#include "rtrm_cpu.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

struct SynthGraph {
  int N = 0, T = 0, S = 16, E = 0;
  std::vector<float> x_num, x_mask, trip_valid, edge_attr, floor_bias, prior_vec;
  std::vector<int64_t> x_cat, trip_node_idx, edge_src, edge_dst, edge_type, feed_id;
};

SynthGraph make_synth(const rtrm_spec_c_t& s, int N, int E, uint64_t seed = 42) {
  SynthGraph g;
  g.N = N;
  g.T = std::max(1, (N + g.S - 1) / g.S);
  g.E = E;
  auto next = [&]() -> uint64_t { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed; };
  auto urand = [&]() { return static_cast<float>(next() & 0xFFFFFF) / static_cast<float>(0x1000000); };
  auto nrand = [&]() { return (urand() + urand() + urand() - 1.5f) * 2.0f; };

  g.x_num.resize(static_cast<size_t>(N) * s.n_num);
  for (auto& v : g.x_num) v = nrand();
  g.x_mask.resize(static_cast<size_t>(N) * s.n_mask);
  for (auto& v : g.x_mask) v = urand() > 0.2f ? 1.0f : 0.0f;
  g.x_cat.resize(static_cast<size_t>(N) * 3);
  for (int i = 0; i < N; ++i) {
    g.x_cat[i * 3 + 0] = static_cast<int64_t>(next() % static_cast<uint64_t>(s.n_cat_vocab));
    g.x_cat[i * 3 + 1] = static_cast<int64_t>(next() % static_cast<uint64_t>(std::min(20, s.n_owner_vocab)));
    g.x_cat[i * 3 + 2] = static_cast<int64_t>(next() % static_cast<uint64_t>(s.n_tod_vocab));
  }
  g.trip_node_idx.assign(static_cast<size_t>(g.T) * g.S, 0);
  g.trip_valid.assign(static_cast<size_t>(g.T) * g.S, 0.0f);
  for (int t = 0; t < g.T; ++t) {
    int st = t * g.S, en = std::min(N, st + g.S);
    for (int p = 0; p < en - st; ++p) {
      g.trip_node_idx[t * g.S + p] = st + p;
      g.trip_valid[t * g.S + p] = 1.0f;
    }
  }
  g.edge_src.resize(E);
  g.edge_dst.resize(E);
  g.edge_type.resize(E);
  g.edge_attr.resize(static_cast<size_t>(E) * s.n_edge);
  int n_local = static_cast<int>(E * 0.30);
  for (int i = 0; i < E; ++i) {
    if (i < n_local && N > 1) {
      g.edge_src[i] = static_cast<int64_t>(next() % static_cast<uint64_t>(N - 1));
      g.edge_dst[i] = g.edge_src[i] + 1;
    } else {
      g.edge_src[i] = static_cast<int64_t>(next() % static_cast<uint64_t>(N));
      g.edge_dst[i] = static_cast<int64_t>(next() % static_cast<uint64_t>(N));
    }
    g.edge_type[i] = static_cast<int64_t>(next() % static_cast<uint64_t>(s.n_rel));
  }
  for (auto& v : g.edge_attr) v = nrand();
  g.feed_id.assign(N, 0);
  g.floor_bias.assign(N, 0.0f);
  if (s.use_prior) {
    g.prior_vec.resize(static_cast<size_t>(N) * s.prior_dim);
    for (auto& v : g.prior_vec) v = nrand();
  }
  return g;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "Usage: %s <model.rtrmbin> [--threads K] [--fp16-ecsr] [--runs R]\n", argv[0]);
    return 1;
  }
  int n_threads = 8;
  int fp16_ecsr = 0;
  int runs = 7;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--threads" && i + 1 < argc) n_threads = std::atoi(argv[++i]);
    else if (a == "--fp16-ecsr") fp16_ecsr = 1;
    else if (a == "--runs" && i + 1 < argc) runs = std::max(1, std::atoi(argv[++i]));
  }
  rtrm_handle_t* h = rtrm_load(argv[1], n_threads);
  if (!h) {
    std::fprintf(stderr, "rtrm_load failed: %s\n", rtrm_last_error());
    return 2;
  }
  rtrm_spec_c_t s{};
  rtrm_get_spec(h, &s);

  for (auto [N, E] : std::vector<std::pair<int, int>>{{7110, 24694}, {26566, 129477}, {125631, 868492}}) {
    SynthGraph g = make_synth(s, N, E);
    std::vector<float> w0(N), w_mix(static_cast<size_t>(N) * s.n_moln), mu(static_cast<size_t>(N) * s.n_moln),
        sigma(static_cast<size_t>(N) * s.n_moln), p_can(N), factors(static_cast<size_t>(N) * s.factor_dim);
    float nu = 0.0f;
    rtrm_inputs_c_t in{N, g.T, g.S, E, g.x_num.data(), g.x_mask.data(), g.x_cat.data(),
                       g.trip_node_idx.data(), g.trip_valid.data(), g.edge_src.data(),
                       g.edge_dst.data(), g.edge_type.data(), g.edge_attr.data(),
                       g.feed_id.data(), g.floor_bias.data(),
                       s.use_prior ? g.prior_vec.data() : nullptr, 0, fp16_ecsr};
    rtrm_outputs_c_t out{w0.data(), w_mix.data(), mu.data(), sigma.data(), p_can.data(), factors.data(), &nu};

    if (rtrm_forward(h, &in, &out) != 0) {
      std::fprintf(stderr, "rtrm_forward failed: %s\n", rtrm_last_error());
      rtrm_free(h);
      return 3;
    }
    std::vector<double> ts;
    for (int r = 0; r < runs; ++r) {
      auto t0 = std::chrono::steady_clock::now();
      rtrm_forward(h, &in, &out);
      auto t1 = std::chrono::steady_clock::now();
      ts.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(ts.begin(), ts.end());
    std::printf("[rtrm-cpu] L=%d d=%3d fp16=%d t=%d N=%6d E=%7d -> med=%6.1f ms  min=%6.1f ms\n",
                s.n_layers, s.d_model, fp16_ecsr, n_threads, N, E, ts[ts.size() / 2], ts.front());
  }
  rtrm_free(h);
  return 0;
}
