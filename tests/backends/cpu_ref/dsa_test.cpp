// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// DeepSeek's lightning indexer (ABI 142 index_mode DSA) through the backend ABI.  one_block.h's DsaModel (an
// embedding, NemoChonk's attention at test sizes, a head) with random weights gives, prefilled, every row's logits as
// backend_abi.h's flyx_attn_block says, computed here from that text alone: a row's index key written before its
// scores (its own competes), every position while there are no more than token_budget, else the token_budget best
// positions by score, equal scores to the earlier one, and the out projection's bias where the block has one.  With
// index keys of 16 and of 32 bits, without and with an output bias, in one pass and in two (the second's rows score
// the first's keys, kept in the INDEXER state); and the rows past the budget do read fewer positions (their logits are
// not dense attention's).
//
//   cpu_ref_dsa_test [BACKEND]   (cpu_ref; cuda: the CUDA backend's float32 kernels on weights whose values are bf16
//                                 values, which it holds exactly, and its binary16 K/V cache, against the same text)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "ops/dtype/ref.h"
#include "ops/norm/ref.h"
#include "tests/backends/cpu_ref/one_block.h"
#include "tests/backends/cpu_ref/place_resident.h"
#include "tests/common/check.h"

namespace {

using flyx::test::check;
using flyx::test::cpu_ref::DsaModel;
using Vec = std::vector<double>;

constexpr int kTokens = 12;

std::string sci(double v) {
  char s[32];
  std::snprintf(s, sizeof s, "%.1e", v);
  return s;
}

Vec tensor_of(const DsaModel& m, int w) { return Vec(m.data[size_t(w)].begin(), m.data[size_t(w)].end()); }

// y = W x for W [N, K] as the model holds it.
Vec times(const DsaModel& m, int w, const Vec& x) {
  const std::vector<float>& W = m.data[size_t(w)];
  const size_t K = x.size(), N = W.size() / K;
  Vec y(N, 0.0);
  for (size_t n = 0; n < N; ++n)
    for (size_t k = 0; k < K; ++k) y[n] += double(W[n * K + k]) * x[k];
  return y;
}

// The positions row p attends to.
std::vector<int> selected(const DsaModel& m, const std::vector<Vec>& keys, const Vec& h, int p, bool dense) {
  const flyx_attn_block& a = m.blocks[DsaModel::kAttn].attn;
  const int D = a.index_dim, Q = a.index_heads, H = a.hidden;
  std::vector<int> all(size_t(p) + 1);
  std::iota(all.begin(), all.end(), 0);
  if (dense || p + 1 <= a.token_budget) return all;
  Vec normed(H);
  flyx::ops::layernorm(h.data(), tensor_of(m, a.index_q_in.w).data(), tensor_of(m, a.index_q_in.b).data(), H,
                       a.index_q_in.eps, normed.data());
  const Vec q = times(m, a.index_q, normed), w = times(m, a.index_w, h);
  Vec score(size_t(p) + 1, 0.0);
  for (int t = 0; t <= p; ++t)
    for (int i = 0; i < Q; ++i) {
      double dot = 0;
      for (int j = 0; j < D; ++j) dot += q[size_t(i) * D + j] * keys[size_t(t)][size_t(j)];
      score[size_t(t)] += w[size_t(i)] / std::sqrt(double(D) * Q) * std::max(0.0, dot);
    }
  std::stable_sort(all.begin(), all.end(), [&](int x, int y) { return score[size_t(x)] > score[size_t(y)]; });
  all.resize(size_t(a.token_budget));
  std::sort(all.begin(), all.end());
  return all;
}

// Every row's logits for tokens from position 0; dense: every row attends to every position up to its own; kv16: K and
// V cached as binary16 values (a backend's binary16 K/V cache).
std::vector<Vec> expected(const DsaModel& m, const std::vector<int32_t>& tokens, bool dense, bool kv16) {
  const flyx_attn_block& a = m.blocks[DsaModel::kAttn].attn;
  const flyx_head_block& head = m.blocks[DsaModel::kHead].head;
  const int H = a.hidden, D = a.index_dim, hd = a.head_dim, T = int(tokens.size());
  const std::vector<float>& table = m.data[size_t(m.blocks[DsaModel::kEmbed].embed.table)];
  std::vector<Vec> keys, k, v, logits;
  for (int p = 0; p < T; ++p) {
    const auto row = table.begin() + ptrdiff_t(tokens[size_t(p)]) * H;
    const Vec x(row, row + H);
    Vec h(H);
    flyx::ops::rmsnorm(x.data(), tensor_of(m, a.norm.w).data(), H, a.norm.eps, a.norm.offset, h.data());
    k.push_back(times(m, a.k, h));
    v.push_back(times(m, a.v, h));
    if (kv16)
      for (Vec* cached : {&k.back(), &v.back()})
        for (double& e : *cached) e = flyx::ops::round_kv16(e);
    Vec key(D);
    flyx::ops::layernorm(times(m, a.index_k, h).data(), tensor_of(m, a.index_k_out.w).data(),
                         tensor_of(m, a.index_k_out.b).data(), D, a.index_k_out.eps, key.data());
    if (a.index_key_bits == 16)
      for (double& e : key) e = flyx::ops::round_kv16(e);
    keys.push_back(key);
    const std::vector<int> at = selected(m, keys, h, p, dense);
    const Vec q = times(m, a.q, h);
    Vec o(size_t(a.n_heads) * hd, 0.0);
    for (int i = 0; i < a.n_heads; ++i) {  // one K/V head
      Vec e;
      for (int t : at) {
        double dot = 0;
        for (int j = 0; j < hd; ++j) dot += q[size_t(i) * hd + j] * k[size_t(t)][size_t(j)];
        e.push_back(dot / std::sqrt(double(hd)));
      }
      const double top = *std::max_element(e.begin(), e.end());
      double sum = 0;
      for (double& z : e) sum += z = std::exp(z - top);
      for (size_t s = 0; s < at.size(); ++s)
        for (int j = 0; j < hd; ++j) o[size_t(i) * hd + j] += e[s] / sum * v[size_t(at[s])][size_t(j)];
    }
    const Vec y = times(m, a.o, o), bias = a.o_b >= 0 ? tensor_of(m, a.o_b) : Vec(size_t(H), 0.0);
    Vec out(H), hn(H);
    for (int c = 0; c < H; ++c) out[size_t(c)] = x[size_t(c)] + y[size_t(c)] + bias[size_t(c)];
    flyx::ops::rmsnorm(out.data(), tensor_of(m, head.norm.w).data(), H, head.norm.eps, head.norm.offset, hn.data());
    logits.push_back(times(m, head.w, hn));
  }
  return logits;
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  flyx::EngineOptions eo;
  eo.backend = argc > 1 ? argv[1] : "cpu_ref";
  const bool float32 = eo.backend != "cpu_ref";
  // the logits come back as float32; a float32 backend's sums in their order besides
  const double kTol = float32 ? 2e-5 : 1e-6;
  std::unique_ptr<flyx::os::DynLib> lib;
  const flyx_backend_api* api = nullptr;
  flyx_device_info info{};
  std::string err;
  if (!flyx::open_backend(eo, &lib, &api, &info, &err))
    return std::fprintf(stderr, "%s: %s\n", eo.backend.c_str(), err.c_str()), 1;
  std::mt19937 rng(20261219);
  std::uniform_int_distribution<int32_t> token(0, DsaModel::kVocab - 1);
  std::vector<int32_t> tokens(kTokens);
  for (int32_t& t : tokens) t = token(rng);
  const flyx_node nodes[] = {{FLYX_NODE_RUN, DsaModel::kEmbed, 0, 0},
                             {FLYX_NODE_RUN, DsaModel::kAttn, 0, 0},
                             {FLYX_NODE_RUN, DsaModel::kHead, 0, 0}};  // every row's logits
  flyx_program prefill{};
  prefill.phase = FLYX_PHASE_PREFILL;
  prefill.max_rows = kTokens;
  prefill.n_nodes = 3;
  prefill.nodes = nodes;
  for (int bits : {16, 32})
    for (bool bias : {false, true}) {
      DsaModel model;
      std::uniform_real_distribution<float> value(-0.25f, 0.25f);
      for (std::vector<float>& t : model.data)  // in place: the views keep pointing at them
        for (float& e : t) e = float32 ? float(flyx::ops::round_bf16(value(rng))) : value(rng);
      model.attn().index_key_bits = bits;
      if (bias) model.attn().o_b = model.o_bias;
      const std::string with = "keys of " + std::to_string(bits) + " bits" + (bias ? ", an output bias" : "");
      const std::vector<Vec> want = expected(model, tokens, false, float32),
                             dense = expected(model, tokens, true, float32);
      flyx_open_options opts{};
      flyx_bmodel* bm = nullptr;
      flyx_plan* plan = nullptr;
      flyx::test::cpu_ref::Placed placed;
      std::string placing;
      if (api->open(&model.desc, &opts, &bm) == 0 && float32)
        placing = flyx::test::cpu_ref::place_resident(
            api, bm, {DsaModel::kEmbed, kTokens, 1, kTokens + FLYX_MAX_ROWS}, &placed);
      if (!bm || !placing.empty() || api->lower(bm, &prefill, &plan) != 0) {
        check(false, with + ": the model opens and its prefill lowers (" + (placing.empty() ? api->last_error() :
                                                                                               placing) + ")");
        if (bm) api->close(bm);
        continue;
      }
      // Rows [first, first + n) of one sequence, prefilled in passes of the given sizes, against want's.
      auto run = [&](std::initializer_list<int> passes, const std::string& what) {
        flyx_seq* seq = nullptr;
        if (api->seq_new(bm, kTokens + FLYX_MAX_ROWS, &seq) != 0) return check(false, what + ": a sequence"), void();
        int first = 0;
        double worst = 0, from_dense = 0;
        bool ok = true;
        for (int n : passes) {
          ok = ok && (!float32 || api->enter_prefill(bm, placed.prefill.c_pass()) == 0);
          ok = ok && api->prefill(plan, seq, tokens.data() + first, n, nullptr) == 0;
          std::vector<float> got(DsaModel::kVocab);
          for (int r = 0; ok && r < n; ++r) {
            ok = api->logits(seq, r, got.data()) == 0;
            const size_t p = size_t(first + r);
            for (int i = 0; ok && i < DsaModel::kVocab; ++i) {
              worst = std::max(worst, std::abs(double(got[size_t(i)]) - want[p][size_t(i)]));
              if (int(p) >= DsaModel::kBudget)
                from_dense = std::max(from_dense, std::abs(want[p][size_t(i)] - dense[p][size_t(i)]));
            }
          }
          first += n;
        }
        const std::string why = ok ? "" : std::string(" (") + api->last_error() + ")";
        check(ok, what + ": prefilled, every row's logits read" + why);
        check(ok && worst <= kTol, what + ": every row as backend_abi.h's DSA gives it (worst " + sci(worst) +
                                       " apart)");
        check(from_dense > 1e-3, what + ": the rows past the budget read fewer positions than dense attention (" +
                                     sci(from_dense) + " apart)");
        api->seq_free(seq);
      };
      run({kTokens}, with + ", one pass");
      run({5, kTokens - 5}, with + ", two passes");
      api->plan_free(plan);
      api->close(bm);
    }
  return flyx::test::finish(float32 ? "cpu_ref_dsa_test " + eo.backend : std::string("cpu_ref_dsa_test"));
}
