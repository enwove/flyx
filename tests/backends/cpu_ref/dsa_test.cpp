// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// DeepSeek's lightning indexer (ABI 142 index_mode DSA) through the backend ABI.  one_block.h's DsaModel (an
// embedding, NemoChonk's attention at test sizes, a head) with random weights gives, prefilled, every row's logits as
// backend_abi.h's flyx_attn_block says, computed here from that text alone: a row's index key written before its
// scores (its own competes), every position while there are no more than token_budget, else the token_budget best
// positions by score, equal scores to the earlier one, and the out projection's bias where the block has one.  With
// index keys of 16 and of 32 bits, without and with an output bias, in one pass and in two (the second's rows score
// the first's keys, kept in the INDEXER state); and the rows past the budget do read fewer positions (their logits are
// not dense attention's).  Then the out projection in Q8_0, whose inputs are 8 bits (the attention's output rounded
// as ops/linear/ref.h's linear_a8 rounds it), without and with its bias, over 24 rows in one pass and in passes of 4
// and 20: the CUDA backend's pass of more than FLYX_MAX_ROWS rows, every one past the budget, has the attention write
// those 8 bits in its epilogue and the projection add its bias after them (layers.cpp's qsa_stage_q8); each pass's
// last row's logits are checked (the CUDA backend's logits hold 16 rows).  On a float32 backend V is zero there: its
// attention's output, summed in float32 in its own order from a V rounded to binary16 from a float32 projection,
// rounds a value at a half step to the other 8 bits than the float64 one does, a step far past the tolerance; with V
// zero its 8 bits are exact.
//
//   cpu_ref_dsa_test [BACKEND]   (cpu_ref; cuda: the CUDA backend's float32 kernels on weights whose values are bf16
//                                 values, which it holds exactly, and its binary16 K/V cache, against the same text)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "ops/dtype/ref.h"
#include "ops/linear/ref.h"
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
// V cached as binary16 values (a backend's binary16 K/V cache).  An out projection whose weight takes 8-bit inputs
// (FLYX_ACT_Q8) reads the attention's output rounded to them (linear_a8).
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
    Vec y(H);
    if (m.weights[size_t(a.o)].activations == FLYX_ACT_Q8)
      flyx::ops::linear_a8(o.data(), 1, int(o.size()), &m.views[size_t(a.o)], H, y.data());
    else
      y = times(m, a.o, o);
    const Vec bias = a.o_b >= 0 ? tensor_of(m, a.o_b) : Vec(size_t(H), 0.0);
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
  const flyx_node every_row[] = {{FLYX_NODE_RUN, DsaModel::kEmbed, 0, 0},
                                 {FLYX_NODE_RUN, DsaModel::kAttn, 0, 0},
                                 {FLYX_NODE_RUN, DsaModel::kHead, 0, 0}};
  const flyx_node last_row[] = {{FLYX_NODE_RUN, DsaModel::kEmbed, 0, 0},
                                {FLYX_NODE_RUN, DsaModel::kAttn, 0, 0},
                                {FLYX_NODE_RUN, DsaModel::kHead, 1, 0}};
  std::uniform_real_distribution<float> value(-0.25f, 0.25f);
  auto draw = [&](DsaModel& model) {
    for (std::vector<float>& t : model.data)  // in place: the views keep pointing at them
      for (float& e : t) e = float32 ? float(flyx::ops::round_bf16(value(rng))) : value(rng);
  };
  // A model's rows for tokens, prefilled in passes of each split's sizes, against expected()'s: every row's logits, or
  // (last_only: passes of more than FLYX_MAX_ROWS rows, whose rows the CUDA backend's logits do not all hold) each
  // pass's last row's, which CUDA gives as row 0 and cpu_ref as its own, the row picking the pass's token.  attends:
  // its rows past the budget read fewer positions than dense attention's (not where V is zero: every position gives 0).
  auto test_model = [&](const DsaModel& model, const std::vector<int32_t>& tokens, const std::string& with,
                        bool attends, bool last_only, const std::vector<std::vector<int>>& splits) {
    const int T = int(tokens.size());
    const std::vector<Vec> want = expected(model, tokens, false, float32),
                           dense = expected(model, tokens, true, float32);
    flyx_program prefill{};
    prefill.phase = FLYX_PHASE_PREFILL;
    prefill.max_rows = T;
    prefill.n_nodes = 3;
    prefill.nodes = last_only ? last_row : every_row;
    flyx_open_options opts{};
    flyx_bmodel* bm = nullptr;
    flyx_plan* plan = nullptr;
    flyx::test::cpu_ref::Placed placed;
    std::string placing;
    if (api->open(&model.desc, &opts, &bm) == 0 && float32)
      placing = flyx::test::cpu_ref::place_resident(api, bm, {DsaModel::kEmbed, T, 1, T + FLYX_MAX_ROWS}, &placed);
    const bool lowered = bm && placing.empty() && api->lower(bm, &prefill, &plan) == 0;
    if (!lowered) {
      check(false, with + ": the model opens and its prefill lowers (" + (placing.empty() ? api->last_error() :
                                                                                             placing) + ")");
      if (bm) api->close(bm);
      return;
    }
    flyx_gen_params greedy{};  // a last row's head runs where the pass picks its token
    greedy.top_p = 1.f;
    greedy.limit = T + FLYX_MAX_ROWS;
    for (const std::vector<int>& passes : splits) {
      std::string what = with + (passes.size() == 1 ? ", one pass" : ", passes of");
      for (size_t i = 0; passes.size() > 1 && i < passes.size(); ++i)
        what += (i ? " and " : " ") + std::to_string(passes[i]);
      flyx_seq* seq = nullptr;
      if (api->seq_new(bm, T + FLYX_MAX_ROWS, &seq) != 0) {
        check(false, what + ": a sequence");
        continue;
      }
      int first = 0;
      double worst = 0, from_dense = 0;
      bool ok = true;
      for (int n : passes) {
        ok = ok && (!float32 || api->enter_prefill(bm, placed.prefill.c_pass()) == 0);
        ok = ok && api->prefill(plan, seq, tokens.data() + first, n, last_only ? &greedy : nullptr) == 0;
        flyx_round_result picked{};  // the token a pass picks is read before the next pass
        ok = ok && (!last_only || api->read(seq, &picked) == 0);
        std::vector<float> got(DsaModel::kVocab);
        for (int r = last_only ? n - 1 : 0; ok && r < n; ++r) {
          ok = api->logits(seq, last_only && float32 ? 0 : r, got.data()) == 0;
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
      const std::string rows = last_only ? "each pass's last row" : "every row";
      check(ok, what + ": prefilled, " + rows + "'s logits read" + why);
      check(ok && worst <= kTol, what + ": " + rows + " as backend_abi.h's DSA gives it (worst " + sci(worst) +
                                     " apart)");
      if (attends)
        check(from_dense > 1e-3, what + ": the rows past the budget read fewer positions than dense attention (" +
                                     sci(from_dense) + " apart)");
      api->seq_free(seq);
    }
    api->plan_free(plan);
    api->close(bm);
  };
  for (int bits : {16, 32})
    for (bool bias : {false, true}) {
      DsaModel model;
      draw(model);
      model.attn().index_key_bits = bits;
      if (bias) model.attn().o_b = model.o_bias;
      test_model(model, tokens, "keys of " + std::to_string(bits) + " bits" + (bias ? ", an output bias" : ""), true,
                 false, {{kTokens}, {5, kTokens - 5}});
    }
  constexpr int kLong = 24;
  std::vector<int32_t> long_tokens(kLong);
  for (int32_t& t : long_tokens) t = token(rng);
  for (bool bias : {false, true}) {
    DsaModel model;
    draw(model);
    flyx_attn_block& a = model.attn();
    if (float32) std::fill(model.data[size_t(a.v)].begin(), model.data[size_t(a.v)].end(), 0.f);
    if (bias) a.o_b = model.o_bias;
    // W_out as Q8_0 blocks (a binary16 scale, then 32 int8); the model's floats become the values they hold
    const int K = a.n_heads * a.head_dim, groups = K / 32;
    std::vector<float>& w = model.data[size_t(a.o)];
    std::vector<uint8_t> q8(static_cast<size_t>(a.hidden) * groups * 34), payload(static_cast<size_t>(K));
    std::vector<uint16_t> scales(static_cast<size_t>(groups));
    for (int n = 0; n < a.hidden; ++n) {
      float* row = w.data() + size_t(n) * K;
      flyx::ops::quantize_row_q8_0(row, K, K, payload.data(), scales.data());
      for (int g = 0; g < groups; ++g) {
        uint8_t* block = q8.data() + (size_t(n) * groups + g) * 34;
        std::memcpy(block, &scales[size_t(g)], 2);
        std::memcpy(block + 2, payload.data() + size_t(g) * 32, 32);
        const float d = float(flyx::ops::ggml::half(scales[size_t(g)]));
        for (int e = 0; e < 32; ++e) row[g * 32 + e] = d * float(int8_t(payload[size_t(g) * 32 + e]));
      }
    }
    flyx_tensor_view& o = model.views[size_t(a.o)];
    o.dtype = FLYX_DT_GGML_Q8_0;
    o.data = q8.data();
    o.nbytes = q8.size();
    // its inputs in 8 bits, as a model asks of a GGML block (the default, FLYX_ACT_FORMAT, takes binary16 ones)
    model.weights[size_t(a.o)].activations = FLYX_ACT_Q8;
    test_model(model, long_tokens, std::string("the out projection in Q8_0") + (bias ? ", an output bias" : ""),
               !float32, true, {{kLong}, {DsaModel::kBudget, kLong - DsaModel::kBudget}});
  }
  return flyx::test::finish(float32 ? "cpu_ref_dsa_test " + eo.backend : std::string("cpu_ref_dsa_test"));
}
