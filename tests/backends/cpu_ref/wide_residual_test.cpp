// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A wide residual (HC READ and WRITE) through prefill passes of the float64 reference backend: one_block.h's
// WideResidual on weights of varied values (each retention with entries off its diagonal, the bf16 one's values exact
// in bf16) gives, row by row, the logits of the forward computed here by loops of its own: the embedding's row in each
// of three streams; per body, the READ's weighted sum of the streams RMS-normed, the SwiGLU body on it and the WRITE
// X_s = r_s X_s + w_s x, r_s the retention's diagonal; the head's READ (no norm), then the head.  The same forward
// reading each retention whole gives other logits, so the check tells the two apart.  The side read (has_side), which
// an MoE routed from the side rows reads, runs in latent_moe_test.cpp.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "tests/common/one_block.h"
#include "tests/common/check.h"

namespace {

using flyx::test::check;
using flyx::test::kHidden;
using flyx::test::kInter;
using flyx::test::WideResidual;
using Vec = std::vector<double>;
using M = WideResidual;
constexpr int H = kHidden, I = kInter, S = M::kStreams, V = M::kVocab;

// A value in [-1, 1) from a tensor's index and an element's: the same on every compiler.
float varied(int tensor, int k) {
  const uint32_t h = (uint32_t(tensor) * 2654435761u) ^ (uint32_t(k) * 40503u + 12345u);
  return float(h % 2048u) / 1024.0f - 1.0f;
}

// Tensor w's values, as many as it holds (its storage stays where the description points).
void set(M& m, int w, std::initializer_list<float> values) {
  std::vector<float>& data = m.data[size_t(w)];
  check(data.size() == values.size(), "tensor " + std::to_string(w) + ": " + std::to_string(values.size()) + " values");
  std::copy_n(values.begin(), std::min(data.size(), values.size()), data.begin());
}

// Varied weights: matrices small, the embedding's rows and norm weights about 1, and each READ's and WRITE's weights
// and retention by hand.
void fill(M& m) {
  for (size_t t = 0; t < m.data.size(); ++t)
    for (size_t k = 0; k < m.data[t].size(); ++k) m.data[t][k] = 0.3f * varied(int(t), int(k));
  const int table = m.blocks[M::kEmbed].embed.table;
  for (size_t k = 0; k < m.data[size_t(table)].size(); ++k) m.data[size_t(table)][k] = varied(table, int(k));
  for (const flyx_norm* n : {&m.blocks[M::kRead1].hc.norm, &m.blocks[M::kRead2].hc.norm, &m.blocks[M::kHead].head.norm})
    for (size_t k = 0; k < size_t(H); ++k) m.data[size_t(n->w)][k] = 1.0f + 0.5f * varied(n->w, int(k));
  set(m, m.blocks[M::kRead1].hc.weights, {0.75f, -0.5f, 1.25f});
  set(m, m.blocks[M::kRead2].hc.weights, {1.5f, 0.25f, -0.75f});
  set(m, m.blocks[M::kReadHead].hc.weights, {0.5f, 1.0f, -0.25f});
  set(m, m.blocks[M::kWrite1].hc.weights, {1.0f, -0.5f, 0.25f});
  set(m, m.blocks[M::kWrite2].hc.weights, {0.5f, 1.5f, -1.0f});
  set(m, m.blocks[M::kWrite1].hc.retain, {0.75f, 0.3f, -0.2f, /**/ 0.4f, 1.0f, 0.25f, /**/ -0.35f, 0.15f, -0.5f});
  set(m, m.blocks[M::kWrite2].hc.retain, {1.25f, -0.375f, 0.25f, /**/ 0.5f, 0.5f, -0.125f, /**/ 0.625f, 0.25f, 0.875f});
  m.retention_bf16();
}

// A weight's values as the reference reads them: float32's, or the bf16 retention's.
Vec values(const M& m, int w) {
  Vec out;
  if (m.views[size_t(w)].dtype == FLYX_DT_BF16)
    for (const uint16_t b : m.retain16) out.push_back(double(std::bit_cast<float>(uint32_t(b) << 16)));
  else
    for (const float f : m.data[size_t(w)]) out.push_back(double(f));
  return out;
}

Vec rms_norm(const Vec& x, const M& m, const flyx_norm& n) {
  const Vec gamma = values(m, n.w);
  double ss = 0;
  for (const double v : x) ss += v * v;
  const double inv = 1.0 / std::sqrt(ss / double(x.size()) + n.eps);
  Vec y(x.size());
  for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * inv * (n.offset + gamma[i]);
  return y;
}

Vec matvec(const Vec& W, const Vec& x, int rows) {
  Vec y(size_t(rows), 0.0);
  for (size_t r = 0; r < size_t(rows); ++r)
    for (size_t k = 0; k < x.size(); ++k) y[r] += W[r * x.size() + k] * x[k];
  return y;
}

// The logits of one token: whole_retention reads every entry of each retention (X_s = sum_t R[s, t] X_t + w_s x).
Vec forward(const M& m, int token, bool whole_retention) {
  const Vec table = values(m, m.blocks[M::kEmbed].embed.table);
  const Vec row(table.begin() + ptrdiff_t(token) * H, table.begin() + ptrdiff_t(token + 1) * H);
  std::vector<Vec> X(static_cast<size_t>(S), row);
  auto read = [&](const flyx_hc_block& h) {
    const Vec w = values(m, h.weights);
    Vec sum(size_t(H), 0.0);
    for (size_t s = 0; s < size_t(S); ++s)
      for (size_t i = 0; i < size_t(H); ++i) sum[i] += w[s] * X[s][i];
    return h.norm.w < 0 ? sum : rms_norm(sum, m, h.norm);
  };
  auto body = [&](const flyx_mlp_block& f, const Vec& x) {
    const Vec g = matvec(values(m, f.gate), x, I), u = matvec(values(m, f.up), x, I);
    Vec a(static_cast<size_t>(I));
    for (size_t j = 0; j < size_t(I); ++j) a[j] = g[j] / (1.0 + std::exp(-g[j])) * u[j];
    return matvec(values(m, f.down), a, H);
  };
  auto write = [&](const flyx_hc_block& h, const Vec& x) {
    const Vec w = values(m, h.weights), R = values(m, h.retain);
    std::vector<Vec> next(static_cast<size_t>(S), Vec(static_cast<size_t>(H)));
    for (size_t s = 0; s < size_t(S); ++s)
      for (size_t i = 0; i < size_t(H); ++i) {
        double kept = 0;
        for (size_t t = 0; t < size_t(S); ++t)
          if (whole_retention || t == s) kept += R[s * size_t(S) + t] * X[t][i];
        next[s][i] = kept + w[s] * x[i];
      }
    X = next;
  };
  const int layers[2][3] = {{M::kRead1, M::kBody1, M::kWrite1}, {M::kRead2, M::kBody2, M::kWrite2}};
  for (const auto& l : layers) write(m.blocks[l[2]].hc, body(m.blocks[l[1]].mlp, read(m.blocks[l[0]].hc)));
  const flyx_head_block& head = m.blocks[M::kHead].head;
  return matvec(values(m, head.w), rms_norm(read(m.blocks[M::kReadHead].hc), m, head.norm), V);
}

double max_error(const std::vector<float>& got, const Vec& want) {
  double err = 0;
  for (size_t i = 0; i < want.size(); ++i) err = std::fmax(err, std::fabs(double(got[i]) - want[i]));
  return err;
}

std::string sci(double v) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.2e", v);
  return buf;
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  flyx::EngineOptions eo;
  eo.backend = "cpu_ref";
  std::unique_ptr<flyx::os::DynLib> lib;
  const flyx_backend_api* api = nullptr;
  flyx_device_info info{};
  std::string err;
  if (!flyx::open_backend(eo, &lib, &api, &info, &err)) return std::fprintf(stderr, "cpu_ref: %s\n", err.c_str()), 1;

  M m;
  fill(m);
  flyx_open_options opts{};
  flyx_bmodel* bm = nullptr;
  if (api->open(&m.desc, &opts, &bm) != 0) {
    check(false, std::string("the wide residual opens (refused: ") + api->last_error() + ")");
    return flyx::test::finish("cpu_ref_wide_residual_test");
  }
  std::vector<flyx_node> nodes;
  for (int b = 0; b < M::kBlocks; ++b) nodes.push_back(flyx_node{FLYX_NODE_RUN, b, 0, 0});  // the head: every row
  flyx_program prog{};
  prog.phase = FLYX_PHASE_PREFILL;
  prog.max_rows = 8;
  prog.n_nodes = int32_t(nodes.size());
  prog.nodes = nodes.data();
  // A residual program can prefill without producing a result. A round must publish exactly one.
  const flyx_node invalid[] = {{FLYX_NODE_RES_RESET, -1, 0, 0}, {FLYX_NODE_ACCEPT, -1, 0, 0},
                               {FLYX_NODE_ACCEPT, -1, 0, 0}};
  for (int n : {1, 3}) {
    flyx_program round{};
    round.phase = FLYX_PHASE_ROUND;
    round.max_rows = 1;
    round.nodes = invalid;
    round.n_nodes = n;
    flyx_plan* bad = nullptr;
    check(api->lower(bm, &round, &bad) != 0, "refuse a round with missing or duplicate acceptance");
    if (bad) api->plan_free(bad);
  }
  flyx_plan* plan = nullptr;
  flyx_seq* seq = nullptr;
  check(api->lower(bm, &prog, &plan) == 0, "a prefill program of every block lowers");
  check(api->seq_new(bm, 64, &seq) == 0, "a session");
  if (plan && seq) {
    // A pass of five rows, then one of a single row: the pass's streams sized again.
    for (const std::vector<int32_t>& tokens : {std::vector<int32_t>{3, 11, 0, 7, 15}, std::vector<int32_t>{9}}) {
      const std::string pass = "a pass of " + std::to_string(tokens.size()) + (tokens.size() == 1 ? " row" : " rows");
      if (api->prefill(plan, seq, tokens.data(), int32_t(tokens.size()), nullptr) != 0) {
        check(false, pass + ": prefill (" + api->last_error() + ")");
        continue;
      }
      for (size_t r = 0; r < tokens.size(); ++r) {
        std::vector<float> got(static_cast<size_t>(V));
        const std::string row = pass + ", row " + std::to_string(r);
        if (api->logits(seq, int32_t(r), got.data()) != 0) {
          check(false, row + ": logits");
          continue;
        }
        const double diagonal = max_error(got, forward(m, tokens[r], false));
        const double whole = max_error(got, forward(m, tokens[r], true));
        check(diagonal <= 1e-6, row + ": the logits of the forward computed here (max error " + sci(diagonal) + ")");
        check(whole > 1e-2,
              row + ": not those of a forward reading each retention whole (max difference " + sci(whole) + ")");
      }
    }
  }
  if (seq) api->seq_free(seq);
  if (plan) api->plan_free(plan);
  api->close(bm);
  return flyx::test::finish("cpu_ref_wide_residual_test");
}
