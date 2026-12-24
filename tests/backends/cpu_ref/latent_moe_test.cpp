// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The float64 reference backend's NemoChonk FFN blocks (backend ABI 142) through the backend ABI, each block of
// latent_experts.h's description (random values, act_limit 2 so that relu2's tanh bends) run alone in a layer of a
// wide residual: the embedding, EXPAND to two streams, a READ (has_side: the side rows too), the block, its WRITE, the
// head's READ and the head.  Every row's logits of prefill passes of 3 rows and of FLYX_MAX_ROWS + 4 are those of a
// float64 forward written here, to float32's rounding of the logits: the squared-ReLU MLP (x += down(relu2(up(norm
// x))), a body's x = down(relu2(up x))); squared-ReLU experts on the hidden rows; latent experts (z = latent_down(r),
// their routed sum in the latent width, latent_norm, latent_up) beside the squared-ReLU shared MLP body (x = routed +
// shared) or a normed SwiGLU MLP without its norm after down (x += routed + mlp(x)), routed from the block's rows or
// from the side rows the READ writes, the router's bias on its logits or on its scores.  A layer whose READ writes no
// side rows is refused at open.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "core/exec/engine.h"
#include "backends/common/abi_checks.h"
#include "ops/activation/ref.h"
#include "tests/common/latent_experts.h"
#include "tests/common/check.h"

namespace {

using flyx::test::check;
using flyx::test::kHidden;
using flyx::test::LatentExperts;
using Rows = std::vector<double>;

constexpr int H = kHidden;
constexpr float kLimit = 2.f;

// LatentExperts' blocks (at their indices, so the beside MLPs its MoEs name are where they say) and after them a layer
// of a wide residual around one FFN block, kFfn: a copy of one of theirs or a variant of one.  The beside MLPs are
// run by their MoE, never by the program.
struct Layer : LatentExperts {
  enum { kEmbed = kBlocks, kExpand, kRead, kFfn, kWrite, kReadHead, kHead, kLayerBlocks };
  static constexpr int kVocab = 16, kStreams = 2;
  std::vector<flyx_block> layer;

  flyx_block hc(int phase) {
    flyx_block b{};
    b.kind = FLYX_BLOCK_HC;
    flyx_hc_block& h = b.hc;
    h.phase = phase;
    h.hidden = H;
    h.streams = kStreams;
    h.norm = h.side_norm = none();
    h.weights = h.retain = h.side_weights = -1;
    return b;
  }

  Layer() : LatentExperts(kLimit) {
    layer = blocks;
    layer.resize(kLayerBlocks);
    flyx_embed_block& e = layer[kEmbed].embed;
    layer[kEmbed].kind = FLYX_BLOCK_EMBED;
    e.hidden = H;
    e.vocab = kVocab;
    e.table = tensor(kVocab, H);
    layer[kExpand] = hc(FLYX_HC_EXPAND);
    layer[kRead] = hc(FLYX_HC_READ);  // no norm: the FFN block norms its rows where it has a norm
    layer[kRead].hc.weights = tensor(kStreams);
    layer[kRead].hc.side_weights = tensor(kStreams);
    layer[kRead].hc.side_norm = norm();
    layer[kFfn] = blocks[kMlp];
    layer[kWrite] = hc(FLYX_HC_WRITE);
    layer[kWrite].hc.weights = tensor(kStreams);
    layer[kWrite].hc.retain = tensor(kStreams, kStreams);
    layer[kReadHead] = hc(FLYX_HC_READ);
    layer[kReadHead].hc.weights = tensor(kStreams);
    flyx_head_block& h = layer[kHead].head;
    layer[kHead].kind = FLYX_BLOCK_HEAD;
    h.hidden = H;
    h.vocab = kVocab;
    h.norm = norm();
    h.w = tensor(kVocab, H);
    done();
    desc.vocab = kVocab;
    desc.n_blocks = kLayerBlocks;
    desc.blocks = layer.data();
  }

  // The layer around `ffn`; its READ writes the side rows where ffn's experts are routed from them.
  void around(const flyx_block& ffn) {
    layer[kFfn] = ffn;
    layer[kRead].hc.has_side = ffn.kind == FLYX_BLOCK_MOE && ffn.moe.routed_from_side;
  }
};

// ---- the model's values and the forward the backend must give ----------------------------------------------------

// Every float32 tensor random with unit-sized products (N(0, 1 / fan-in)); then the embedding's rows of about 1, the
// norms' weights about 1, the routers' logits of a few units and their biases on the scale of the scores, so that the
// two bias spaces choose differently; the READs' and the WRITE's weights and retention by hand.
void set(Layer& m, int w, std::initializer_list<float> values) {
  std::copy(values.begin(), values.end(), m.data[size_t(w)].begin());
}
void draw(Layer& m) {
  std::mt19937_64 rng(135);
  std::normal_distribution<double> nd(0.0, 1.0);
  for (size_t i = 0; i < m.views.size(); ++i) {
    const flyx_tensor_view& v = m.views[i];
    if (v.dtype != FLYX_DT_F32) continue;
    const double fan_in = v.ndim == 1 ? 1.0 : double(v.shape[v.ndim - 1]);
    for (float& x : m.data[i]) x = float(nd(rng) / std::sqrt(fan_in));
  }
  auto refill = [&](int w, double mean, double sd) {
    for (float& x : m.data[size_t(w)]) x = float(mean + sd * nd(rng));
  };
  const flyx_moe_block& e = m.blocks[LatentExperts::kMoe].moe;
  const flyx_moe_block& wide = m.blocks[LatentExperts::kWide].moe;
  refill(m.layer[Layer::kEmbed].embed.table, 0.0, 1.0);
  for (int w : {m.blocks[LatentExperts::kMlp].mlp.norm.w, m.blocks[LatentExperts::kSwiglu].mlp.norm.w, wide.norm.w,
                e.latent_norm.w, m.layer[Layer::kRead].hc.side_norm.w, m.layer[Layer::kHead].head.norm.w})
    refill(w, 1.0, 0.2);
  for (int w : {e.router, wide.router}) refill(w, 0.0, 2.0 / std::sqrt(double(H)));
  for (int w : {e.router_bias, wide.router_bias}) refill(w, 0.0, 0.3);
  const flyx_hc_block &read = m.layer[Layer::kRead].hc, &write = m.layer[Layer::kWrite].hc;
  set(m, read.weights, {0.75f, 0.5f});
  set(m, read.side_weights, {1.25f, -0.5f});
  set(m, write.weights, {1.0f, -0.5f});
  set(m, write.retain, {0.5f, 0.f, /**/ 0.f, 1.5f});
  set(m, m.layer[Layer::kReadHead].hc.weights, {1.0f, 0.5f});  // the FFN's rows reach it: 1.0 - 0.5 * 0.5 = 0.75
}

const std::vector<float>& values(const LatentExperts& m, int w) { return m.data[size_t(w)]; }

// y = W x, W [N, K] at `off` values into the tensor (an expert's slice of its stack)
Rows matvec(const LatentExperts& m, int w, size_t off, const double* x, int N, int K) {
  const std::vector<float>& W = values(m, w);
  Rows y(static_cast<size_t>(N));
  for (int n = 0; n < N; ++n) {
    double acc = 0.0;
    for (int k = 0; k < K; ++k) acc += double(W[off + size_t(n) * size_t(K) + size_t(k)]) * x[k];
    y[size_t(n)] = acc;
  }
  return y;
}

Rows rms(const LatentExperts& m, const flyx_norm& n, const double* x, int len) {
  double ss = 0.0;
  for (int i = 0; i < len; ++i) ss += x[i] * x[i];
  const double r = 1.0 / std::sqrt(ss / len + n.eps);
  Rows y(static_cast<size_t>(len));
  for (int i = 0; i < len; ++i) y[size_t(i)] = x[i] * r * (n.w >= 0 ? double(values(m, n.w)[size_t(i)]) : 1.0);
  return y;
}

double sigmoid_of(double v) { return 1.0 / (1.0 + std::exp(-v)); }

// The routing: sigmoid scores p, the experts by (logits or p) + bias, ties to the lower expert, weights p / sum(p)
// times route_scale.
struct Choice {
  std::vector<int> experts;
  Rows weights;
};
Choice choose(const LatentExperts& m, const flyx_moe_block& e, const double* r) {
  const Rows z = matvec(m, e.router, 0, r, e.n_experts, H);
  Rows p(z.size()), key(z.size());
  for (size_t i = 0; i < z.size(); ++i) {
    p[i] = sigmoid_of(z[i]);
    key[i] = (e.router_bias_on_logits ? z[i] : p[i]) + double(values(m, e.router_bias)[i]);
  }
  std::vector<int> order(z.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return key[size_t(a)] > key[size_t(b)]; });
  Choice c{std::vector<int>(order.begin(), order.begin() + e.top_k), Rows(size_t(e.top_k))};
  double sum = 0.0;
  for (int k : c.experts) sum += p[size_t(k)];
  for (int k = 0; k < e.top_k; ++k) c.weights[size_t(k)] = p[size_t(c.experts[size_t(k)])] / sum * e.route_scale;
  return c;
}

// The routed experts' output on one row: r what the router and latent_down read, h what experts on the hidden rows
// read.
Rows routed(const LatentExperts& m, const flyx_moe_block& e, const double* r, const double* h) {
  const int L = e.latent, X = L > 0 ? L : H, I = e.inter;
  const Rows z = L > 0 ? matvec(m, e.latent_down, 0, r, L, H) : Rows(h, h + H);
  const Choice c = choose(m, e, r);
  Rows sum(size_t(X), 0.0);
  for (int k = 0; k < e.top_k; ++k) {
    const size_t ex = size_t(c.experts[size_t(k)]);
    Rows t = matvec(m, e.gate_up, ex * size_t(I) * size_t(X), z.data(), I, X);
    for (double& v : t) v = flyx::ops::relu2(v, e.act_limit);
    const Rows o = matvec(m, e.down, ex * size_t(X) * size_t(I), t.data(), X, I);
    for (int i = 0; i < X; ++i) sum[size_t(i)] += c.weights[size_t(k)] * o[size_t(i)];
  }
  if (L == 0) return sum;
  const Rows n = rms(m, e.latent_norm, sum.data(), L);
  return matvec(m, e.latent_up, 0, n.data(), H, L);
}

// An MLP block's output on one row (before any add): RELU2's down(relu2(up(h))), SwiGLU's down(silu(gate h) up h),
// h its normed row (a body's: the row).
Rows mlp_of(const LatentExperts& m, const flyx_mlp_block& f, const double* x) {
  const Rows h = f.body_only ? Rows(x, x + H) : rms(m, f.norm, x, H);
  Rows u = matvec(m, f.up, 0, h.data(), f.inter, H);
  if (f.act == FLYX_MOE_RELU2) {
    for (double& v : u) v = flyx::ops::relu2(v, f.act_limit);
  } else {
    const Rows g = matvec(m, f.gate, 0, h.data(), f.inter, H);
    for (size_t i = 0; i < u.size(); ++i) u[i] *= g[i] / (1.0 + std::exp(-g[i]));
  }
  return matvec(m, f.down, 0, u.data(), H, f.inter);
}

// The FFN block's rows after it on one row x: an MLP's; an MoE's, the routed value first, its experts routed from x
// normed or from the side rows.
Rows ffn_of(const LatentExperts& m, const flyx_block& b, const double* x, const double* side) {
  Rows out(x, x + H);
  if (b.kind == FLYX_BLOCK_MLP) {
    const Rows y = mlp_of(m, b.mlp, x);
    for (int c = 0; c < H; ++c) out[size_t(c)] = b.mlp.body_only ? y[size_t(c)] : x[c] + y[size_t(c)];
    return out;
  }
  const flyx_moe_block& e = b.moe;
  const Rows h = e.body_only ? Rows(x, x + H) : rms(m, e.norm, x, H);
  const Rows routed_row = routed(m, e, e.routed_from_side ? side : h.data(), h.data());
  const Rows beside = e.has_mlp ? mlp_of(m, m.blocks[size_t(e.mlp)].mlp, x) : Rows(size_t(H), 0.0);
  for (int c = 0; c < H; ++c) {
    const double u = routed_row[size_t(c)] + beside[size_t(c)];
    out[size_t(c)] = e.body_only ? u : x[c] + u;
  }
  return out;
}

// A token's embedding row in each stream (EXPAND).
std::vector<Rows> streams_of(const Layer& m, int32_t token) {
  const std::vector<float>& table = values(m, m.layer[Layer::kEmbed].embed.table);
  const Rows row(table.begin() + ptrdiff_t(token) * H, table.begin() + ptrdiff_t(token + 1) * H);
  return std::vector<Rows>(Layer::kStreams, row);
}

// A READ's weighted sum of the streams by `weights` (no norm).
Rows read_streams(const Layer& m, const std::vector<Rows>& X, int weights) {
  const std::vector<float>& w = values(m, weights);
  Rows sum(size_t(H), 0.0);
  for (size_t s = 0; s < X.size(); ++s)
    for (size_t i = 0; i < size_t(H); ++i) sum[i] += double(w[s]) * X[s][i];
  return sum;
}

// One token's logits through the layer around `ffn`: its embedding row in each stream; the READ's weighted sum of the
// streams (and the side rows: side_norm of the sum by its side weights); the FFN; the WRITE
// X_s = r_s X_s + w_s x, r_s the retention's diagonal; the head's READ (no norm), then the head.
Rows forward(const Layer& m, const flyx_block& ffn, int32_t token) {
  std::vector<Rows> X = streams_of(m, token);
  const flyx_hc_block& in = m.layer[Layer::kRead].hc;
  const Rows x = read_streams(m, X, in.weights);
  const Rows side = rms(m, in.side_norm, read_streams(m, X, in.side_weights).data(), H);  // read where routed from
  const Rows y = ffn_of(m, ffn, x.data(), side.data());
  const flyx_hc_block& out = m.layer[Layer::kWrite].hc;
  const std::vector<float> &w = values(m, out.weights), &retain = values(m, out.retain);
  for (size_t s = 0; s < X.size(); ++s)
    for (size_t i = 0; i < size_t(H); ++i)
      X[s][i] = double(retain[s * X.size() + s]) * X[s][i] + double(w[s]) * y[i];
  const flyx_head_block& head = m.layer[Layer::kHead].head;
  const Rows top = read_streams(m, X, m.layer[Layer::kReadHead].hc.weights);
  const Rows normed = rms(m, head.norm, top.data(), H);
  return matvec(m, head.w, 0, normed.data(), Layer::kVocab, H);
}

// Whether got (float32 logits) are want's to float32's rounding: a float64 logit rounded to float32 moves by at most
// half an ulp, and float64's accumulation order by far less, so within one ulp (2^-23 of the value).
bool same_logits(const std::vector<float>& got, const Rows& want) {
  if (got.size() != want.size()) return false;
  for (size_t i = 0; i < got.size(); ++i)
    if (!(std::fabs(double(got[i]) - want[i]) <= 0x1p-23 * std::fabs(want[i]) + 1e-12)) return false;
  return true;
}
bool same_logits(const std::vector<float>& got, const std::vector<float>& other) {
  return same_logits(got, Rows(other.begin(), other.end()));
}

// The reference's logits of every row of a prefill pass of `tokens`, the layer around `ffn`; none, the check failed,
// where a call fails.
std::vector<std::vector<float>> run(const flyx_backend_api* api, Layer& m, const flyx_block& ffn,
                                    const std::vector<int32_t>& tokens, const std::string& what) {
  m.around(ffn);
  std::vector<std::vector<float>> out;
  flyx_open_options opts{};
  flyx_bmodel* bm = nullptr;
  if (api->open(&m.desc, &opts, &bm) != 0) {
    check(false, what + ": the layer opens (refused: " + api->last_error() + ")");
    return out;
  }
  std::vector<flyx_node> nodes;
  for (int b = Layer::kEmbed; b < Layer::kLayerBlocks; ++b) nodes.push_back(flyx_node{FLYX_NODE_RUN, b, 0, 0});
  flyx_program prog{};
  prog.phase = FLYX_PHASE_PREFILL;
  prog.max_rows = FLYX_MAX_ROWS + 4;
  prog.n_nodes = int32_t(nodes.size());
  prog.nodes = nodes.data();
  flyx_plan* plan = nullptr;
  flyx_seq* seq = nullptr;
  bool ok = api->lower(bm, &prog, &plan) == 0 && api->seq_new(bm, 64, &seq) == 0 &&
            api->prefill(plan, seq, tokens.data(), int32_t(tokens.size()), nullptr) == 0;
  out.assign(tokens.size(), std::vector<float>(size_t(Layer::kVocab)));
  for (size_t r = 0; ok && r < tokens.size(); ++r) ok = api->logits(seq, int32_t(r), out[r].data()) == 0;
  if (!ok) {
    check(false, what + ": a prefill pass and its rows' logits (" + api->last_error() + ")");
    out.clear();
  }
  if (seq) api->seq_free(seq);
  if (plan) api->plan_free(plan);
  api->close(bm);
  return out;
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
  Layer fixture;
  draw(fixture);
  const flyx_block &dense = fixture.blocks[LatentExperts::kMlp], &shared = fixture.blocks[LatentExperts::kShared];
  const flyx_block &latent = fixture.blocks[LatentExperts::kMoe], &wide = fixture.blocks[LatentExperts::kWide];
  flyx_block scores = latent;
  scores.moe.router_bias_on_logits = 0;
  flyx_block from_side = latent;
  from_side.moe.routed_from_side = 1;
  flyx_block normed = latent;  // a block of its own norm, beside a normed SwiGLU MLP without its norm after down
  normed.moe.body_only = 0;
  normed.moe.norm = dense.mlp.norm;
  normed.moe.mlp = LatentExperts::kSwiglu;
  flyx_block normed_from_side = normed;
  normed_from_side.moe.routed_from_side = 1;
  const std::pair<const char*, const flyx_block*> ffns[] = {
      {"a squared-ReLU MLP: x += down(relu2(up(norm x)))", &dense},
      {"a squared-ReLU MLP body: x = down(relu2(up x))", &shared},
      {"squared-ReLU experts on the hidden rows, the bias on the scores: x += sum w down(relu2(up(norm x)))", &wide},
      {"latent experts, the bias on the logits, beside the shared MLP body: x = latent_up(latent_norm(sum w "
       "down(relu2(up(latent_down x))))) + shared(x)",
       &latent},
      {"latent experts, the bias on the scores", &scores},
      {"latent experts routed from the side rows: the router and latent_down read them, the shared MLP x", &from_side},
      {"latent experts beside a SwiGLU MLP without its norm after down: x += latent_up(...) + mlp(x)", &normed},
      {"latent experts of their own norm routed from the side rows", &normed_from_side},
  };
  for (const int R : {3, FLYX_MAX_ROWS + 4}) {  // a pass of a round's rows; one past FLYX_MAX_ROWS
    const std::string rows = " (" + std::to_string(R) + " rows)";
    std::vector<int32_t> tokens(static_cast<size_t>(R));
    for (int r = 0; r < R; ++r) tokens[size_t(r)] = (5 * r + 3) % Layer::kVocab;
    for (const auto& [what, ffn] : ffns) {
      const std::vector<std::vector<float>> got = run(api, fixture, *ffn, tokens, what + rows);
      bool all = !got.empty();
      for (int r = 0; all && r < R; ++r) all = same_logits(got[size_t(r)], forward(fixture, *ffn, tokens[size_t(r)]));
      check(all, what + rows);
    }
    const auto by_x = run(api, fixture, latent, tokens, "latent experts" + rows);
    const auto by_side = run(api, fixture, from_side, tokens, "latent experts routed from the side rows" + rows);
    bool differ = false;
    for (size_t r = 0; r < by_x.size() && r < by_side.size(); ++r) differ = differ || !same_logits(by_side[r], by_x[r]);
    check(differ, "the side rows, not x, route them" + rows);
  }
  // The data tells the two bias spaces apart: on the rows latent experts read, the bias on the logits and on the scores
  // choose different experts.
  int differ = 0;
  for (int32_t t = 0; t < Layer::kVocab; ++t) {
    const Rows x = read_streams(fixture, streams_of(fixture, t), fixture.layer[Layer::kRead].hc.weights);
    differ += choose(fixture, latent.moe, x.data()).experts != choose(fixture, scores.moe, x.data()).experts;
  }
  check(differ > 0, "the bias on the logits and on the scores choose different experts for " + std::to_string(differ) +
                        " of the " + std::to_string(Layer::kVocab) + " tokens");
  // A layer whose READ writes no side rows: open refuses latent experts routed from them.
  {
    namespace ac = flyx::backends::abi_checks;
    fixture.around(from_side);
    fixture.layer[Layer::kRead].hc.has_side = 0;
    flyx_open_options opts{};
    flyx_bmodel* bm = nullptr;
    const int rc = api->open(&fixture.desc, &opts, &bm);
    const std::string got = rc == 0 ? "" : api->last_error();
    if (rc == 0) api->close(bm);
    check(got == ac::block_refusal(FLYX_BLOCK_MOE, Layer::kFfn, ac::kRoutedFromSide),
          "a layer whose READ writes no side rows: latent experts routed from them refused (" + got + ")");
  }
  return flyx::test::finish("cpu_ref_latent_moe_test");
}
