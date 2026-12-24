// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The float64 reference backend's NemoChonk FFN blocks (backend ABI 142), run block by block on latent_experts.h's
// description (random values, act_limit 2 so that relu2's tanh bends) against a float64 composition written here:
// the squared-ReLU MLP (x += down(relu2(up(norm x))), a body's x = down(relu2(up x))); squared-ReLU experts on the
// hidden rows; latent experts (z = latent_down(r), their routed sum in the latent width, latent_norm, latent_up)
// beside the squared-ReLU shared MLP body (x = routed + shared) or a normed SwiGLU MLP without its norm after down
// (x += routed + mlp(x)), routed from the block's rows or from the pass's side rows, the router's bias on its logits
// or on its scores; rows of a round and of a pass longer than FLYX_MAX_ROWS.  The side rows are filled here by hand
// (in a pass an HC READ with has_side writes them).  And the open rule that a side writer precede routed_from_side in
// its layer, on descriptions in NemoChonk's order and others.  Built with the backend's own source, to reach its
// functions and RefSeq.
#define FLYX_STATIC_BACKEND
#include "backends/cpu_ref/cpu_ref.cpp"

#include <random>

#include "tests/backends/cpu_ref/latent_experts.h"
#include "tests/common/check.h"

namespace {

using flyx::test::cpu_ref::kHidden;
using flyx::test::cpu_ref::kInter;
using flyx::test::cpu_ref::LatentExperts;
using Rows = std::vector<double>;

constexpr int H = kHidden;
constexpr float kLimit = 2.f;

// ---- the model's values and the composition the backend must give ------------------------------------------------

// Every float32 tensor random with unit-sized products (N(0, 1 / fan-in)); then the norms' weights about 1, the
// routers' logits of a few units and their biases on the scale of the scores, so that the two bias spaces choose
// differently.
void draw(LatentExperts& m) {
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
  for (int w : {m.blocks[LatentExperts::kMlp].mlp.norm.w, m.blocks[LatentExperts::kSwiglu].mlp.norm.w, wide.norm.w,
                e.latent_norm.w})
    refill(w, 1.0, 0.2);
  for (int w : {e.router, wide.router}) refill(w, 0.0, 2.0 / std::sqrt(double(H)));
  for (int w : {e.router_bias, wide.router_bias}) refill(w, 0.0, 0.3);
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

Rows random_rows(int rows, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  Rows x(size_t(rows) * size_t(H));
  for (double& v : x) v = nd(rng);
  return x;
}

// Whether got is want to float64's accumulation order: within 1e-12 of the rows' largest value.
bool same_rows(const Rows& got, const Rows& want) {
  double top = 1.0;
  for (double v : want) top = std::max(top, std::fabs(v));
  if (got.size() != want.size()) return false;
  for (size_t i = 0; i < got.size(); ++i)
    if (!(std::fabs(got[i] - want[i]) <= 1e-12 * top)) return false;
  return true;
}

// ---- the side-writer rule's descriptions --------------------------------------------------------------------------

flyx_block kind(int k) {
  flyx_block b{};
  b.kind = k;
  return b;
}
flyx_block hc(int phase, int side = 0) {
  flyx_block b = kind(FLYX_BLOCK_HC);
  b.hc.phase = phase;
  b.hc.has_side = side;
  return b;
}
flyx_block side_moe(int beside = -1) {  // routed from the side rows; beside: its MLP's block
  flyx_block b = kind(FLYX_BLOCK_MOE);
  b.moe.routed_from_side = 1;
  b.moe.has_mlp = beside >= 0;
  b.moe.mlp = beside;
  b.moe.router_bias = b.moe.router_logit_b = -1;
  return b;
}
// open's answer for MoE block i of these blocks: "" where it keeps the rules, else the rule it breaks
std::string rule(std::vector<flyx_block> blocks, int i) {
  flyx_model_desc d{};
  d.blocks = blocks.data();
  d.n_blocks = int(blocks.size());
  const char* why = flyx::interfaces::abi_checks::moe_experts_rule(d, i);
  return why ? why : "";
}

}  // namespace

int main() {
  namespace ac = flyx::interfaces::abi_checks;
  flyx::test::print_passes = true;
  LatentExperts fixture(kLimit);
  draw(fixture);
  flyx_open_options opts{};
  flyx_bmodel* bm = nullptr;
  if (open_model(&fixture.desc, &opts, &bm) != 0) {
    std::printf("FAIL open: %s\n", g_error.c_str());
    return 1;
  }
  RefModel* M = as_m(bm);
  const flyx_mlp_block& dense = M->block(LatentExperts::kMlp).mlp;
  const flyx_mlp_block& shared = M->block(LatentExperts::kShared).mlp;
  const flyx_moe_block& latent = M->block(LatentExperts::kMoe).moe;
  const flyx_moe_block& wide = M->block(LatentExperts::kWide).moe;

  for (int R : {3, FLYX_MAX_ROWS + 4}) {  // a round's rows; a pass's, past FLYX_MAX_ROWS
    const std::string rows = " (" + std::to_string(R) + " rows)";
    const Rows x0 = random_rows(R, 7 + uint64_t(R)), side = random_rows(R, 11 + uint64_t(R));
    // the squared-ReLU MLP, normed and as a body
    for (const flyx_mlp_block* f : {&dense, &shared}) {
      Rows got = x0, want(x0.size());
      mlp(M, *f, got.data(), R);
      for (int r = 0; r < R; ++r) {
        const Rows y = mlp_of(fixture, *f, &x0[size_t(r) * H]);
        for (int c = 0; c < H; ++c)
          want[size_t(r) * H + size_t(c)] = f->body_only ? y[size_t(c)] : x0[size_t(r) * H + size_t(c)] + y[size_t(c)];
      }
      check(same_rows(got, want), std::string(f->body_only ? "a squared-ReLU MLP body: x = down(relu2(up x))"
                                                           : "a squared-ReLU MLP: x += down(relu2(up(norm x)))") +
                                      rows);
    }
    // an MoE block's run on the pass's rows x0 (and side rows), against x's rows each from the composition
    RefSeq s;
    s.m = M;
    auto run = [&](const flyx_moe_block& e, bool with_side) {
      s.rows = R;
      s.x = x0;
      s.side = with_side ? side : Rows();
      moe_ffn(&s, e, false);
      return s.x;
    };
    auto expect = [&](const flyx_moe_block& e) {
      Rows want(x0.size());
      for (int r = 0; r < R; ++r) {
        const double* x = &x0[size_t(r) * H];
        const Rows h = e.body_only ? Rows(x, x + H) : rms(fixture, e.norm, x, H);
        const Rows routed_row = routed(fixture, e, e.routed_from_side ? &side[size_t(r) * H] : h.data(), h.data());
        const Rows beside = e.has_mlp ? mlp_of(fixture, M->block(e.mlp).mlp, x) : Rows(size_t(H), 0.0);
        for (int c = 0; c < H; ++c) {
          const double u = routed_row[size_t(c)] + beside[size_t(c)];  // the routed value first
          want[size_t(r) * H + size_t(c)] = e.body_only ? u : x[c] + u;
        }
      }
      return want;
    };
    check(same_rows(run(wide, false), expect(wide)),
          "squared-ReLU experts on the hidden rows, the bias on the scores: x += sum w down(relu2(up(norm x)))" + rows);
    check(same_rows(run(latent, false), expect(latent)),
          "latent experts, the bias on the logits, beside the shared MLP body: x = latent_up(latent_norm(sum w "
          "down(relu2(up(latent_down x))))) + shared(x)" +
              rows);
    flyx_moe_block scores = latent;
    scores.router_bias_on_logits = 0;
    check(same_rows(run(scores, false), expect(scores)), "latent experts, the bias on the scores" + rows);
    int differ = 0;
    for (int r = 0; r < R; ++r) {
      const double* x = &x0[size_t(r) * H];
      differ += choose(fixture, latent, x).experts != choose(fixture, scores, x).experts;
    }
    check(differ > 0, "the bias on the logits and on the scores choose different experts on " +
                          std::to_string(differ) + " of the rows" + rows);
    flyx_moe_block from_side = latent;
    from_side.routed_from_side = 1;
    check(same_rows(run(from_side, true), expect(from_side)),
          "latent experts routed from the side rows: the router and latent_down read them, the shared MLP x" + rows);
    check(!same_rows(run(from_side, true), run(latent, false)), "the side rows, not x, route them" + rows);
    flyx_moe_block normed = latent;  // a block of its own norm, beside a normed SwiGLU MLP without its norm after down
    normed.body_only = 0;
    normed.norm = dense.norm;
    normed.mlp = LatentExperts::kSwiglu;
    check(same_rows(run(normed, false), expect(normed)),
          "latent experts beside a SwiGLU MLP without its norm after down: x += latent_up(...) + mlp(x)" + rows);
    normed.routed_from_side = 1;
    check(same_rows(run(normed, true), expect(normed)),
          "latent experts of their own norm routed from the side rows" + rows);
    bool threw = false;
    try {
      run(from_side, false);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    check(threw, "a pass without side rows refuses latent experts routed from them" + rows);
  }
  close_model(bm);

  // The side-writer rule (abi_checks.h's kRoutedFromSide): an HC READ with has_side between the MoE and its layer's
  // mixer, or leading that mixer; an MTP layer's MoE, its MTP block's has_side.
  using B = std::vector<flyx_block>;
  const std::string none = ac::kRoutedFromSide;
  const flyx_block E = kind(FLYX_BLOCK_EMBED), X = hc(FLYX_HC_EXPAND), Rs = hc(FLYX_HC_READ, 1),
                   R0 = hc(FLYX_HC_READ), W = hc(FLYX_HC_WRITE), A = kind(FLYX_BLOCK_ATTN), G = kind(FLYX_BLOCK_GDN),
                   F = kind(FLYX_BLOCK_MLP);
  check(rule(B{E, X, Rs, A, W, R0, side_moe(8), W, F}, 6).empty(),
        "NemoChonk's layer: the attention's READ writes the side rows its MoE reads");
  check(rule(B{E, X, Rs, G, W, R0, side_moe()}, 6).empty(), "the same around a gated delta net");
  check(rule(B{E, X, R0, A, W, R0, side_moe()}, 6) == none, "no READ of the layer has has_side: refused");
  check(rule(B{E, X, R0, A, W, Rs, side_moe()}, 6).empty(), "the FFN's own READ writes them");
  const B two = {E, X, Rs, G, W, R0, side_moe(), W, R0, A, W, R0, side_moe()};
  check(rule(two, 6).empty() && rule(two, 12) == none, "the layer before's side rows are not the next layer's");
  check(rule(B{E, A, side_moe()}, 2) == none, "an MoE after a mixer without hyper-connections: no writer");
  check(rule(B{side_moe()}, 0) == none, "nothing before it");
  check(rule(B{E, Rs, A, F, side_moe(3)}, 4).empty(), "its own MLP before it (Gemma 4's order) is part of its layer");
  check(rule(B{E, Rs, A, F, side_moe()}, 4) == none, "another FFN between it and its layer's mixer: refused");
  flyx_block mtp = kind(FLYX_BLOCK_MTP);
  mtp.mtp.attn = 1;
  mtp.mtp.mlp = 2;
  mtp.mtp.has_side = 1;
  check(rule(B{E, A, side_moe(), mtp}, 2).empty(), "an MTP layer's MoE: its side norm (has_side) writes them");
  mtp.mtp.has_side = 0;
  check(rule(B{E, A, side_moe(), mtp}, 2) == none, "an MTP layer's MoE without has_side: refused");
  return flyx::test::finish("cpu_ref_latent_moe_test");
}
