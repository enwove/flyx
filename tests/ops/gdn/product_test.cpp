// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The gated delta product's float64 reference (ops/gdn/ref.h, ABI 142): gdn_product_row at u = 1 and u = 3 is the
// delta steps written out here (the token's decay before the first only); a fold's replay (no output) leaves the
// state the row left.  gdn_decay's floor, gdn_out_norm's two orders against values worked out by hand, and the ABI's
// channel helpers (flyx_gdn_conv_channels, the block's and the state's).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "flyx/backend_abi.h"
#include "ops/gdn/ref.h"
#include "tests/common/check.h"

using flyx::test::check;

namespace {

using Vec = std::vector<double>;

bool same_bits(const Vec& a, const Vec& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}
bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

Vec random(size_t n, double scale, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> U(-1.0, 1.0);
  Vec v(n);
  for (double& e : v) e = scale * U(rng);
  return v;
}

// u delta steps written out, one row of the state at a time, each sum over i in order as gdn_row takes it: the row
// times e^g before the first step only, then each step's delta rule; o read after the last.
void product_alone(double* S, const double* q, const double* k, const double* v, const double* beta, double g, int u,
                   int dk, int dv, double* out) {
  const double decay = std::exp(g);
  for (int j = 0; j < dv; ++j) {
    double* s = S + size_t(j) * dk;
    for (int t = 0; t < u; ++t) {
      const double* kt = k + size_t(t) * dk;
      double mem = 0;
      for (int i = 0; i < dk; ++i) {
        if (t == 0) s[i] *= decay;
        mem += s[i] * kt[i];
      }
      const double delta = (v[size_t(t) * dv + j] - mem) * beta[t];
      for (int i = 0; i < dk; ++i) s[i] += kt[i] * delta;
    }
    double o = 0;
    for (int i = 0; i < dk; ++i) o += s[i] * q[i];
    out[j] = o;
  }
}

// One token's inputs for one value head: q (already times 1/sqrt(dk)), u steps' k, v and beta, and the decay g.
struct Token {
  Vec q, k, v, beta;
  double g;
};

Token token(int u, int dk, int dv, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> U01(0.05, 0.95), Ug(-2.0, -0.01);
  Token t{random(size_t(dk), 1.0 / std::sqrt(double(dk)), rng), random(size_t(u) * dk, 0.2, rng),
          random(size_t(u) * dv, 1.0, rng), Vec(size_t(u)), Ug(rng)};
  for (double& b : t.beta) b = U01(rng);
  return t;
}

std::string dims(int dk, int dv) { return std::to_string(dv) + "x" + std::to_string(dk); }

void product_rows(int dk, int dv, std::mt19937_64& rng) {
  const size_t n = size_t(dv) * dk;
  constexpr int kTokens = 5;
  for (const int u : {1, 3}) {  // the steps written out; a fold's replay
    Vec S = random(n, 0.1, rng), S_alone = S, S_fold = S;
    Vec got(static_cast<size_t>(dv)), want(static_cast<size_t>(dv));
    bool same_alone = true, same_fold = true;
    for (int t = 0; t < kTokens; ++t) {
      const Token x = token(u, dk, dv, rng);
      flyx::ops::gdn_product_row(S.data(), x.q.data(), x.k.data(), x.v.data(), x.beta.data(), x.g, u, dk, dv,
                                 got.data());
      product_alone(S_alone.data(), x.q.data(), x.k.data(), x.v.data(), x.beta.data(), x.g, u, dk, dv, want.data());
      same_alone = same_alone && same_bits(got, want) && same_bits(S, S_alone);
      // a fold replays the stored steps without an output, any q (the fold passes k)
      flyx::ops::gdn_product_row(S_fold.data(), x.k.data(), x.k.data(), x.v.data(), x.beta.data(), x.g, u, dk, dv,
                                 nullptr);
      same_fold = same_fold && same_bits(S_fold, S);
    }
    const std::string at = "gdn_product_row " + dims(dk, dv) + ", u " + std::to_string(u) + ", " +
                           std::to_string(kTokens) + " tokens: ";
    check(same_alone, at + "the steps written out (decay before the first only), state and outputs bit for bit");
    check(same_fold, at + "the fold's replay (no output, q not the row's) leaves the same state");
  }
}

void decays() {
  using flyx::ops::gdn_decay;
  using flyx::ops::softplus;
  // Flash's floor: a = 30, dt_bias 0, A = -1 gives A softplus(30) = -30, floored to -20
  check(gdn_decay(30.0, 0.0, -1.0, FLYX_GDN_DECAY_NEG_EXP, -20.0) == -20.0,
        "gdn_decay: a 30, dt_bias 0, A -1 (NEG_EXP), floor -20: -20");
  check(gdn_decay(30.0, 0.0, 0.0, FLYX_GDN_DECAY_LOG, -20.0) == -20.0,
        "gdn_decay: a 30, dt_bias 0, A -exp(0) (LOG), floor -20: -20");
  check(gdn_decay(30.0, 0.0, -1.0, FLYX_GDN_DECAY_NEG_EXP, 0.0) == -30.0,
        "gdn_decay: a 30, dt_bias 0, A -1, no floor (decay_min 0): -30");
  check(gdn_decay(30.0, 0.0, -1.0, FLYX_GDN_DECAY_NEG_EXP, -0.0) == -30.0,
        "gdn_decay: decay_min -0 is no floor: -30");
  check(gdn_decay(15.0, 5.0, -1.0, FLYX_GDN_DECAY_NEG_EXP, -20.0) == -20.0,
        "gdn_decay: a 15, dt_bias 5 (A softplus(20) just below -20), floor -20: -20");
  // above the floor, and with none: A softplus(a + dt_bias), the plain gated delta net's bits
  bool same = true;
  for (const double a : {-3.0, -0.4, 0.0, 0.7, 2.5, 19.0, 25.0})
    for (const double dt : {-1.0, 0.0, 0.3})
      for (const double w : {-0.2, -1.5, 0.4}) {
        const double g_neg_exp = w * softplus(a + dt), g_log = -std::exp(w) * softplus(a + dt);
        for (const double decay_min : {0.0, -1e9}) {  // -1e9: a floor no g here reaches
          same = same && same_bits(gdn_decay(a, dt, w, FLYX_GDN_DECAY_NEG_EXP, decay_min), g_neg_exp);
          same = same && same_bits(gdn_decay(a, dt, w, FLYX_GDN_DECAY_LOG, decay_min), g_log);
        }
      }
  check(same, "gdn_decay above its floor or without one: A softplus(a + dt_bias), bit for bit");
}

void out_norms(std::mt19937_64& rng) {
  using flyx::ops::gdn_out_norm;
  {  // by hand: o (2, -2, 2, -2) has rms 2; eps 0; z 0, so the sigmoid gate is 1/2 and the SiLU gate 0
    const Vec o{2.0, -2.0, 2.0, -2.0}, z(4, 0.0), w{1.0, 2.0, 3.0, 4.0};
    Vec y(4);
    gdn_out_norm(o.data(), z.data(), w.data(), 4, 0.0, false, true, y.data());
    check(y == Vec{0.5, -1.0, 1.5, -2.0}, "gdn_out_norm, gate after the norm, by hand: (o / 2) w / 2");
    gdn_out_norm(o.data(), z.data(), w.data(), 4, 0.0, true, true, y.data());
    check(y == Vec{1.0, -2.0, 3.0, -4.0}, "gdn_out_norm, gate first, by hand: rmsnorm(o / 2) w = (o / 2) w");
    gdn_out_norm(o.data(), z.data(), nullptr, 4, 0.0, true, true, y.data());
    check(y == Vec{1.0, -1.0, 1.0, -1.0}, "gdn_out_norm without weights is no norm: o / 2");
    gdn_out_norm(o.data(), z.data(), w.data(), 4, 0.0, false, false, y.data());
    check(y == Vec{0.0, -0.0, 0.0, -0.0}, "gdn_out_norm, SiLU gate of 0: 0");
  }
  // random heads against the formulas written out
  constexpr int dv = 64;
  constexpr double eps = 1e-6;
  double err = 0;
  bool in_place = true;
  for (int rep = 0; rep < 20; ++rep) {
    const Vec o = random(dv, 3.0, rng), z = random(dv, 4.0, rng), w = random(dv, 1.5, rng);
    for (const bool gate_first : {false, true})
      for (const bool sigmoid_gate : {false, true}) {
        Vec want(dv), gated(dv), got(dv);
        auto act = [&](double v) { return sigmoid_gate ? 1.0 / (1.0 + std::exp(-v)) : v / (1.0 + std::exp(-v)); };
        const Vec& normed_in = gate_first ? gated : o;
        for (int j = 0; j < dv; ++j) gated[size_t(j)] = o[size_t(j)] * act(z[size_t(j)]);
        double ss = 0;
        for (const double e : normed_in) ss += e * e;
        const double rms = std::sqrt(ss / dv + eps);
        for (int j = 0; j < dv; ++j) {
          const double n = normed_in[size_t(j)] / rms * w[size_t(j)];
          want[size_t(j)] = gate_first ? n : n * act(z[size_t(j)]);
        }
        gdn_out_norm(o.data(), z.data(), w.data(), dv, eps, gate_first, sigmoid_gate, got.data());
        for (int j = 0; j < dv; ++j)
          err = std::max(err, std::abs(got[size_t(j)] - want[size_t(j)]) / (1.0 + std::abs(want[size_t(j)])));
        Vec y = o;  // y may be o
        gdn_out_norm(y.data(), z.data(), w.data(), dv, eps, gate_first, sigmoid_gate, y.data());
        in_place = in_place && same_bits(y, got);
      }
  }
  char max_err[32];
  std::snprintf(max_err, sizeof max_err, "%.3g", err);
  check(err <= 1e-14, std::string("gdn_out_norm, both orders, SiLU and sigmoid gates: the formulas written out (max "
                                  "error ") + max_err + ")");
  check(in_place, "gdn_out_norm in place (y = o): the bits of a separate y");
}

void channels() {
  bool same = true;
  for (const int nk : {1, 2, 16})
    for (const int rep : {1, 2, 3})
      for (const int updates : {0, 1, 2, 3}) {
        const int nv = nk * rep, dk = 128, dv = 64;
        flyx_gdn_block b{};
        b.nk = nk, b.nv = nv, b.dk = dk, b.dv = dv, b.updates = updates;
        flyx_state s{};
        s.kind = FLYX_STATE_GDN, s.nk = nk, s.nv = nv, s.dk = dk, s.dv = dv, s.updates = updates;
        const int c = flyx_gdn_conv_channels(nk, nv, dk, dv, updates), u = updates > 1 ? updates : 1;
        same = same && c == nk * dk + u * (nk * dk + nv * dv) && c == flyx_gdn_channels(&b) &&
               c == flyx_gdn_state_channels(&s);
      }
  check(same,
        "flyx_gdn_conv_channels: nk dk + u (nk dk + nv dv), u = max(updates, 1), the ABI's block and state helpers'");
  check(flyx_gdn_conv_channels(16, 32, 128, 128, 0) == 2 * 16 * 128 + 32 * 128,
        "flyx_gdn_conv_channels at updates 0: 2 nk dk + nv dv (the plain gated delta net)");
  check(flyx_gdn_conv_channels(24, 24, 128, 64, 3) == 16896 && flyx_gdn_conv_channels(40, 40, 128, 64, 3) == 28160,
        "flyx_gdn_conv_channels at updates 3, 24 and 40 heads of 128 and 64: 704 a head (16,896; 28,160)");
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  std::mt19937_64 rng(20261219);
  for (const int dk : {128, 32})
    for (const int dv : {64, 66, 3}) product_rows(dk, dv, rng);
  decays();
  out_norms(rng);
  channels();
  return flyx::test::finish("gdn_product_test");
}
