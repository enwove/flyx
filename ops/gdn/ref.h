// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Gated DeltaNet and Mamba-2: the causal depthwise conv before the mixer, and
// the gated delta rule or the selective state space's, one row at a time; the
// gated delta product (ABI 142, NemoChonk's mixer), u delta steps a token, and
// a value head's gated norm.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>

#include "flyx/backend_abi.h"
#include "ops/activation/ref.h"
#include "ops/norm/ref.h"

namespace flyx::ops {

// A gated delta net's convolved channels (ABI 142): nk dk + u (nk dk + nv dv), u = max(updates, 1).
inline int gdn_channels(int nk, int nv, int dk, int dv, int updates) {
  const int u = updates > 1 ? updates : 1;
  return nk * dk + u * (nk * dk + nv * dv);
}

// A value head's decay exponent: g = A softplus(a + dt_bias), A = decay_w (FLYX_GDN_DECAY_NEG_EXP) or -exp(decay_w)
// (FLYX_GDN_DECAY_LOG); then max(g, decay_min) where decay_min < 0 (ABI 142), else g.
inline double gdn_decay(double a, double dt_bias, double decay_w, int decay_kind, double decay_min) {
  const double A = decay_kind == FLYX_GDN_DECAY_NEG_EXP ? decay_w : -std::exp(decay_w);
  const double g = A * softplus(a + dt_bias);
  return decay_min < 0.0 ? std::max(g, decay_min) : g;
}

// Causal depthwise conv over the window [prev (k-1) rows | this row], then SiLU.
// window: (k-1) rows of `dim`; row: this row's input; w: [dim, k]; b: [dim] added before SiLU, null for none.
inline void conv_row(const double* window, const double* row, const double* w, int dim, int k, double* out,
                     const double* b = nullptr) {
  for (int c = 0; c < dim; ++c) {
    double acc = 0;
    for (int j = 0; j < k - 1; ++j) acc += window[size_t(j) * dim + c] * w[size_t(c) * k + j];
    acc += row[c] * w[size_t(c) * k + k - 1];
    out[c] = silu(b ? acc + b[c] : acc);
  }
}

// Shift the window by one row.
inline void conv_push(double* window, const double* row, int dim, int k) {
  if (k <= 1) return;
  std::memmove(window, window + dim, sizeof(double) * size_t(k - 2) * dim);
  std::memcpy(window + size_t(k - 2) * dim, row, sizeof(double) * dim);
}

// gdn_row() for rows j0 .. j0 + J - 1 of the state, side by side: the CPU overlaps their sums (each still runs over
// i in order, so every row gets the bits it gets alone).
template <int J>
inline void gdn_rows(double* S, const double* q, const double* k, const double* v, double beta, double decay, int dk,
                     int j0, double* out) {
  double* s[J];
  double mem[J] = {}, delta[J], o[J] = {};
  for (int j = 0; j < J; ++j) s[j] = S + size_t(j0 + j) * dk;
  for (int i = 0; i < dk; ++i)
    for (int j = 0; j < J; ++j) {
      s[j][i] *= decay;
      mem[j] += s[j][i] * k[i];
    }
  for (int j = 0; j < J; ++j) delta[j] = (v[j0 + j] - mem[j]) * beta;
  for (int i = 0; i < dk; ++i)
    for (int j = 0; j < J; ++j) {
      s[j][i] += k[i] * delta[j];
      o[j] += s[j][i] * q[i];
    }
  if (out)
    for (int j = 0; j < J; ++j) out[j0 + j] = o[j];
}

// Gated delta rule, one row, one value head.  S is [dv][dk] (column-major in
// the usual math: S[j][i] = state[i][j]).  q already includes 1/sqrt(dk).
// Per row j of S: s *= e^g; mem = s . k; delta = (v[j] - mem) beta; s += k delta; out[j] = s . q.
inline void gdn_row(double* S, const double* q, const double* k, const double* v, double beta, double g, int dk,
                    int dv, double* out) {
  const double decay = std::exp(g);
  int j = 0;
  for (; j + 4 <= dv; j += 4) gdn_rows<4>(S, q, k, v, beta, decay, dk, j, out);
  for (; j < dv; ++j) gdn_rows<1>(S, q, k, v, beta, decay, dk, j, out);
}

// Mamba-2's selective state space, one row, one head of dv channels over the same state [dv][dk].  k: the head's
// group's B, q: its C, v: the head's x, g = -exp(A_log) dt, D the head's skip.
// Per row j of S: s = s e^g + k (v[j] dt); out[j] = s . q + D v[j].
inline void ssm_row(double* S, const double* q, const double* k, const double* v, double dt, double g, double D, int dk,
                    int dv, double* out) {
  const double decay = std::exp(g);
  for (int j = 0; j < dv; ++j) {
    double* s = S + size_t(j) * dk;
    const double delta = v[j] * dt;
    double o = 0;
    for (int i = 0; i < dk; ++i) {
      s[i] = s[i] * decay + k[i] * delta;
      if (out) o += s[i] * q[i];
    }
    if (out) out[j] = o + D * v[j];
  }
}

// Mamba-2's output gate and norm of one row: y = w * rmsnorm(o * silu(z)), the norm over each of `groups` equal runs
// of the n channels.
inline void ssm_gated_norm(const double* o, const double* z, const double* w, int n, int groups, double eps,
                           double* y) {
  const int len = n / groups;
  for (int g = 0; g < groups; ++g) {
    double ss = 0;
    for (int c = g * len; c < (g + 1) * len; ++c) {
      y[c] = o[c] * silu(z[c]);
      ss += y[c] * y[c];
    }
    const double inv = 1.0 / std::sqrt(ss / len + eps);
    for (int c = g * len; c < (g + 1) * len; ++c) y[c] *= inv * w[c];
  }
}

// The gated delta product (ABI 142), one row, one value head: the state decays once by e^g, then takes u >= 1 delta
// steps (k[j], v[j], beta[j], j = 0 .. u-1) in order; out reads the state after the last (null: no output, as a fold
// replays a row; q is still read).  k [u][dk], v [u][dv], q already times 1/sqrt(dk).  Written as gdn_row(S, q, k_j,
// v_j, beta_j, j == 0 ? g : 0, dk, dv, j == u-1 ? out : nullptr): e^0 is 1 exactly, so at u = 1 it is gdn_row, and
// it is gdn_row over u rows whose decays are g, 0, .., 0 (a CUDA prefill's pseudo-rows).
inline void gdn_product_row(double* S, const double* q, const double* k, const double* v, const double* beta,
                            double g, int u, int dk, int dv, double* out) {
  for (int j = 0; j < u; ++j)
    gdn_row(S, q, k + size_t(j) * dk, v + size_t(j) * dv, beta[j], j == 0 ? g : 0.0, dk, dv,
            j == u - 1 ? out : nullptr);
}

// A value head's output with its gate (ABI 142): gate_first: y = rmsnorm(o act(z); w, eps); else rmsnorm(o; w, eps)
// act(z) (the gate after the norm, every gated delta net before ABI 142).  act silu, or sigmoid where sigmoid_gate;
// w the head's dv weights (null: no norm, y = o act(z)).  y may be o.
inline void gdn_out_norm(const double* o, const double* z, const double* w, int dv, double eps, bool gate_first,
                         bool sigmoid_gate, double* y) {
  auto act = [sigmoid_gate](double v) { return sigmoid_gate ? sigmoid(v) : silu(v); };
  if (gate_first) {
    for (int j = 0; j < dv; ++j) y[j] = o[j] * act(z[j]);
    if (w) rmsnorm(y, w, dv, eps, 0.0, y);
    return;
  }
  if (w) rmsnorm(o, w, dv, eps, 0.0, y);
  else if (y != o) std::copy(o, o + dv, y);
  for (int j = 0; j < dv; ++j) y[j] *= act(z[j]);
}

}  // namespace flyx::ops
