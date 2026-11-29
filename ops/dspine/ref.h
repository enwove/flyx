// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
//
// DSpine (backend_abi.h flyx_dspine_block; python/reference/flyx_ref/dspine.py): the code bridge's write after each
// of its layers and the walk that drafts from the last one, in float64.
//
// The write over a block's rows (row 0 the anchor), x_r a row's residual after the layer:
//   rms_r = sqrt(mean(x_r^2))
//   c_r   = sqrt(C) u_r / (|u_r| + eps), u_r = read (x_r / (rms_r + eps))          (r >= 1)
//   c_0   = sqrt(C) codebook[anchor]
//   m_r   = sigmoid(gate c_r + pred c_{r-1} + gate_bias) * (prev c_{r-1})           (r >= 1; m_0 = 0)
//   x_r  += rms_r write m_r
// The walk: with cand the head's candidates for the rows after the anchor (row t + 1's at cand[t K ..]), x_r, rms_r and
// g_r = gate c_r from before the last layer's write, draft t is the candidate maximising
//   score(t, e, k) = <x_{t+1} + rms_{t+1} write m(g_{t+1}, e), norm_w * head[cand[t K + k]]>
//                  = <x_{t+1}, norm_w * head[k]> + rms_{t+1} m(g_{t+1}, e) . (write^T (norm_w * head[k]))
// with e = sqrt(C) codebook[the draft before it] (the anchor for t = 0), m(g, e) = sigmoid(g + pred e + gate_bias) *
// (prev e); the first candidate on ties, in the second form (the base, then the message against each candidate's head
// row through write), as a backend computes it, every sender at once.  The products by read, gate, pred, prev and
// write (and write^T) are GEMMs on bf16 weights: each takes its input as bf16_gemm_input rounds it (K the input's
// length: hidden, code, rank; hidden for write^T's input norm_w * head[k]), or exact where the bridge is a model's
// with hyper-connections (DSpineBridge::exact), or as bf16x2_gemm_input does where it is a model's with routed
// experts (DSpineBridge::two); the rest is exact.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "ops/activation/ref.h"
#include "ops/linear/ref.h"

namespace flyx::ops {

// The bridge's weights, row-major in float64: codebook [vocab, code], gate / pred / prev [rank, code], gate_bias
// [rank].  exact: its GEMMs take their inputs exact, not as bf16_gemm_input rounds them: a model's with
// hyper-connections, whose bf16 GEMMs the engine takes on three bf16 parts (24 bits: a float32 row's values exactly);
// two: as two bf16 parts (bf16x2_gemm_input): a model's with routed experts.
struct DSpineBridge {
  int hidden = 0, code = 0, rank = 0;
  double eps = 0;
  const double *codebook = nullptr, *gate = nullptr, *pred = nullptr, *prev = nullptr, *gate_bias = nullptr;
  bool exact = false, two = false;
};

// A value of a bridge GEMM's input of length K as the GEMM takes it.
inline double dspine_input(const DSpineBridge& b, double v, int K) {
  return b.exact ? v : b.two ? bf16x2_gemm_input(v, K) : bf16_gemm_input(v, K);
}

// y[n] = sum_k W[n K + k] x[k], n < N: a GEMM of the bridge's on bf16 weights, x as it takes it (dspine_input).
inline void dspine_mv(const DSpineBridge& b, const double* W, int N, int K, const double* x, double* y) {
  std::vector<double> xr(x, x + K);
  for (double& v : xr) v = dspine_input(b, v, K);
  for (int n = 0; n < N; ++n) {
    double s = 0;
    for (int k = 0; k < K; ++k) s += W[size_t(n) * size_t(K) + size_t(k)] * xr[size_t(k)];
    y[n] = s;
  }
}

inline double dspine_rms(const double* x, int H) {
  double s = 0;
  for (int h = 0; h < H; ++h) s += x[h] * x[h];
  return std::sqrt(s / H);
}

// A row's code from u = read (x / (rms + eps)), in place: sqrt(code) u / (|u| + eps).
inline void dspine_code_of(const DSpineBridge& b, double* u) {
  double n2 = 0;
  for (int i = 0; i < b.code; ++i) n2 += u[i] * u[i];
  const double f = std::sqrt(double(b.code)) / (std::sqrt(n2) + b.eps);
  for (int i = 0; i < b.code; ++i) u[i] *= f;
}

// A row's code from its residual x (rms its rms), through the layer's read [code, hidden].
inline void dspine_code(const DSpineBridge& b, const double* read, const double* x, double rms, double* c) {
  std::vector<double> xn(size_t(b.hidden));
  for (int h = 0; h < b.hidden; ++h) xn[size_t(h)] = x[h] / (rms + b.eps);
  dspine_mv(b, read, b.code, b.hidden, xn.data(), c);
  dspine_code_of(b, c);
}

// A token's code: sqrt(code) codebook[token].
inline void dspine_token_code(const DSpineBridge& b, int32_t token, double* c) {
  const double f = std::sqrt(double(b.code));
  for (int i = 0; i < b.code; ++i) c[i] = f * b.codebook[size_t(token) * size_t(b.code) + size_t(i)];
}

// The message to a row of gate projection g (gate c_r) from its sender's pred e and prev e (sp, sv).
inline void dspine_message_of(const DSpineBridge& b, const double* g, const double* sp, const double* sv, double* m) {
  for (int i = 0; i < b.rank; ++i) m[i] = sigmoid(g[i] + sp[i] + b.gate_bias[i]) * sv[i];
}

// The message to a row of gate projection g (gate c_r) from a sender's code e.
inline void dspine_message(const DSpineBridge& b, const double* g, const double* e, double* m) {
  std::vector<double> sp(size_t(b.rank)), sv(size_t(b.rank));
  dspine_mv(b, b.pred, b.rank, b.code, e, sp.data());
  dspine_mv(b, b.prev, b.rank, b.code, e, sv.data());
  dspine_message_of(b, g, sp.data(), sv.data(), m);
}

// A layer's write on `rows` rows x [rows, hidden] in place (read [code, hidden], write [hidden, rank] the layer's).
// Out when given: every row's rms [rows] and gate projection g [rows, rank], and x as it was [rows, hidden].
inline void dspine_write(const DSpineBridge& b, const double* read, const double* write, int32_t anchor, int rows,
                         double* x, double* rms_out = nullptr, double* g_out = nullptr, double* x_before = nullptr) {
  const int H = b.hidden, C = b.code, R = b.rank;
  std::vector<double> rms(static_cast<size_t>(rows)), code(size_t(rows) * C), g(size_t(rows) * R),
      m(static_cast<size_t>(R)), d(static_cast<size_t>(H));
  for (int r = 0; r < rows; ++r) {
    rms[size_t(r)] = dspine_rms(x + size_t(r) * H, H);
    if (r == 0) dspine_token_code(b, anchor, code.data());
    else dspine_code(b, read, x + size_t(r) * H, rms[size_t(r)], code.data() + size_t(r) * C);
    dspine_mv(b, b.gate, R, C, code.data() + size_t(r) * C, g.data() + size_t(r) * R);
  }
  if (x_before) std::copy(x, x + size_t(rows) * H, x_before);
  for (int r = rows - 1; r >= 1; --r) {  // each row from its sender's code, which the write does not change
    dspine_message(b, g.data() + size_t(r) * R, code.data() + size_t(r - 1) * C, m.data());
    dspine_mv(b, write, H, R, m.data(), d.data());
    for (int h = 0; h < H; ++h) x[size_t(r) * H + h] += rms[size_t(r)] * d[size_t(h)];
  }
  if (rms_out) std::copy(rms.begin(), rms.end(), rms_out);
  if (g_out) std::copy(g.begin(), g.end(), g_out);
}

// write^T s [rank] for a candidate's head row as the norm scales it, s = norm_w * head[k] [hidden]: a GEMM on s (write
// [hidden, rank] the last layer's, its transpose the weight), s as it takes it (dspine_input).
inline void dspine_through_write(const DSpineBridge& b, const double* write, const double* s, double* tg) {
  const int H = b.hidden, R = b.rank;
  std::vector<double> sr(s, s + H);
  for (double& v : sr) v = dspine_input(b, v, H);
  for (int r = 0; r < R; ++r) {
    double t = 0;
    for (int h = 0; h < H; ++h) t += write[size_t(h) * size_t(R) + size_t(r)] * sr[size_t(h)];
    tg[r] = t;
  }
}

// score(t, e, k) above for one row from its message m (from the sender's code) and the candidate's s = norm_w *
// head[k] [hidden] and write^T s (tg): <x, s> + rms m . tg, x and rms the row's from before the last write.
inline double dspine_score_of(const DSpineBridge& b, const double* x, double rms, const double* m, const double* s,
                              const double* tg) {
  double base = 0, msg = 0;
  for (int h = 0; h < b.hidden; ++h) base += x[h] * s[h];
  for (int r = 0; r < b.rank; ++r) msg += m[r] * tg[r];
  return base + rms * msg;
}

// score(t, e, k) above for one row: x, rms and g the row's from before the last write, e the sender's code, hk the
// candidate's head row [hidden]; write the last layer's [hidden, rank], nw the final norm's weight.
inline double dspine_score(const DSpineBridge& b, const double* write, const double* nw, const double* x, double rms,
                           const double* g, const double* e, const double* hk) {
  std::vector<double> s(static_cast<size_t>(b.hidden)), m(static_cast<size_t>(b.rank)), tg(m.size());
  for (int h = 0; h < b.hidden; ++h) s[size_t(h)] = nw[h] * hk[h];
  dspine_message(b, g, e, m.data());
  dspine_through_write(b, write, s.data(), tg.data());
  return dspine_score_of(b, x, rms, m.data(), s.data(), tg.data());
}

// The walk's n drafts (rows 1..n of the block): x [n + 1, hidden], rms [n + 1] and g [n + 1, rank] from before the
// last write (row 0 the anchor's), cand [n, k]; head_row(token) the head's row of a token [hidden].  scores [n, k]
// out when given: each row's scores after the draft before it.
template <class HeadRow>
void dspine_walk(const DSpineBridge& b, const double* write, const double* nw, const double* x, const double* rms,
                 const double* g, const int32_t* cand, int k, int n, int32_t anchor, HeadRow head_row,
                 int32_t* drafts, double* scores = nullptr) {
  const int H = b.hidden, R = b.rank;
  std::vector<double> e(size_t(b.code));
  int32_t prev = anchor;
  for (int t = 0; t < n; ++t) {
    dspine_token_code(b, prev, e.data());
    int best = 0;
    double best_score = 0;
    for (int c = 0; c < k; ++c) {
      const double s = dspine_score(b, write, nw, x + size_t(t + 1) * H, rms[t + 1], g + size_t(t + 1) * R,
                                    e.data(), head_row(cand[size_t(t) * k + c]));
      if (scores) scores[size_t(t) * k + c] = s;
      if (c == 0 || s > best_score) best = c, best_score = s;
    }
    prev = cand[size_t(t) * k + best];
    drafts[t] = prev;
  }
}

}  // namespace flyx::ops
