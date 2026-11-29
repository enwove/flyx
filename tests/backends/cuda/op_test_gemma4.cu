// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Gemma 4's pieces against the float64 reference: a norm after a projection added to the residual and the layer's
// scalar (norm_add), the embedding's scale (scale_rows), GELU's tanh form in the gated rows (swiglu), and attn_prep
// on its global layers (v as k's projection, normed without a weight; proportional rotary from the table its bind
// makes: a quarter of the head turned at the whole head's frequencies) and its sliding ones (v normed); its experts
// (26B-A4B): the routed weights times each expert's scale (moe_route) and GELU (tanh) of the gate times up, on bf16,
// Q8_0 and NVFP4 experts, gate and up of the last over scales of their own as GGML's NVFP4 stores them.
#include "tests/backends/cuda/op_test.cuh"

#include "ops/activation/ref.h"
#include "ops/draft/ref.h"
#include "ops/dtype/ggml.h"
#include "ops/dtype/ref.h"
#include "ops/moe/ref.h"
#include "ops/norm/ref.h"
#include "ops/per_layer/ref.h"
#include "ops/rope/ref.h"

namespace flyx::optest {
namespace {

constexpr int kPrefills = 8;  // attention()'s splits in a prefill pass (backend.h kPrefillSplits)

// x = (x + rmsnorm(y) w) * s over rows 1 and 20 (a row's bits whatever the rows), with and without the scalar.
void norm_add_case() {
  const int n = 3840, rows = 20;
  seed("gemma4_norm_add", n, rows);
  const Vec x = randv(size_t(rows) * n, 4.0), y = randv(size_t(rows) * n, 30.0), w = randv(n, 0.5);
  const double s = 0.6182;
  float* dw = up(w);
  float* ds = up(Vec{s});
  for (const bool scaled : {false, true}) {
    Vec want(x.size()), normed(n);
    for (int r = 0; r < rows; ++r) {
      ops::rmsnorm(&y[size_t(r) * n], w.data(), n, 1e-6, 0.0, normed.data());
      for (int c = 0; c < n; ++c)
        want[size_t(r) * n + c] = (float(x[size_t(r) * n + c]) + normed[size_t(c)]) * (scaled ? float(s) : 1.0);
    }
    float *dx = up(x), *dy = up(y), *dx1 = up(Vec(x.begin(), x.begin() + n));
    norm_add(dx, n, dy, n, dw, 0.f, 1e-6f, scaled ? ds : nullptr, rows, n, 0);
    norm_add(dx1, n, dy, n, dw, 0.f, 1e-6f, scaled ? ds : nullptr, 1, n, 0);
    const Vec got = down(dx, x.size());
    expect(std::string("norm_add") + (scaled ? ", times the layer's scalar" : ""), got, want, 1e-5);
    expect(std::string("norm_add") + (scaled ? ", times the layer's scalar" : "") + ": a row alone, the same bits",
           down(dx1, size_t(n)), Vec(got.begin(), got.begin() + n), 0);
    for (void* p : {static_cast<void*>(dx), static_cast<void*>(dy), static_cast<void*>(dx1)}) CK(cudaFree(p));
  }
  CK(cudaFree(dw));
  CK(cudaFree(ds));
}

// x *= s: each value the float32 product; on a Launch (lora_down's, launched after the kernel before it) the same.
void scale_rows_case() {
  const int n = 2560, rows = 7, ld = n + 5;
  seed("gemma4_scale_rows", n, rows);
  Vec x = randv(size_t(rows) * ld, 2.0);
  for (double& v : x) v = float(v);
  const float s = 50.5f;  // bf16(sqrt(2560))
  Vec want = x;
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < n; ++c) want[size_t(r) * ld + c] = double(float(x[size_t(r) * ld + c]) * s);
  float *dx = up(x), *dx_dependent = up(x);
  scale_rows(dx, ld, n, s, rows, 0);
  scale_rows(dx_dependent, ld, n, s, rows, TL);
  expect("scale_rows: the float32 products, the columns past n kept", down(dx, x.size()), want, 0);
  expect("scale_rows on a Launch (a dependent launch): the same", down(dx_dependent, x.size()), want, 0);
  CK(cudaFree(dx));
  CK(cudaFree(dx_dependent));
}

// act(gate) * up, both activations, against float64 (the float32 functions' error).
void glu_act_case() {
  const int I = 1536, rows = 3, ld = 2 * I + 8;
  seed("gemma4_glu_act", I, rows);
  const Vec gu = randv(size_t(rows) * ld, 3.0);
  float* dgu = up(gu);
  float* dout = dev<float>(size_t(rows) * I);
  for (const int act : {FLYX_MOE_SWIGLU, FLYX_MOE_GELU_TANH}) {
    Vec want(size_t(rows) * I);
    for (int r = 0; r < rows; ++r)
      for (int i = 0; i < I; ++i) {
        const double g = float(gu[size_t(r) * ld + i]), u = float(gu[size_t(r) * ld + I + i]);
        want[size_t(r) * I + i] = ops::glu_act(act, g) * u;
      }
    swiglu(dgu, ld, I, dout, I, rows, 0, act);
    expect(act == FLYX_MOE_GELU_TANH ? "GELU (tanh) gated rows" : "SiLU gated rows", down(dout, want.size()), want,
           2e-6);
  }
  CK(cudaFree(dgu));
  CK(cudaFree(dout));
}

// attn_prep as Gemma 4's layers run it.  global: q|k rows only (v is k's projection), proportional rotary of rot_dim
// over hd from its table, q and k normed with weights; sliding: q|k|v, plain rotary.  v normed without a weight at
// k's eps either way.  Positions near 10^5.
void prep_case(bool global) {
  const int nh = 4, nkv = global ? 1 : 2, hd = global ? 512 : 256, rot = global ? 128 : hd, R = 3;
  const double theta = global ? 1e6 : 1e4, eps = 1e-6;
  seed("gemma4_prep", global, nh, nkv, hd);
  const int ld = (nh + (global ? 1 : 2) * nkv) * hd, k_off = nh * hd, v_off = global ? k_off : (nh + nkv) * hd;
  const Vec qkv = randv(size_t(R) * ld, 2.0), qw = randv(hd, 0.3), kw = randv(hd, 0.3);
  std::vector<double> inv(size_t(hd / 2));
  if (global) ops::proportional_inv_freq(theta, hd, rot, inv.data());
  else for (int i = 0; i < hd / 2; ++i) inv[size_t(i)] = 1.0 / std::pow(theta, 2.0 * i / hd);
  const int base = 100000;
  Vec want_q(size_t(R) * nh * hd), want_k(size_t(R) * nkv * hd), want_v(size_t(R) * nkv * hd);
  for (int r = 0; r < R; ++r) {
    for (int h = 0; h < nh + nkv; ++h) {
      const bool q = h < nh;
      const double* src = &qkv[size_t(r) * ld + (q ? 0 : k_off) + (q ? h : h - nh) * hd];
      Vec y(hd);
      ops::rmsnorm(src, q ? qw.data() : kw.data(), hd, eps, 0.0, y.data());
      ops::rope_with(y.data(), base + r, inv.data(), hd);
      std::copy(y.begin(), y.end(), q ? want_q.begin() + ptrdiff_t(r * nh + h) * hd
                                      : want_k.begin() + ptrdiff_t(r * nkv + h - nh) * hd);
    }
    for (int j = 0; j < nkv; ++j)
      ops::rmsnorm(&qkv[size_t(r) * ld + v_off + j * hd], nullptr, hd, eps, 0.0, &want_v[(size_t(r) * nkv + j) * hd]);
  }
  double* d_inv = nullptr;
  if (global) {
    d_inv = dev<double>(inv.size());
    CK(cudaMemcpy(d_inv, inv.data(), inv.size() * sizeof(double), cudaMemcpyHostToDevice));
  }
  float *d_qkv = up(qkv), *d_qw = up(qw), *d_kw = up(kw), *d_q = dev<float>(want_q.size());
  const size_t cells = size_t(base + R) * nkv * hd;
  kv16 *k16 = dev<kv16>(cells), *v16 = dev<kv16>(cells);
  DevParams P{};
  P.position = base;
  DevParams* dP = dev<DevParams>(1);
  CK(cudaMemcpy(dP, &P, sizeof(P), cudaMemcpyHostToDevice));
  KvRef kv{k16, v16, nullptr, nullptr};
  if (!global) rope_register(theta, hd);
  attn_prep(d_qkv, ld, 0, k_off, v_off, d_qw, d_kw, 0.f, float(eps), theta, hd, nh, nkv, hd, R, dP, kPosPosition,
            false, d_q, kv, 0, 0, nullptr, 0, CanvasKeys{}, MRoPE{}, d_inv, nullptr, nullptr, float(eps));
  const std::string what = global ? "global layer (proportional rotary, v from k)" : "sliding layer";
  expect(what + ": q", down(d_q, want_q.size()), want_q, 2e-6);
  auto cache = [&](const kv16* c) {
    std::vector<kv16> h(size_t(R) * nkv * hd);
    CK(cudaMemcpy(h.data(), c + size_t(base) * nkv * hd, h.size() * sizeof(kv16), cudaMemcpyDeviceToHost));
    Vec v(h.size());
    for (size_t i = 0; i < h.size(); ++i) v[i] = __half2float(h[i]);
    return v;
  };
  expect(what + ": k (binary16 cache)", cache(k16), want_k, 1e-3);
  expect(what + ": v normed without a weight (binary16 cache)", cache(v16), want_v, 1e-3);
  if (d_inv) CK(cudaFree(d_inv));
  for (void* p : {static_cast<void*>(d_qkv), static_cast<void*>(d_qw), static_cast<void*>(d_kw),
                  static_cast<void*>(d_q), static_cast<void*>(k16), static_cast<void*>(v16), static_cast<void*>(dP)})
    CK(cudaFree(p));
}

// Head dim 512 (Gemma 4's global layers) in a prefill pass: the tensor-core kernel (two warps a row's 16, each half of
// the head's dims), against float64 on the binary16 cache; a row's result whatever row its pass starts at (key tiles
// on absolute positions), and over windows of keys (host caches) the one pass's bits.
void prefill_512_case() {
  const int nh = 16, nkv = 2, hd = 512, rows = 70, ctx = 200;
  seed("gemma4_prefill_512", nh, nkv, hd, rows, ctx);
  const int cap = ctx + rows + 16;
  const float scale = float(1.0 / std::sqrt(double(hd)));  // (expect_windows's)
  Vec q = randv(size_t(rows) * nh * hd, 0.08 * std::sqrt(double(hd)));
  Vec Kc = randv(size_t(cap) * nkv * hd), Vc = randv(size_t(cap) * nkv * hd);
  round_f16(Kc);
  round_f16(Vc);
  float *dq = up(q), *dout = dev<float>(q.size()), *dsplit = dev<float>(q.size());
  kv16 *dK = up_f16(Kc), *dV = up_f16(Vc);
  DevParams P{};
  P.position = ctx;
  DevParams* dP = dev<DevParams>(1);
  CK(cudaMemcpy(dP, &P, sizeof(P), cudaMemcpyHostToDevice));
  float* part = dev<float>(attention_partial_floats(FLYX_MAX_ROWS, nh, hd, kPrefills));
  const KvRef kv{dK, dV, nullptr, nullptr};
  attention(dq, kv, nh, nkv, hd, rows, true, 0, scale, dP, nullptr, 0, dout, nh * hd, part, kPrefills, TL);
  const int cut = 37;  // the same rows in two passes, the second starting at row cut
  attention(dq, kv, nh, nkv, hd, cut, true, 0, scale, dP, nullptr, 0, dsplit, nh * hd, part, kPrefills, TL);
  attention(dq + size_t(cut) * nh * hd, kv, nh, nkv, hd, rows - cut, true, 0, scale, dP, nullptr, 0,
            dsplit + size_t(cut) * nh * hd, nh * hd, part, kPrefills, TL, cut);
  Vec want(q.size());
  for (int r = 0; r < rows; ++r)
    for (int h = 0; h < nh; ++h) {
      const int kvh = h / (nh / nkv), last = ctx + r;
      std::vector<double> sc(size_t(last) + 1);
      double mx = -1e300;
      for (int k = 0; k <= last; ++k) {
        double d = 0;
        for (int c = 0; c < hd; ++c)
          d += double(float(q[(size_t(r) * nh + h) * hd + c])) * Kc[(size_t(k) * nkv + kvh) * hd + c];
        sc[size_t(k)] = d *= scale;
        mx = std::max(mx, d);
      }
      double sum = 0;
      for (double& v : sc) sum += (v = std::exp(v - mx));
      for (int c = 0; c < hd; ++c) {
        double o = 0;
        for (int k = 0; k <= last; ++k) o += sc[size_t(k)] * Vc[(size_t(k) * nkv + kvh) * hd + c];
        want[(size_t(r) * nh + h) * hd + c] = o / sum;
      }
    }
  const Vec got = down(dout, q.size());
  expect("head dim 512, a prefill pass of 70 rows on tensor cores", got, want, 2e-3);
  expect("head dim 512: a row's result whatever row its pass starts at", down(dsplit, q.size()), got, 0);
  expect_windows<kv16>("head dim 512", dq, dK, dV, nullptr, nullptr, nh, nkv, hd, rows, ctx + rows, dP, nullptr, 0,
                       got);
  for (void* p : {static_cast<void*>(dq), static_cast<void*>(dout), static_cast<void*>(dsplit), static_cast<void*>(dK),
                  static_cast<void*>(dV), static_cast<void*>(dP), static_cast<void*>(part)})
    CK(cudaFree(p));
}

// Per-layer inputs (E2B, E4B): each of a row's layers' dim-wide slices normed alone, the table row times its scale
// added, the sum times the mix (ops::per_layer_input_row, on the float32 values the kernel takes); a row alone gives
// a pass's bits.
void per_layer_inputs_case() {
  const int rows = 5, layers = 3, dim = 256, W = layers * dim, ldy = W + 3, ldp = W;
  seed("gemma4_per_layer_inputs", rows, layers, dim);
  Vec y = randv(size_t(rows) * ldy, 3.0), t = randv(size_t(rows) * ldp, 1.0), w = randv(dim, 0.5);
  for (Vec* v : {&y, &t, &w})
    for (double& e : *v) e = float(e);
  const float ts = 16.f, mix = 0.70710677f, eps = 1e-6f;
  Vec want(size_t(rows) * ldp);
  for (int r = 0; r < rows; ++r)
    ops::per_layer_input_row(&y[size_t(r) * ldy], &t[size_t(r) * ldp], layers, dim, w.data(), 0.0, eps, ts, mix,
                             &want[size_t(r) * ldp]);
  float *dy = up(y), *dp = up(t), *dp1 = up(Vec(t.begin(), t.begin() + ldp)), *dw = up(w);
  per_layer_inputs(dy, ldy, dp, ldp, layers, dim, dw, 0.f, eps, ts, mix, rows, 0);
  per_layer_inputs(dy, ldy, dp1, ldp, layers, dim, dw, 0.f, eps, ts, mix, 1, 0);
  const Vec got = down(dp, want.size());
  expect("per_layer_inputs", got, want, 1e-5);
  expect("per_layer_inputs: a row alone, the same bits", down(dp1, size_t(ldp)), Vec(got.begin(), got.begin() + ldp),
         0);
  for (void* q : {static_cast<void*>(dy), static_cast<void*>(dp), static_cast<void*>(dp1), static_cast<void*>(dw)})
    CK(cudaFree(q));
}

// An MLP's per-layer gate: g = act(g) * p, GELU (tanh) and SiLU (ops::per_layer_gate).
void per_layer_gate_case() {
  const int rows = 6, dim = 256, ldg = 300, ldp = 1024;
  seed("gemma4_per_layer_gate", rows, dim);
  const Vec g = randv(size_t(rows) * ldg, 4.0), p = randv(size_t(rows) * ldp, 2.0);
  for (const int act : {FLYX_MOE_GELU_TANH, FLYX_MOE_SWIGLU}) {
    Vec want(g.size());
    for (size_t i = 0; i < g.size(); ++i) want[i] = float(g[i]);
    for (int r = 0; r < rows; ++r)
      for (int k = 0; k < dim; ++k) {
        const double v = float(g[size_t(r) * ldg + k]);
        want[size_t(r) * ldg + k] = ops::per_layer_gate(act, v, float(p[size_t(r) * ldp + k]));
      }
    float *dg = up(g), *dp = up(p);
    per_layer_gate(dg, ldg, dp, ldp, dim, act, rows, 0);
    expect(std::string("per_layer_gate ") + (act == FLYX_MOE_GELU_TANH ? "GELU (tanh)" : "SiLU") +
               ", the columns past dim kept",
           down(dg, want.size()), want, 1e-5);
    CK(cudaFree(dg));
    CK(cudaFree(dp));
  }
}

// The assistant's clustered head (E2B, E4B): its clusters' tokens in turn (ops::cluster_candidates), each scored
// against the bf16 head in float32, the chosen positions mapped back to tokens.
void cluster_head_case() {
  const int V = 512, H = 64, clusters_n = 16, top_k = 4, per = V / clusters_n, C = top_k * per;
  seed("gemma4_cluster_head", V, H, clusters_n);
  Vec head = randv(size_t(V) * H, 0.5), x = randv(H, 1.0);
  round_bf16(head);
  std::vector<int> order(V), clusters = {3, 11, 0, 7};
  for (int i = 0; i < V; ++i) order[size_t(i)] = (i * 37 + 5) % V;
  bf16* dh = up_bf16(head);
  float* dx = up(x);
  int *dorder = dev<int>(V), *dcl = dev<int>(top_k), *dcand = dev<int>(C), *dpos = dev<int>(3), *dids = dev<int>(3);
  float* dscore = dev<float>(C);
  CK(cudaMemcpy(dorder, order.data(), V * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dcl, clusters.data(), top_k * 4, cudaMemcpyHostToDevice));
  cluster_candidates(dcl, top_k, dorder, per, dcand, 0);
  gather_logits(dh, H, dcand, C, dx, dscore, 0);
  std::vector<int> cand(C), want_cand(C), pos = {5, 0, C - 1}, ids(3);
  CK(cudaMemcpy(cand.data(), dcand, C * 4, cudaMemcpyDeviceToHost));
  ops::cluster_candidates(clusters.data(), top_k, order.data(), per, want_cand.data());
  CK(cudaMemcpy(dpos, pos.data(), 3 * 4, cudaMemcpyHostToDevice));
  map_ids(dpos, dcand, 3, dids, 0);
  CK(cudaMemcpy(ids.data(), dids, 3 * 4, cudaMemcpyDeviceToHost));
  bool same = cand == want_cand;
  Vec want(C);
  for (int c = 0; c < C; ++c) {
    double l = 0;
    for (int k = 0; k < H; ++k) l += head[size_t(cand[size_t(c)]) * H + k] * float(x[size_t(k)]);
    want[size_t(c)] = l;
  }
  for (int i = 0; i < 3; ++i) same = same && ids[size_t(i)] == cand[size_t(pos[size_t(i)])];
  std::printf("  %s cluster_candidates, map_ids: the clusters' tokens in turn\n", same ? "ok  " : "FAIL");
  if (!same) ++g_fail;
  expect("gather_logits", down(dscore, size_t(C)), want, 1e-5);
  for (void* q : {static_cast<void*>(dh), static_cast<void*>(dx), static_cast<void*>(dorder), static_cast<void*>(dcl),
                  static_cast<void*>(dcand), static_cast<void*>(dpos), static_cast<void*>(dids),
                  static_cast<void*>(dscore)})
    CK(cudaFree(q));
}

// moe_route as Gemma 4's router runs it (26B-A4B: the top 8 of 128 experts): a softmax over every expert, the top_k
// normalized, each weight times its expert's scale (expert_scale), against ops::moe_route.
void moe_route_case() {
  const int R = 9, E = 128, top_k = 8;
  seed("gemma4_moe_route", R, E, top_k);
  Vec logits = randv(size_t(R) * E, 2.0), scale = randv(size_t(E), 0.5);
  for (double& v : logits) v = float(v);
  for (double& s : scale) s = float(std::exp(s));
  std::vector<int> want_i(size_t(R) * top_k);
  Vec want_w(size_t(R) * top_k);
  for (int r = 0; r < R; ++r)
    ops::moe_route(&logits[size_t(r) * E], nullptr, E, top_k, false, true, 0.0, 1.0, &want_i[size_t(r) * top_k],
                   &want_w[size_t(r) * top_k], scale.data());
  float *dl = up(logits), *ds = up(scale), *dw = dev<float>(want_w.size());
  int* di = dev<int>(want_i.size());
  moe_route(dl, nullptr, R, E, top_k, false, true, 0.f, 1.f, di, dw, TL, nullptr, ds);
  const bool same = down_i(di, want_i.size()) == want_i;
  std::printf("  %-4s %-48s\n", same ? "ok" : "FAIL", "moe_route times each expert's scale: the experts");
  g_fail += !same;
  expect("moe_route times each expert's scale: the weights", down(dw, want_w.size()), want_w, 1e-5);
  for (void* p : {static_cast<void*>(dl), static_cast<void*>(ds), static_cast<void*>(dw), static_cast<void*>(di)})
    CK(cudaFree(p));
}

// The experts a case runs: bf16; GGML's Q8_0 with 8-bit inputs (FLYX_ACT_Q8); NVFP4 with gate and up over
// per-expert scales of their own, as GGML's NVFP4 experts store them, stacked under gate's as the bind stacks them.
enum class Experts { bf16, q8_0, nvfp4_apart };

// Random NVFP4 experts [E][N][K] as the kernels read them (ExpertMat q and s; rs is the caller's): e2m1 codes and an
// e4m3 scale near 1 for each 16 values; their values in float64, without rs.
void nvfp4_experts(int E, int N, int K, ExpertMat* w, Vec* f64) {
  std::uniform_int_distribution<int> code_pair(0, 255), block_scale(0x30, 0x3F);  // e4m3 0.5 .. 1.875
  std::vector<uint8_t> q(size_t(E) * N * (K / 2)), s(size_t(E) * N * (K / 16));
  for (uint8_t& b : q) b = uint8_t(code_pair(rng));
  for (uint8_t& b : s) b = uint8_t(block_scale(rng));
  f64->resize(size_t(E) * N * K);
  for (size_t row = 0; row < size_t(E) * N; ++row)
    for (int k = 0; k < K; ++k) {
      const uint8_t pair = q[row * (K / 2) + k / 2];
      (*f64)[row * K + k] = ops::e2m1_to_double(uint8_t((k & 1) ? pair >> 4 : pair & 15)) *
                            ops::e4m3_to_double(s[row * (K / 16) + k / 16]);
    }
  auto upload = [](const std::vector<uint8_t>& h) {
    uint8_t* d = dev<uint8_t>(h.size());
    CK(cudaMemcpy(d, h.data(), h.size(), cudaMemcpyHostToDevice));
    return d;
  };
  w->q = upload(q);
  w->s = upload(s);
}

// Gemma 4's experts (26B-A4B's routing and activation at smaller widths) over R rows against float64, each GEMM on
// the inputs its kernels take (bf16 experts: float32 in a round of up to 16 rows, bf16 in a prefill pass of more;
// Q8_0: 8 bits; NVFP4: bf16): the routed weights from moe_route with the scales the bind gives it (each expert's,
// times up's over gate's where gate and up have scales of their own); GELU (tanh) of the gate times up
// (FLYX_MOE_GELU_TANH) in the gate|up GEMM's epilogue, moe_act_rows' bits on its raw rows; the down GEMM's weighted
// sum, each expert's product under its own scales.  A round's rows, and a pass's where its kernels keep a round's
// sums (not bf16 experts': moe_bf16_pass), are each row's alone, bit for bit.
void moe_case(Experts kind, int R) {
  const int E = 8, top_k = 2, H = 256, I = 192;
  seed("gemma4_moe", int(kind), R, E, top_k, H, I);
  const bool pass = R > FLYX_MAX_ROWS;
  const std::string tag = std::string(kind == Experts::bf16   ? "bf16"
                                      : kind == Experts::q8_0 ? "Q8_0 q8"
                                                              : "NVFP4, gate and up over scales apart") +
                          " R=" + std::to_string(R);
  ExpertMat w_gu{}, w_dn{};
  w_gu.n_experts = w_dn.n_experts = E;
  w_gu.N = 2 * I;
  w_dn.N = H;
  Vec gu, dn;  // [E][2 I][H] (an expert's gate rows, then its up rows) and [E][H][I], each expert under its own scales
  Vec up_over_gate(E, 1.0), routed_scale(E);  // up's scale over the one the stack holds it under; moe_route's scales
  Vec scale = randv(size_t(E), 0.5);          // the experts' own (Gemma 4's per-expert scale)
  for (double& s : scale) s = float(std::exp(s));
  for (int e = 0; e < E; ++e) routed_scale[size_t(e)] = scale[size_t(e)];
  double x_scale = 1.0;  // the rows' scale: the gate's values within GELU's bend
  if (kind == Experts::bf16) {
    gu = randv(size_t(E) * 2 * I * H, 0.1);
    dn = randv(size_t(E) * H * I, 0.1);
    round_bf16(gu);
    round_bf16(dn);
    w_gu.w = up_bf16(gu);
    w_dn.w = up_bf16(dn);
  } else if (kind == Experts::q8_0) {
    auto blocks = [&](int K, ExpertMat* w, Vec* f64) {
      const std::vector<uint8_t> raw = random_blocks(block_type(FLYX_DT_GGML_Q8_0), size_t(E) * w->N * (K / 32));
      f64->resize(size_t(E) * w->N * K);
      for (size_t i = 0; i < f64->size(); ++i) (*f64)[i] = ops::ggml::value(FLYX_DT_GGML_Q8_0, raw.data(), i);
      w->blk = up_blocks(FLYX_DT_GGML_Q8_0, raw, E * w->N);
      w->blk.q8 = true;
    };
    blocks(H, &w_gu, &gu);
    blocks(I, &w_dn, &dn);
    x_scale = 0.03;  // random blocks' values reach 16
  } else {
    nvfp4_experts(E, 2 * I, H, &w_gu, &gu);
    nvfp4_experts(E, H, I, &w_dn, &dn);  // down's scale is in expert_scale, as GGML's converter puts it
    const Vec lg = randv(size_t(E), 0.5), lu = randv(size_t(E), 0.5);
    std::vector<float> sg(static_cast<size_t>(E));
    for (int e = 0; e < E; ++e) {
      const float g = float(0.03 * std::exp(lg[size_t(e)])), u = float(0.03 * std::exp(lu[size_t(e)]));
      sg[size_t(e)] = g;
      up_over_gate[size_t(e)] = double(u) / double(g);
      routed_scale[size_t(e)] = float(scale[size_t(e)]) * (u / g);  // the bind's fold, in float32
      for (int n = 0; n < 2 * I; ++n)
        for (int k = 0; k < H; ++k) gu[(size_t(e) * 2 * I + n) * H + k] *= n < I ? g : u;
    }
    float* d_sg = dev<float>(sg.size());
    CK(cudaMemcpy(d_sg, sg.data(), sg.size() * sizeof(float), cudaMemcpyHostToDevice));
    w_gu.rs = d_sg;  // the stack of gate and up under gate's scales
  }
  Vec x = randv(size_t(R) * H, x_scale), logits = randv(size_t(R) * E, 1.0);
  for (double& v : x) v = float(v);
  for (double& v : logits) v = float(v);
  std::vector<int> eidx(size_t(R) * top_k);
  Vec ew(size_t(R) * top_k);
  for (int r = 0; r < R; ++r)
    ops::moe_route(&logits[size_t(r) * E], nullptr, E, top_k, false, true, 0.0, 1.0, &eidx[size_t(r) * top_k],
                   &ew[size_t(r) * top_k], scale.data());
  float *d_x = up(x), *d_logits = up(logits), *d_scale = up(routed_scale), *d_ew = dev<float>(ew.size());
  int* d_eidx = dev<int>(eidx.size());
  moe_route(d_logits, nullptr, R, E, top_k, false, true, 0.f, 1.f, d_eidx, d_ew, TL, nullptr, d_scale);
  const bool same_experts = down_i(d_eidx, eidx.size()) == eidx;
  std::printf("  %-4s experts' routing %s: float64's experts\n", same_experts ? "ok" : "FAIL", tag.c_str());
  g_fail += !same_experts;
  Vec want_ew(ew.size());
  for (size_t i = 0; i < ew.size(); ++i) want_ew[i] = ew[i] * up_over_gate[size_t(eidx[i])];
  expect("experts' routed weights, up's over gate's in them " + tag, down(d_ew, ew.size()), want_ew, 1e-5);

  // how the expert GEMMs take their rows: bf16 experts float32 in a round, bf16 in a pass; Q8_0 8 bits; NVFP4 bf16
  auto round_in = [&](double* row, int K) {
    if (kind == Experts::q8_0) round_q8_row(row, K);
    else if (kind == Experts::nvfp4_apart || pass)
      for (int i = 0; i < K; ++i) row[i] = ops::round_bf16(row[i]);
  };
  Vec want_gu(size_t(R) * top_k * 2 * I), want_act(size_t(R) * top_k * I);
  for (int slot = 0; slot < R * top_k; ++slot) {
    const int e = eidx[size_t(slot)];
    Vec xr(x.begin() + ptrdiff_t(slot / top_k) * H, x.begin() + ptrdiff_t(slot / top_k + 1) * H), g(size_t(2) * I);
    round_in(xr.data(), H);
    ops::linear_expert_f64(xr.data(), H, gu.data(), e, 2 * I, g.data());
    for (int i = 0; i < I; ++i) {
      const double up_held = g[size_t(I + i)] / up_over_gate[size_t(e)];  // under gate's scale, as the stack holds it
      want_gu[size_t(slot) * 2 * I + i] = g[size_t(i)];
      want_gu[size_t(slot) * 2 * I + I + i] = up_held;
      want_act[size_t(slot) * I + i] = ops::gelu_tanh(g[size_t(i)]) * up_held;
    }
  }
  const MoeScratch msc = moe_scratch(R, top_k, E, H, I);
  const MoeAct act{FLYX_MOE_GELU_TANH, 0.f, 0.f, nullptr};
  float* d_gu = dev<float>(want_gu.size());
  float* d_act_u = dev<float>(want_act.size());
  float* d_act = dev<float>(want_act.size());
  float* d_y = dev<float>(size_t(R) * H);
  moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, act, false, d_gu, 2 * I, &msc, TL);
  moe_act_rows(d_gu, 2 * I, I, act, d_eidx, d_act_u, I, R * top_k, 0);
  const int grouped = moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, act, true, d_act, I, &msc, TL);
  moe_down(d_act, I, w_dn, d_eidx, d_ew, R, top_k, H, I, d_y, H, false, &msc, TL, nullptr, grouped);
  const double tol = kind == Experts::q8_0 ? 5e-5 : 3e-5;
  const Vec got_act = down(d_act, want_act.size()), got_y = down(d_y, size_t(R) * H);
  expect("experts' gate|up " + tag, down(d_gu, want_gu.size()), want_gu, tol);
  expect("experts' GELU (tanh) of gate times up " + tag, got_act, want_act, tol);
  expect("experts' activation fused in the GEMM, as moe_act_rows' " + tag, got_act, down(d_act_u, want_act.size()),
         0);
  // the down GEMM on the activations it was given, rounded as it takes its rows: each expert's product under its own
  // scales, up's over gate's put back and the expert's scale in the routed weight
  Vec want_y(size_t(R) * H, 0.0), a(static_cast<size_t>(I)), y(static_cast<size_t>(H));
  for (int slot = 0; slot < R * top_k; ++slot) {
    const int e = eidx[size_t(slot)];
    std::copy_n(got_act.begin() + ptrdiff_t(slot) * I, I, a.begin());
    round_in(a.data(), I);
    ops::linear_expert_f64(a.data(), I, dn.data(), e, H, y.data());
    for (int c = 0; c < H; ++c)
      want_y[size_t(slot / top_k) * H + c] += ew[size_t(slot)] * up_over_gate[size_t(e)] * y[size_t(c)];
  }
  expect("experts' output " + tag, got_y, want_y, tol);
  if (R > 1 && !(pass && kind == Experts::bf16)) {
    float* d_a1 = dev<float>(size_t(top_k) * I);
    float* d_y1 = dev<float>(size_t(H));
    Vec act1(want_act.size()), y1(size_t(R) * H);
    for (int r = 0; r < R; ++r) {
      const int g1 = moe_gate_up(d_x + size_t(r) * H, H, w_gu, d_eidx + size_t(r) * top_k, 1, top_k, I, H, act, true,
                                 d_a1, I, &msc, TL);
      moe_down(d_a1, I, w_dn, d_eidx + size_t(r) * top_k, d_ew + size_t(r) * top_k, 1, top_k, H, I, d_y1, H, false,
               &msc, TL, nullptr, g1);
      const Vec a1 = down(d_a1, size_t(top_k) * I), o1 = down(d_y1, size_t(H));
      std::copy(a1.begin(), a1.end(), act1.begin() + ptrdiff_t(r) * top_k * I);
      std::copy(o1.begin(), o1.end(), y1.begin() + ptrdiff_t(r) * H);
    }
    expect("experts' activation, each row alone " + tag, got_act, act1, 0);
    expect("experts' output, each row alone " + tag, got_y, y1, 0);
    CK(cudaFree(d_a1));
    CK(cudaFree(d_y1));
  }
  free_scratch(msc);
  for (const void* p : std::initializer_list<const void*>{w_gu.w, w_dn.w, w_gu.q, w_gu.s, w_gu.rs, w_dn.q, w_dn.s,
                                                          w_gu.blk.data, w_gu.blk.scales, w_dn.blk.data,
                                                          w_dn.blk.scales})
    if (p) CK(cudaFree(const_cast<void*>(p)));
  for (void* p : std::initializer_list<void*>{d_x, d_logits, d_scale, d_ew, d_eidx, d_gu, d_act_u, d_act, d_y})
    CK(cudaFree(p));
}

}  // namespace

void test_gemma4() {
  std::printf("gemma4\n");
  per_layer_inputs_case();
  per_layer_gate_case();
  cluster_head_case();
  norm_add_case();
  scale_rows_case();
  glu_act_case();
  prep_case(true);
  prep_case(false);
  prefill_512_case();
  moe_route_case();
  for (const Experts kind : {Experts::bf16, Experts::q8_0, Experts::nvfp4_apart})
    for (const int R : {1, 8, 37}) moe_case(kind, R);
}

}  // namespace flyx::optest
