// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// NemoChonk's gated delta product (GDN updates) against ops/gdn/ref.h: its rounds (by the separate kernels and
// by gdn_round's one), trees and folds, its gated norm, and its prefill on gdn_chunk's pseudo-rows.
#include <cmath>

#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/gdn_prefill_fast.cuh"
#include "tests/backends/cuda/op_test.cuh"

namespace flyx::optest {
namespace {

// A gated delta product layer's inputs: proj rows [mixed (C) | z (nv dv) | b (u nv) | a (nv)], the conv weights,
// A_log, dt_bias, and the start state and window.  steep: every other value head's A is -2550 (NemoChonk's ssm_a),
// where exp(g) is 0 in float32 without the floor.
struct GdpLayer {
  GdnDims d;
  int C, vd, ld;
  Vec proj, convw, alog, dtb, S0, W0;
};

GdpLayer gdp_layer(const GdnDims& d, int rows, bool steep) {
  GdpLayer L;
  L.d = d;
  L.C = d.C();
  L.vd = d.nv * d.dv;
  L.ld = L.C + L.vd + (d.updates + 1) * d.nv;
  L.proj = randv(size_t(rows) * L.ld);
  L.convw = randv(size_t(L.C) * d.ck, 0.5);
  L.alog = randv(d.nv, 0.5);
  L.dtb = randv(d.nv, 0.5);
  L.S0 = randv(size_t(d.nv) * d.dv * d.dk, 0.2);
  L.W0 = randv(size_t(d.ck - 1) * L.C);
  if (steep)
    for (int h = 0; h < d.nv; h += 2) L.alog[h] = std::log(2550.0);
  return L;
}

// One proj row through the float64 gated delta product from (S, win), both advanced: the conv, q and the u keys
// normalised, then each value head's u delta steps after its decay (gdn_product_row).  o: the row's output before the
// gated norm ([nv dv]), or null.  floored: counts the heads whose g the floor raised.  bf16: q, the keys and the
// values rounded to bf16 before the steps, as gdn_chunk's products take them.
void gdp_ref_row(const GdpLayer& L, const double* row, Vec& S, Vec& win, double* o, int* floored = nullptr,
                 bool bf16 = false) {
  const GdnDims& d = L.d;
  const int u = d.updates, kd = d.nk * d.dk;
  Vec conv(size_t(L.C));
  ops::conv_row(win.data(), row, L.convw.data(), L.C, d.ck, conv.data());
  ops::conv_push(win.data(), row, L.C, d.ck);
  // channels: q (nk dk) | u keys (u nk dk) | u values (u nv dv), update-major
  for (int kh = 0; kh < d.nk; ++kh) {
    ops::l2norm(&conv[size_t(kh) * d.dk], d.dk, 1e-6);
    for (int i = 0; i < d.dk; ++i) conv[size_t(kh) * d.dk + i] /= std::sqrt(double(d.dk));
    for (int j = 0; j < u; ++j) ops::l2norm(&conv[kd + size_t(j * d.nk + kh) * d.dk], d.dk, 1e-6);
  }
  if (bf16)
    for (double& x : conv) x = ops::round_bf16(x);
  Vec k(size_t(u) * d.dk), v(size_t(u) * d.dv), beta(size_t(u), 0.0), none(size_t(d.dv));
  for (int h = 0; h < d.nv; ++h) {
    const int kh = d.key_head(h);
    for (int j = 0; j < u; ++j) {
      std::copy_n(&conv[kd + size_t(j * d.nk + kh) * d.dk], d.dk, &k[size_t(j) * d.dk]);
      std::copy_n(&conv[size_t(u + 1) * kd + size_t(j * d.nv + h) * d.dv], d.dv, &v[size_t(j) * d.dv]);
      beta[size_t(j)] = ops::sigmoid(row[L.C + L.vd + j * d.nv + h]);
    }
    const double a = row[L.C + L.vd + u * d.nv + h];
    const double g = ops::gdn_decay(a, L.dtb[size_t(h)], L.alog[size_t(h)], FLYX_GDN_DECAY_LOG, d.g_min);
    if (floored && g != ops::gdn_decay(a, L.dtb[size_t(h)], L.alog[size_t(h)], FLYX_GDN_DECAY_LOG, 0.0)) ++*floored;
    ops::gdn_product_row(&S[size_t(h) * d.dv * d.dk], &conv[size_t(kh) * d.dk], k.data(), v.data(), beta.data(), g, u,
                         d.dk, d.dv, o ? o + size_t(h) * d.dv : none.data());
  }
}

// A layer on the device: its proj rows and weights, four state and window slots (slot `home` holding the start), a
// round's replay set of four slots and the q scratch beside it.
struct GdpDev {
  size_t ss = 0, ws = 0;
  float *proj = nullptr, *convw = nullptr, *alog = nullptr, *dtb = nullptr, *S = nullptr, *W = nullptr;
  GdnBufs bf;
};

GdpDev gdp_dev(const GdpLayer& L, int rows_cap, int home) {
  GdpDev g;
  g.ss = L.S0.size();
  g.ws = L.W0.size();
  Vec S4(4 * g.ss, 0.0), W4(4 * g.ws, 0.0);
  std::copy(L.S0.begin(), L.S0.end(), S4.begin() + home * g.ss);
  std::copy(L.W0.begin(), L.W0.end(), W4.begin() + home * g.ws);
  g.proj = up(L.proj);
  g.convw = up(L.convw);
  g.alog = up(L.alog);
  g.dtb = up(L.dtb);
  g.S = up(S4);
  g.W = up(W4);
  g.bf = GdnBufs::round(std::max(16, rows_cap), L.d);
  g.bf.base = dev<float>(4 * g.bf.slot_stride);
  g.bf.qn = dev<float>(size_t(g.bf.rows_cap) * L.d.nk * L.d.dk);
  return g;
}

void free_dev(GdpDev& g) {
  for (void* p : std::initializer_list<void*>{g.proj, g.convw, g.alog, g.dtb, g.S, g.W, g.bf.base, g.bf.qn})
    CK(cudaFree(p));
  g = GdpDev{};
}

// gdn_conv, gdn_prep and gdn_recur over `rows` rows of proj (L's row width) from the window and state of slot in_sel;
// out_sel >= 0 writes the advanced window and state there (-1: a verification, nothing written); outputs to out
// (null: none).  tree: a tree round's rows (gdn_recur_tree; out_sel -1).
void gdp_pass(const GdpLayer& L, const GdpDev& g, const float* proj, int rows, int in_sel, int out_sel, GdnBufs bf,
              int bufs_sel, const DevParams* P, float* out, const TreeRows* tree = nullptr) {
  gdn_conv(proj, L.ld, g.convw, g.W, g.ws, in_sel, out_sel, kSkipNever, bf, bufs_sel, P, rows, 0, -1, -1, tree);
  gdn_prep(bf, bufs_sel, proj + L.C + L.vd, proj + L.C + L.vd + L.d.updates * L.d.nv, L.ld, g.alog, g.dtb, P, rows, 0);
  if (!tree) {
    gdn_recur(g.S, g.ss, in_sel, out_sel, bf, bufs_sel, P, out, rows, nullptr, kSkipNever, 0);
  } else if (!gdn_recur_tree(g.S, g.ss, in_sel, bf, bufs_sel, P, out, rows, tree, 0)) {
    std::printf("  FAIL gdn_recur_tree refused a tree of %d rows\n", rows);
    ++g_fail;
  }
}

Vec slot_of(const Vec& v, int slot, size_t stride) {
  return Vec(v.begin() + slot * stride, v.begin() + (slot + 1) * stride);
}
Vec as_float(Vec v) {
  for (double& x : v) x = double(float(x));
  return v;
}
void check(bool ok, const std::string& what) {
  std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", what.c_str());
  g_fail += !ok;
}
DevParams* params_of(const DevParams& p) {
  DevParams* d = dev<DevParams>(1);
  CK(cuda_copy(d, &p, sizeof(p), cudaMemcpyHostToDevice));
  return d;
}

// The bytes of n values at p on the device.
template <class V>
std::vector<unsigned char> raw_bytes(const V* p, size_t n) {
  CK(cudaDeviceSynchronize());
  std::vector<unsigned char> b(n * sizeof(V));
  CK(cuda_copy(b.data(), p, b.size(), cudaMemcpyDeviceToHost));
  return b;
}

std::string dims_tag(const GdnDims& d) {
  char b[160];
  std::snprintf(b, sizeof b, "nk %d, nv %d, dk %d, dv %d, ck %d, u %d, floor %g", d.nk, d.nv, d.dk, d.dv, d.ck,
                d.updates,
                double(d.g_min));
  return b;
}

// A round's rows at u = 3: the verification's outputs against float64 (the state left alone), the commit's fold of
// all rows and of an accepted prefix (rows_dev), a commit after a stopped round (nothing written), the pass in place
// (the fold's bits), the rows one at a time (decoding: the same bits), and the rows on a prefill set (slot_stride 0: a
// prefill pass of the gated delta product, the recurrence token by token): the same bits.
void gdp_recur_case(GdnDims d, int rows, bool steep, double tol) {
  const std::string tag = " (" + dims_tag(d) + ", " + std::to_string(rows) + " rows" + (steep ? ", A -2550" : "") + ")";
  std::printf("gated delta product, a round%s\n", tag.c_str());
  seed("gdp recur", d.nk, d.nv, d.dk, d.dv, d.ck, d.updates, int(-d.g_min), rows, int(steep));
  const GdpLayer L = gdp_layer(d, rows, steep);
  const int vd = L.vd, m = std::max(1, rows / 2);
  // float64: the rows in order from (S0, W0); the state and window after the first m rows too
  Vec S = L.S0, win = L.W0, o(size_t(rows) * vd), Sm, Wm;
  int floored = 0;
  for (int r = 0; r < rows; ++r) {
    if (r == m) Sm = S, Wm = win;
    gdp_ref_row(L, &L.proj[size_t(r) * L.ld], S, win, &o[size_t(r) * vd], &floored);
  }
  if (m == rows) Sm = S, Wm = win;
  if (d.g_min < 0.f) check(floored > 0, "the floor raises some g (" + std::to_string(floored) + " of them)");
  GdpDev g = gdp_dev(L, rows, 1);
  const size_t ss = g.ss, ws = g.ws;
  DevParams* P = params(0, 1);
  float* dout = dev<float>(size_t(rows) * vd);
  // a verification from slot 1 (round 1): outputs, the state alone
  gdp_pass(L, g, g.proj, rows, kSlotCur, -1, g.bf, kSlotCur, P, dout);
  expect("outputs", down(dout, o.size()), o, tol);
  Vec Sd = down(g.S, 4 * ss), Wd;
  expect("a verification leaves the state alone", slot_of(Sd, 1, ss), as_float(L.S0), 0);
  // the commit's fold of every row, slot 1 into slot 3; the q scratch poisoned (a fold never reads it)
  CK(cudaMemset(g.bf.qn, 0xff, size_t(g.bf.rows_cap) * d.nk * d.dk * sizeof(float)));
  gdn_recur(g.S, ss, kSlotExplicit + 1, kSlotExplicit + 3, g.bf, kSlotExplicit + 1, P, nullptr, rows, nullptr,
            kSkipNever, 0);
  gdn_conv_fold(g.W, ws, kSlotExplicit + 1, kSlotExplicit + 3, g.bf, kSlotExplicit + 1, P, rows, nullptr, false, 0);
  Sd = down(g.S, 4 * ss);
  Wd = down(g.W, 4 * ws);
  expect("fold: state", slot_of(Sd, 3, ss), S, tol);
  expect("fold: conv window", slot_of(Wd, 3, ws), win, 1e-6);
  // an accepted prefix of m rows (rows_dev: m - 1) into slot 0: the state and window after m rows, a fold of m rows'
  // bits; a commit after a stopped round (P->noop) writes nothing
  int* rdev = dev<int>(1);
  const int last = m - 1;
  CK(cuda_copy(rdev, &last, sizeof(int), cudaMemcpyHostToDevice));
  gdn_recur(g.S, ss, kSlotExplicit + 1, kSlotExplicit + 0, g.bf, kSlotExplicit + 1, P, nullptr, 0, rdev, kSkipIfNoop,
            0);
  gdn_conv_fold(g.W, ws, kSlotExplicit + 1, kSlotExplicit + 0, g.bf, kSlotExplicit + 1, P, 0, rdev, true, 0);
  gdn_recur(g.S, ss, kSlotExplicit + 1, kSlotExplicit + 2, g.bf, kSlotExplicit + 1, P, nullptr, m, nullptr, kSkipNever,
            0);
  gdn_conv_fold(g.W, ws, kSlotExplicit + 1, kSlotExplicit + 2, g.bf, kSlotExplicit + 1, P, m, nullptr, false, 0);
  Sd = down(g.S, 4 * ss);
  Wd = down(g.W, 4 * ws);
  expect("rows_dev: the state after " + std::to_string(m) + " rows", slot_of(Sd, 0, ss), Sm, tol);
  expect("rows_dev: the window after " + std::to_string(m) + " rows", slot_of(Wd, 0, ws), Wm, 1e-6);
  expect("rows_dev: a fold of as many rows' state bits", slot_of(Sd, 0, ss), slot_of(Sd, 2, ss), 0);
  expect("rows_dev: a fold of as many rows' window bits", slot_of(Wd, 0, ws), slot_of(Wd, 2, ws), 0);
  {
    DevParams hp{};
    hp.round = 1;
    hp.noop = 1;
    DevParams* Pn = params_of(hp);
    CK(cudaMemset(g.S, 0x7f, ss * sizeof(float)));
    CK(cudaMemset(g.W, 0x7f, ws * sizeof(float)));
    const Vec S_before = slot_of(down(g.S, 4 * ss), 0, ss), W_before = slot_of(down(g.W, 4 * ws), 0, ws);
    gdn_recur(g.S, ss, kSlotExplicit + 1, kSlotExplicit + 0, g.bf, kSlotExplicit + 1, Pn, nullptr, 0, rdev,
              kSkipIfNoop, 0);
    gdn_conv_fold(g.W, ws, kSlotExplicit + 1, kSlotExplicit + 0, g.bf, kSlotExplicit + 1, Pn, 0, rdev, true, 0);
    expect("after a stopped round: no state written", slot_of(down(g.S, 4 * ss), 0, ss), S_before, 0);
    expect("after a stopped round: no window written", slot_of(down(g.W, 4 * ws), 0, ws), W_before, 0);
    CK(cudaFree(Pn));
  }
  // in place on slot 1: the fold's bits
  gdp_pass(L, g, g.proj, rows, kSlotCur, kSlotCur, g.bf, kSlotCur, P, dout);
  Sd = down(g.S, 4 * ss);
  Wd = down(g.W, 4 * ws);
  expect("in place: state", slot_of(Sd, 1, ss), S, tol);
  expect("in place: conv window", slot_of(Wd, 1, ws), win, 1e-6);
  expect("fold and in place: same state bits", slot_of(Sd, 3, ss), slot_of(Sd, 1, ss), 0);
  expect("fold and in place: same window bits", slot_of(Wd, 3, ws), slot_of(Wd, 1, ws), 0);
  const Vec all_out = down(dout, size_t(rows) * vd);
  // one row at a time (decoding), slot 2: the bits of all rows at once
  {
    GdpDev g1 = gdp_dev(L, 1, 2);
    float* dout1 = dev<float>(size_t(rows) * vd);
    for (int r = 0; r < rows; ++r)
      gdp_pass(L, g1, g1.proj + size_t(r) * L.ld, 1, kSlotExplicit + 2, kSlotExplicit + 2, g1.bf, kSlotExplicit + 2, P,
               dout1 + size_t(r) * vd);
    expect("row by row: same output bits", down(dout1, all_out.size()), all_out, 0);
    expect("row by row: same state bits", slot_of(down(g1.S, 4 * ss), 2, ss), slot_of(Sd, 1, ss), 0);
    expect("row by row: same window bits", slot_of(down(g1.W, 4 * ws), 2, ws), slot_of(Wd, 1, ws), 0);
    CK(cudaFree(dout1));
    free_dev(g1);
  }
  // a prefill set (slot_stride 0, q inside it): what a prefill pass of the gated delta product runs
  {
    GdpDev g2 = gdp_dev(L, 1, 2);
    GdnBufs pre = GdnBufs::prefill(rows, d);
    pre.base = dev<float>(pre.floats());
    float* dout2 = dev<float>(size_t(rows) * vd);
    gdp_pass(L, g2, g2.proj, rows, kSlotExplicit + 2, kSlotExplicit + 2, pre, kSlotCur, P, dout2);
    expect("a prefill set: same output bits", down(dout2, all_out.size()), all_out, 0);
    expect("a prefill set: same state bits", slot_of(down(g2.S, 4 * ss), 2, ss), slot_of(Sd, 1, ss), 0);
    expect("a prefill set: same window bits", slot_of(down(g2.W, 4 * ws), 2, ws), slot_of(Wd, 1, ws), 0);
    CK(cudaFree(dout2));
    CK(cudaFree(pre.base));
    free_dev(g2);
  }
  for (void* p : std::initializer_list<void*>{P, dout, rdev}) CK(cudaFree(p));
  free_dev(g);
}

// A round in one kernel (gdn_round at u = 3): its outputs, the gated norm's rows, against float64, and the bits of
// gdn_conv, gdn_prep, gdn_recur and gdp_gated_norm; the replay set theirs and the state alone; its output staged for
// the next GEMM as gdp_gated_norm_split stages it, `also` beside it, a batch's slice of the staged rows; the next
// window and state of plain decoding; after a stopped round nothing but outputs.
void gdp_round_case(GdnDims d, int rows, bool steep, double tol) {
  const std::string tag = " (" + dims_tag(d) + ", " + std::to_string(rows) + " rows" + (steep ? ", A -2550" : "") +
                          (d.gate_first ? ", gate first" : ", gate after") +
                          (d.norm_per_head ? ", a weight a head" : ", one weight") +
                          (d.sigmoid_output ? ", sigmoid" : ", silu") + ")";
  std::printf("gated delta product, a round in one kernel%s\n", tag.c_str());
  seed("gdp round", d.nk, d.nv, d.dv, int(-d.g_min), rows, int(steep), d.gate_first, d.norm_per_head,
       d.sigmoid_output);
  const GdpLayer L = gdp_layer(d, rows, steep);
  const int vd = L.vd, u = d.updates, ld = L.ld;
  const size_t n = size_t(rows) * vd;
  Vec w = randv(size_t(vd), 0.3);
  for (double& x : w) x = double(float(x + 1.0));
  Vec S = L.S0, win = L.W0, o(n), want(n);
  for (int r = 0; r < rows; ++r) {
    const double* row = &L.proj[size_t(r) * ld];
    gdp_ref_row(L, row, S, win, &o[size_t(r) * vd]);
    for (int h = 0; h < d.nv; ++h)
      ops::gdn_out_norm(&o[size_t(r) * vd + size_t(h) * d.dv], row + L.C + size_t(h) * d.dv,
                        &w[d.norm_per_head ? size_t(h) * d.dv : 0], d.dv, 1e-6, d.gate_first != 0,
                        d.sigmoid_output != 0, &want[size_t(r) * vd + size_t(h) * d.dv]);
  }
  GdpDev g = gdp_dev(L, rows, 1);
  float *dw = up(w), *dout = dev<float>(n), *dy = dev<float>(n), *dy1 = dev<float>(n);
  DevParams* P = params(0, 1);
  const float *b = g.proj + L.C + vd, *a = b + u * d.nv;
  auto poison = [](float* p, size_t values) { CK(cudaMemset(p, 0xff, values * sizeof(float))); };
  float* replay = g.bf.base + g.bf.slot_stride;  // round 1's slot
  auto round = [&](float* W, float* St, int next, const DevParams* Pr, int m, float* y, bool q8 = false, int total = 0,
                   int at = 0, float* also = nullptr) {
    return gdn_round(g.proj, ld, g.convw, W, g.ws, St, g.ss, next, g.alog, g.dtb, dw, 1e-6f, g.bf, Pr, m, y, TL, q8,
                     total, at, also);
  };
  // the separate kernels
  poison(replay, g.bf.floats());
  gdp_pass(L, g, g.proj, rows, kSlotCur, -1, g.bf, kSlotCur, P, dout);
  gdp_gated_norm(dout, vd, g.proj + L.C, ld, dw, 1e-6f, dy, rows, d, 0);
  const Vec apart = down(dy, n), S0 = down(g.S, 4 * g.ss), W0 = down(g.W, 4 * g.ws);
  // replay sets as bits: what no kernel writes stays the poison's NaN
  const std::vector<unsigned char> replay_apart = raw_bytes(replay, g.bf.floats());
  poison(replay, g.bf.floats());
  const bool took = round(g.W, g.S, -1, P, rows, dy1);
  check(took, "one kernel takes the round" + tag);
  if (took) {
    const Vec got = down(dy1, n);
    expect("one kernel" + tag, got, want, tol);
    expect("one kernel: the separate kernels' output bits", got, apart, 0);
    check(raw_bytes(replay, g.bf.floats()) == replay_apart, "one kernel: the separate kernels' replay set");
    expect("one kernel: the state alone", down(g.S, 4 * g.ss), S0, 0);
    expect("one kernel: the window alone", down(g.W, 4 * g.ws), W0, 0);
    // staged for the next GEMM: the rows gdp_gated_norm_split leaves (8 bits: its rows; bf16 parts: a GEMM's bits)
    const int N = 64, off = 2, total = rows + off;
    Vec wv = randv(size_t(N) * vd, 1.0 / std::sqrt(vd));
    round_bf16(wv);
    bf16* bw = up_bf16(wv);
    float *g1 = dev<float>(size_t(rows) * N), *g2 = dev<float>(size_t(rows) * N);
    float* dalso = dev<float>(size_t(total) * vd);
    gdp_gated_norm_split(dout, vd, g.proj + L.C, ld, dw, 1e-6f, rows, d, TL);
    gemm_presplit(bw, N, vd, g1, N, rows, false, TL);
    poison(dalso, size_t(total) * vd);
    poison_staged(rows, vd, false);
    round(g.W, g.S, -1, P, rows, nullptr, false, 0, 0, dalso);
    gemm_presplit(bw, N, vd, g2, N, rows, false, TL);
    expect("one kernel into the split, a bf16 GEMM: the bits on its rows", down(g2, size_t(rows) * N),
           down(g1, size_t(rows) * N), 0);
    expect("one kernel into the split: also the output's bits", down(dalso, n), apart, 0);
    if (d.dv % 32 == 0) {
      gdp_gated_norm_split(dout, vd, g.proj + L.C, ld, dw, 1e-6f, rows, d, TL, true);
      const Q8Rows staged = q8_rows(rows, vd);
      poison_staged(rows, vd, true);
      round(g.W, g.S, -1, P, rows, nullptr, true);
      check(q8_rows(rows, vd) == staged, "one kernel in 8 bits: gdp_gated_norm_split's rows");
    }
    for (const bool q8 : {false, true}) {  // a slice of a batch's staged rows
      if (q8 && d.dv % 32) continue;
      poison(dalso, size_t(total) * vd);
      round(g.W, g.S, -1, P, rows, nullptr, q8, total, off, dalso + size_t(off) * vd);
      expect(std::string("one kernel, a slice ") + (q8 ? "in 8 bits" : "of the split") + ": also the output's bits",
             down(dalso + size_t(off) * vd, n), apart, 0);
      const Vec before = down(dalso, size_t(off) * vd);
      check(std::all_of(before.begin(), before.end(), [](double v) { return std::isnan(v); }),
            "one kernel, a slice: no row outside it");
    }
    // the first row decoded alone: the next slots' window and state (gdn_recur's and gdn_conv's kSlotNext)
    {
      GdpDev g3 = gdp_dev(L, 1, 1);
      gdn_conv(g.proj, ld, g.convw, g3.W, g.ws, kSlotCur, kSlotNext, kSkipIfStopped, g3.bf, kSlotCur, P, 1, 0);
      gdn_prep(g3.bf, kSlotCur, b, a, ld, g.alog, g.dtb, P, 1, 0);
      gdn_recur(g3.S, g.ss, kSlotCur, kSlotNext, g3.bf, kSlotCur, P, dout, 1, nullptr, kSkipIfStopped, 0);
      const Vec S_apart = down(g3.S, 4 * g.ss), W_apart = down(g3.W, 4 * g.ws);
      float *S1 = up(S0), *W1 = up(W0), *y1 = dev<float>(vd);
      round(W1, S1, kSlotNext, P, 1, y1);
      expect("one kernel, plain decoding: the first row's bits", down(y1, size_t(vd)),
             Vec(apart.begin(), apart.begin() + vd), 0);
      expect("one kernel, plain decoding: the next state's bits", down(S1, 4 * g.ss), S_apart, 0);
      expect("one kernel, plain decoding: the next window's bits", down(W1, 4 * g.ws), W_apart, 0);
      for (float* p : {S1, W1, y1}) CK(cudaFree(p));
      free_dev(g3);
    }
    // a round after the sequence stopped (P->stopped): outputs alone
    {
      DevParams hp{};
      hp.round = 1;
      hp.stopped = 1;
      DevParams* Ps = params_of(hp);
      CK(cudaMemset(replay, 0x7f, g.bf.floats() * sizeof(float)));
      const std::vector<unsigned char> before = raw_bytes(replay, g.bf.floats());
      round(g.W, g.S, rows == 1 ? kSlotNext : -1, Ps, rows, dy1);
      expect("one kernel, stopped: the output's bits", down(dy1, n), apart, 0);
      check(raw_bytes(replay, g.bf.floats()) == before, "one kernel, stopped: no replay set written");
      expect("one kernel, stopped: no state written", down(g.S, 4 * g.ss), S0, 0);
      expect("one kernel, stopped: no window written", down(g.W, 4 * g.ws), W0, 0);
      CK(cudaFree(Ps));
    }
    for (void* p : std::initializer_list<void*>{bw, g1, g2, dalso}) CK(cudaFree(p));
  }
  for (void* p : std::initializer_list<void*>{dw, dout, dy, dy1, P}) CK(cudaFree(p));
  free_dev(g);
}

// Tree rows: row r's parent is r - 1 below `trunk`, a random earlier row from there.
TreeRows random_tree(int rows, int trunk) {
  TreeRows t{};
  t.n = rows;
  for (int r = 1; r < rows; ++r) {
    const int p = r < trunk ? r - 1 : int(rng() % uint32_t(r));
    t.depth[r] = t.depth[p] + 1;
    for (int e = 0; e < t.depth[r]; ++e) t.path[r][e] = t.path[p][e];
    t.path[r][t.depth[r]] = static_cast<unsigned char>(r);
  }
  return t;
}

// A tree round at u = 3 on `layers` alike layers (gdn_conv's tree rows, gdn_prep, gdn_recur_tree): each row's outputs
// against float64 along its path, and the bits of its path decoded alone; then the deepest path accepted:
// gdn_compact (all layers, and one) gives that path's replay rows, gdn_fold_layers (and gdn_recur with
// gdn_conv_fold, one layer) the state and window of the path decoded, its bits.
void gdp_tree_case(GdnDims d, int rows, int trunk, int layers, double tol) {
  const std::string tag = " (" + dims_tag(d) + ", " + std::to_string(rows) + " rows, trunk " + std::to_string(trunk) +
                          ", " + std::to_string(layers) + " layers)";
  std::printf("gated delta product, a tree round%s\n", tag.c_str());
  seed("gdp tree", d.nk, d.nv, d.dk, d.dv, d.ck, d.updates, int(-d.g_min), rows, trunk, layers);
  TreeRows t = random_tree(rows, trunk);
  int leaf = 0;
  for (int r = 0; r < rows; ++r)
    if (t.depth[r] >= t.depth[leaf]) leaf = r;
  const int n_taken = t.depth[leaf];
  t.n_taken = n_taken;
  for (int e = 0; e <= n_taken; ++e) t.taken[e] = t.path[leaf][e];
  TreeRows* dtree = dev<TreeRows>(1);
  CK(cuda_copy(dtree, &t, sizeof(t), cudaMemcpyHostToDevice));
  DevParams* P = params(0, 1);
  DevParams hp{};
  hp.round = 1;
  hp.last_round = 1;  // the tree round's replay slot (kSlotLast)
  hp.last_slot = 1;
  DevParams* Pc = params_of(hp);
  std::vector<GdpLayer> Ls;
  std::vector<GdpDev> gs;
  for (int l = 0; l < layers; ++l) {
    Ls.push_back(gdp_layer(d, rows, false));
    gs.push_back(gdp_dev(Ls.back(), rows, 1));
  }
  const GdpLayer& L = Ls[0];
  const int vd = L.vd;
  const size_t ss = gs[0].ss, ws = gs[0].ws, rs = 4 * gs[0].bf.slot_stride;
  // the round on every layer from slot 1
  std::vector<float*> outs;
  for (int l = 0; l < layers; ++l) {
    outs.push_back(dev<float>(size_t(rows) * vd));
    gdp_pass(Ls[size_t(l)], gs[size_t(l)], gs[size_t(l)].proj, rows, kSlotCur, -1, gs[size_t(l)].bf, kSlotCur, P,
             outs.back(), dtree);
  }
  const Vec tree_out = down(outs[0], size_t(rows) * vd);
  {
    Vec want(size_t(rows) * vd);
    for (int r = 0; r < rows; ++r) {
      Vec S = L.S0, win = L.W0;
      for (int e = 0; e <= t.depth[r]; ++e)
        gdp_ref_row(L, &L.proj[size_t(t.path[r][e]) * L.ld], S, win, e == t.depth[r] ? &want[size_t(r) * vd] : nullptr);
    }
    expect("each row's outputs along its path", tree_out, want, tol);
  }
  // each row's path decoded alone (in place from the start, slot 2, replay slot 0): its last output's bits
  GdpDev gp = gdp_dev(L, rows, 2);
  const Vec start_S = down(gp.S, 4 * ss), start_W = down(gp.W, 4 * ws);
  float *dpath = dev<float>(size_t(rows) * L.ld), *dpo = dev<float>(size_t(rows) * vd);
  Vec path_out(size_t(rows) * vd), leaf_S, leaf_W, leaf_replay;
  for (int r = 0; r < rows; ++r) {
    const int n = t.depth[r] + 1;
    for (int e = 0; e < n; ++e)
      CK(cuda_copy(dpath + size_t(e) * L.ld, gp.proj + size_t(t.path[r][e]) * L.ld, size_t(L.ld) * sizeof(float),
                   cudaMemcpyDeviceToDevice));
    CK(cuda_copy(gp.S, as_f32(start_S).data(), 4 * ss * sizeof(float), cudaMemcpyHostToDevice));
    CK(cuda_copy(gp.W, as_f32(start_W).data(), 4 * ws * sizeof(float), cudaMemcpyHostToDevice));
    gdp_pass(L, gp, dpath, n, kSlotExplicit + 2, kSlotExplicit + 2, gp.bf, kSlotExplicit + 0, P, dpo);
    const Vec o = down(dpo + size_t(n - 1) * vd, size_t(vd));
    std::copy(o.begin(), o.end(), path_out.begin() + size_t(r) * vd);
    if (r == leaf) {
      leaf_S = slot_of(down(gp.S, 4 * ss), 2, ss);
      leaf_W = slot_of(down(gp.W, 4 * ws), 2, ws);
      leaf_replay = down(gp.bf.base, gp.bf.slot_stride);  // replay slot 0
    }
  }
  expect("each row: the output bits of its path decoded alone", tree_out, path_out, 0);
  // the deepest path accepted (rows taken[1 ..] to 1 .. n_taken): gdn_compact on every layer at once and on one, the
  // path decoded's replay rows (the conv inputs, v, the keys, the betas, g)
  std::vector<float*> backup;
  for (int l = 0; l < layers; ++l) {
    backup.push_back(dev<float>(rs));
    CK(cuda_copy(backup.back(), gs[size_t(l)].bf.base, rs * sizeof(float), cudaMemcpyDeviceToDevice));
  }
  std::vector<GdnLayer> hl;
  for (const GdpDev& g : gs) hl.push_back(GdnLayer{g.S, g.W, g.bf.base});
  GdnLayer* dl = dev<GdnLayer>(hl.size());
  CK(cuda_copy(dl, hl.data(), hl.size() * sizeof(GdnLayer), cudaMemcpyHostToDevice));
  gdn_compact(dl, layers, gs[0].bf, Pc, dtree, 0);
  for (int l = 0; l < layers; ++l) {
    GdnBufs one = gs[size_t(l)].bf;
    one.base = backup[size_t(l)];
    gdn_compact(nullptr, 1, one, Pc, dtree, 0);
    expect("gdn_compact of layer " + std::to_string(l) + ": one layer's bits", down(gs[size_t(l)].bf.base, rs),
           down(backup[size_t(l)], rs), 0);
  }
  {
    const GdnBufs& b = gs[0].bf;
    const Vec got = slot_of(down(b.base, rs), 1, b.slot_stride);
    const int u = d.updates;
    auto rows_of = [&](const Vec& v, size_t at, size_t width) {
      return Vec(v.begin() + at, v.begin() + at + size_t(n_taken + 1) * width);
    };
    const size_t kd = size_t(u) * d.nk * d.dk, vw = size_t(u) * vd, nb = size_t(u) * d.nv;
    bool same = rows_of(got, 0, size_t(L.C)) == rows_of(leaf_replay, 0, size_t(L.C)) &&
                rows_of(got, b.o_v(), vw) == rows_of(leaf_replay, b.o_v(), vw) &&
                rows_of(got, b.o_kn(), kd) == rows_of(leaf_replay, b.o_kn(), kd) &&
                rows_of(got, b.o_beta(), nb) == rows_of(leaf_replay, b.o_beta(), nb) &&
                rows_of(got, b.o_g(), size_t(d.nv)) == rows_of(leaf_replay, b.o_g(), size_t(d.nv));
    check(same, "gdn_compact: the accepted path's replay rows, the path decoded's");
  }
  // the commit: gdn_fold_layers (slot 1 into 3, rows_dev n_taken) against each layer's gdn_recur and gdn_conv_fold
  // (slot 1 into 2); layer 0's, the path decoded's bits
  int* rdev = dev<int>(1);
  CK(cuda_copy(rdev, &n_taken, sizeof(int), cudaMemcpyHostToDevice));
  check(gdn_fold_layers(dl, layers, ss, ws, gs[0].bf, kSlotExplicit + 1, kSlotExplicit + 3, kSlotExplicit + 1, P, rdev,
                        0),
        "gdn_fold_layers takes the layers");
  for (int l = 0; l < layers; ++l) {
    const GdpDev& g = gs[size_t(l)];
    gdn_recur(g.S, ss, kSlotExplicit + 1, kSlotExplicit + 2, g.bf, kSlotExplicit + 1, P, nullptr, n_taken + 1, nullptr,
              kSkipNever, 0);
    gdn_conv_fold(g.W, ws, kSlotExplicit + 1, kSlotExplicit + 2, g.bf, kSlotExplicit + 1, P, n_taken + 1, nullptr,
                  false, 0);
    const Vec Sd = down(g.S, 4 * ss), Wd = down(g.W, 4 * ws);
    const std::string ln = " (layer " + std::to_string(l) + ")";
    expect("gdn_fold_layers: one layer's state bits" + ln, slot_of(Sd, 3, ss), slot_of(Sd, 2, ss), 0);
    expect("gdn_fold_layers: one layer's window bits" + ln, slot_of(Wd, 3, ws), slot_of(Wd, 2, ws), 0);
    if (l == 0) {
      expect("the commit: the accepted path decoded's state bits", slot_of(Sd, 2, ss), leaf_S, 0);
      expect("the commit: the accepted path decoded's window bits", slot_of(Wd, 2, ws), leaf_W, 0);
      Vec S = L.S0, win = L.W0;
      for (int e = 0; e <= n_taken; ++e) gdp_ref_row(L, &L.proj[size_t(t.path[leaf][e]) * L.ld], S, win, nullptr);
      expect("the commit: the state against float64", slot_of(Sd, 3, ss), S, tol);
      expect("the commit: the window against float64", slot_of(Wd, 3, ws), win, 1e-6);
    }
  }
  {  // a commit after a stopped round (P->noop) writes nothing
    DevParams np{};
    np.round = 1;
    np.noop = 1;
    DevParams* Pn = params_of(np);
    std::vector<Vec> S_before, W_before;
    for (const GdpDev& g : gs) {
      CK(cudaMemset(g.S, 0x7f, ss * sizeof(float)));
      CK(cudaMemset(g.W, 0x7f, ws * sizeof(float)));
      S_before.push_back(down(g.S, 4 * ss));
      W_before.push_back(down(g.W, 4 * ws));
    }
    gdn_fold_layers(dl, layers, ss, ws, gs[0].bf, kSlotExplicit + 1, kSlotExplicit + 0, kSlotExplicit + 1, Pn, rdev, 0);
    bool none = true;
    for (int l = 0; l < layers; ++l)
      none = none && down(gs[size_t(l)].S, 4 * ss) == S_before[size_t(l)] &&
             down(gs[size_t(l)].W, 4 * ws) == W_before[size_t(l)];
    check(none, "gdn_fold_layers after a stopped round: nothing written");
    CK(cudaFree(Pn));
  }
  for (float* p : outs) CK(cudaFree(p));
  for (float* p : backup) CK(cudaFree(p));
  for (GdpDev& g : gs) free_dev(g);
  free_dev(gp);
  for (void* p : std::initializer_list<void*>{dtree, P, Pc, dpath, dpo, dl, rdev}) CK(cudaFree(p));
}

// A checkpoint at u = 3 (checkpoints.cpp's: a slot's state, nv dv dk floats, and window, (ck - 1) C floats, d.updates
// keys and values a row wide) saved after m1 rows and restored into a slot that held other values: the next rows'
// outputs and their commit's fold give the bits of one pass over every row.
void gdp_checkpoint_case(GdnDims d, int m1, int m2) {
  const std::string tag = " (" + dims_tag(d) + ", " + std::to_string(m1) + " then " + std::to_string(m2) + " rows)";
  std::printf("gated delta product, a checkpoint saved and restored%s\n", tag.c_str());
  seed("gdp checkpoint", d.nk, d.nv, d.dk, d.dv, d.ck, d.updates, m1, m2);
  const int rows = m1 + m2;
  const GdpLayer L = gdp_layer(d, rows, false);
  const int vd = L.vd;
  GdpDev g = gdp_dev(L, rows, 1);
  const size_t ss = g.ss, ws = g.ws;
  DevParams* P = params(0, 1);
  float* dall = dev<float>(size_t(rows) * vd);
  float *dpost = dev<float>(size_t(m2) * vd), *dpre = dev<float>(size_t(m1) * vd);
  // one pass, in place on slot 1
  gdp_pass(L, g, g.proj, rows, kSlotExplicit + 1, kSlotExplicit + 1, g.bf, kSlotExplicit + 1, P, dall);
  // m1 rows in place on slot 2 (from the start), the checkpoint of slot 2, slot 0 poisoned, the checkpoint restored
  // into slot 0; the next m2 rows verified from slot 0 and folded into slot 3
  CK(cuda_copy(g.S + 2 * ss, as_f32(L.S0).data(), ss * sizeof(float), cudaMemcpyHostToDevice));
  CK(cuda_copy(g.W + 2 * ws, as_f32(L.W0).data(), ws * sizeof(float), cudaMemcpyHostToDevice));
  gdp_pass(L, g, g.proj, m1, kSlotExplicit + 2, kSlotExplicit + 2, g.bf, kSlotExplicit + 0, P, dpre);
  float *ckS = dev<float>(ss), *ckW = dev<float>(ws);
  CK(cuda_copy(ckS, g.S + 2 * ss, ss * sizeof(float), cudaMemcpyDeviceToDevice));
  CK(cuda_copy(ckW, g.W + 2 * ws, ws * sizeof(float), cudaMemcpyDeviceToDevice));
  CK(cudaMemset(g.S, 0xff, ss * sizeof(float)));
  CK(cudaMemset(g.W, 0xff, ws * sizeof(float)));
  CK(cuda_copy(g.S, ckS, ss * sizeof(float), cudaMemcpyDeviceToDevice));
  CK(cuda_copy(g.W, ckW, ws * sizeof(float), cudaMemcpyDeviceToDevice));
  const float* next = g.proj + size_t(m1) * L.ld;
  gdp_pass(L, g, next, m2, kSlotExplicit + 0, -1, g.bf, kSlotExplicit + 1, P, dpost);
  gdn_recur(g.S, ss, kSlotExplicit + 0, kSlotExplicit + 3, g.bf, kSlotExplicit + 1, P, nullptr, m2, nullptr, kSkipNever,
            0);
  gdn_conv_fold(g.W, ws, kSlotExplicit + 0, kSlotExplicit + 3, g.bf, kSlotExplicit + 1, P, m2, nullptr, false, 0);
  const Vec all = down(dall, size_t(rows) * vd), Sd = down(g.S, 4 * ss), Wd = down(g.W, 4 * ws);
  expect("restored: the outputs' bits", down(dpost, size_t(m2) * vd), Vec(all.begin() + size_t(m1) * vd, all.end()), 0);
  expect("restored, then the fold: the state's bits", slot_of(Sd, 3, ss), slot_of(Sd, 1, ss), 0);
  expect("restored, then the fold: the window's bits", slot_of(Wd, 3, ws), slot_of(Wd, 1, ws), 0);
  for (void* p : std::initializer_list<void*>{P, dall, dpost, dpre, ckS, ckW}) CK(cudaFree(p));
  free_dev(g);
}

GdnDims gdp_dims(int nk, int dk, int dv, int ck, float g_min) {
  GdnDims d{nk, nk, dk, dv, ck};
  d.updates = 3;
  d.g_min = g_min;
  return d;
}

// The rows a pass of `tokens` tokens writes into a pseudo set (u a token): each region's rows in turn (v, q, k, beta,
// g), as they are on the device.
Vec pseudo_rows(const GdnBufs& ps, int tokens, int u) {
  const Vec all = down(ps.base, ps.floats());
  const size_t n = size_t(u) * tokens, kd = size_t(ps.d.nk) * ps.d.dk, vd = size_t(ps.d.nv) * ps.d.dv;
  Vec out;
  auto take = [&](size_t at, size_t width) { out.insert(out.end(), all.begin() + at, all.begin() + at + n * width); };
  take(ps.o_v(), vd);
  take(ps.o_qn(), kd);
  take(ps.o_kn(), kd);
  take(ps.o_beta(), size_t(ps.d.nv));
  take(ps.o_g(), size_t(ps.d.nv));
  return out;
}

// gdn_conv and gdn_prep's token set (d.updates u) as those rows, by the table: a token's u values, keys and betas are
// its u rows' in order; its q on its last row and its g on its first, zeros on the others.
Vec spread_of(const GdnBufs& tok, int tokens) {
  const Vec all = down(tok.base, tok.floats());
  const int u = tok.d.updates, nv = tok.d.nv;
  const size_t n = size_t(u) * tokens, kd = size_t(tok.d.nk) * tok.d.dk, vd = size_t(nv) * tok.d.dv;
  Vec out;
  auto same = [&](size_t at, size_t width) { out.insert(out.end(), all.begin() + at, all.begin() + at + n * width); };
  same(tok.o_v(), vd);
  for (size_t p = 0; p < n; ++p)
    for (size_t e = 0; e < kd; ++e) out.push_back(p % u == size_t(u - 1) ? all[tok.o_qn() + p / u * kd + e] : 0.0);
  same(tok.o_kn(), kd);
  same(tok.o_beta(), size_t(nv));
  for (size_t p = 0; p < n; ++p)
    for (int h = 0; h < nv; ++h) out.push_back(p % u == 0 ? all[tok.o_g() + p / u * nv + h] : 0.0);
  return out;
}

// What gdp_conv_prep writes for gdp_chunk: the values and betas of the tokens' u rows, their keys in bf16, and a row a
// token of q (bf16) and g.
Vec chunk_rows(const GdnBufs& ps, int tokens, int u) {
  const auto packed = gdp_packed_rows(ps);
  const Vec all = down(ps.base, packed.floats);
  const size_t n = size_t(u) * tokens, kd = size_t(ps.d.nk) * ps.d.dk, nv = size_t(ps.d.nv), vd = nv * ps.d.dv;
  Vec out;
  auto take = [&](size_t at, size_t count) { out.insert(out.end(), all.begin() + at, all.begin() + at + count); };
  auto take16 = [&](size_t at, size_t count) {
    const Vec x = down_bf16(reinterpret_cast<const bf16*>(ps.base + at), count);
    out.insert(out.end(), x.begin(), x.end());
  };
  take(packed.v, n * vd);
  take16(packed.q, size_t(tokens) * kd);
  take16(packed.k, n * kd);
  take(packed.beta, n * nv);
  take(packed.g, size_t(tokens) * nv);
  return out;
}

// gdn_conv and gdn_prep's token set as those: q and the keys rounded to bf16.
Vec chunk_rows_of(const GdnBufs& tok, int tokens) {
  const Vec all = down(tok.base, tok.floats());
  const size_t n = size_t(tok.d.updates) * tokens, kd = size_t(tok.d.nk) * tok.d.dk, nv = size_t(tok.d.nv);
  Vec out;
  auto take = [&](size_t at, size_t count, bool rounded) {
    Vec x(all.begin() + at, all.begin() + at + count);
    if (rounded) round_bf16(x);
    out.insert(out.end(), x.begin(), x.end());
  };
  take(tok.o_v(), n * nv * tok.d.dv, false);
  take(tok.o_qn(), size_t(tokens) * kd, true);
  take(tok.o_kn(), n * kd, true);
  take(tok.o_beta(), n * nv, false);
  take(tok.o_g(), size_t(tokens) * nv, false);
  return out;
}

// A token's output: the last of its u pseudo-rows' outputs ([u tokens][vd] on the device).
Vec token_outputs(const float* out, int tokens, int u, int vd) {
  const Vec all = down(out, size_t(u) * tokens * vd);
  Vec o(size_t(tokens) * vd);
  for (int t = 0; t < tokens; ++t)
    std::copy_n(all.begin() + (size_t(u) * t + u - 1) * vd, vd, o.begin() + size_t(t) * vd);
  return o;
}

// A prefill pass of a gated delta product on gdn_chunk's pseudo-rows, `rows` tokens from position pos0.  gdp_spread lays
// gdn_conv and gdn_prep's token set out as the pseudo-rows for gdn_chunk; gdp_conv_prep writes gdp_chunk's rows (their
// bits, q and the keys in bf16, and gdn_conv's window) from the in-projection's, each from slots of its own; gdp_chunk
// against the float64 recurrence (the chunked GDN's tolerance), and gdn_chunk's bits.  snap >= 0 (pos0 + snap a multiple
// of 32): the snapshot before token snap (gdp_conv_prep's window, gdp_chunk's state) is the state there, and inside the
// pass the pass cut there gives one pass's bits.  Dims gdn_chunk does not take (dk 64, or a GPU without the chunked
// prefill): the rows alone.
void gdp_prefill_case(GdnDims d, int rows, int pos0, int snap, bool steep, double tol) {
  const std::string tag = " (" + dims_tag(d) + ", " + std::to_string(rows) + " tokens from " + std::to_string(pos0) +
                          (snap >= 0 ? ", the snapshot before " + std::to_string(snap) : "") +
                          (steep ? ", A -2550" : "") + ")";
  std::printf("gated delta product, a prefill pass on gdn_chunk's pseudo-rows%s\n", tag.c_str());
  seed("gdp prefill", d.nk, d.dk, d.dv, d.ck, int(-d.g_min), rows, pos0, snap, int(steep));
  const GdpLayer L = gdp_layer(d, rows, steep);
  const int u = d.updates, vd = L.vd;
  // float64: the tokens in order from (S0, W0); the state and window before token snap
  Vec S = L.S0, win = L.W0, o(size_t(rows) * vd), Ss, Ws;
  int floored = 0;
  for (int r = 0; r < rows; ++r) {
    if (r == snap) Ss = S, Ws = win;
    gdp_ref_row(L, &L.proj[size_t(r) * L.ld], S, win, &o[size_t(r) * vd], &floored, gdn_chunk_takes(d.one_update()));
  }
  if (steep && d.g_min < 0.f) check(floored > 0, "the floor raises some g (" + std::to_string(floored) + " of them)");
  GdpDev g = gdp_dev(L, rows, 1);
  const size_t ss = g.ss, ws = g.ws;
  for (const int k : {0, 2}) {  // slots 0 and 2 start where slot 1 does; slot 3 takes the snapshot
    CK(cuda_copy(g.S + k * ss, g.S + ss, ss * sizeof(float), cudaMemcpyDeviceToDevice));
    CK(cuda_copy(g.W + k * ws, g.W + ws, ws * sizeof(float), cudaMemcpyDeviceToDevice));
  }
  DevParams* P = params(pos0, 1);
  const float *b = g.proj + L.C + vd, *a = b + u * d.nv;
  const int Rg = std::max(rows, gdn_chunk_rows());
  GdnBufs tok = GdnBufs::prefill(Rg, d), ps = GdnBufs::pseudo(Rg, d), pf = ps;
  tok.base = dev<float>(tok.floats());
  ps.base = dev<float>(ps.floats());
  pf.base = dev<float>(gdp_packed_rows(pf).floats);
  CK(cudaMemset(ps.base, 0xff, ps.floats() * sizeof(float)));  // poisoned apart: a value neither writes differs
  CK(cudaMemset(pf.base, 0x7f, gdp_packed_rows(pf).floats * sizeof(float)));
  const int snap_sel = snap >= 0 ? kSlotExplicit + 3 : -1;
  // fusion=0's way on slot 1: gdn_conv and gdn_prep on the token set, spread into the pseudo-rows
  gdn_conv(g.proj, L.ld, g.convw, g.W, ws, kSlotExplicit + 1, kSlotExplicit + 1, kSkipNever, tok, kSlotCur, P, rows, 0);
  gdn_prep(tok, kSlotCur, b, a, L.ld, g.alog, g.dtb, P, rows, 0);
  gdp_spread(tok, ps, rows, 0);
  // the fused way on slot 2, its window before token snap to slot 3
  gdp_conv_prep(g.proj, L.ld, b, a, L.ld, g.convw, g.W, ws, kSlotExplicit + 2, kSlotExplicit + 2, d, pf, g.alog, g.dtb,
                P, rows, 0, snap_sel, snap);
  expect("gdp_spread: the token set's values at their rows", pseudo_rows(ps, rows, u), spread_of(tok, rows), 0);
  expect("gdp_conv_prep: gdn_conv and gdn_prep's bits, q and the keys rounded to bf16", chunk_rows(pf, rows, u),
         chunk_rows_of(tok, rows), 0);
  const Vec Wd = down(g.W, 4 * ws);
  expect("gdp_conv_prep: gdn_conv's window bits", slot_of(Wd, 2, ws), slot_of(Wd, 1, ws), 0);
  expect("the window against float64", slot_of(Wd, 2, ws), win, 1e-6);
  if (snap >= 0) expect("the snapshot: the window before it", slot_of(Wd, 3, ws), Ws, 1e-6);
  std::vector<void*> owned{P, tok.base, ps.base, pf.base};
  if (!gdn_chunk_takes(d.one_update())) {
    std::printf("  (gdn_chunk does not take these dims%s: the pseudo-rows alone)\n",
                gdn_chunk_device() ? "" : " on this GPU");
  } else {
    float *o1 = dev<float>(size_t(u) * rows * vd), *o2 = dev<float>(size_t(rows) * vd);
    owned.insert(owned.end(), {o1, o2});
    check(gdn_chunk(g.S, ss, kSlotExplicit + 1, ps, P, u * pos0, o1, u * rows, 0),
          "gdn_chunk takes the spread pseudo-rows");
    check(gdp_chunk(g.S, ss, kSlotExplicit + 2, pf, P, pos0, o2, rows, 0, snap_sel, snap),
          "gdp_chunk takes gdp_conv_prep's rows");
    const Vec out = down(o2, size_t(rows) * vd), Sd = down(g.S, 4 * ss);
    expect("outputs against float64", out, o, tol);
    expect("state against float64", slot_of(Sd, 2, ss), S, tol);
    expect("fusion=0: the same output bits", token_outputs(o1, rows, u, vd), out, 0);
    expect("fusion=0: the same state bits", slot_of(Sd, 1, ss), slot_of(Sd, 2, ss), 0);
    if (snap >= 0) expect("the snapshot: the state before it", slot_of(Sd, 3, ss), Ss, tol);
    if (snap > 0 && snap < rows) {  // two passes cut at the snapshot on slot 0, a pseudo set each: one pass's bits
      const int n2 = rows - snap;
      GdnBufs pa = GdnBufs::pseudo(std::max(snap, gdn_chunk_rows()), d);
      GdnBufs pb = GdnBufs::pseudo(std::max(n2, gdn_chunk_rows()), d);
      pa.base = dev<float>(gdp_packed_rows(pa).floats);
      pb.base = dev<float>(gdp_packed_rows(pb).floats);
      float *oa = dev<float>(size_t(snap) * vd), *ob = dev<float>(size_t(n2) * vd);
      owned.insert(owned.end(), {pa.base, pb.base, oa, ob});
      const float* p2 = g.proj + size_t(snap) * L.ld;
      gdp_conv_prep(g.proj, L.ld, b, a, L.ld, g.convw, g.W, ws, kSlotExplicit + 0, kSlotExplicit + 0, d, pa, g.alog,
                    g.dtb, P, snap, 0);
      const bool took = gdp_chunk(g.S, ss, kSlotExplicit + 0, pa, P, pos0, oa, snap, 0);
      const Vec Sa = slot_of(down(g.S, 4 * ss), 0, ss), Wa = slot_of(down(g.W, 4 * ws), 0, ws);
      gdp_conv_prep(p2, L.ld, p2 + L.C + vd, p2 + L.C + vd + u * d.nv, L.ld, g.convw, g.W, ws, kSlotExplicit + 0,
                    kSlotExplicit + 0, d, pb, g.alog, g.dtb, P, n2, 0);
      check(took && gdp_chunk(g.S, ss, kSlotExplicit + 0, pb, P, pos0 + snap, ob, n2, 0),
            "two passes: gdp_chunk takes them");
      expect("the snapshot: the state bits of a pass ending there", slot_of(Sd, 3, ss), Sa, 0);
      expect("the snapshot: the window bits of a pass ending there", slot_of(Wd, 3, ws), Wa, 0);
      Vec two = down(oa, size_t(snap) * vd);
      const Vec tail = down(ob, size_t(n2) * vd);
      two.insert(two.end(), tail.begin(), tail.end());
      expect("two passes cut there: one pass's output bits", two, out, 0);
      expect("two passes cut there: one pass's state bits", slot_of(down(g.S, 4 * ss), 0, ss), slot_of(Sd, 2, ss), 0);
      expect("two passes cut there: one pass's window bits", slot_of(down(g.W, 4 * ws), 0, ws), slot_of(Wd, 2, ws), 0);
    }
  }
  for (void* p : owned) CK(cudaFree(p));
  free_dev(g);
}

}  // namespace

void test_gdp_recur() {
  gdp_recur_case(gdp_dims(4, 128, 64, 4, 0.f), 1, false, 1e-5);     // NemoChonk's heads, plain decoding
  gdp_recur_case(gdp_dims(4, 128, 64, 4, -1.f), 8, false, 1e-5);    // a stage of the lanes kernel, the floor
  gdp_recur_case(gdp_dims(4, 128, 64, 4, -20.f), 16, true, 1e-5);   // A -2550 with its floor
  gdp_recur_case(gdp_dims(4, 128, 64, 4, 0.f), 16, true, 1e-5);     // A -2550, no floor: exp(g) 0
  gdp_recur_case(gdp_dims(2, 32, 32, 4, -1.f), 37, false, 1e-5);    // stages, more rows than a conv block
  gdp_recur_case(gdp_dims(2, 24, 40, 3, -1.f), 9, false, 1e-5);     // generic kernels (dk 24, ck 3)
}

// gdn_round's shapes: NemoChonk's heads (24 of them too), 1 to 4 rows, the norm's forms.
void test_gdp_round() {
  auto dims = [](int nv, int dv, float g_min, bool gate_first, bool per_head, bool sigmoid) {
    GdnDims d = gdp_dims(nv, 128, dv, 4, g_min);
    d.gate_first = gate_first;
    d.norm_per_head = per_head;
    d.sigmoid_output = sigmoid;
    return d;
  };
  const GdnDims flash = dims(4, 64, -1.f, true, true, true);
  check(gdn_round_fits(flash, 4, nullptr, 4, TL) && !gdn_round_fits(flash, 5, nullptr, 4, TL),
        "a gated delta product's round of more than 4 rows: the separate kernels");
  for (const int rows : {1, 2, 3, 4}) gdp_round_case(dims(4, 64, -1.f, true, true, true), rows, false, 1e-5);
  gdp_round_case(dims(24, 64, 0.f, true, true, true), 1, true, 1e-5);    // Nano's heads, no floor
  gdp_round_case(dims(24, 64, -20.f, true, true, true), 4, true, 1e-5);  // the floor
  gdp_round_case(dims(4, 64, 0.f, false, false, false), 4, false, 1e-5);
  GdnDims shared = dims(4, 64, -1.f, true, true, true);  // two value heads a key head
  shared.nk = 2;
  gdp_round_case(shared, 3, false, 1e-5);
  gdp_round_case(dims(4, 64, 0.f, true, false, false), 2, false, 1e-5);
  gdp_round_case(dims(2, 48, 0.f, false, true, true), 4, false, 1e-5);  // a head's last group of 16 values
  gdp_round_case(dims(2, 48, 0.f, true, true, false), 1, false, 1e-5);
}

void test_gdp_tree_fold() {
  gdp_tree_case(gdp_dims(4, 128, 64, 4, -1.f), 12, 1, 3, 1e-5);   // a random tree, three layers
  gdp_tree_case(gdp_dims(4, 128, 64, 4, 0.f), 16, 6, 2, 1e-5);    // a trunk, then branches: the tree's most rows
  gdp_tree_case(gdp_dims(2, 32, 32, 4, -1.f), 9, 1, 2, 1e-5);
  gdp_checkpoint_case(gdp_dims(4, 128, 64, 4, -1.f), 5, 7);
  gdp_checkpoint_case(gdp_dims(2, 24, 40, 3, 0.f), 3, 4);         // generic kernels
}

// gdp_gated_norm and gdp_gated_norm_split against float64 (gdn_out_norm): the gate before the norm or after it, a
// weight a head or one for all, silu or sigmoid; o rows nv dv apart (a round's) or 3 nv dv (a prefill pass's
// pseudo-rows, a token's output its last); into the split where the fused region takes the block (nv dv a multiple of
// 64: fused_gdn) (bf16 parts: a GEMM's bits on the plain rows; 8 bits: blocks_stage's rows and a Q4_K GEMM's bits).
// The gate after the norm with one weight is gdn_gated_norm's arithmetic: its bits.
void test_gdp_gated_norm() {
  std::printf("gated delta product: the gated norm\n");
  const int N = 96;
  for (const GdnDims base : {GdnDims{4, 4, 128, 64, 4}, GdnDims{2, 2, 32, 128, 4}, GdnDims{3, 3, 32, 48, 4}}) {
    seed("gdp gated norm", base.nv, base.dv);
    const int nv = base.nv, dv = base.dv, vd = nv * dv, ld_z = 2 * vd + 3;
    Vec w = randv(size_t(vd), 0.3), wv = randv(size_t(N) * vd, 1.0 / std::sqrt(vd));
    for (double& x : w) x += 1.0;
    round_bf16(wv);
    float* dw = up(w);
    bf16* bw = up_bf16(wv);
    const bool split = vd % 64 == 0, q8 = split && dv % 32 == 0;
    const BlockType& q4k = block_type(FLYX_DT_GGML_Q4_K);
    BlockMat qw{};
    if (q8) {
      qw = up_blocks(q4k.dtype, random_blocks(q4k, size_t(N) * vd / flyx_block_values(q4k.dtype)), N);
      qw.q8 = true;
    }
    for (const int rows : {1, 5, 16, 40}) {
      const Vec o3 = randv(size_t(rows) * 3 * vd), z = randv(size_t(rows) * ld_z, 2.0);
      float *do3 = up(o3), *dz = up(z), *dy = dev<float>(size_t(rows) * vd), *dy2 = dev<float>(size_t(rows) * vd);
      float *y1 = dev<float>(size_t(rows) * N), *y2 = dev<float>(size_t(rows) * N);
      for (const int pseudo : {0, 1})
        for (const int gate_first : {1, 0})
          for (const int per_head : {1, 0})
            for (const int sig : {0, 1}) {
              GdnDims d = base;
              d.updates = 3;
              d.gate_first = gate_first;
              d.norm_per_head = per_head;
              d.sigmoid_output = sig;
              const int ld_o = pseudo ? 3 * vd : vd;
              const size_t first = pseudo ? size_t(2) * vd : 0;  // a token's last pseudo-row
              const float* dov = do3 + first;
              const std::string tag = std::string(" (") + (gate_first ? "gate first" : "gate after") +
                                      (per_head ? ", a weight a head" : ", one weight") +
                                      (sig ? ", sigmoid" : ", silu") + ", dv " + std::to_string(dv) + ", " +
                                      std::to_string(rows) + " rows" + (pseudo ? ", o 3 nv dv apart" : "") + ")";
              Vec want(size_t(rows) * vd);
              for (int r = 0; r < rows; ++r)
                for (int h = 0; h < nv; ++h)
                  ops::gdn_out_norm(&o3[size_t(r) * ld_o + first + size_t(h) * dv],
                                    &z[size_t(r) * ld_z + size_t(h) * dv], &w[per_head ? size_t(h) * dv : 0], dv, 1e-6,
                                    gate_first != 0, sig != 0, &want[size_t(r) * vd + size_t(h) * dv]);
              gdp_gated_norm(dov, ld_o, dz, ld_z, dw, 1e-6f, dy, rows, d, 0);
              const Vec got = down(dy, want.size());
              expect("gdp_gated_norm" + tag, got, want, 1e-5);
              if (!gate_first && !per_head && !pseudo) {
                gdn_gated_norm(dov, dz, ld_z, dw, 1e-6f, dy2, rows, d, 0);
                expect("gdn_gated_norm's bits" + tag, got, down(dy2, want.size()), 0);
              }
              if (split) {
                gemm(dy, vd, bw, N, vd, y1, N, rows, false, TL);
                gdp_gated_norm_split(dov, ld_o, dz, ld_z, dw, 1e-6f, rows, d, TL);
                gemm_presplit(bw, N, vd, y2, N, rows, false, TL);
                expect("into the split, a bf16 GEMM: the bits on its rows" + tag, down(y2, size_t(rows) * N),
                       down(y1, size_t(rows) * N), 0);
              }
              if (q8) {  // the staging poisoned between them: the split's own rows
                blocks_stage(dy, vd, vd, rows, TL, true);
                const Q8Rows staged = q8_rows(rows, vd);
                gemm_blocks_staged(qw, vd, y1, N, rows, false, TL);
                CK(cudaMemset(TL.scratch->q8, 0x55, size_t(rows) * vd));
                CK(cudaMemset(TL.scratch->q8_scale, 0x55, size_t(rows) * vd / 32 * sizeof(float)));
                if (rows <= 16) CK(cudaMemset(TL.scratch->q8_sums, 0x55, size_t(rows) * vd / 16 * sizeof(float)));
                gdp_gated_norm_split(dov, ld_o, dz, ld_z, dw, 1e-6f, rows, d, TL, true);
                check(q8_rows(rows, vd) == staged, "in 8 bits: blocks_stage's rows" + tag);
                gemm_blocks_staged(qw, vd, y2, N, rows, false, TL);
                expect("in 8 bits, a Q4_K GEMM: the bits on its rows" + tag, down(y2, size_t(rows) * N),
                       down(y1, size_t(rows) * N), 0);
              }
            }
      for (void* p : std::initializer_list<void*>{do3, dz, dy, dy2, y1, y2}) CK(cudaFree(p));
    }
    for (const void* p : std::initializer_list<const void*>{dw, bw, qw.data, qw.scales})
      if (p) CK(cudaFree(const_cast<void*>(p)));
  }
}

// The gated norm on rows and weights aligned in fours (four values a thread) against float64, and the bits of the same
// rows apart by an odd number of values (a value a thread), plain, into the split and in 8 bits.
void test_gdp_gated_norm_fours() {
  std::printf("gated delta product: the gated norm in fours\n");
  for (const GdnDims base : {GdnDims{4, 4, 128, 64, 4}, GdnDims{2, 2, 32, 128, 4}, GdnDims{2, 2, 32, 96, 4},
                             GdnDims{4, 4, 32, 32, 4}, GdnDims{24, 24, 128, 64, 4}})
    for (const int rows : {1, 5, 16, 40}) {
      seed("gdp gated norm in fours", base.nv, base.dv, rows);
      const int nv = base.nv, dv = base.dv, vd = nv * dv, ld4 = 2 * vd, ld1 = 2 * vd + 3;
      const size_t n = size_t(rows) * vd;
      const Vec o = as_float(randv(n)), z = as_float(randv(size_t(rows) * ld4, 2.0)), w = as_float(randv(size_t(vd)));
      float *d_o = up(o), *dz4 = up(z), *dz1 = dev<float>(size_t(rows) * ld1), *dw = up(w), *y4 = dev<float>(n),
            *y1 = dev<float>(n);
      CK(cudaMemcpy2D(dz1, size_t(ld1) * sizeof(float), dz4, size_t(ld4) * sizeof(float), size_t(vd) * sizeof(float),
                      rows, cudaMemcpyDeviceToDevice));
      for (const int form : {0, 1, 2, 3, 4, 5, 6, 7}) {
        GdnDims d = base;
        d.updates = 3;
        d.gate_first = form & 1;
        d.norm_per_head = form >> 1 & 1;
        d.sigmoid_output = form >> 2;
        const std::string tag = std::string(" (") + (d.gate_first ? "gate first" : "gate after") +
                                (d.norm_per_head ? ", a weight a head" : ", one weight") +
                                (d.sigmoid_output ? ", sigmoid" : ", silu") + ", " + std::to_string(nv) + " x " +
                                std::to_string(dv) + ", " + std::to_string(rows) + " rows)";
        Vec want(n);
        for (int r = 0; r < rows; ++r)
          for (int h = 0; h < nv; ++h)
            ops::gdn_out_norm(&o[size_t(r) * vd + size_t(h) * dv], &z[size_t(r) * ld4 + size_t(h) * dv],
                              &w[d.norm_per_head ? size_t(h) * dv : 0], dv, 1e-6, d.gate_first != 0,
                              d.sigmoid_output != 0, &want[size_t(r) * vd + size_t(h) * dv]);
        gdp_gated_norm(d_o, vd, dz4, ld4, dw, 1e-6f, y4, rows, d, 0);
        expect("in fours" + tag, down(y4, n), want, 1e-5);
        gdp_gated_norm(d_o, vd, dz1, ld1, dw, 1e-6f, y1, rows, d, 0);
        check(raw_bytes(y4, n) == raw_bytes(y1, n), "in fours: the bits of one by one" + tag);
        const Out s = split_out(TL, rows, vd);
        auto planes = [&] {  // what the split holds, overwritten after
          std::vector<unsigned char> all;
          auto add = [&](auto* p) {
            if (!p) return;
            const auto b = raw_bytes(p, n);
            all.insert(all.end(), b.begin(), b.end());
            CK(cudaMemset(p, 0x55, n * sizeof(*p)));
          };
          add(s.hi), add(s.mid), add(s.lo), add(s.f32);
          return all;
        };
        planes();
        gdp_gated_norm_split(d_o, vd, dz4, ld4, dw, 1e-6f, rows, d, TL);
        const auto split4 = planes();
        gdp_gated_norm_split(d_o, vd, dz1, ld1, dw, 1e-6f, rows, d, TL);
        check(planes() == split4, "in fours into the split: the bits of one by one" + tag);
        gdp_gated_norm_split(d_o, vd, dz4, ld4, dw, 1e-6f, rows, d, TL, true);
        const Q8Rows fours = q8_rows(rows, vd);
        poison_staged(rows, vd, true);
        gdp_gated_norm_split(d_o, vd, dz1, ld1, dw, 1e-6f, rows, d, TL, true);
        check(q8_rows(rows, vd) == fours, "in fours in 8 bits: the bits of one by one" + tag);
      }
      for (float* p : {d_o, dz4, dz1, dw, y4, y1}) CK(cudaFree(p));
    }
}

void test_gdp_prefill() {
  gdp_prefill_case(gdp_dims(4, 128, 64, 4, -20.f), 150, 64, 96, false, 1e-2);  // Flash's heads and floor
  gdp_prefill_case(gdp_dims(4, 128, 64, 4, 0.f), 300, 0, 160, false, 1e-2);    // Nano's (no floor), a longer pass
  gdp_prefill_case(gdp_dims(2, 128, 64, 3, -1.f), 77, 32, 0, false, 1e-2);     // the generic conv; a snapshot at 0
  gdp_prefill_case(gdp_dims(4, 128, 64, 4, -20.f), 5, 32, -1, false, 1e-2);    // fewer tokens than a block's rows
  gdp_prefill_case(gdp_dims(4, 128, 64, 4, -1.f), 100, 37, 27, false, 1e-2);   // a start inside a chunk
  gdp_prefill_case(gdp_dims(96, 128, 64, 4, 0.f), 70, 0, 32, false, 1e-2);     // more scan blocks than a GPU's SMs
  gdp_prefill_case(gdp_dims(3, 64, 64, 4, -1.f), 40, 0, 32, false, 1e-2);      // dk 64: the rows alone
}

// NemoChonk's ssm_a (A -2550 on every other head): a token's g near -2550 times softplus, which Flash floors at -20
// and Nano does not (exp(g) 0 in float32, and in the chunk's exp(gamma_t - gamma_s) <= 1 too): finite, within the
// chunked tolerance of float64.
void test_gdp_chunk_extreme() {
  gdp_prefill_case(gdp_dims(4, 128, 64, 4, -20.f), 100, 0, 64, true, 1e-2);
  gdp_prefill_case(gdp_dims(4, 128, 64, 4, 0.f), 100, 0, 64, true, 1e-2);
}

}  // namespace flyx::optest
