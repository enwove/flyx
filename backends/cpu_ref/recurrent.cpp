// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Mixers with a recurrent state: gated delta nets, Mamba-2, short convolutions.
#include <algorithm>
#include <cmath>
#include <utility>

#include "backends/cpu_ref/layers.h"
#include "backends/cpu_ref/parts.h"
#include "backends/cpu_ref/sequence.h"
#include "flyx/backend_abi.h"
#include "ops/ops.h"

namespace flyx::backends::cpu_ref {
using namespace ops;

namespace {

// A gated delta net's rows kept for a fold (fold_into), zeroed: a row's u steps per value head, k [u][dk], v [u][dv],
// beta [u].
void keep_gdn_rows(Slot& sl, int L, int rows, int nv, int dk, int dv, int cdim, int u = 1) {
  sl.k[L].assign(size_t(rows) * nv * u * dk, 0);
  sl.v[L].assign(size_t(rows) * nv * u * dv, 0);
  sl.beta[L].assign(size_t(rows) * nv * u, 0);
  sl.g[L].assign(size_t(rows) * nv, 0);
  sl.mixed[L].assign(size_t(rows) * cdim, 0);
}

// Mamba-2's mixer (FLYX_GDN_RULE_SSM) on a gated delta net's state: the rows a round keeps are its k (the head's
// group's B), v (x), beta (dt) and g.
void ssm_mixer(RefSeq* s, int block_idx, const flyx_gdn_block& B, bool verify) {
  const auto* M = s->m;
  const int L = B.state, H = B.hidden, nk = B.nk, nv = B.nv, dk = B.dk, dv = B.dv, ck = B.conv;
  const int kd = nk * dk, vd = nv * dv, cdim = 2 * kd + vd, rep = nv / nk;
  const flyx_activation_capture* cap = !verify && block_has_capture(s->capture, block_idx) ? s->capture : nullptr;
  Slot& sl = s->slot[cur_slot(s)];
  Vec S = sl.S[L], win = sl.conv[L];  // copies; written back only for prefill
  if (verify) keep_gdn_rows(sl, L, s->rows, nv, dk, dv, cdim);
  const double* cb = B.conv_b >= 0 ? M->vec(B.conv_b).data() : nullptr;
  const Vec &cw = M->vec(B.conv_w), &alog = M->vec(B.A_log), &dtb = M->vec(B.dt_bias), &D = M->vec(B.D);
  Vec h(H), mixed(cdim), conv(cdim), z(vd), b(nv), o(vd), y(H), t(vd);
  for (int r = 0; r < s->rows; ++r) {
    const int cslot = cap ? capture_slot(cap, s->start + r) : -1;
    double* xr = &s->x[size_t(r) * H];
    norm(M, B.norm, xr, H, h.data());
    if (cslot >= 0) {
      capture_write(cap, block_idx, FLYX_PROJ_GDN_QKV, false, cslot, h.data(), H);
      capture_write(cap, block_idx, FLYX_PROJ_GDN_Z, false, cslot, h.data(), H);
      capture_write(cap, block_idx, FLYX_PROJ_GDN_B, false, cslot, h.data(), H);
    }
    lin(M, B.qkv, h.data(), 1, H, cdim, mixed.data(), s->rows);
    lin(M, B.z, h.data(), 1, H, vd, z.data(), s->rows);
    lin(M, B.b, h.data(), 1, H, nv, b.data(), s->rows);
    if (cslot >= 0) {
      capture_write(cap, block_idx, FLYX_PROJ_GDN_QKV, true, cslot, mixed.data(), cdim);
      capture_write(cap, block_idx, FLYX_PROJ_GDN_Z, true, cslot, z.data(), vd);
      capture_write(cap, block_idx, FLYX_PROJ_GDN_B, true, cslot, b.data(), nv);
    }
    conv_row(win.data(), mixed.data(), cw.data(), cdim, ck, conv.data(), cb);
    conv_push(win.data(), mixed.data(), cdim, ck);
    for (int vh = 0; vh < nv; ++vh) {
      const double* v = &conv[size_t(vh) * dv];
      const double* k = &conv[vd + size_t(vh / rep) * dk];
      const double* q = &conv[vd + kd + size_t(vh / rep) * dk];
      const double dt = softplus(b[vh] + dtb[vh]);
      const double g = (B.decay == FLYX_GDN_DECAY_NEG_EXP ? alog[vh] : -std::exp(alog[vh])) * dt;
      ssm_row(&S[size_t(vh) * dv * dk], q, k, v, dt, g, D[vh], dk, dv, &o[size_t(vh) * dv]);
      if (verify) {
        const size_t at = size_t(r) * nv + vh;
        std::copy(k, k + dk, &sl.k[L][at * dk]);
        std::copy(v, v + dv, &sl.v[L][at * dv]);
        sl.beta[L][at] = dt;
        sl.g[L][at] = g;
      }
    }
    ssm_gated_norm(o.data(), z.data(), M->vec(B.out_norm.w).data(), vd, nk, B.out_norm.eps, t.data());
    if (verify) std::copy(mixed.begin(), mixed.end(), &sl.mixed[L][size_t(r) * cdim]);
    if (cslot >= 0) capture_write(cap, block_idx, FLYX_PROJ_GDN_OUT, false, cslot, t.data(), vd);
    lin(M, B.out, t.data(), 1, vd, H, y.data(), s->rows);
    if (cslot >= 0) capture_write(cap, block_idx, FLYX_PROJ_GDN_OUT, true, cslot, y.data(), H);
    for (int c = 0; c < H; ++c) xr[c] = residual_add(M, s->rows, xr[c], y[c]);
  }
  if (!verify) {
    sl.S[L] = std::move(S);
    sl.conv[L] = std::move(win);
  }
}

}  // namespace

void gdn_mixer(RefSeq* s, const flyx_gdn_block& B, bool verify, int block_idx) {
  if (B.rule == FLYX_GDN_RULE_SSM) return ssm_mixer(s, block_idx, B, verify);
  const auto* M = s->m;
  const int L = B.state;
  const int H = B.hidden, nk = B.nk, nv = B.nv, dk = B.dk, dv = B.dv, ck = B.conv;
  const int u = std::max(B.updates, 1);
  const int kd = nk * dk, cdim = flyx_gdn_channels(&B), rep = nv / nk;
  const flyx_activation_capture* cap = !verify && block_has_capture(s->capture, block_idx) ? s->capture : nullptr;
  Slot& sl = s->slot[cur_slot(s)];
  Vec S = sl.S[L], win = sl.conv[L];  // copies; written back only for prefill
  if (verify) keep_gdn_rows(sl, L, s->rows, nv, dk, dv, cdim, u);
  const Vec& cw = M->vec(B.conv_w);
  const Vec& alog = M->vec(B.A_log);
  const Vec& dtb = M->vec(B.dt_bias);
  const Vec* out_w = B.out_norm.w >= 0 ? &M->vec(B.out_norm.w) : nullptr;  // [dv], or [nv dv] (out_norm_heads)
  Vec h(H), mixed(cdim), conv(cdim), z(nv * dv), b(size_t(u) * nv), a(nv), o(nv * dv), y(H);
  Vec ks(size_t(u) * dk), vs(size_t(u) * dv), betas(u), head_w(dv);  // a value head's steps; its norm's weights
  for (int r = 0; r < s->rows; ++r) {
    const int cslot = cap ? capture_slot(cap, s->start + r) : -1;
    double* xr = &s->x[size_t(r) * H];
    if (B.body_only) std::copy_n(xr, H, h.data());
    else norm(M, B.norm, xr, H, h.data());
    if (cslot >= 0) {
      capture_write(cap, block_idx, FLYX_PROJ_GDN_QKV, false, cslot, h.data(), H);
      capture_write(cap, block_idx, FLYX_PROJ_GDN_Z, false, cslot, h.data(), H);
      capture_write(cap, block_idx, FLYX_PROJ_GDN_B, false, cslot, h.data(), H);
      capture_write(cap, block_idx, FLYX_PROJ_GDN_A, false, cslot, h.data(), H);
    }
    if (B.qkv >= 0) {
      lin(M, B.qkv, h.data(), 1, H, cdim, mixed.data(), s->rows);
    } else {  // q, k and v apart: their rows the channels' in that order
      lin(M, B.q, h.data(), 1, H, kd, mixed.data(), s->rows);
      lin(M, B.k, h.data(), 1, H, u * kd, mixed.data() + kd, s->rows);
      lin(M, B.v, h.data(), 1, H, u * nv * dv, mixed.data() + size_t(u + 1) * kd, s->rows);
    }
    lin(M, B.z, h.data(), 1, H, nv * dv, z.data(), s->rows);
    lin(M, B.b, h.data(), 1, H, u * nv, b.data(), s->rows);
    lin(M, B.a, h.data(), 1, H, nv, a.data(), s->rows);
    // ABI 50: the block's own adapters, in the weights' head order (open reorders them)
    lora(M, B.lora[FLYX_GDN_LIN_QKV], h.data(), 1, H, cdim, mixed.data());
    lora(M, B.lora[FLYX_GDN_LIN_Z], h.data(), 1, H, nv * dv, z.data());
    lora(M, B.lora[FLYX_GDN_LIN_B], h.data(), 1, H, nv, b.data());
    lora(M, B.lora[FLYX_GDN_LIN_A], h.data(), 1, H, nv, a.data());
    if (cslot >= 0) {
      capture_write(cap, block_idx, FLYX_PROJ_GDN_QKV, true, cslot, mixed.data(), cdim);
      capture_write(cap, block_idx, FLYX_PROJ_GDN_Z, true, cslot, z.data(), nv * dv);
      capture_write(cap, block_idx, FLYX_PROJ_GDN_B, true, cslot, b.data(), u * nv);
      capture_write(cap, block_idx, FLYX_PROJ_GDN_A, true, cslot, a.data(), nv);
    }
    bool adapted = false;
    for (const flyx_lora& l : B.lora) adapted = adapted || l.rank > 0;
    // NVFP4 inputs in a pass: the engine holds the in-projection's rows in bf16 (as vLLM and SGLang do); beside
    // adapters, whose products it adds in float32, and in a gated delta product's pass (u > 1), in float32
    if (u == 1 && s->rows > FLYX_MAX_ROWS && !adapted &&
        M->inputs[size_t(B.qkv >= 0 ? B.qkv : B.q)] == Inputs::kNvfp4Bf16)
      for (Vec* v : {&mixed, &z, &b, &a})
        for (double& e : *v) e = ops::round_bf16(e);
    conv_row(win.data(), mixed.data(), cw.data(), cdim, ck, conv.data());
    conv_push(win.data(), mixed.data(), cdim, ck);
    for (int kh = 0; kh < nk; ++kh) {  // q's head and every step's key of that head
      l2norm(&conv[size_t(kh) * dk], dk, 1e-6);
      for (int j = 0; j < u; ++j) l2norm(&conv[kd + (size_t(j) * nk + kh) * dk], dk, 1e-6);
      for (int i = 0; i < dk; ++i) conv[size_t(kh) * dk + i] /= std::sqrt(double(dk));
    }
    for (int vh = 0; vh < nv; ++vh) {
      const int kh = B.head_order == FLYX_GDN_HEADS_TILED ? vh % nk : vh / rep;
      const double g = gdn_decay(a[vh], dtb[vh], alog[vh], B.decay, B.decay_min);
      for (int j = 0; j < u; ++j) {  // step j's key, value and beta, gathered from the update-major channels
        std::copy_n(&conv[kd + (size_t(j) * nk + kh) * dk], dk, &ks[size_t(j) * dk]);
        std::copy_n(&conv[size_t(u + 1) * kd + (size_t(j) * nv + vh) * dv], dv, &vs[size_t(j) * dv]);
        betas[j] = sigmoid(b[size_t(j) * nv + vh]);
      }
      double* ov = &o[size_t(vh) * dv];
      gdn_product_row(&S[size_t(vh) * dv * dk], &conv[size_t(kh) * dk], ks.data(), vs.data(), betas.data(), g, u,
                      dk, dv, ov);
      if (verify) {
        const size_t at = size_t(r) * nv + vh;
        std::copy_n(ks.data(), size_t(u) * dk, &sl.k[L][at * u * dk]);
        std::copy_n(vs.data(), size_t(u) * dv, &sl.v[L][at * u * dv]);
        std::copy_n(betas.data(), u, &sl.beta[L][at * u]);
        sl.g[L][at] = g;
      }
      const double* wv = nullptr;  // the head's norm weights with the norm's offset in them (rmsnorm's offset + w)
      if (out_w) {
        const double* w = out_w->data() + (B.out_norm_heads ? size_t(vh) * dv : 0);
        for (int j = 0; j < dv; ++j) head_w[j] = B.out_norm.offset + w[j];
        wv = head_w.data();
      }
      gdn_out_norm(ov, &z[size_t(vh) * dv], wv, dv, B.out_norm.eps, B.gate_first != 0, B.out_gate_act != 0, ov);
    }
    if (verify) std::copy(mixed.begin(), mixed.end(), &sl.mixed[L][size_t(r) * cdim]);
    if (cslot >= 0) capture_write(cap, block_idx, FLYX_PROJ_GDN_OUT, false, cslot, o.data(), nv * dv);
    lin(M, B.out, o.data(), 1, nv * dv, H, y.data(), s->rows);
    lora(M, B.lora[FLYX_GDN_LIN_OUT], o.data(), 1, nv * dv, H, y.data());
    if (cslot >= 0) capture_write(cap, block_idx, FLYX_PROJ_GDN_OUT, true, cslot, y.data(), H);
    for (int c = 0; c < H; ++c) xr[c] = B.body_only ? y[c] : residual_add(M, s->rows, xr[c], y[c]);
  }
  if (!verify) {
    sl.S[L] = std::move(S);
    sl.conv[L] = std::move(win);
  }
}

void run_shortconv_slice(RefSeq* s, int L, int off, int len, int conv, int n_heads, const double* in, int w_idx,
                         const double* dyn, bool verify, Vec* out) {
  const int R = s->rows;
  const int C_tot = s->m->states[size_t(L)].channels;
  const int hist = conv - 1;
  Slot& sl = s->slot[cur_slot(s)];
  Vec sub_st(size_t(hist) * size_t(len), 0.0);
  for (int k = 0; k < hist; ++k)
    std::copy_n(sl.sc[size_t(L)].data() + size_t(k) * size_t(C_tot) + size_t(off), len,
                sub_st.data() + size_t(k) * size_t(len));
  const Vec& w = s->m->vec(w_idx);
  out->assign(size_t(R) * size_t(len), 0.0);
  shortconv(in, w.data(), dyn, sub_st.data(), R, len, conv, n_heads, out->data());
  if (!verify) {
    for (int k = 0; k < hist; ++k)
      std::copy_n(sub_st.data() + size_t(k) * size_t(len), len,
                  sl.sc[size_t(L)].data() + size_t(k) * size_t(C_tot) + size_t(off));
  } else {
    for (int r = 0; r < R; ++r)
      std::copy_n(in + size_t(r) * size_t(len), len,
                  sl.sc_in[size_t(L)].data() + size_t(r) * size_t(C_tot) + size_t(off));
  }
}

}  // namespace flyx::backends::cpu_ref
