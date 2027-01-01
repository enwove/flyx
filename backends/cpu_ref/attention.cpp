// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Attention over K/V caches, whole, over the positions an index selects (QSA, DSA), and with relative positions.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "backends/common/abi_checks.h"
#include "backends/cpu_ref/layers.h"
#include "backends/cpu_ref/parts.h"
#include "backends/cpu_ref/sequence.h"
#include "flyx/backend_abi.h"
#include "flyx/kv_storage.h"
#include "ops/ops.h"
#include "ops/qsa/ref.h"

namespace flyx::backends::cpu_ref {
using namespace ops;

void q_proj(const RefModel* M, const flyx_attn_block& B, const double* h, int R, double* qg, int gemm_rows) {
  const int H = B.hidden, q = B.n_heads * B.head_dim;
  if (B.gate != FLYX_GATE_SEPARATE) {
    lin(M, B.q, h, R, H, (B.gate ? 2 : 1) * q, qg, gemm_rows);
    return;
  }
  Vec qs(size_t(R) * q), gs(size_t(R) * q);
  lin(M, B.q, h, R, H, q, qs.data(), gemm_rows);
  lin(M, B.gate_w, h, R, H, q, gs.data(), gemm_rows);
  for (int r = 0; r < R; ++r) {
    std::copy_n(&qs[size_t(r) * q], q, qg + size_t(r) * 2 * q);
    std::copy_n(&gs[size_t(r) * q], q, qg + size_t(r) * 2 * q + q);
  }
}

void dsa_write_key(RefSeq* s, const flyx_attn_block& b, const double* x, int pos, int gemm_rows) {
  const RefModel* M = s->m;
  const int D = b.index_dim;
  Vec projected(D);
  lin(M, b.index_k, x, 1, b.hidden, D, projected.data(), gemm_rows);
  dsa_key(projected.data(), M->vec(b.index_k_out.w).data(), M->vec(b.index_k_out.b).data(), b.index_k_out.eps, D,
          b.index_key_bits, s->K[b.index_state][0].data() + size_t(pos) * (D + 3));
}

std::vector<int> dsa_select(RefSeq* s, const flyx_attn_block& b, const double* x, int pos, int gemm_rows) {
  if (pos + 1 <= b.token_budget) return {};
  const RefModel* M = s->m;
  const int D = b.index_dim, Q = b.index_heads, H = b.hidden;
  const double* keys = s->K[b.index_state][0].data();
  Vec normed(H), queries(size_t(Q) * D), weights(Q), scores(size_t(pos) + 1);
  vnorm(M, b.index_q_in, x, H, normed.data());
  lin(M, b.index_q, normed.data(), 1, H, Q * D, queries.data(), gemm_rows);
  lin(M, b.index_w, x, 1, H, Q, weights.data(), gemm_rows);
  for (double& w : weights) w /= std::sqrt(double(D) * Q);
  for (int t = 0; t <= pos; ++t)
    scores[size_t(t)] = dsa_score(queries.data(), weights.data(), keys + size_t(t) * (D + 3), Q, D);
  return qsa_positions(scores, pos + 1, 1, b.token_budget);
}

namespace {

std::vector<int> dsa_positions(RefSeq* s, const flyx_attn_block& b, const double* x, int pos) {
  dsa_write_key(s, b, x, pos, s->rows);
  return dsa_select(s, b, x, pos, s->rows);
}

// QSA: retain raw keys and their RoPE coordinates. Pool before normalization and rotate at each group's first token.
std::vector<int> index_positions(RefSeq* s, const flyx_attn_block& b, const double* x, int pos, const int32_t* coords) {
  if (b.index_mode == FLYX_INDEX_DSA) return dsa_positions(s, b, x, pos);
  const int D = b.index_dim, Q = b.index_heads, G = b.group_size;
  auto& keys = s->K[b.index_state][0];
  auto raw = [&](int i) { return keys.data() + size_t(i) * (D + 3); };
  double* current = raw(pos);
  lin(s->m, b.index_k, x, 1, b.hidden, D, current, s->rows);
  for (int i = 0; i < 3; ++i) current[D + i] = coords ? coords[i] : pos + s->rope_delta;
  const int groups = (pos + 1) / G;
  if (groups <= b.token_budget / G) return {};
  auto rotary = b;
  rotary.head_dim = D;
  Vec queries(size_t(Q) * D), pooled(D), scores(groups);
  auto prep = [&](const flyx_norm& norm, double* head, const double* xyz) {
    const int32_t p[] = {int32_t(xyz[0]), int32_t(xyz[1]), int32_t(xyz[2])};
    Vec tmp(D);
    prep_head(s->m, rotary, norm, head, p[0], tmp.data(), p);
    std::copy(tmp.begin(), tmp.end(), head);
  };
  lin(s->m, b.index_q, x, 1, b.hidden, Q * D, queries.data(), s->rows);
  for (int h = 0; h < Q; ++h) prep(b.index_q_norm, queries.data() + size_t(h) * D, current + D);
  for (int g = 0; g < groups; ++g) {
    std::fill(pooled.begin(), pooled.end(), 0.0);
    for (int j = 0; j < G; ++j)
      for (int i = 0; i < D; ++i) pooled[i] += raw(g * G + j)[i];
    for (auto& v : pooled) v /= G;
    prep(b.index_k_norm, pooled.data(), raw(g * G) + D);
    scores[g] = qsa_score(queries.data(), pooled.data(), Q, D);
  }
  return qsa_positions(scores, pos + 1, G, b.token_budget);
}

}  // namespace

void round_kv_nvfp4(int nkv, int hd, double* row_vals) {
  std::vector<float> xf(size_t(nkv) * size_t(hd));
  for (size_t i = 0; i < xf.size(); ++i) xf[i] = static_cast<float>(row_vals[i]);
  std::vector<uint8_t> packed(ops::kv_nvfp4_row_bytes(nkv, hd));
  std::vector<float> inv(static_cast<size_t>(nkv));
  ops::kv_nvfp4_pack(xf.data(), nkv, hd, packed.data(), inv.data());
  ops::kv_nvfp4_unpack(packed.data(), inv.data(), nkv, hd, row_vals);
}

void gather_rows(const Vec& KC, const Vec& VC, const std::vector<int>& selected, int width, Vec* k, Vec* v) {
  k->clear();
  v->clear();
  k->reserve(selected.size() * width);
  v->reserve(selected.size() * width);
  for (int i : selected) {
    auto at = size_t(i) * width;
    k->insert(k->end(), KC.data() + at, KC.data() + at + width);
    v->insert(v->end(), VC.data() + at, VC.data() + at + width);
  }
}

void attn_mixer(RefSeq* s, const flyx_attn_block& B, int block_idx) {
  const auto* M = s->m;
  const int H = B.hidden, nh = B.n_heads, nkv = B.n_kv, hd = B.head_dim, R = s->rows;
  const int qw = (B.gate ? 2 : 1) * nh * hd;  // the q projection's rows: q, and the gate's with an output gate
  const flyx_activation_capture* cap = block_has_capture(s->capture, block_idx) ? s->capture : nullptr;
  Vec h(size_t(R) * H), qg(size_t(R) * qw), k(size_t(R) * nkv * hd), v(size_t(R) * nkv * hd);
  if (B.body_only) h = s->x;
  else for (int r = 0; r < R; ++r) norm(M, B.norm, &s->x[size_t(r) * H], H, &h[size_t(r) * H]);
  if (B.gate == FLYX_GATE_SEPARATE) {
    const int q = nh * hd;
    Vec qs(size_t(R) * q), gs(size_t(R) * q);
    lin(M, B.q, h.data(), R, H, q, qs.data(), R);
    lin(M, B.gate_w, h.data(), R, H, q, gs.data(), R);
    lora(M, B.lora[FLYX_LIN_Q], h.data(), R, H, q, qs.data());
    lora(M, B.gate_lora, h.data(), R, H, q, gs.data());
    for (int r = 0; r < R; ++r) {
      std::copy_n(&qs[size_t(r) * q], q, qg.data() + size_t(r) * 2 * q);
      std::copy_n(&gs[size_t(r) * q], q, qg.data() + size_t(r) * 2 * q + q);
    }
  } else {
    q_proj(M, B, h.data(), R, qg.data(), R);
    lora(M, B.lora[FLYX_LIN_Q], h.data(), R, H, qw, qg.data());  // q's and the gate's rows, the weight's layout (open)
  }
  if (!B.kv_shared) lin(M, B.k, h.data(), R, H, nkv * hd, k.data(), R);
  if (!B.kv_shared && !B.v_from_k) lin(M, B.v, h.data(), R, H, nkv * hd, v.data(), R);
  lora(M, B.lora[FLYX_LIN_K], h.data(), R, H, nkv * hd, k.data());
  if (B.v_from_k) {  // v is k's projection, before k's norm and rotary (Gemma 4's attention_k_eq_v)
    if (B.v >= 0 || B.lora[FLYX_LIN_V].rank || B.v_b >= 0) throw std::runtime_error("v from k beside a v weight");
    v = k;
  }
  lora(M, B.lora[FLYX_LIN_V], h.data(), R, H, nkv * hd, v.data());
  if (B.q_b >= 0 && B.gate) throw std::runtime_error("q biases on a gated attention block");
  for (auto [bw, y, n] : {std::tuple{B.q_b, &qg, nh * hd}, {B.k_b, &k, nkv * hd}, {B.v_b, &v, nkv * hd}})
    if (bw >= 0) {
      const Vec& b = M->vec(bw);
      for (int r = 0; r < R; ++r)
        for (int c = 0; c < n; ++c) (*y)[size_t(r) * n + c] += b[size_t(c)];
    }
  if (cap) {
    const bool interleaved = B.rope_kind == FLYX_ROPE_INTERLEAVED;
    const int perm_dim = B.rot_dim > 0 ? B.rot_dim : hd;
    Vec q_un(size_t(nh) * hd), g_un(B.gate ? size_t(nh) * hd : 0), k_un(size_t(nkv) * hd);
    for (int r = 0; r < R; ++r) {
      const int cslot = capture_slot(cap, s->start + r);
      if (cslot < 0) continue;
      const double* hr = &h[size_t(r) * H];
      capture_write(cap, block_idx, FLYX_PROJ_ATTN_Q, false, cslot, hr, H);
      if (!B.kv_shared) capture_write(cap, block_idx, FLYX_PROJ_ATTN_K, false, cslot, hr, H);
      if (!B.kv_shared && !B.v_from_k) capture_write(cap, block_idx, FLYX_PROJ_ATTN_V, false, cslot, hr, H);
      if (B.gate) capture_write(cap, block_idx, FLYX_PROJ_ATTN_GATE, false, cslot, hr, H);

      for (int hh = 0; hh < nh; ++hh) {
        const double* qsrc = &qg[size_t(r) * qw + q_at(B, hh)];
        for (int d = 0; d < hd; ++d) {
          const int sd = interleaved ? ops::rope_halves_source(d, perm_dim) : d;
          q_un[size_t(hh) * hd + d] = qsrc[sd];
        }
      }
      capture_write(cap, block_idx, FLYX_PROJ_ATTN_Q, true, cslot, q_un.data(), nh * hd);
      if (B.gate) {
        for (int hh = 0; hh < nh; ++hh)
          std::copy_n(&qg[size_t(r) * qw + gate_at(B, hh)], hd, &g_un[size_t(hh) * hd]);
        capture_write(cap, block_idx, FLYX_PROJ_ATTN_GATE, true, cslot, g_un.data(), nh * hd);
      }
      if (!B.kv_shared) {
        for (int hh = 0; hh < nkv; ++hh) {
          const double* ksrc = &k[(size_t(r) * nkv + hh) * hd];
          for (int d = 0; d < hd; ++d) {
            const int sd = interleaved ? ops::rope_halves_source(d, perm_dim) : d;
            k_un[size_t(hh) * hd + d] = ksrc[sd];
          }
        }
        capture_write(cap, block_idx, FLYX_PROJ_ATTN_K, true, cslot, k_un.data(), nkv * hd);
        if (!B.v_from_k)
          capture_write(cap, block_idx, FLYX_PROJ_ATTN_V, true, cslot, &v[size_t(r) * nkv * hd], nkv * hd);
      }
    }
  }
  if (B.v_norm)  // each head's v RMS-normed without a weight, at k_norm's eps
    for (int r = 0; r < R; ++r)
      for (int j = 0; j < nkv; ++j) {
        double* vh = &v[(size_t(r) * nkv + j) * hd];
        ops::rmsnorm(vh, nullptr, hd, B.k_norm.eps, 0.0, vh);
      }
  const double scale = B.scale > 0.f ? double(B.scale) : 1.0 / std::sqrt(double(hd));
  const double* sinks = B.sinks >= 0 ? M->vec(B.sinks).data() : nullptr;
  Vec& KC = s->K[size_t(B.kv)][0];
  Vec& VC = s->V[size_t(B.kv)][0];
  Vec tmp(hd);
  for (int r = 0; r < R && !B.kv_shared; ++r) {  // another block's K/V: that one writes it
    int pos = s->start + r;
    const int32_t* p3 = s->pos_3d ? s->pos_3d + size_t(r) * 3 : nullptr;
    const int rope_pos = pos + (abi_checks::has_mrope(B) ? s->rope_delta : 0);
    for (int j = 0; j < nkv; ++j) {
      prep_head(M, B, B.k_norm, &k[(size_t(r) * nkv + j) * hd], rope_pos, tmp.data(), p3);
      std::copy(tmp.begin(), tmp.end(), &KC[(size_t(pos) * nkv + j) * hd]);
      std::copy(&v[(size_t(r) * nkv + j) * hd], &v[(size_t(r) * nkv + j) * hd] + hd, &VC[(size_t(pos) * nkv + j) * hd]);
    }
    if (M->kv_format == kv_storage::KvFormat::nvfp4 && B.window == 0 &&
        M->states[size_t(B.kv)].layers == 1 && hd <= 256 && hd % 16 == 0) {
      round_kv_nvfp4(nkv, hd, &KC[size_t(pos) * nkv * hd]);
      round_kv_nvfp4(nkv, hd, &VC[size_t(pos) * nkv * hd]);
    }
  }
  Vec o(size_t(nh) * hd), y(H), q(hd);
  for (int r = 0; r < R; ++r) {
    int pos = s->start + r;
    const int cslot = cap ? capture_slot(cap, pos) : -1;
    const int32_t* p3 = s->pos_3d ? s->pos_3d + size_t(r) * 3 : nullptr;
    const int rope_pos = pos + (abi_checks::has_mrope(B) ? s->rope_delta : 0);
    Vec selected_k, selected_v;
    const auto selected = B.has_indexer ? index_positions(s, B, h.data() + size_t(r) * H, pos, p3) : std::vector<int>{};
    gather_rows(KC, VC, selected, nkv * hd, &selected_k, &selected_v);
    for (int hh = 0; hh < nh; ++hh) {
      prep_head(M, B, B.q_norm, &qg[size_t(r) * qw + q_at(B, hh)], rope_pos, q.data(), p3);
      const int from = B.window > 0 ? std::max(0, pos + 1 - B.window) : 0;  // a sliding window's first position
      if (!selected.empty())
        attend(q.data(), selected_k.data(), selected_v.data(), int(selected.size()), nkv, hd, hh / (nh / nkv), scale,
               &o[size_t(hh) * hd]);
      else
        attend_range(q.data(), KC.data(), VC.data(), from, pos + 1, nkv, hd, hh / (nh / nkv), scale,
                     &o[size_t(hh) * hd], sinks ? sinks[hh] : -INFINITY);
    }
    if (B.gate)
      for (int hh = 0; hh < nh; ++hh) {
        const double* gate = &qg[size_t(r) * qw + gate_at(B, hh)];
        for (int i = 0; i < hd; ++i) o[size_t(hh) * hd + i] *= sigmoid(gate[i]);
      }
    if (cslot >= 0) capture_write(cap, block_idx, FLYX_PROJ_ATTN_O, false, cslot, o.data(), nh * hd);
    lin(M, B.o, o.data(), 1, nh * hd, H, y.data(), R);
    lora(M, B.lora[FLYX_LIN_O], o.data(), 1, nh * hd, H, y.data());
    if (B.o_b >= 0)
      for (int c = 0; c < H; ++c) y[c] += M->vec(B.o_b)[size_t(c)];
    if (cslot >= 0) capture_write(cap, block_idx, FLYX_PROJ_ATTN_O, true, cslot, y.data(), H);
    if (B.has_post_norm) norm(M, B.post_norm, y.data(), H, y.data());
    for (int c = 0; c < H; ++c) {
      auto& dst = s->x[size_t(r) * H + c];
      dst = B.body_only ? y[c] : residual_add(M, R, dst, y[c]);
    }
  }
}

void rel_attn_mixer(RefSeq* s, const flyx_rel_attn_block& B, bool verify) {
  const auto* M = s->m;
  const int H = B.hidden, nh = B.n_heads, nkv = B.n_kv, hd = B.head_dim, R = s->rows;
  const int q_dim = nh * hd, kv_dim = nkv * hd, dr = B.d_rel;
  const bool is_swa = B.window > 0;
  const int Lsc = B.sconv;
  if (verify) {
    Slot& sl = s->slot[cur_slot(s)];
    sl.sc_in[size_t(Lsc)].assign(size_t(R) * size_t(M->states[size_t(Lsc)].channels), 0.0);
  }
  const Vec inpSA = s->x;
  if (B.loop_msg_query >= 0) {
    const Vec& mq = M->vec(B.loop_msg_query);
    mix_bank(s->loop_bank, s->loop_bank_out, mq.data(), 4, R, H, &s->loop_msg);
  }
  Vec inputs[3] = {inpSA, inpSA, inpSA};
  if (B.res_query >= 0) {
    const Vec& rq = M->vec(B.res_query);
    const int nq = is_swa ? 1 : 3;
    Vec mixed;
    mix_bank(s->res_bank, inpSA, rq.data(), nq, R, H, &mixed);
    if (is_swa) {
      inputs[0] = inputs[1] = inputs[2] = std::move(mixed);
    } else {
      for (int j = 0; j < 3; ++j) {
        inputs[j].resize(size_t(R) * size_t(H));
        for (int r = 0; r < R; ++r)
          std::copy_n(mixed.data() + (size_t(r) * 3 + size_t(j)) * size_t(H), H,
                      inputs[j].data() + size_t(r) * size_t(H));
      }
    }
  }
  if (B.loop_rank > 0) {
    Vec msg_j(size_t(R) * size_t(H)), out_j(size_t(R) * size_t(H));
    for (int j = 0; j < 3; ++j) {
      for (int r = 0; r < R; ++r)
        std::copy_n(s->loop_msg.data() + (size_t(r) * 4 + size_t(j)) * size_t(H), H,
                    msg_j.data() + size_t(r) * size_t(H));
      loop_control(inputs[j].data(), msg_j.data(), R, H, B.loop_rank, M->w(B.loop_ctrl_down[j]),
                   M->w(B.loop_ctrl_gain[j]), M->w(B.loop_ctrl_forget[j]), out_j.data());
      inputs[j] = out_j;
    }
  }
  const flyx_norm in_norms[3] = {B.q_norm_in, B.k_norm_in, B.v_norm_in};
  for (int j = 0; j < 3; ++j)
    for (int r = 0; r < R; ++r)
      norm(M, in_norms[j], inputs[j].data() + size_t(r) * size_t(H), H, inputs[j].data() + size_t(r) * size_t(H));

  Vec q(size_t(R) * size_t(q_dim)), k_raw(size_t(R) * size_t(kv_dim)), v_raw(size_t(R) * size_t(kv_dim));
  Vec rel_q(size_t(R) * size_t(nh) * size_t(dr)), sink(size_t(R) * size_t(nh)), gate(size_t(R) * size_t(q_dim));
  lin(M, B.q, inputs[0].data(), R, H, q_dim, q.data(), R);
  lin(M, B.k, inputs[1].data(), R, H, kv_dim, k_raw.data(), R);
  lin(M, B.v, inputs[2].data(), R, H, kv_dim, v_raw.data(), R);
  lin(M, B.rel, inputs[0].data(), R, H, nh * dr, rel_q.data(), R);
  lin(M, B.sink_proj, inputs[0].data(), R, H, nh, sink.data(), R);
  lin(M, B.gate, inputs[0].data(), R, H, q_dim, gate.data(), R);
  // Its adapters (ABI 92) on the rows each linear reads: q, rel and gate the q input's, k and v their own.
  lora(M, B.lora[FLYX_REL_LIN_Q], inputs[0].data(), R, H, q_dim, q.data());
  lora(M, B.lora[FLYX_REL_LIN_K], inputs[1].data(), R, H, kv_dim, k_raw.data());
  lora(M, B.lora[FLYX_REL_LIN_V], inputs[2].data(), R, H, kv_dim, v_raw.data());
  lora(M, B.lora[FLYX_REL_LIN_REL], inputs[0].data(), R, H, nh * dr, rel_q.data());
  lora(M, B.lora[FLYX_REL_LIN_GATE], inputs[0].data(), R, H, q_dim, gate.data());

  Vec k_dyn, v_dyn;
  if (B.k_conv_proj >= 0) {
    k_dyn.assign(size_t(R) * size_t(nkv) * size_t(B.conv), 0.0);
    v_dyn.assign(size_t(R) * size_t(nkv) * size_t(B.conv), 0.0);
    lin(M, B.k_conv_proj, inputs[1].data(), R, H, nkv * B.conv, k_dyn.data(), R);
    lin(M, B.v_conv_proj, inputs[2].data(), R, H, nkv * B.conv, v_dyn.data(), R);
  }
  Vec k_conv, v_conv;
  run_shortconv_slice(s, Lsc, 0, kv_dim, B.conv, nkv, k_raw.data(), B.k_conv,
                      k_dyn.empty() ? nullptr : k_dyn.data(), verify, &k_conv);
  run_shortconv_slice(s, Lsc, kv_dim, kv_dim, B.conv, nkv, v_raw.data(), B.v_conv,
                      v_dyn.empty() ? nullptr : v_dyn.data(), verify, &v_conv);

  const Vec& q_clip_w = M->vec(B.q_clip_w);
  const Vec& rel_clip_w = M->vec(B.rel_clip_w);
  const Vec& rel_bias = M->vec(B.rel_bias);
  Vec& KC = s->K[size_t(B.kv)][0];
  Vec& VC = s->V[size_t(B.kv)][0];
  Vec tmp_q(static_cast<size_t>(hd)), tmp_r(static_cast<size_t>(dr));
  for (int r = 0; r < R; ++r) {
    const int pos = s->start + r;
    const double tau = is_swa ? 1.0 : log_pos_scale(pos, B.log_scale_floor, B.log_scale_alpha);
    for (int hh = 0; hh < nh; ++hh) {
      double* qp = &q[(size_t(r) * size_t(nh) + size_t(hh)) * size_t(hd)];
      l2_clip(qp, &q_clip_w[size_t(hh) * size_t(hd)], hd, B.qk_clip, tmp_q.data());
      for (int i = 0; i < hd; ++i) qp[i] = tmp_q[size_t(i)] * tau;
      double* rp = &rel_q[(size_t(r) * size_t(nh) + size_t(hh)) * size_t(dr)];
      l2_clip(rp, &rel_clip_w[size_t(hh) * size_t(dr)], dr, B.rel_clip, tmp_r.data());
      for (int i = 0; i < dr; ++i) rp[i] = tmp_r[size_t(i)] * tau;
    }
    for (int kh = 0; kh < nkv; ++kh) {
      l2_clip(&k_conv[(size_t(r) * size_t(nkv) + size_t(kh)) * size_t(hd)], nullptr, hd, B.qk_clip,
              &KC[(size_t(pos) * size_t(nkv) + size_t(kh)) * size_t(hd)]);
      rmsnorm(&v_conv[(size_t(r) * size_t(nkv) + size_t(kh)) * size_t(hd)], nullptr, hd, B.eps, 0.0,
              &VC[(size_t(pos) * size_t(nkv) + size_t(kh)) * size_t(hd)]);
    }
  }
  Vec o(size_t(R) * size_t(q_dim), 0.0);
  const double scale = 1.0 / std::sqrt(double(hd));
  for (int r = 0; r < R; ++r) {
    const int pos = s->start + r;
    for (int hh = 0; hh < nh; ++hh) {
      attend_rel(&q[(size_t(r) * size_t(nh) + size_t(hh)) * size_t(hd)],
                 &rel_q[(size_t(r) * size_t(nh) + size_t(hh)) * size_t(dr)], KC.data(), VC.data(), rel_bias.data(),
                 sink[size_t(r) * size_t(nh) + size_t(hh)], pos, B.window, nkv, hd, dr, B.rel_extent,
                 hh / (nh / nkv), scale, &o[(size_t(r) * size_t(nh) + size_t(hh)) * size_t(hd)]);
    }
  }
  for (size_t i = 0; i < o.size(); ++i) o[i] *= sigmoid(gate[i]);
  Vec ao(size_t(R) * size_t(H));
  lin(M, B.o, o.data(), R, q_dim, H, ao.data(), R);
  lora(M, B.lora[FLYX_REL_LIN_O], o.data(), R, q_dim, H, ao.data());
  Vec attn_out;
  run_shortconv_slice(s, Lsc, 2 * kv_dim, H, B.conv, 0, ao.data(), B.post_conv, nullptr, verify, &attn_out);
  if (B.res_push) {
    s->res_bank.push_back(inpSA);
    s->x = std::move(attn_out);
  } else {
    for (size_t i = 0; i < s->x.size(); ++i) s->x[i] = inpSA[i] + attn_out[i];
  }
}

}  // namespace flyx::backends::cpu_ref
