// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Drafters that fill a block of rows at a time: DFlash2, DSpine (python/reference/flyx_ref/dspine.py,
// ops/dspine/ref.h) and DSpark (Inkling-2).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include "backends/cpu_ref/drafters.h"
#include "backends/cpu_ref/parts.h"
#include "backends/cpu_ref/sequence.h"
#include "flyx/backend_abi.h"
#include "ops/ops.h"

namespace flyx::backends::cpu_ref {
using namespace ops;

namespace {

// Layer j of a block drafter.
const flyx_dflash2_layer_block& layer_of(const RefModel* M, const flyx_dflash2_block& d, int j) {
  return M->block(d.first_layer + j).dflash2_layer;
}
const flyx_dspine_layer_block& layer_of(const RefModel* M, const flyx_dspine_block& d, int j) {
  return M->block(d.first_layer + j).dspine_layer;
}
const flyx_dspark_layer_block& layer_of(const RefModel* M, const flyx_dspark_block& d, int j) {
  return M->block(d.first_layer + j).dspark_layer;
}

void draft_conv(const RefModel* M, int proj, int base_w, const Vec& h, int B, int H,
                const flyx_dflash2_block& d, Vec* out, Vec* delta_out) {
  int G = H / d.conv_group, T = d.conv_taps;
  Vec ker(size_t(B) * 2 * T * G);
  lin(M, proj, h.data(), B, H, 2 * T * G, ker.data(), B);
  Vec d0(size_t(B) * T * G);
  delta_out->assign(size_t(B) * T * G, 0);
  for (int r = 0; r < B; ++r)
    for (int i = 0; i < T * G; ++i) {
      d0[size_t(r) * T * G + i] = ker[size_t(r) * 2 * T * G + i];
      (*delta_out)[size_t(r) * T * G + i] = ker[size_t(r) * 2 * T * G + T * G + i];
    }
  const Vec& base = M->vec(base_w);  // [2, T, H]
  out->assign(size_t(B) * H, 0);
  grouped_conv(h.data(), d0.data(), base.data(), B, H, T, d.conv_group, B, out->data());  // the B rows: one block
}

// The keys row r of a block at position ctx sees, a contiguous run of positions [first, second): those less than
// `window` from its own (all without one), both ways or, causal, up to its own.
auto block_keys(int ctx, int B, int window, bool causal) {
  return [=](int r) {
    const int qp = ctx + r, lo = window > 0 ? std::max(0, qp - window + 1) : 0;
    return std::pair(lo, causal ? qp + 1 : window > 0 ? std::min(ctx + B, qp + window) : ctx + B);
  };
}

// One layer of a block drafter (DFlash2's, DSpine's, DSpark's) over the block's B rows x, after `ctx` positions of
// context in its cache (dK, dV): attention to the positions keys(row) gives of them and the block, and the MLP,
// DFlash2's token-conditioned convolutions around both where the block has them.
template <class Block, class Layer, class Keys>
void block_layer(const RefModel* M, const Block& d, const Layer& l, const Vec& dK, const Vec& dV, int ctx, int B,
                 const Keys& keys, Vec& x) {
  const int H = d.hidden, nh = d.n_heads, nkv = d.n_kv, hd = d.head_dim, I = d.inter;
  bool conv = false;
  if constexpr (std::is_same_v<Block, flyx_dflash2_block>) conv = d.conv_taps > 0;
  Vec h(size_t(B) * H), hc, delta, q(size_t(B) * nh * hd), k(size_t(B) * nkv * hd), v(k.size()), tmp(hd);
  // `out` added into x, through the convolution `base` (its second half) where the block has them
  auto add = [&](Vec& out, int base) {
    if constexpr (std::is_same_v<Block, flyx_dflash2_block>) {
      if (conv) {
        Vec fin(size_t(B) * H);
        grouped_conv(out.data(), delta.data(), M->vec(base).data() + size_t(d.conv_taps) * H, B, H, d.conv_taps,
                     d.conv_group, B, fin.data());
        out.swap(fin);
      }
    }
    for (size_t i = 0; i < x.size(); ++i) x[i] += out[i];
  };
  // the rows' inputs to a projection: normed, through the convolution `proj`/`base` where the block has them
  auto inputs = [&](const flyx_norm& n, int proj, int base) {
    for (int r = 0; r < B; ++r) norm(M, n, &x[size_t(r) * H], H, &h[size_t(r) * H]);
    if constexpr (std::is_same_v<Block, flyx_dflash2_block>) {
      if (conv) return draft_conv(M, proj, base, h, B, H, d, &hc, &delta);
    }
    hc = h;
  };
  int attn_proj = -1, attn_base = -1, mlp_proj = -1, mlp_base = -1;
  if constexpr (std::is_same_v<Block, flyx_dflash2_block>)
    attn_proj = l.attn_conv_proj, attn_base = l.attn_conv_base, mlp_proj = l.mlp_conv_proj, mlp_base = l.mlp_conv_base;
  inputs(l.norm, attn_proj, attn_base);
  lin(M, l.q, hc.data(), B, H, nh * hd, q.data(), B);
  lin(M, l.k, hc.data(), B, H, nkv * hd, k.data(), B);
  lin(M, l.v, hc.data(), B, H, nkv * hd, v.data(), B);
  Vec KA(size_t(ctx + B) * nkv * hd), VA(KA.size());
  std::copy(dK.begin(), dK.begin() + size_t(ctx) * nkv * hd, KA.begin());
  std::copy(dV.begin(), dV.begin() + size_t(ctx) * nkv * hd, VA.begin());
  for (int r = 0; r < B; ++r) {
    for (int kh = 0; kh < nkv; ++kh) {
      norm(M, l.k_norm, &k[(size_t(r) * nkv + kh) * hd], hd, tmp.data());
      rope(tmp.data(), ctx + r, d.theta, hd);
      std::copy(tmp.begin(), tmp.end(), &KA[(size_t(ctx + r) * nkv + kh) * hd]);
      std::copy(&v[(size_t(r) * nkv + kh) * hd], &v[(size_t(r) * nkv + kh) * hd] + hd,
                &VA[(size_t(ctx + r) * nkv + kh) * hd]);
    }
  }
  Vec o(size_t(B) * nh * hd);
  for (int r = 0; r < B; ++r) {
    const auto [lo, hi] = keys(r);
    for (int hh = 0; hh < nh; ++hh) {
      norm(M, l.q_norm, &q[(size_t(r) * nh + hh) * hd], hd, tmp.data());
      rope(tmp.data(), ctx + r, d.theta, hd);
      attend(tmp.data(), KA.data() + size_t(lo) * nkv * hd, VA.data() + size_t(lo) * nkv * hd, hi - lo, nkv, hd,
             hh / (nh / nkv), 1.0 / std::sqrt(double(hd)), &o[(size_t(r) * nh + hh) * hd]);
    }
  }
  Vec ao(size_t(B) * H);
  lin(M, l.o, o.data(), B, nh * hd, H, ao.data(), B);
  add(ao, attn_base);
  inputs(l.post_norm, mlp_proj, mlp_base);
  Vec g(size_t(B) * I), u(size_t(B) * I), mo(size_t(B) * H);
  lin(M, l.gate, hc.data(), B, H, I, g.data(), B);
  lin(M, l.up, hc.data(), B, H, I, u.data(), B);
  for (size_t i = 0; i < g.size(); ++i) g[i] = silu(g[i]) * u[i];
  lin(M, l.down, g.data(), B, I, H, mo.data(), B);
  add(mo, mlp_base);
}

// A block drafter's context (DFlash2's, DSpine's): fc(the taps) -> hidden_norm -> each layer's k
// (k_norm, rope) and v into its cache at the pass's positions.
template <class Block>
void block_context(RefSeq* s, const Block& d, int n_rows) {
  const auto* M = s->m;
  const int H = d.hidden, F = d.n_taps * M->hidden, hd = d.head_dim;
  const int F_row = M->total_taps * M->hidden, F_off = M->dflash_tap_off * M->hidden;
  Vec h(H), hn(H), k(size_t(d.n_kv) * hd), v(k.size()), tmp(hd);
  for (int r = 0; r < n_rows; ++r) {
    int pos = s->start + r;
    lin(M, d.fc, &s->feats[size_t(r) * size_t(F_row) + size_t(F_off)], 1, F, H, h.data(), n_rows);
    norm(M, d.hidden_norm, h.data(), H, hn.data());
    for (int j = 0; j < d.layers; ++j) {
      const auto& l = layer_of(M, d, j);
      lin(M, l.k, hn.data(), 1, H, d.n_kv * hd, k.data(), n_rows);
      lin(M, l.v, hn.data(), 1, H, d.n_kv * hd, v.data(), n_rows);
      for (int kh = 0; kh < d.n_kv; ++kh) {
        norm(M, l.k_norm, &k[size_t(kh) * hd], hd, tmp.data());
        rope(tmp.data(), pos, d.theta, hd);
        std::copy(tmp.begin(), tmp.end(), &s->K[size_t(d.kv)][size_t(j)][(size_t(pos) * d.n_kv + kh) * hd]);
        std::copy(&v[size_t(kh) * hd], &v[size_t(kh) * hd] + hd,
                  &s->V[size_t(d.kv)][size_t(j)][(size_t(pos) * d.n_kv + kh) * hd]);
      }
    }
  }
}

// The learned mix of a row's taps: the sum over them of mix[t] * tap t.
void mix_taps(const double* taps, const Vec& mix, int n_taps, int H, Vec* out) {
  std::fill(out->begin(), out->end(), 0.0);
  for (int t = 0; t < n_taps; ++t)
    for (int c = 0; c < H; ++c) (*out)[size_t(c)] += mix[size_t(t)] * taps[size_t(t) * size_t(H) + size_t(c)];
}

}  // namespace

void dflash2_draft(RefSeq* s, const flyx_dflash2_block& d, int width) {
  const auto* M = s->m;
  // a chain wider than the block: width + 1 mask rows in one block (the CUDA backend's wide block)
  // ABI 49: from the anchor's row (draft_from 0) or the next; convolutions and the selector's gate optional; ABI 52:
  // the selector optional.
  const int off = d.draft_from;
  const int B = std::min(FLYX_MAX_ROWS, std::max(d.block, width + off));
  const int H = d.hidden, ctx = s->position;
  std::vector<int32_t> ids(B, d.mask_token);
  ids[0] = s->anchor;
  Vec x;
  embed_rows(s, M->block(d.embed).embed, ids.data(), B, &x, false, d.embed_raw != 0);
  for (int j = 0; j < d.layers; ++j)
    block_layer(M, d, layer_of(M, d, j), s->K[size_t(d.kv)][size_t(j)], s->V[size_t(d.kv)][size_t(j)], ctx, B,
                block_keys(ctx, B, d.window, d.causal != 0), x);
  const auto& head = M->block(d.head).head;
  const int V = head.vocab_out > 0 ? head.vocab_out : head.vocab;  // the candidates: no padding row
  const int K = d.sel_topk, Rk = d.sel_rank;
  Vec hn(H), logits(V), hid(Rk), val(K);
  std::vector<int> cand(K);
  // ABI 52: no selector (rank 0): each candidate's score its logit alone
  const auto* pred = Rk ? M->w(d.sel_pred) : nullptr;
  const auto* succ = Rk ? M->w(d.sel_succ) : nullptr;
  int prev = s->anchor;
  s->drafts.assign(width, 0);
  for (int st = 0; st < B - off && st < width; ++st) {
    norm(M, d.norm, &x[size_t(st + off) * H], H, hn.data());
    linear(hn.data(), 1, H, M->w(head.w), V, logits.data());
    topk(logits.data(), V, K, cand.data(), val.data());
    if (d.sel_hid >= 0) lin(M, d.sel_hid, hn.data(), 1, H, Rk, hid.data(), 1);
    else std::fill(hid.begin(), hid.end(), 1.0);  // no sel_hid: a unit gate
    for (int c = 0; c < K; ++c) {
      double e = 0;
      for (int i = 0; i < Rk; ++i)
        e += load(pred, size_t(prev) * Rk + i) * hid[i] * load(succ, size_t(cand[c]) * Rk + i);
      val[c] = ops::dflash2_selector_score(val[c], e, double(d.softcap), d.softcap_mode);
    }
    if (const auto& g = s->gen; g.temperature > 0.f) {
      std::vector<float> picks(val.begin(), val.end());
      ops::couple_drafts(&picks, cand.data(), {g.temperature, g.seed, int64_t(ctx), g.top_p, g.top_k}, st);
      val.assign(picks.begin(), picks.end());
    }
    prev = cand[std::max_element(val.begin(), val.end()) - val.begin()];
    s->drafts[st] = prev;
  }
  if (forced_drafts(s))
    for (int i = 0; i < width; ++i) s->drafts[i] = forced_draft(s, ctx + 1 + i);
}

void dflash2_context(RefSeq* s, const flyx_dflash2_block& d, int rows) { block_context(s, d, rows); }

void dspine_context(RefSeq* s, const flyx_dspine_block& d, int rows) { block_context(s, d, rows); }

void dspark_context(RefSeq* s, const flyx_dspark_block& d, int n_rows) {
  const auto* M = s->m;
  const int H = d.hidden, nt = d.n_taps, nkv = d.n_kv, hd = d.head_dim;
  const int F_row = M->total_taps * H, F_off = M->dspark_tap_off * H;
  Vec mixed(static_cast<size_t>(H)), cn(static_cast<size_t>(H)), k(size_t(nkv) * size_t(hd)), v(k.size()),
      tmp(static_cast<size_t>(hd));
  const Vec& m_mix = M->vec(d.markov_ctx_mix);
  for (int r = 0; r < n_rows; ++r) {
    const int pos = s->start + r;
    const double* fr = &s->feats[size_t(r) * size_t(F_row) + size_t(F_off)];
    mix_taps(fr, m_mix, nt, H, &mixed);
    norm(M, d.markov_ctx_norm, mixed.data(), H, &s->hidden_at[size_t(pos) * size_t(H)]);
  }
  for (int j = 0; j < d.layers; ++j) {
    const auto& l = layer_of(M, d, j);
    const Vec& cmix = M->vec(l.ctx_mix);
    for (int r = 0; r < n_rows; ++r) {
      const int pos = s->start + r;
      const double* fr = &s->feats[size_t(r) * size_t(F_row) + size_t(F_off)];
      mix_taps(fr, cmix, nt, H, &mixed);
      norm(M, l.ctx_norm, mixed.data(), H, cn.data());
      lin(M, l.k_ctx, cn.data(), 1, H, nkv * hd, k.data(), n_rows);
      lin(M, l.v_ctx, cn.data(), 1, H, nkv * hd, v.data(), n_rows);
      for (int kh = 0; kh < nkv; ++kh) {
        norm(M, l.k_ctx_norm, &k[size_t(kh) * size_t(hd)], hd, tmp.data());
        rope(tmp.data(), pos, d.theta, hd);
        std::copy(tmp.begin(), tmp.end(),
                  &s->K[size_t(l.kv)][0][(size_t(pos) * size_t(nkv) + size_t(kh)) * size_t(hd)]);
        std::copy_n(&v[size_t(kh) * size_t(hd)], hd,
                    &s->V[size_t(l.kv)][0][(size_t(pos) * size_t(nkv) + size_t(kh)) * size_t(hd)]);
      }
    }
  }
}

void dspark_draft(RefSeq* s, const flyx_dspark_block& d, int width) {
  const auto* M = s->m;
  const int B = std::min(d.block, width + 1);
  const int H = d.hidden, ctx = s->position;
  Vec x(size_t(B) * size_t(H), 0.0);
  // Row 0: anchor embedding followed by DSpark tok_norm; rows 1..B-1: mask_embd[0..B-2].
  const auto* E = M->w(M->block(d.embed).embed.table);
  for (int c = 0; c < H; ++c) x[size_t(c)] = load(E, size_t(s->anchor) * size_t(H) + size_t(c));
  norm(M, d.tok_norm, x.data(), H, x.data());
  const Vec& masks = M->vec(d.mask_embd);
  for (int r = 1; r < B; ++r)
    std::copy_n(masks.data() + size_t(r - 1) * size_t(H), H, x.data() + size_t(r) * size_t(H));

  for (int j = 0; j < d.layers; ++j) {
    const auto& l = layer_of(M, d, j);
    // One window for the block: every row sees the context its first row does and the whole block.
    const int lo = l.window > 0 ? std::max(0, ctx - l.window + 1) : 0;
    block_layer(M, d, l, s->K[size_t(l.kv)][0], s->V[size_t(l.kv)][0], ctx, B,
                [&](int) { return std::pair(lo, ctx + B); }, x);
  }
  Vec hn(size_t(B) * size_t(H));
  for (int r = 0; r < B; ++r) norm(M, d.norm, &x[size_t(r) * size_t(H)], H, &hn[size_t(r) * size_t(H)]);

  const auto& head = M->block(d.head).head;
  const int V = d.vocab_out > 0 ? d.vocab_out : head.vocab;
  const int Rk = d.markov_rank;
  const auto* w1 = M->w(d.markov_w1);
  const Vec& jb = M->vec(d.joint_proj_b);
  const double* w2b = d.markov_w2_b >= 0 ? M->vec(d.markov_w2_b).data() : nullptr;
  Vec f_rnn(size_t(H), 0.0);
  if (ctx > 0 && !s->hidden_at.empty())
    std::copy_n(&s->hidden_at[size_t(ctx - 1) * size_t(H)], H, f_rnn.data());

  Vec state(static_cast<size_t>(Rk), 0.0), markov(static_cast<size_t>(Rk)), joint(static_cast<size_t>(2 * Rk + 2 * H)),
      joint_out(static_cast<size_t>(3 * Rk));
  Vec base(static_cast<size_t>(V)), bias(static_cast<size_t>(V)), col(static_cast<size_t>(V));
  int prev = s->anchor;
  s->drafts.assign(size_t(width), 0);
  for (int st = 0; st < B - 1 && st < width; ++st) {
    const int i = st + 1;
    std::copy(state.begin(), state.end(), joint.begin());
    for (int k_i = 0; k_i < Rk; ++k_i) joint[size_t(Rk + k_i)] = load(w1, size_t(prev) * size_t(Rk) + size_t(k_i));
    std::copy_n(&hn[size_t(i) * size_t(H)], H, joint.data() + size_t(2 * Rk));
    std::copy_n(f_rnn.data(), H, joint.data() + size_t(2 * Rk + H));
    lin(M, d.joint_proj, joint.data(), 1, 2 * Rk + 2 * H, 3 * Rk, joint_out.data(), 1);
    for (int k_i = 0; k_i < 3 * Rk; ++k_i) joint_out[size_t(k_i)] += jb[size_t(k_i)];
    dspark_markov_gate(joint_out.data(), Rk, state.data(), markov.data());
    lin(M, d.markov_w2, markov.data(), 1, Rk, V, bias.data(), 1);
    if (w2b)
      for (int v_i = 0; v_i < V; ++v_i) bias[size_t(v_i)] += w2b[v_i];
    lin(M, head.w, &hn[size_t(i) * size_t(H)], 1, H, V, base.data(), B);
    for (int v_i = 0; v_i < V; ++v_i)
      col[size_t(v_i)] = d.softcap > 0.f ? softcap(base[size_t(v_i)] + bias[size_t(v_i)], double(d.softcap))
                                         : base[size_t(v_i)] + bias[size_t(v_i)];
    prev = argmax(col.data(), V);
    s->drafts[size_t(st)] = prev;
  }
  if (forced_drafts(s))
    for (int i = 0; i < width; ++i) s->drafts[size_t(i)] = forced_draft(s, ctx + 1 + i);
}

void dspine_draft(RefSeq* s, const flyx_dspine_block& d, int width) {
  const auto* M = s->m;
  const int B = std::min(d.block, width + 1), H = d.hidden, ctx = s->position, K = d.topk;
  std::vector<int32_t> ids(B, d.mask_token);
  ids[0] = s->anchor;
  Vec x;
  embed_rows(s, M->block(d.embed).embed, ids.data(), B, &x);
  const ops::DSpineBridge br{H,           d.code,           d.rank,           d.bridge_eps, f64(M, d.codebook),
                                    f64(M, d.gate), f64(M, d.pred), f64(M, d.prev), M->vec(d.gate_bias).data()};
  Vec before(size_t(B) * H), rms(B), g(size_t(B) * d.rank);
  for (int j = 0; j < d.layers; ++j) {
    const auto& l = layer_of(M, d, j);
    block_layer(M, d, l, s->K[size_t(d.kv)][size_t(j)], s->V[size_t(d.kv)][size_t(j)], ctx, B,
                block_keys(ctx, B, d.window, true), x);
    const bool last = j == d.layers - 1;  // the walk redoes the last write: what it started from
    ops::dspine_write(br, f64(M, l.read), f64(M, l.write), s->anchor, B, x.data(), last ? rms.data() : nullptr,
                            last ? g.data() : nullptr, last ? before.data() : nullptr);
  }
  const auto& head = M->block(d.head).head;
  const int V = head.vocab_out > 0 ? head.vocab_out : head.vocab;  // the candidates: no padding row
  Vec hn(H), logits(V), val(K);
  std::vector<int> c(K);
  std::vector<int32_t> cand(size_t(B - 1) * K), drafts(size_t(B - 1));
  for (int st = 0; st < B - 1; ++st) {
    norm(M, d.norm, &x[size_t(st + 1) * H], H, hn.data());
    linear(hn.data(), 1, H, M->w(head.w), V, logits.data());
    topk(logits.data(), V, K, c.data(), val.data());
    std::copy(c.begin(), c.end(), cand.begin() + size_t(st) * K);
  }
  const double* hw = f64(M, head.w);
  ops::dspine_walk(br, f64(M, layer_of(M, d, d.layers - 1).write), M->vec(d.norm.w).data(), before.data(),
                         rms.data(), g.data(), cand.data(), K, B - 1, s->anchor,
                         [&](int32_t t) { return hw + size_t(t) * H; }, drafts.data());
  s->drafts.assign(width, 0);
  for (int i = 0; i < width && i < B - 1; ++i) s->drafts[i] = drafts[size_t(i)];
  if (forced_drafts(s))
    for (int i = 0; i < width; ++i) s->drafts[i] = forced_draft(s, ctx + 1 + i);
}

}  // namespace flyx::backends::cpu_ref
