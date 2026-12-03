// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A round of several sequences (regions/batch.cpp) through a stack of relative-position attention and MoE blocks.
// The blocks' layers run once on every row of the round (rel_attn_layer and moe_layer on SharedRows::all): the
// projections, the loop controllers, the AttnRes mixes, the router and the experts read their weights once, and the
// buffers laid out a block or a query at a time (the AttnRes bank, the loop's banks and messages, the mixed inputs,
// the K and V halves of the ShortConv rows) take the round's rows as their stride.  What reads or writes a
// sequence's own state runs here for each sequence on its rows: the ShortConv windows and replay (the sublayer
// boundaries' convolutions, K's and V's), and the K/V a block writes and attends over at the sequence's positions.
// Each of those launches is the one a round of the sequence's own makes, on its rows' values: the same bits.
#include "backends/cuda/regions/layers.h"

namespace flyx::cuda {
namespace {

// A sequence's ShortConv state as its round's kernels take it (rel_attn_layer): plain decoding writes the next
// window in the pass, a round with drafts leaves its rows in the replay its commit folds.
struct RoundConv {
  float* win;
  size_t w_stride;
  int next_sel, skip;
  float* replay;
  size_t r_stride;
  int channels;
};

RoundConv round_conv(const Pass& q, int sconv) {
  const ShortConvBuf& sc = q.s->sconv[size_t(sconv)];
  const bool direct = q.p->width == 0;
  return {sc.win, sc.w_stride, direct ? kSlotNext : -1, direct ? kSkipIfStopped : kSkipNever, sc.replay, sc.r_stride,
          sc.channels};
}

bool takes_pending(const flyx_node& n, const Block* b) {
  return n.kind == FLYX_NODE_RUN && b &&
         (std::holds_alternative<RelAttnBlock>(*b) || std::holds_alternative<MoeBlock>(*b));
}

}  // namespace

void shortconv_seqs(const Pass& ps, int sconv, const float* x, int ldx, const float* w, const float* dyn, int n_heads,
                    int ch_off, int C, int conv, float* out, int ldo, bool accumulate, const float* res_src) {
  const BatchPass& bp = *ps.batch;
  for (size_t i = 0; i < bp.seq.size(); ++i) {
    const Pass& q = bp.seq[i];
    const size_t first = size_t(bp.first[i]);
    const RoundConv c = round_conv(q, sconv);
    shortconv_pass(x + first * size_t(ldx), ldx, w, dyn ? dyn + first * size_t(n_heads) * size_t(conv) : nullptr,
                   c.win, c.w_stride, kSlotCur, c.next_sel, c.skip, c.replay, c.r_stride, kSlotCur, ch_off, c.channels,
                   C, conv, n_heads, q.s->P, q.rows, out + first * size_t(ldo), ldo, ps.v.L.st, accumulate,
                   res_src ? res_src + first * size_t(ldo) : nullptr);
  }
}

void rel_attention_seqs(const Pass& ps, const RelAttnBlock& a, const float* k_dyn, const float* v_dyn, bool kv_conv) {
  const RowView& rv = ps.v;
  const BatchPass& bp = *ps.batch;
  const int nh = a.nh, nkv = a.nkv, hd = a.hd, dr = a.d_rel;
  const int q_dim = nh * hd, kv_dim = nkv * hd, taps = nkv * a.conv;
  const float* v_rows = rv.b.kv_conv + size_t(ps.rows) * kv_dim;  // V's half follows K's of every row of the round
  for (size_t i = 0; i < bp.seq.size(); ++i) {
    const Pass& q = bp.seq[i];
    flyx_seq* s = q.s;
    const size_t first = size_t(bp.first[i]);
    const KvBuf& kb = s->kv[size_t(a.kv)];
    const RoundConv c = round_conv(q, a.sconv);
    const KvShortConv kv_sc{a.k_conv, a.v_conv, k_dyn ? k_dyn + first * taps : nullptr,
                            v_dyn ? v_dyn + first * taps : nullptr, c.win, c.w_stride, kSlotCur, c.next_sel, c.skip,
                            c.replay, c.r_stride, kSlotCur, c.channels, a.conv};
    const float* proj = rv.b.proj + first * size_t(rv.ld_proj);  // q | gate | rel
    float* qbuf = rv.b.qbuf + first * q_dim;
    float* rel_q = rv.b.rel_q + first * size_t(nh) * dr;
    rel_attn_prep(proj, rv.ld_proj, rv.b.kv_conv + first * kv_dim, kv_dim, v_rows + first * kv_dim, kv_dim,
                  proj + 2 * q_dim, rv.ld_proj, a.q_clip_w, a.rel_clip_w, a.qk_clip, a.rel_clip, a.eps,
                  a.log_scale_floor, a.log_scale_alpha, nh, nkv, hd, dr, q.rows, s->P, kPosPosition, a.window > 0, qbuf,
                  rel_q, kb.ref(), rv.L.st, 0, 0, kv_conv ? &kv_sc : nullptr);
    rel_attention(qbuf, rel_q, kb.ref(), a.rel_bias, rv.b.sink + first * nh, nh, proj + q_dim, rv.ld_proj, nh, nkv, hd,
                  dr, a.rel_extent, a.window, q.rows, s->P, rv.b.act + first * q_dim, q_dim, rv.b.part, kRoundSplits,
                  rv.L);
  }
}

SharedRows::SharedRows(const BatchPass& bp) : all(bp.seq[0]) {
  all.rows = bp.rows;
  all.v = bp.v;
  all.strata = kStrataNone;
  all.batch = &bp;
  res.x_cur = bp.v.b.x;
  if (bp.seq[0].s->m->need.max_bank > 0) all.res = &res;
}

void SharedRows::before(const flyx_node& n, const Block* b) {
  if (!takes_pending(n, b)) flush_pending_post_conv(all, true);
}

bool SharedRows::bank_node(const flyx_node& n, const Block* b) {
  if (n.kind != FLYX_NODE_RES_RESET && n.kind != FLYX_NODE_LOOP_PRELUDE && n.kind != FLYX_NODE_LOOP_NEXT &&
      n.kind != FLYX_NODE_RES_MIX)
    return false;
  run_node(all, n, b);
  return true;
}

}  // namespace flyx::cuda
