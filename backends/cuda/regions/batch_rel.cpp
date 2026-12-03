// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A round of several sequences (regions/batch.cpp) through a stack of relative-position attention and MoE blocks.
// The blocks' layers run once on every row of the round (rel_attn_layer and moe_layer on SharedRows::all): the
// projections, the loop controllers, the AttnRes mixes, the router and the experts read their weights once, and the
// buffers laid out a block or a query at a time (the AttnRes bank, the loop's banks and messages, the mixed inputs,
// the K and V halves of the ShortConv rows) take the round's rows as their stride.  What reads or writes a
// sequence's own state runs here for each sequence on its rows: the ShortConv windows and replay (the sublayer
// boundaries' convolutions, K's and V's), and the K/V a block writes and attends over at the sequence's positions.
// The fused layers launch each of those once for every sequence's rows (shortconv_res_mix_norm_seqs,
// shortconv_pass_seqs, rel_attn_prep_seqs, rel_attention_seqs: a block finds its row's sequence in the round's
// table, seq_tables), the generic ones once a sequence (shortconv_pass, rel_attn_prep, rel_attention).  Either way a
// sequence's blocks are those of a round of its own, on its rows' values: the same bits.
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

// A round's table for ShortConv state `sconv` (a block's visit), an entry a row: null without the tables.
const RelSeq* table_of(const RelSeq* tables, int sconv) {
  return tables ? tables + size_t(sconv) * FLYX_MAX_ROWS : nullptr;
}

}  // namespace

void seq_tables(BatchRounds& B, BatchPass* bp) {
  if (!B.seq_dev) return;
  const flyx_bmodel* m = bp->seq[0].s->m;
  // A slot the device is done with: its last upload has run (a launch's copy leaves the host when the batch's stream
  // comes to it).
  const int slot = B.seq_slot++ % BatchRounds::kSeqSlots;
  CK(cudaEventSynchronize(B.seq_ev[slot]));
  RelSeq* host = B.seq_host + size_t(slot) * B.seq_entries;
  std::fill(host, host + B.seq_entries, RelSeq{});
  // Every ShortConv state's table: each sequence's window and replay there, for whichever block's convolution runs
  // through it; the state of a relative attention block also the cache that block's rows go to.
  for (size_t state = 0; state < m->states.sconv.size(); ++state) {
    RelSeq* t = host + state * FLYX_MAX_ROWS;
    for (size_t i = 0; i < bp->seq.size(); ++i) {
      const Pass& q = bp->seq[i];
      const RoundConv c = round_conv(q, int(state));
      const RelSeq e{KvRef{}, q.s->P, c.win, c.replay, bp->first[i], q.rows, c.next_sel, c.skip};
      for (int r = 0; r < q.rows; ++r) t[bp->first[i] + r] = e;
    }
  }
  for (const Block& blk : m->blocks) {
    const auto* a = std::get_if<RelAttnBlock>(&blk);
    if (!a) continue;
    RelSeq* t = host + size_t(a->sconv) * FLYX_MAX_ROWS;
    for (size_t i = 0; i < bp->seq.size(); ++i) {
      const KvRef kv = bp->seq[i].s->kv[size_t(a->kv)].ref();
      for (int r = 0; r < bp->seq[i].rows; ++r) t[bp->first[i] + r].kv = kv;
    }
  }
  CK(cudaMemcpyAsync(B.seq_dev, host, B.seq_entries * sizeof(RelSeq), cudaMemcpyHostToDevice, B.st));
  CK(cudaEventRecord(B.seq_ev[slot], B.st));
  bp->seqs = host;
  bp->seqs_dev = B.seq_dev;
}

void shortconv_seqs(const Pass& ps, int sconv, const float* x, int ldx, const float* w, const float* dyn, int n_heads,
                    int ch_off, int C, int conv, float* out, int ldo, bool accumulate, const float* res_src,
                    bool one_launch) {
  const BatchPass& bp = *ps.batch;
  if (one_launch && bp.seqs) {
    const RoundConv c = round_conv(bp.seq[0], sconv);  // every sequence's strides and channels
    shortconv_pass_seqs(table_of(bp.seqs, sconv), table_of(bp.seqs_dev, sconv), ps.rows, x, ldx, w, dyn,
                        c.w_stride, kSlotCur, c.r_stride, kSlotCur, ch_off, c.channels, C, conv, n_heads, out, ldo,
                        ps.v.L.st, accumulate, res_src);
    return;
  }
  bp.by_sequence = true;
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

void sublayer_seqs(const Pass& ps, int sconv, const SublayerPostConv& sc, const float* x_src, float* x_dst,
                   const float* queries, int n_queries, float* mix_out, SublayerNorm norm_mode, const Norm& norm,
                   float* norm_y, const MoeScratch* msc, bool moe_mins) {
  const BatchPass& bp = *ps.batch;
  const int H = ps.s->m->hidden;
  shortconv_res_mix_norm_seqs(table_of(bp.seqs, sconv), table_of(bp.seqs_dev, sconv), ps.rows, sc, x_src, x_dst,
                              ps.v.b.res_bank, ps.res->res_n, queries, n_queries, mix_out, norm_mode,
                              norm_mode == SublayerNorm::None ? nullptr : norm.w, norm.offset, norm.eps, norm_y, H, msc,
                              moe_mins, H, ps.v.L);
}

bool rel_attn_seqs(const Pass& ps, const RelAttnBlock& a, const float* k_dyn, const float* v_dyn, bool kv_conv,
                   bool one_launch, bool q8_rows, bool split_rows) {
  const RowView& rv = ps.v;
  const BatchPass& bp = *ps.batch;
  const int nh = a.nh, nkv = a.nkv, hd = a.hd, dr = a.d_rel;
  const int q_dim = nh * hd, kv_dim = nkv * hd, taps = nkv * a.conv;
  const float* v_rows = rv.b.kv_conv + size_t(ps.rows) * kv_dim;  // V's half follows K's of every row of the round
  const RelSeq* seqs = one_launch ? table_of(bp.seqs, a.sconv) : nullptr;
  const RelSeq* dev = table_of(bp.seqs_dev, a.sconv);
  bool prepped = false, attended = false;
  if (seqs) {  // one launch for every sequence's rows, where one launch takes their caches together
    const RoundConv c = round_conv(bp.seq[0], a.sconv);  // every sequence's strides and channels
    const KvShortConv kv_sc{a.k_conv, a.v_conv, k_dyn, v_dyn, nullptr, c.w_stride, kSlotCur, -1, kSkipNever, nullptr,
                            c.r_stride, kSlotCur, c.channels, a.conv};
    prepped = rel_attn_prep_seqs(seqs, dev, ps.rows, rv.b.proj, rv.ld_proj, rv.b.kv_conv, kv_dim, v_rows, kv_dim,
                                 rv.b.proj + 2 * q_dim, rv.ld_proj, a.q_clip_w, a.rel_clip_w, a.qk_clip, a.rel_clip,
                                 a.eps, a.log_scale_floor, a.log_scale_alpha, nh, nkv, hd, dr, a.window > 0, rv.b.qbuf,
                                 rv.b.rel_q, rv.L.st, kv_conv ? &kv_sc : nullptr);
  }
  if (!prepped) bp.by_sequence = true;
  if (!prepped)
    for (size_t i = 0; i < bp.seq.size(); ++i) {
      const Pass& q = bp.seq[i];
      const size_t first = size_t(bp.first[i]);
      const RoundConv c = round_conv(q, a.sconv);
      const KvShortConv kv_sc{a.k_conv, a.v_conv, k_dyn ? k_dyn + first * taps : nullptr,
                              v_dyn ? v_dyn + first * taps : nullptr, c.win, c.w_stride, kSlotCur, c.next_sel, c.skip,
                              c.replay, c.r_stride, kSlotCur, c.channels, a.conv};
      const float* proj = rv.b.proj + first * size_t(rv.ld_proj);  // q | gate | rel
      rel_attn_prep(proj, rv.ld_proj, rv.b.kv_conv + first * kv_dim, kv_dim, v_rows + first * kv_dim, kv_dim,
                    proj + 2 * q_dim, rv.ld_proj, a.q_clip_w, a.rel_clip_w, a.qk_clip, a.rel_clip, a.eps,
                    a.log_scale_floor, a.log_scale_alpha, nh, nkv, hd, dr, q.rows, q.s->P, kPosPosition, a.window > 0,
                    rv.b.qbuf + first * q_dim, rv.b.rel_q + first * size_t(nh) * dr, q.s->kv[size_t(a.kv)].ref(),
                    rv.L.st, 0, 0, kv_conv ? &kv_sc : nullptr);
    }
  // The out projection's input rows from the attention's last kernel (8 bits, or the three bf16 parts) where one
  // launch writes every row of them; else float32 rows, which that projection stages.
  const bool staged = seqs && (q8_rows || split_rows);
  if (seqs)
    attended = rel_attention_seqs(seqs, dev, ps.rows, rv.b.qbuf, rv.b.rel_q, a.rel_bias, rv.b.sink, nh,
                                  rv.b.proj + q_dim, rv.ld_proj, nh, nkv, hd, dr, a.rel_extent, a.window,
                                  staged ? nullptr : rv.b.act, q_dim, rv.b.part, kRoundSplits, rv.L, staged && q8_rows);
  if (attended) return staged;
  bp.by_sequence = true;
  for (size_t i = 0; i < bp.seq.size(); ++i) {
    const Pass& q = bp.seq[i];
    const size_t first = size_t(bp.first[i]);
    const float* proj = rv.b.proj + first * size_t(rv.ld_proj);
    rel_attention(rv.b.qbuf + first * q_dim, rv.b.rel_q + first * size_t(nh) * dr, q.s->kv[size_t(a.kv)].ref(),
                  a.rel_bias, rv.b.sink + first * nh, nh, proj + q_dim, rv.ld_proj, nh, nkv, hd, dr, a.rel_extent,
                  a.window, q.rows, q.s->P, rv.b.act + first * q_dim, q_dim, rv.b.part, kRoundSplits, rv.L);
  }
  return false;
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
