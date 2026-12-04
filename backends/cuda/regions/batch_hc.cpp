// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A round of several sequences (regions/batch.cpp) through a stack of hyper-connections: each layer a gated delta
// net or an attention, then routed experts or a dense MLP, each between a mix and a scatter of the wide residual,
// and a PLE block that adds to it.  The blocks' layers run once on every row of the round (hc_layer, gdn_layer,
// attn_layer, ple_layer, mlp_layer and moe_layer on SharedRows::all): the mixes, the bodies' projections, the
// router, the experts and the head read their weights once.  What reads or writes a sequence's own state runs here
// for each sequence on its rows, with the launchers of a round of its own: the gated delta net's convolution window
// and recurrent state, rotary and the K/V a block writes and attends over at the sequence's positions (a QSA
// layer's index keys, groups and selection among them), the PLE block's token window.  A row's mix, projection,
// expert and head bits are its own whatever rows run with it, so a sequence's blocks are those of a round of its
// own, on its rows' values: the same bits.
#include "backends/cuda/regions/layers.h"

namespace flyx::cuda {

void abreast(const BatchPass& bp, size_t n, bool beside, const std::function<void(size_t, cudaStream_t)>& each) {
  BatchRounds& B = *bp.seq[0].s->m->batch;
  const cudaStream_t st = bp.v.L.st;
  if (!beside || n < 2 || B.seq_sides.size() + 1 < n) {
    for (size_t j = 0; j < n; ++j) each(j, st);
    return;
  }
  CK(cudaEventRecord(B.seq_sides[0].fork, st));
  for (size_t j = 0; j < n; ++j) {
    const cudaStream_t own = j == 0 ? st : B.seq_sides[j - 1].st;
    if (j > 0) CK(cudaStreamWaitEvent(own, B.seq_sides[0].fork, 0));
    each(j, own);
    if (j > 0) CK(cudaEventRecord(B.seq_sides[j - 1].join, own));
  }
  for (size_t j = 1; j < n; ++j) CK(cudaStreamWaitEvent(st, B.seq_sides[j - 1].join, 0));
}

bool gdn_seqs(const Pass& ps, const GdnBlock& g, bool fused) {
  const BatchPass& bp = *ps.batch;
  const RowView& v = ps.v;
  const GdnDims gd = g.gd;
  const int R = ps.rows, C = gd.C(), vd = g.v_width();
  const bool q8 = g.w_out.q8_inputs();
  // gdn_round where every sequence's rows take it, as gdn_layer asks of a sequence's own round.
  bool rounds = fused;
  for (const Pass& q : bp.seq) {
    const GdnBuf& sb = q.s->gdn[size_t(g.state)];
    rounds = rounds && gdn_round_fits(gd, q.rows, sb.S, sb.s_stride, v.L, q8);
  }
  abreast(bp, bp.seq.size(), rounds, [&](size_t i, cudaStream_t st) {
    const Pass& q = bp.seq[i];
    flyx_seq* s = q.s;
    GdnBuf& sb = s->gdn[size_t(g.state)];
    const float* proj = v.b.proj + size_t(bp.first[i]) * v.ld_proj;
    const bool direct = q.p->width == 0;  // plain decoding writes the next window and state in the pass
    const int next = direct ? kSlotNext : -1;
    if (rounds) {
      GdnBufs replay = sb.replay;
      replay.d.sigmoid_output = gd.sigmoid_output;
      Launch own = v.L;
      own.st = st;
      gdn_round(proj, v.ld_proj, g.conv_w, sb.win, sb.w_stride, sb.S, sb.s_stride, next, g.A_log, g.dt_bias,
                g.gated.w, g.gated.eps, replay, s->P, q.rows, nullptr, own, q8, R, bp.first[i]);
      return;
    }
    const float* b = proj + C + vd;
    const float* a = b + gd.nv;
    const GdnBufs& bf = sb.replay;
    gdn_conv(proj, v.ld_proj, g.conv_w, sb.win, sb.w_stride, kSlotCur, next, kSkipIfStopped, bf, kSlotCur, s->P,
             q.rows, st);
    gdn_prep(bf, kSlotCur, b, a, v.ld_proj, g.A_log, g.dt_bias, s->P, q.rows, st);
    gdn_recur(sb.S, sb.s_stride, kSlotCur, next, bf, kSlotCur, s->P, v.b.gdn_o + size_t(bp.first[i]) * vd, q.rows,
              nullptr, direct ? kSkipIfStopped : kSkipNever, st);
  });
  return rounds;
}

void attn_seqs(const Pass& ps, const AttnBlock& a, bool fused) {
  const BatchPass& bp = *ps.batch;
  const RowView& v = ps.v;
  const int nh = a.nh, nkv = a.nkv, hd = a.hd, w = nh * hd;
  const int width = (a.index_heads + 1) * a.index_dim;
  abreast(bp, bp.seq.size(), fused, [&](size_t i, cudaStream_t st) {
    const Pass& q = bp.seq[i];
    flyx_seq* s = q.s;
    const size_t first = size_t(bp.first[i]);
    const KvBuf& kb = s->kv[size_t(a.kv)];
    const float* proj = v.b.proj + first * size_t(v.ld_proj);
    const float* gate = a.gate ? proj + w : nullptr;
    float* qb = v.b.qbuf + first * size_t(w);
    float* out = v.b.act + first * size_t(w);
    attn_prep(proj, v.ld_proj, 0, a.q_width(), a.q_width() + nkv * hd, a.q_norm.w, a.k_norm.w, a.q_norm.offset,
              a.q_norm.eps, a.theta, a.rot, nh, nkv, hd, q.rows, s->P, kPosPosition, false, qb, kb.ref(), st, 0,
              nullptr, 0, CanvasKeys{}, a.mrope());
    if (a.index_state >= 0) {  // a QSA layer: the sequence's index keys, its groups' scores and the ones it keeps
      const SparseIndex ix{a.index_dim,
                           a.index_heads,
                           a.group,
                           a.budget / a.group,
                           a.rot,
                           a.theta,
                           a.mrope(),
                           a.index_q_norm.w,
                           a.index_k_norm.w,
                           a.index_q_norm.eps,
                           a.index_q_norm.offset};
      indexed_attention(ix, v.b.index_proj + first * size_t(width), s->index_bufs.at(a.index_state).ref(),
                        s->index_scores, s->cap / s->m->need.index_group + 1, s->index_selected, qb, kb.ref(), nh, nkv,
                        hd, gate, v.ld_proj, out, q.rows, s->P, nullptr, st, s->index_tile, s->own.part,
                        kQsaDecodeSplits, false, s->index_select_scratch, nullptr);
    } else if (q.reads_cache(kb)) {
      Launch own = rows_of(s).L;  // its attention's partials and counters, as in a round of its own
      own.st = st;
      s->stage_before(kb, 0, q.rows, st);
      attention(qb, kb.staged(), nh, nkv, hd, q.rows, true, 0, 1.f / std::sqrt(float(hd)), s->P, gate, v.ld_proj, out,
                w, s->own.part, kRoundSplits, own);
    }
  });
}

void ple_hash_seqs(const Pass& ps, const PleBlock& b) {
  const BatchPass& bp = *ps.batch;
  const RowBufs& buf = ps.v.b;
  const int heads = b.heads();
  for (size_t i = 0; i < bp.seq.size(); ++i) {
    const Pass& q = bp.seq[i];
    const auto& sc = q.s->sconv.at(size_t(b.state));
    const PleWindow window{sc.win, sc.replay, sc.w_stride, sc.r_stride};
    const size_t first = size_t(bp.first[i]);
    ple_hash(b.dims, window, buf.tokens + first, buf.ple_ids + first * size_t(heads), q.rows, q.s->P, nullptr,
             ps.v.L.st);
  }
}

void ple_convolve_seqs(const Pass& ps, const PleBlock& b) {
  const BatchPass& bp = *ps.batch;
  const RowBufs& buf = ps.v.b;
  const size_t W = size_t(b.dims.streams) * size_t(b.dims.hidden);
  for (size_t i = 0; i < bp.seq.size(); ++i) {
    const Pass& q = bp.seq[i];
    const auto& sc = q.s->sconv.at(size_t(b.state));
    const PleWindow window{sc.win, sc.replay, sc.w_stride, sc.r_stride};
    const size_t first = size_t(bp.first[i]);
    const int next = q.p->width == 0 ? kSlotNext : -1;  // plain decoding writes the next window in the pass
    ple_convolve(b.dims, window, b.conv, buf.proj + first * W, buf.ple_input + first * (W + 1),
                 buf.hc_wide + first * W, buf.tokens + first, q.rows, q.s->P, nullptr, true, next, -1, 0, ps.v.L.st);
  }
}

void SharedRows::before_hc(const flyx_plan* p, size_t k) {
  if (!hc_) return;
  // forward_nodes' steps ahead of a node: a scatter left for the next mix lands unless this node is that mix, the
  // rows a mix staged for its body are gone unless this node is that body, and a node knows the block after it.
  const flyx_node& n = p->nodes[k];
  const Block* b = p->block[k];
  const bool run = n.kind == FLYX_NODE_RUN && b;
  const auto* hc = run ? std::get_if<HcBlock>(b) : nullptr;
  const bool takes_scatter =
      hc && !generic_impl(p->impl[k]) && (hc->phase == FLYX_HC_MIX || hc->phase == FLYX_HC_COLLAPSE);
  if (!takes_scatter) flush_pending_hc_scatter(all);
  const bool takes_staged = run && (std::holds_alternative<GdnBlock>(*b) || std::holds_alternative<AttnBlock>(*b) ||
                                    std::holds_alternative<MlpBlock>(*b) || std::holds_alternative<MoeBlock>(*b));
  if (!takes_staged) {
    res.x_staged = false;
    res.x_staged_moe_q8 = false;
  }
  const bool next_run = k + 1 < p->nodes.size() && p->nodes[k + 1].kind == FLYX_NODE_RUN && p->block[k + 1];
  all.next_block = next_run ? p->block[k + 1] : nullptr;
  all.next_fused = next_run && !generic_impl(p->impl[k + 1]);
  all.next_moe = next_run ? std::get_if<MoeBlock>(p->block[k + 1]) : nullptr;
}

bool SharedRows::hc_node(const flyx_node& n, const Block* b, bool fused) {
  if (!hc_ || n.kind != FLYX_NODE_RUN || !b) return false;
  if (const auto* hc = std::get_if<HcBlock>(b)) hc_layer(all, *hc, fused);
  else if (const auto* p = std::get_if<PleBlock>(b)) ple_layer(all, *p);
  else if (const auto* g = std::get_if<GdnBlock>(b)) gdn_layer(all, *g, fused);
  else if (const auto* a = std::get_if<AttnBlock>(b)) attn_layer(all, *a, fused);
  else if (const auto* f = std::get_if<MlpBlock>(b)) mlp_layer(all, *f, fused);
  else return false;  // (the embedding, the routed experts and the head: run_batch's own)
  return true;
}

}  // namespace flyx::cuda
