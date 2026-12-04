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
// An MTP layer between hyper-connections drafts for the sequences in lockstep (mtp_draft_seqs: a step of every
// drafting sequence runs the layer once, a row a sequence) and takes its context a sequence at a time (its plan's
// own node).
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

namespace {

// The MTP layer between hyper-connections for the round's drafting sequences in lockstep (mtp_draft's steps): step i
// of every sequence that still drafts runs the layer once, a row a sequence in the round's buffers, so the three
// mixes, the attention's projections, the layer's FFN (its routed experts and shared one, or its dense MLP) and the
// head's 1-bit copy are read once a step for all of them.  Each sequence's own: the pairs of its token and the
// streams before it (its hidden ring for the first step, then its own last step's wide row, kept in its mg as
// mtp_draft keeps it), rotary, the step's K/V and the attention over its MTP cache, and its choice among the head's
// candidates (its sampling noise, its penalties, its oracle).  A row's mix, projection, expert and candidate bits are
// its own whatever rows run with it, and the head scores a row as its own one-row launch does (exact_1row), so every
// sequence drafts what mtp_draft drafts for it.  A step of one sequence is mtp_draft's own launches.
void mtp_draft_seqs(const BatchPass& bp, const MtpBlock& b, const std::vector<size_t>& members, bool fused) {
  const RowView& v = bp.v;
  flyx_seq* lead = bp.seq[0].s;  // its buffers hold the round's rows, and the steps' before them
  const flyx_bmodel* m = lead->m;
  const auto& E = block<EmbedBlock>(m, b.embed);
  const auto& head = block<HeadBlock>(m, b.head);
  const auto& a = block<AttnBlock>(m, b.attn);
  const auto& hc_attn = block<HcBlock>(m, b.hc_attn);
  const auto& hc_ffn = block<HcBlock>(m, b.hc_ffn);
  const auto& hc_head = block<HcBlock>(m, b.hc_head);
  const int H = a.hidden, q_w = a.nh * a.hd, C = hc_attn.streams;
  const size_t W = size_t(C) * H;
  const int K = std::min(ops::kMtpCands, head.vocab);  // the head's best a draft step chooses from
  const int per = std::max(1, FLYX_MAX_ROWS / C);       // the sequences whose pairs one fc launch takes
  const Launch& L = v.L;
  const cudaStream_t st = L.st;
  int max_w = 0;
  for (size_t idx : members) {
    const Pass& ps = bp.seq[idx];
    build_rows(ps.s->P, nullptr, 0, ps.s->mtok, 1, st);  // mtok[0] = anchor
    max_w = std::max(max_w, ps.p->nodes[0].arg0);
  }
  ResState mres{};
  Pass mp{};
  mp.s = lead;
  mp.round = true;
  mp.v = v;
  mp.res = &mres;
  std::vector<size_t> active;
  active.reserve(members.size());
  for (int i = 0; i < max_w; ++i) {
    active.clear();
    for (size_t idx : members)
      if (i < bp.seq[idx].p->nodes[0].arg0) active.push_back(idx);
    const int A = static_cast<int>(active.size());
    mp.rows = A;
    for (int j0 = 0; j0 < A; j0 += per) {
      const int n = std::min(per, A - j0);
      for (int j = j0; j < j0 + n; ++j) {
        flyx_seq* s = bp.seq[active[size_t(j)]].s;
        float* hj = v.b.h + size_t(j) * H;
        if (E.blk.data) embed_blocks(s->mtok + i, E.blk, H, hj, 1, st);
        mtp_gather(s->P, kPosPosition, false, i == 0 ? nullptr : s->mg, s->ring, nullptr, 0, s->mtok + i, E.table, hj,
                   b.norm_emb.w, b.norm_hidden.w, b.norm_emb.offset, b.norm_emb.eps, H, 1,
                   v.b.mcat + size_t(j - j0) * C * 2 * H, st, C, 0);
      }
      gemm(v.b.mcat, 2 * H, b.fc, H, 2 * H, v.b.hc_wide + size_t(j0) * W, H, n * C, false, L);
    }
    mp.next_block = &m->blocks[size_t(b.attn)];
    mp.next_fused = fused;
    hc_layer(mp, hc_attn, fused);
    if (fused && mres.x_staged && mres.x_staged_q8 == a.w_in.q8_inputs() && can_stage_lin(a.w_in, H, A, L))
      gemm_presplit(a.w_in, a.n_in(), H, v.b.proj, v.ld_proj, A, false, L);
    else
      gemm(v.b.x, H, a.w_in, a.n_in(), H, v.b.proj, v.ld_proj, A, false, L);
    mres.x_staged = false;
    mres.x_staged_moe_q8 = false;
    abreast(bp, size_t(A), fused, [&](size_t j, cudaStream_t on) {
      flyx_seq* s = bp.seq[active[j]].s;
      Launch own = rows_of(s).L;  // its attention's partials and counters, as in a draft of its own
      own.st = on;
      mtp_draft_attention(s, a, s->kv[size_t(a.kv)], i - 1, v.b.proj + j * size_t(v.ld_proj), v.ld_proj,
                          v.b.qbuf + j * size_t(q_w), v.b.act + j * size_t(q_w), s->own.part, own);
    });
    gemm(v.b.act, q_w, a.w_out, H, q_w, v.b.x, H, A, false, L);
    if (fused) {
      mres.pending_hc_scatter = true;
      mres.pending_hc_streams = C;
      mres.pending_hc_hidden = H;
      mres.pending_hc_wide_copy = nullptr;
    } else {
      hc_rows(FLYX_HC_SCATTER, v.b.x, v.b.hc_wide, nullptr, v.b.hc_inject, nullptr, A, C, H, st);
    }
    mp.next_block = &m->blocks[size_t(b.mlp)];
    mp.next_fused = fused;
    hc_layer(mp, hc_ffn, fused);
    if (const auto* f_moe = std::get_if<MoeBlock>(&m->blocks[size_t(b.mlp)])) {
      moe_layer(mp, *f_moe, fused);
    } else {
      const auto& f = block<MlpBlock>(m, b.mlp);
      if (fused && mres.x_staged && mres.x_staged_q8 == f.w_gu.q8_inputs() && can_stage_lin(f.w_gu, H, A, L))
        gemm_presplit(f.w_gu, 2 * f.inter, H, v.b.proj, v.ld_proj, A, false, L);
      else
        gemm(v.b.x, H, f.w_gu, 2 * f.inter, H, v.b.proj, v.ld_proj, A, false, L);
      mres.x_staged = false;
      mres.x_staged_moe_q8 = false;
      swiglu(v.b.proj, v.ld_proj, f.inter, v.b.act, v.ld_act, A, st);
      gemm(v.b.act, v.ld_act, f.w_down, H, f.inter, v.b.x, H, A, false, L);
    }
    if (fused) {
      mres.pending_hc_scatter = true;
      mres.pending_hc_streams = C;
      mres.pending_hc_hidden = H;
      mres.pending_hc_wide_copy = nullptr;
    } else {
      hc_rows(FLYX_HC_SCATTER, v.b.x, v.b.hc_wide, nullptr, v.b.hc_inject, nullptr, A, C, H, st);
    }
    mp.next_block = nullptr;
    mp.next_fused = false;
    hc_layer(mp, hc_head, fused);  // (the scatter left for it lands in hc_wide: each sequence's streams after the step)
    for (int j = 0; j < A; ++j)
      CK(cudaMemcpyAsync(bp.seq[active[size_t(j)]].s->mg, v.b.hc_wide + size_t(j) * W, W * sizeof(float),
                         cudaMemcpyDeviceToDevice, st));
    const float* head_in = v.b.x;
    if (b.norm.w) {
      rmsnorm(v.b.x, H, b.norm.w, b.norm.offset, b.norm.eps, v.b.h, H, A, H, st);
      head_in = v.b.h;
    }
    if (A >= 2) {
      draft_head_pick(head, head_in, A, K, v.b.mcand, v.b.mval, pick_scratch(bp.seq[active[0]].s, v.logits), L, true);
      for (int j = 0; j < A; ++j) {
        flyx_seq* s = bp.seq[active[size_t(j)]].s;
        mtp_choose(s->P, s->G, s->reply.count, v.b.mcand + size_t(j) * K, v.b.mval + size_t(j) * K, K, head.vocab, i,
                   s->mtok, st);
        mtp_oracle(s->P, s->oracle, i, s->mtok, st);
      }
    } else {
      flyx_seq* s = bp.seq[active[0]].s;
      draft_head_pick(head, head_in, 1, K, s->mcand, s->mval, s, L);
      mtp_choose(s->P, s->G, s->reply.count, s->mcand, s->mval, K, head.vocab, i, s->mtok, st);
      mtp_oracle(s->P, s->oracle, i, s->mtok, st);
    }
  }
  for (size_t idx : members) {
    const Pass& ps = bp.seq[idx];
    copy_ints(ps.s->mtok + 1, ps.s->drafts, ps.p->nodes[0].arg0, st);
  }
}

// The stack's MTP layer takes sequence i's drafting from its plan's own node.
bool hc_drafts(SharedRows& sr, size_t i) {
  const Pass& q = sr.bp.seq[i];
  if (target_start(q.p) != 1 || q.p->nodes[0].kind != FLYX_NODE_DRAFT || q.p->nodes[0].arg0 < 1) return false;
  const auto* t = std::get_if<MtpBlock>(q.p->block[0]);
  if (!t || !t->has_hc || (sr.drafter && sr.drafter != q.p->block[0])) return false;
  sr.drafter = q.p->block[0];
  sr.drafting.push_back(i);
  return true;
}

// The layer's steps for those sequences in lockstep (mtp_draft_seqs: the layer's weights and the head's 1-bit copy
// read once a step), which leaves their drafts without a probability and margin; one sequence alone: its own node.
void hc_draft(SharedRows& sr, std::vector<bool>* conf) {
  const BatchPass& bp = sr.bp;
  const std::vector<size_t>& drafting = sr.drafting;
  if (drafting.empty()) return;
  if (drafting.size() == 1) {  // a draft of its own, as its plan runs it
    const Pass& q = bp.seq[drafting[0]];
    Pass own = q;
    own.v = rows_of(q.s);
    own.v.L.st = bp.v.L.st;
    q.p->impl[0]->fn(own, q.p->nodes[0], q.p->block[0]);
    return;
  }
  mtp_draft_seqs(bp, std::get<MtpBlock>(*sr.drafter), drafting, !generic_impl(bp.seq[drafting[0]].p->impl[0]));
  for (size_t i : drafting) (*conf)[i] = false;  // (the group's pick keeps no draft's probability and margin)
}

void hc_before(SharedRows& sr, const flyx_plan* p, size_t k) {
  // forward_nodes' steps ahead of a node: a scatter left for the next mix lands unless this node is that mix, the
  // rows a mix staged for its body are gone unless this node is that body, and a node knows the block after it.
  const flyx_node& n = p->nodes[k];
  const Block* b = p->block[k];
  const bool run = n.kind == FLYX_NODE_RUN && b;
  const auto* hc = run ? std::get_if<HcBlock>(b) : nullptr;
  const bool takes_scatter =
      hc && !generic_impl(p->impl[k]) && (hc->phase == FLYX_HC_MIX || hc->phase == FLYX_HC_COLLAPSE);
  if (!takes_scatter) flush_pending_hc_scatter(sr.all);
  const bool takes_staged = run && (std::holds_alternative<GdnBlock>(*b) || std::holds_alternative<AttnBlock>(*b) ||
                                    std::holds_alternative<MlpBlock>(*b) || std::holds_alternative<MoeBlock>(*b));
  if (!takes_staged) {
    sr.res.x_staged = false;
    sr.res.x_staged_moe_q8 = false;
  }
  const bool next_run = k + 1 < p->nodes.size() && p->nodes[k + 1].kind == FLYX_NODE_RUN && p->block[k + 1];
  sr.all.next_block = next_run ? p->block[k + 1] : nullptr;
  sr.all.next_fused = next_run && !generic_impl(p->impl[k + 1]);
  sr.all.next_moe = next_run ? std::get_if<MoeBlock>(p->block[k + 1]) : nullptr;
}

// A mix, scatter, expand or collapse, a PLE block, a gated delta net, an attention or a dense MLP on every row of the
// round.
bool hc_node(SharedRows& sr, const flyx_node& n, const Block* b, bool fused) {
  if (n.kind != FLYX_NODE_RUN || !b) return false;
  if (const auto* hc = std::get_if<HcBlock>(b)) hc_layer(sr.all, *hc, fused);
  else if (const auto* p = std::get_if<PleBlock>(b)) ple_layer(sr.all, *p);
  else if (const auto* g = std::get_if<GdnBlock>(b)) gdn_layer(sr.all, *g, fused);
  else if (const auto* a = std::get_if<AttnBlock>(b)) attn_layer(sr.all, *a, fused);
  else if (const auto* f = std::get_if<MlpBlock>(b)) mlp_layer(sr.all, *f, fused);
  else return false;  // (the embedding, the routed experts and the head: run_batch's own)
  return true;
}

// The MTP layer's context node: each sequence's own, on its rows of the round.
bool hc_context(SharedRows& sr, const flyx_node& n, const Block*, size_t at) {
  const BatchPass& bp = sr.bp;
  if (n.kind != FLYX_NODE_CONTEXT) return false;
  for (const Pass& q : bp.seq) {
    const Block* b = q.p->block[target_start(q.p) + at];
    if (!b || !std::holds_alternative<MtpBlock>(*b)) return false;
  }
  // Each sequence's own node on its rows of the round: its hidden ring and the MTP layer's K/V at its positions.  The
  // pairs it gathers (the streams of each row: more rows than the sequence has) take the round's buffer from its
  // start, a sequence at a time.
  for (const Pass& seq : bp.seq) {
    Pass q = seq;
    const size_t j = target_start(q.p) + at;
    q.v.b.mcat = bp.v.b.mcat;
    q.p->impl[j]->fn(q, q.p->nodes[j], q.p->block[j]);
  }
  return true;
}

// Whether a round plan's target is one a shared round of this stack runs: none with a node of the AttnRes bank or
// of the loop (RES_RESET, LOOP_PRELUDE, LOOP_NEXT, RES_MIX).  No hook of this stack runs one on every row (they are
// the relative-attention stack's: rel_node), and a sequence's own pass of a shared round has no ResState for one.
bool hc_round_target(const flyx_plan* p) {
  for (size_t k = target_start(p); k < p->nodes.size(); ++k) {
    const flyx_node& n = p->nodes[k];
    if (n.kind == FLYX_NODE_RES_RESET || n.kind == FLYX_NODE_LOOP_PRELUDE || n.kind == FLYX_NODE_LOOP_NEXT ||
        n.kind == FLYX_NODE_RES_MIX)
      return false;
  }
  return true;
}

// Whether these sequences' round on this stack runs as one: FLYX_MAX_ROWS rows at most, the plans' targets the same
// nodes and those a shared round runs (hc_round_target), each sequence's a chain of a fixed width (or given drafts)
// under the plain acceptance rule, whose attention reads its K/V on the device and exactly this round (no cache in
// tiers, in pageable memory or behind a QSA cache in host memory, no pool shared with the prefill buffers, no row
// past the switch to a low-bit copy).
bool hc_shares(flyx_plan* const* plans, flyx_seq* const* seqs, const flyx_gen_params* const* gens, int n) {
  int rows = 0;
  for (int i = 0; i < n; ++i) {
    const flyx_plan* p = plans[i];
    const flyx_seq* s = seqs[i];
    if (!gens[i] || p->phase != FLYX_PHASE_ROUND || p->tree || p->adaptive() || relaxed(gens[i])) return false;
    if (i == 0 ? !hc_round_target(p) : !same_target(plans[0], p)) return false;
    if (s->strata_phase(p->width + 1) != kStrataNone || !s->page_layers.empty() || s->uses_shared_prefill() ||
        !s->qsa_layers.empty())
      return false;
    for (const KvBuf& kb : s->kv)
      if (kb.vk || kb.pageable || kb.qsa_host()) return false;
    rows += p->width + 1;
  }
  return rows <= FLYX_MAX_ROWS;
}

}  // namespace

const SharedStack kHcStack = {hc_shares, hc_before, hc_node, hc_drafts, hc_draft, hc_context};

}  // namespace flyx::cuda
