// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A round of several sequences (regions/batch.cpp) through a stack of hyper-connections: each layer a gated delta
// net or an attention, then routed experts or a dense MLP, each between a mix and a scatter of the wide residual,
// and a PLE block that adds to it.  The blocks' layers run once on every row of the round (hc_layer, gdn_layer,
// attn_layer, ple_layer, mlp_layer and moe_layer on SharedRows::all): the mixes, the bodies' projections, the
// router, the experts and the head read their weights once.  What reads or writes a sequence's own state runs here
// for each sequence on its rows, with the launchers of a round of its own: the gated delta net's convolution window
// and recurrent state, rotary and the K/V a block writes and attends over at the sequence's positions (a QSA
// layer's index keys, groups and selection among them), the PLE block's token window.  A gated delta net and an
// attention hand the round over once, after their in-projection (gdn_seqs, attn_seqs): the rest of the layer is
// here with it, to the out projection of every row, as batch.cpp's gdn_rows and attn_rows hold theirs, each
// sequence's part by the functions theirs run (gdn_seq, attn_round_seq; a QSA layer's launches are attn_seq's
// own) on a stream of its own.  A row's mix, projection, expert and head bits are its own whatever rows run with
// it, so a sequence's blocks are those of a round of its own, on its rows' values: the same bits.
// An MTP layer between hyper-connections drafts for each sequence with its plan's own node, in the sequence's own
// buffers (the fused node's on a stream a sequence, side by side), and takes its context a sequence at a time (its
// plan's own node).
#include "backends/cuda/regions/layers.h"

namespace flyx::cuda {

void gdn_seqs(const Pass& ps, const GdnBlock& g, bool fused) {
  const BatchPass& bp = *ps.batch;
  const RowView& v = ps.v;
  const int H = g.hidden, R = ps.rows, vd = g.v_width();
  // gdn_round where every sequence's rows take it, as gdn_layer asks of a sequence's own round.
  const bool rounds = fused && gdn_rounds_fit(bp, g);
  abreast(bp, bp.seq.size(), rounds, [&](size_t i, cudaStream_t st) {
    Launch own = v.L;
    own.st = st;
    gdn_seq(bp, i, g, rounds, own);
  });
  if (rounds) gemm_presplit(g.w_out, H, vd, v.b.x, H, R, !g.body_only, v.L);
  else gdn_out_project(v, g, R, fused, false);
}

namespace {

// Sequence i's rows of an attention in a round of several sequences, on its rows of the round's in-projection
// (BatchPass::v), on L's stream: as a round of its own runs them (attn_round_seq: rotary and the K/V append at its
// positions, then its attention over its own cache into its float32 rows of the round's act); a QSA layer's through
// the sequence's own index keys, its groups' scores and the ones it keeps, from the round's index_proj.  A row's
// splits are its round alone's (the sequence's own partials, s->own.part).
void attn_seq(const BatchPass& bp, size_t i, const AttnBlock& a, const Launch& L) {
  const RowView& v = bp.v;
  const Pass& ps = bp.seq[i];
  flyx_seq* s = ps.s;
  const int nh = a.nh, nkv = a.nkv, hd = a.hd, w = nh * hd;
  const size_t first = size_t(bp.first[i]);
  const KvBuf& kb = s->kv[size_t(a.kv)];
  const float* proj = v.b.proj + first * size_t(v.ld_proj);
  const float* gate = a.gate ? proj + w : nullptr;
  float* q = v.b.qbuf + first * size_t(w);
  float* out = v.b.act + first * size_t(w);
  const cudaStream_t st = L.st;
  if (a.index_state < 0) return attn_round_seq(ps, a, proj, v.ld_proj, q, out, s->own.part, L);
  attn_prep(proj, v.ld_proj, 0, a.q_width(), a.q_width() + nkv * hd, a.q_norm.w, a.k_norm.w, a.q_norm.offset,
            a.q_norm.eps, a.theta, a.rot, nh, nkv, hd, ps.rows, s->P, kPosPosition, false, q, kb.ref(), st, 0,
            nullptr, 0, a.mrope());
  const int width = (a.index_heads + 1) * a.index_dim;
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
                    s->index_scores, s->cap / s->m->need.index_group + 1, s->index_selected, q, kb.ref(), nh, nkv,
                    hd, gate, v.ld_proj, out, ps.rows, s->P, nullptr, st, s->index_tile, s->own.part,
                    kQsaDecodeSplits, false, s->index_select_scratch, nullptr, qsa_decode_tc(L));
}

}  // namespace

void attn_seqs(const Pass& ps, const AttnBlock& a, bool fused, bool index_projected) {
  const BatchPass& bp = *ps.batch;
  const RowView& v = ps.v;
  const int H = a.hidden, R = ps.rows;
  const int width = (a.index_heads + 1) * a.index_dim;
  if (a.index_state >= 0 && a.body_only && !index_projected)
    gemm(v.b.x, H, a.index_in, width, H, v.b.index_proj, width, R, false, v.L);
  abreast(bp, bp.seq.size(), fused, [&](size_t i, cudaStream_t st) {
    flyx_seq* s = bp.seq[i].s;
    Launch own = rows_of(s).L;  // its attention's partials and counters, as in a round of its own
    own.st = st;
    attn_seq(bp, i, a, own);
  });
  attn_out_project(v, a, R, bp.seq[0].s->m->need.lora, false);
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

// The stack's MTP layer takes sequence i's drafting from its plan's own node.
bool hc_drafts(SharedRows& sr, size_t i) {
  const Pass& q = sr.bp.seq[i];
  if (target_start(q.p) != 1 || q.p->nodes[0].kind != FLYX_NODE_DRAFT || q.p->nodes[0].arg0 < 1) return false;
  const auto* t = std::get_if<MtpBlock>(q.p->block[0]);
  if (!t || !t->has_hc) return false;
  sr.drafting.push_back(i);
  return true;
}

// Each of those sequences drafts with its plan's own node, in its own buffers: the drafts, their probability and
// their margin of a draft of its own.  The fused node's on a stream of its own beside the others' (abreast), the
// generic one's one sequence after the other.
void hc_draft(SharedRows& sr) {
  const BatchPass& bp = sr.bp;
  const std::vector<size_t>& drafting = sr.drafting;
  if (drafting.empty()) return;
  abreast(bp, drafting.size(), !generic_impl(bp.seq[drafting[0]].p->impl[0]),
          [&](size_t j, cudaStream_t on) { own_node(bp.seq[drafting[j]], 0, on); });
}

// A mix, scatter, expand or collapse, a PLE block, a gated delta net, an attention, a dense MLP or routed experts on
// every row of the round.
bool hc_node(SharedRows& sr, size_t k) {
  const flyx_plan* p = sr.all.p;
  const flyx_node& n = p->nodes[k];
  const Block* b = p->block[k];
  if (n.kind != FLYX_NODE_RUN || !b) return false;
  if (!std::holds_alternative<HcBlock>(*b) && !std::holds_alternative<PleBlock>(*b) &&
      !std::holds_alternative<GdnBlock>(*b) && !std::holds_alternative<AttnBlock>(*b) &&
      !std::holds_alternative<MlpBlock>(*b) && !std::holds_alternative<MoeBlock>(*b))
    return false;  // (the embedding and the head: run_batch's own)
  p->impl[k]->fn(sr.all, n, b);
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
  for (size_t k = target_start(p); k < p->nodes.size(); ++k)
    if (bank_node(p->nodes[k])) return false;
  return true;
}

// Whether these sequences' round on this stack runs as one: FLYX_MAX_ROWS rows at most, the plans' targets the same
// nodes and those a shared round runs (hc_round_target), each sequence's a chain of a fixed width (or given drafts)
// under the plain acceptance rule, whose attention reads its K/V on the device and exactly this round (no cache in
// tiers, in pageable memory or behind a QSA cache in host memory, no row past the switch to a low-bit copy).  The
// model's paged weights (every block's object, every expert group) and each sequence's planes and ShortConv windows
// on the device under the live decode plan: shared_round_rows asks at each launch, for this stack and the
// relative-attention stack; a model with neither is not asked (shares_round).  A PLE table is no paged object: it is
// where hc_round_model takes it.
bool hc_shares(flyx_plan* const* plans, flyx_seq* const* seqs, const flyx_gen_params* const* gens, int n) {
  const int rows = shared_round_rows(plans, seqs, gens, n, hc_round_target);
  return rows >= 0 && rows <= FLYX_MAX_ROWS;
}

}  // namespace

const SharedStack kHcStack = {hc_shares, hc_node, hc_drafts, hc_draft, hc_context};

}  // namespace flyx::cuda
