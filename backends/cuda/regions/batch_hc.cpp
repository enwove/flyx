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
// sequence's part by the functions theirs run (gdn_seq, attn_round_seq; a QSA layer's qsa_round_seq, as attn_layer
// runs it for a round of its own) on a stream of its own.  A row's mix, projection, expert and head bits are its
// own whatever rows run with it, so a sequence's blocks are those of a round of its own, on its rows' values: the
// same bits.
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
    gdn_seq(bp, i, g, rounds, own, fused);
  });
  if (rounds) gemm_presplit(g.w_out, H, vd, v.b.x, H, R, !g.body_only, v.L);
  else gdn_out_project(v, g, R, fused, false);
}

namespace {

// Sequence i's rows of an attention in a round of several sequences, on its rows of the round's in-projection
// (BatchPass::v), on L's stream, as a round of its own runs them: attn_round_seq (rotary and the K/V append at its
// positions, then its attention over its own cache into its float32 rows of the round's act), a QSA layer's
// qsa_round_seq on its rows of the round's index_proj.  A row's splits are its round alone's (the sequence's own
// partials, s->own.part).
void attn_seq(const BatchPass& bp, size_t i, const AttnBlock& a, const Launch& L) {
  const RowView& v = bp.v;
  const Pass& ps = bp.seq[i];
  const size_t first = size_t(bp.first[i]);
  const float* proj = v.b.proj + first * size_t(v.ld_proj);
  float* q = v.b.qbuf + first * size_t(a.nh * a.hd);
  float* out = v.b.act + first * size_t(a.nh * a.hd);
  float* part = ps.s->own.part;
  if (a.index_state < 0) return attn_round_seq(ps, a, proj, v.ld_proj, q, out, part, L);
  const int width = (a.index_heads + 1) * a.index_dim;
  qsa_round_seq(ps, a, proj, v.ld_proj, v.b.index_proj + first * size_t(width), q, out, part, L, false);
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

void ple_hash_seqs(const Pass& ps, const PleBlock& b, const Launch* L) {
  const BatchPass& bp = *ps.batch;
  const RowBufs& buf = ps.v.b;
  const Launch& on = L ? *L : ps.v.L;
  const int heads = b.heads();
  for (size_t i = 0; i < bp.seq.size(); ++i) {
    const Pass& q = bp.seq[i];
    const auto& sc = q.s->sconv.at(size_t(b.state));
    const PleWindow window{sc.win, sc.replay, sc.w_stride, sc.r_stride};
    const size_t first = size_t(bp.first[i]);
    ple_hash(b.dims, window, buf.tokens + first, buf.ple_ids + first * size_t(heads), q.rows, q.s->P, nullptr, on.st,
             &on);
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
                 buf.hc_wide + first * W, buf.tokens + first, q.rows, q.s->P, nullptr, true, next, -1, 0, ps.v.L.st,
                 &ps.v.L);
  }
}

namespace {

// The stack's MTP layer takes sequence i's drafting from its plan's own node.
bool hc_drafts(SharedRows& sr, size_t i) {
  const Pass& q = sr.bp.seq[i];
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
// every row of the round (the embedding and the head: run_batch's own).
bool hc_takes(const flyx_node& n, const Block* b) {
  return n.kind == FLYX_NODE_RUN && b &&
         (std::holds_alternative<HcBlock>(*b) || std::holds_alternative<PleBlock>(*b) ||
          std::holds_alternative<GdnBlock>(*b) || std::holds_alternative<AttnBlock>(*b) ||
          std::holds_alternative<MlpBlock>(*b) || std::holds_alternative<MoeBlock>(*b));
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
// the relative-attention stack's), and a sequence's own pass of a shared round has no ResState for one.
bool hc_round_target(const flyx_plan* p) {
  for (size_t k = target_start(p); k < p->nodes.size(); ++k)
    if (bank_node(p->nodes[k])) return false;
  return true;
}

// A model of hyper-connections whose sequences share a round: its mixes, bodies' projections, routed experts and
// head run once on every row, each sequence's gated delta nets, attention (QSA indexers and groups included: the
// launches of a round of its own, attn_round_seq and qsa_round_seq) and PLE window on its own rows.  No adapters,
// no block reading per-layer inputs, a PLE table the kernels read where it is (not one fetched through a sequence's
// stage), no QSA layer with a norm after o (attn_seqs' out projection adds it, a round of its own of such a layer does
// not: attn_layer) or with an output bias (both add that one, but no test checks a shared round of such a layer against
// rounds of their own), no drafter but the stack's own MTP layer, and no static READs and WRITEs (hc_static, whose
// sequences each run a round of their own).  Where its weights are is the live decode plan's, asked at each launch
// (shares_round), not the open's.
bool hc_model(const flyx_bmodel* m) {
  if (m->need.hc_streams == 0 || m->hc_static || m->need.lora > 0 || m->need.per_layer > 0) return false;
  for (const DrafterKind k : kAllDrafters)
    if (k != DrafterKind::kMtp && m->drafters.has(k)) return false;
  for (const Block& b : m->blocks) {
    if (const auto* p = std::get_if<PleBlock>(&b); p && !p->table) return false;
    const auto* a = std::get_if<AttnBlock>(&b);
    if (a && a->index_state >= 0 && (a->o_b || a->post_norm.w)) return false;
  }
  return true;
}

}  // namespace

const SharedStack kHcStack = {hc_model,  hc_round_target, hc_takes,   nullptr, nullptr,
                              hc_drafts, hc_draft,        hc_context, true};

}  // namespace flyx::cuda
