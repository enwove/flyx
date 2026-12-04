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
// A DSpark drafter beside that stack: the sequences that draft run its block a group at a time (dspark_draft_group,
// in the batch's row buffers; a round's sequences one group where their rows fit one, else its groups side by side
// on the round's stream and its side stream, rel_draft) and its context runs on every row (dspark_context_rows), so
// its weights too are read once for the sequences; what reads or writes a sequence's own position, hidden ring and
// caches is a launch for a group's sequences, each from and into its own.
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

// A round's table for ShortConv state `sconv` (a block's visit), an entry a row.
const RelSeq* table_of(const BatchPass& bp, const RelSeq* tables, int sconv) {
  return tables + size_t(sconv) * size_t(bp.seq_rows);
}

}  // namespace

void seq_tables(BatchRounds& B, BatchPass* bp) {
  if (!B.seq_dev) return;
  const flyx_bmodel* m = bp->seq[0].s->m;
  // What the round's launches refuse of one of its sequences is refused here, ahead of the round (launch_batch calls
  // this before anything of the round is launched, so the batch is refused whole): a sequence without its parameters
  // or without a window of a ShortConv state, one whose round writes the window it reads (the launches read
  // kSlotCur), and states laid out differently (shortconv_pass_seqs, shortconv_res_mix_norm_seqs,
  // rel_attn_prep_seqs, whose launches take the strides and channels from the first sequence).  The launches' other
  // refusals are of the model's blocks, the same for any sequences.
  for (size_t state = 0; state < m->states.sconv.size(); ++state) {
    const RoundConv c0 = round_conv(bp->seq[0], int(state));
    for (const Pass& q : bp->seq) {
      const RoundConv c = round_conv(q, int(state));
      if (!q.s->P || !c.win || c.next_sel == kSlotCur)
        throw std::logic_error("seq_tables: a sequence without its parameters or a ShortConv window, or one that "
                               "writes the window it reads");
      if (c.w_stride != c0.w_stride || c.r_stride != c0.r_stride || c.channels != c0.channels)
        throw std::logic_error("seq_tables: sequences whose ShortConv state is laid out differently");
    }
  }
  // A slot the device is done with: its last upload has run (a launch's copy leaves the host when the batch's stream
  // comes to it).
  const int slot = B.seq_slot++ % BatchRounds::kSeqSlots;
  CK(cudaEventSynchronize(B.seq_ev[slot]));
  RelSeq* host = B.seq_host + size_t(slot) * B.seq_entries;
  std::fill(host, host + B.seq_entries, RelSeq{});
  // Every ShortConv state's table: each sequence's window and replay there, for whichever block's convolution runs
  // through it; the state of a relative attention block also the cache that block's rows go to.  A launch takes the
  // state's strides and channels from the first sequence for all of them (shortconv_seqs, rel_attn_seqs).
  const size_t stride = size_t(B.seq_rows);  // a state's entries
  for (size_t state = 0; state < m->states.sconv.size(); ++state) {
    RelSeq* t = host + state * stride;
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
    RelSeq* t = host + size_t(a->sconv) * stride;
    for (size_t i = 0; i < bp->seq.size(); ++i) {
      const KvRef kv = bp->seq[i].s->kv[size_t(a->kv)].ref();
      for (int r = 0; r < bp->seq[i].rows; ++r) t[bp->first[i] + r].kv = kv;
    }
  }
  // What of these tables picks the attention launches' kernels: a graph of the round's rows made for other
  // sequences serves these where it is the same (launch_batch).
  B.seq_kernels.clear();
  for (const Block& blk : m->blocks)
    if (const auto* a = std::get_if<RelAttnBlock>(&blk))
      B.seq_kernels.push_back(
          static_cast<signed char>(rel_seqs_kernels(host + size_t(a->sconv) * stride, bp->rows, a->hd,
                                                    kRoundSplits)));
  CK(cudaMemcpyAsync(B.seq_dev, host, B.seq_entries * sizeof(RelSeq), cudaMemcpyHostToDevice, B.st));
  CK(cudaEventRecord(B.seq_ev[slot], B.st));
  bp->seqs = host;
  bp->seqs_dev = B.seq_dev;
  bp->seq_rows = B.seq_rows;
}

void shortconv_seqs(const Pass& ps, int sconv, const float* x, int ldx, const float* w, const float* dyn, int n_heads,
                    int ch_off, int C, int conv, float* out, int ldo, bool accumulate, const float* res_src,
                    bool one_launch) {
  const BatchPass& bp = *ps.batch;
  if (one_launch) {
    const RoundConv c = round_conv(bp.seq[0], sconv);  // every sequence's strides and channels (seq_tables)
    shortconv_pass_seqs(table_of(bp, bp.seqs, sconv), table_of(bp, bp.seqs_dev, sconv), ps.rows, x, ldx, w, dyn,
                        c.w_stride, kSlotCur, c.r_stride, kSlotCur, ch_off, c.channels, C, conv, n_heads, out, ldo,
                        ps.v.L.st, accumulate, res_src);
    return;
  }
  bp.own_launch();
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
  shortconv_res_mix_norm_seqs(table_of(bp, bp.seqs, sconv), table_of(bp, bp.seqs_dev, sconv), ps.rows, sc, x_src, x_dst,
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
  const RelSeq* seqs = one_launch ? table_of(bp, bp.seqs, a.sconv) : nullptr;
  const RelSeq* dev = table_of(bp, bp.seqs_dev, a.sconv);
  bool prepped = false, attended = false;
  if (seqs) {  // one launch for every sequence's rows, where one launch takes their caches together
    const RoundConv c = round_conv(bp.seq[0], a.sconv);  // every sequence's strides and channels (seq_tables)
    const KvShortConv kv_sc{a.k_conv, a.v_conv, k_dyn, v_dyn, nullptr, c.w_stride, kSlotCur, -1, kSkipNever, nullptr,
                            c.r_stride, kSlotCur, c.channels, a.conv};
    prepped = rel_attn_prep_seqs(seqs, dev, ps.rows, rv.b.proj, rv.ld_proj, rv.b.kv_conv, kv_dim, v_rows, kv_dim,
                                 rv.b.proj + 2 * q_dim, rv.ld_proj, a.q_clip_w, a.rel_clip_w, a.qk_clip, a.rel_clip,
                                 a.eps, a.log_scale_floor, a.log_scale_alpha, nh, nkv, hd, dr, a.window > 0, rv.b.qbuf,
                                 rv.b.rel_q, rv.L.st, kv_conv ? &kv_sc : nullptr);
  }
  if (!prepped) {
    bp.own_launch();
    bp.by_sequence = true;
  }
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
  bp.own_launch();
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

namespace {

// A drafting sequence's rows of the drafter's block: its anchor's and its drafts' (rel_drafts: the block's at most).
int block_rows(const Pass& q) { return q.p->nodes[0].arg0 + 1; }

// A group's rough head scores lie in its first sequence's logits rows, and its projections' staged inputs in that
// sequence's scratch: the rows of a round.
static_assert(kDraftGroupRows <= FLYX_MAX_ROWS, "a group's rows: those a sequence's logits and scratch hold");

// DSpark's block for a group of drafting sequences in one pass: their block rows (block_rows each, kDraftGroupRows
// in all at most) one after the other in the batch's row buffers from row `row0`, so the three layers' projections
// and the head's 1-bit copy are read once for the group, and every kernel that reads or writes a sequence's own
// state is one launch for all of them, each sequence's rows from and into its own: the anchors and the mask rows
// (dspark_prep_block_seqs), rotary and the K/V of the block rows (dspark_attn_prep_seqs), the attention over each
// one's drafter cache (dspark_block_attention_seqs), and the draft steps (dspark_draft_steps: a step's kernels for
// the sequences that have the step; the steps' state in the batch's rows from `seq_row`, a row a sequence).  The
// projections and the 1-bit head give a row the same bits whatever rows run with it (gemm_sign_rough_rows:
// dspark_draft scores a sequence's one draft as a row among several), and the kernels of several sequences give a
// sequence's rows what its own launches give them, so every sequence drafts what dspark_draft drafts for it.  Every
// launch of the group is on `st`, and writes only the group's rows of the batch's buffers, the first sequence's
// logits and scratch, and each one's drafter cache and drafts: two groups, of other sequences each, run side by
// side on two streams (rel_draft).
void dspark_draft_group(const BatchPass& bp, const DSparkBlock& b, const size_t* members, int n, bool fused,
                        cudaStream_t st, int seq_row, int row0) {
  // The group's order (dspark_draft_steps'): the most drafts first; the sequences' block rows one after the other in
  // that order.
  flyx_seq* seq[kDraftGroupSeqs];
  int first[kDraftGroupSeqs], rows[kDraftGroupSeqs], R = 0;
  {
    int order[kDraftGroupSeqs], width[kDraftGroupSeqs];
    for (int j = 0; j < n; ++j) {
      width[j] = block_rows(bp.seq[members[j]]) - 1;
      order[j] = j;
    }
    std::stable_sort(order, order + n, [&](int x, int y) { return width[x] > width[y]; });
    for (int u = 0; u < n; ++u) {
      seq[u] = bp.seq[members[order[u]]].s;
      rows[u] = width[order[u]] + 1;
      first[u] = R;
      R += rows[u];
    }
  }
  flyx_seq* g = bp.seq[members[0]].s;  // its logits hold the group's scores, its scratch the projections' inputs
  const flyx_bmodel* m = g->m;
  const auto& E = block<EmbedBlock>(m, b.embed);
  const auto& head = block<HeadBlock>(m, b.head);
  const int H = b.hidden, nh = b.nh, nkv = b.nkv, hd = b.hd, I = b.inter, V = head.vocab, Rk = b.markov_rank;
  const int nqkv = (nh + 2 * nkv) * hd, q_dim = nh * hd, ld = std::max(V, kDraftPickFloats);
  Launch L = rows_of(g).L;  // the group's projections and steps: the first sequence's scratch, on the group's stream
  L.st = st;
  // The group's rows of the batch's buffers.
  const BatchDSpark& d = m->batch->dspark;
  const int ldp = d.ld_proj, splits = std::min(kRoundSplits, kAttnCoresSplits);
  float* x = d.x + size_t(row0) * H;
  float* h = d.h + size_t(row0) * H;
  float* proj = d.proj + size_t(row0) * ldp;
  float* act = d.act + size_t(row0) * d.ld_act;
  float* q = d.q + size_t(row0) * q_dim;
  float* hn = d.hn + size_t(row0) * H;
  float* part = d.part + attention_partial_floats(row0, nh, hd, splits);
  // The drafts' rows among the block's, a step after the other (dspark_draft_steps' rows of the normed rows and of
  // the head's scores): step 0's first.
  int drafted[kDraftGroupRows], drafts = 0;
  for (int step = 0; step < b.block - 1; ++step)
    for (int u = 0; u < n && rows[u] - 1 > step; ++u) drafted[drafts++] = first[u] + 1 + step;
  // The batch's rows of these sequences: each one's anchor and its embedding, and its steps' state.
  DSparkSteps steps{};
  steps.n = n;
  steps.prev = d.prev + seq_row;
  steps.state = d.state + size_t(seq_row) * Rk;
  steps.joint = d.joint + size_t(seq_row) * (2 * Rk + 2 * H);
  steps.jout = d.jout + size_t(seq_row) * 3 * Rk;
  steps.markov = d.markov + size_t(seq_row) * Rk;
  steps.bias = d.bias + size_t(seq_row) * kDraftCandCap;
  steps.w1 = d.w1 + size_t(seq_row) * Rk;
  DSparkBlockSeqs blocks{};
  blocks.n = n;
  for (int u = 0; u < n; ++u) {
    steps.seq[u] = seq[u];
    steps.end[u] = rows[u] - 1;
    blocks.e[u] = DSparkBlockSeq{seq[u]->P, nullptr, nullptr, first[u], rows[u], 0, 0, 0};
  }
  // Row 0 of each block: the anchor's embedding through the token norm; the mask rows after it; the steps' first
  // token (the anchor) and Markov state (zeros).
  int* tok = d.tok + seq_row;
  float* emb = d.emb + size_t(seq_row) * E.hidden;
  dspark_anchors(blocks, tok, st);
  embed_tokens(E, tok, emb, n, st);
  dspark_prep_block_seqs(blocks, emb, E.hidden, b.tok_norm.w, b.tok_norm.eps, b.mask_embd, H, x, steps.prev,
                         steps.state, Rk, st);
  const float scale = 1.f / std::sqrt(float(hd));
  for (int layer = 0; layer < b.layers(); ++layer) {
    const auto& l = block<DSparkLayer>(m, b.first_layer + layer);
    if (l.stacked_qkv) {
      norm_project(x, h, proj, ldp, R, l.norm, l.w_qkv, nqkv, H, L, fused);
    } else {
      rmsnorm(x, H, l.norm.w, l.norm.offset, l.norm.eps, h, H, R, H, st);
      gemm(h, H, l.w_q, q_dim, H, proj, ldp, R, false, L);
      gemm(h, H, l.w_k, nkv * hd, H, proj + q_dim, ldp, R, false, L);
      gemm(h, H, l.w_v, nkv * hd, H, proj + (nh + nkv) * hd, ldp, R, false, L);
    }
    for (int u = 0; u < n; ++u) {  // each sequence's drafter cache of this layer
      const KvBuf& kv = seq[u]->kv[size_t(l.kv)];
      blocks.e[u].K = kv.k16(0);
      blocks.e[u].V = kv.v16(0);
      blocks.e[u].window = l.window > 0 ? l.window : kv.window;
      blocks.e[u].ring = kv.ring;
      blocks.e[u].sink = kv.sink;
    }
    dspark_attn_prep_seqs(proj, ldp, 0, q_dim, (nh + nkv) * hd, l.q_norm.w, l.k_norm.w, l.q_norm.offset, l.q_norm.eps,
                          b.theta, nh, nkv, hd, blocks, q, st);
    dspark_block_attention_seqs(q, nh, nkv, hd, blocks, scale, act, q_dim, part, kRoundSplits, L);
    gemm(act, q_dim, l.w_o, H, q_dim, x, H, R, true, L);
    if (l.stacked_gu) {
      norm_project(x, h, proj, ldp, R, l.post_norm, l.w_gu, 2 * I, H, L, fused);
    } else {
      rmsnorm(x, H, l.post_norm.w, l.post_norm.offset, l.post_norm.eps, h, H, R, H, st);
      gemm(h, H, l.w_gate, I, H, proj, ldp, R, false, L);
      gemm(h, H, l.w_up, I, H, proj + I, ldp, R, false, L);
    }
    if (fused) {
      swiglu_split(proj, ldp, I, R, L, l.w_down.q8_inputs());
      gemm_presplit(l.w_down, H, I, x, H, R, true, L);
    } else {
      swiglu(proj, ldp, I, act, d.ld_act, R, st);
      gemm(act, d.ld_act, l.w_down, H, I, x, H, R, true, L);
    }
  }
  rmsnorm_rows(x, H, drafted, b.norm.w, b.norm.offset, b.norm.eps, hn, H, drafts, H, st);
  gemm_sign_rough_rows(hn, H, head.coarse, V, H, g->logits, ld, drafts, L);
  dspark_draft_steps(b, steps, 0, hn, g->logits, L);
}

// DSpark's context of a round's rows (dspark_context) for every sequence at once: the mixes of the tapped rows, their
// norms and the K/V projections of the three layers on all the rows (the weights read once), each sequence's rows of
// them into its own hidden ring and drafter caches at its positions: a launch for all the sequences where the
// model's layers run fused (hring_put_seqs, draft_ctx_kv_seqs; the option: the copies have no fused override), a
// launch a sequence with the generic ones (hring_put, draft_ctx_kv on the same entries).  A row's mix, norm and
// projection are its own whatever rows run with it: what dspark_context writes for the sequence.
void dspark_context_rows(const BatchPass& bp, const DSparkBlock& b) {
  const RowView& v = bp.v;
  const flyx_bmodel* m = bp.seq[0].s->m;
  const int H = b.hidden, R = bp.rows, nkv = b.nkv, hd = b.hd;
  const cudaStream_t st = v.L.st;
  const float* feats = v.b.feats + b.feats_offset;
  const int n = int(bp.seq.size());
  const bool one_launch = m->opt.fusion;
  dspark_ctx_mix_norm(feats, v.ld_feats, b.markov_ctx_mix, b.markov_ctx_norm.w, b.markov_ctx_norm.eps, b.n_taps, R, H,
                      v.b.cx, st);
  std::vector<HringSeq> rings(bp.seq.size());
  for (size_t i = 0; i < bp.seq.size(); ++i) {
    const Pass& q = bp.seq[i];
    rings[i] = {q.s->P, q.s->ring, bp.first[i], q.rows};
  }
  if (one_launch) {
    hring_put_seqs(rings.data(), n, kPosStart, true, v.b.cx, H, H, st);
  } else {
    for (const HringSeq& q : rings)
      hring_put(q.P, kPosStart, true, v.b.cx + size_t(q.first) * H, H, q.rows, q.hring, H, st);
  }
  std::vector<CtxKvSeq> caches(bp.seq.size());
  for (int j = 0; j < b.layers(); ++j) {
    const auto& l = block<DSparkLayer>(m, b.first_layer + j);
    dspark_ctx_mix_norm(feats, v.ld_feats, l.ctx_mix, l.ctx_norm.w, l.ctx_norm.eps, b.n_taps, R, H, v.b.cx, st);
    if (l.stacked_ctx_kv) {
      gemm(v.b.cx, H, l.w_ctx_kv, 2 * nkv * hd, H, v.b.ckv, v.ld_ckv, R, false, v.L);
    } else {
      gemm(v.b.cx, H, l.w_k_ctx, nkv * hd, H, v.b.ckv, v.ld_ckv, R, false, v.L);
      gemm(v.b.cx, H, l.w_v_ctx, nkv * hd, H, v.b.ckv + nkv * hd, v.ld_ckv, R, false, v.L);
    }
    for (size_t i = 0; i < bp.seq.size(); ++i) {
      const Pass& q = bp.seq[i];
      const KvBuf& kv = q.s->kv[size_t(l.kv)];
      caches[i] = {q.s->P, kv.k16(0), kv.v16(0), kv.layer_stride, bp.first[i], q.rows, kv.ring};
    }
    if (one_launch) {
      draft_ctx_kv_seqs(caches.data(), n, v.b.ckv, v.ld_ckv, l.k_ctx_norm.w, l.k_ctx_norm.eps, b.theta, 1, nkv, hd,
                        kPosStart, true, st);
    } else {
      for (const CtxKvSeq& q : caches)
        draft_ctx_kv(v.b.ckv + size_t(q.first) * v.ld_ckv, v.ld_ckv, l.k_ctx_norm.w, l.k_ctx_norm.eps, b.theta, 1,
                     nkv, hd, q.rows, q.P, kPosStart, true, q.dK, q.dV, q.layer_stride, st, q.ring);
    }
  }
}

// DSpark's context node on every row at once (its mixes, norms and K/V projections; each sequence's rows into its
// own ring and caches).
bool rel_context(SharedRows& sr, const flyx_node& n, const Block* b, size_t) {
  if (n.kind != FLYX_NODE_CONTEXT || !b) return false;
  const auto* d = std::get_if<DSparkBlock>(b);
  if (!d) return false;
  sr.bp.own_launch();  // (each sequence's rows into its own ring and caches)
  dspark_context_rows(sr.bp, *d);
  return true;
}

// DSpark's drafting for the round's sequences that draft with it: of one block, with the two-stage head, while the
// batch's row buffers hold their block rows (BatchDSpark: a round's rows; a sequence whose rows are past them, or
// of a model without them, drafts as its plan's own node does).
bool rel_drafts(SharedRows& sr, size_t i) {
  const Pass& q = sr.bp.seq[i];
  if (target_start(q.p) != 1 || q.p->nodes[0].kind != FLYX_NODE_DRAFT || q.p->nodes[0].arg0 < 1) return false;
  const auto* d = std::get_if<DSparkBlock>(q.p->block[0]);
  if (!d || (sr.drafter && sr.drafter != q.p->block[0])) return false;
  // The two-stage head's rows are what a group shares; a sequence's drafts are within the drafter's block.
  const auto& head = block<HeadBlock>(q.s->m, d->head);
  if (!draft_head_additive_ready(head, d->markov_w2, d->markov_coarse, d->markov_rank) || block_rows(q) > d->block)
    return false;
  int rows = block_rows(q);
  for (const size_t j : sr.drafting) rows += block_rows(sr.bp.seq[j]);
  const BatchDSpark& rb = q.s->m->batch->dspark;
  if (!rb.prev || rows > rb.rows || int(sr.drafting.size()) >= rb.seqs) return false;
  sr.drafter = q.p->block[0];
  sr.drafting.push_back(i);
  return true;
}

// The block once for each group of those sequences, in the batch's row buffers (the drafter's layers and the head's
// 1-bit copy read once a group, each kernel on a sequence's own state and each of a draft step's kernels one launch
// for the group's sequences): every sequence gets the drafts its own node drafts, with their probability and margin.
// A group is consecutive sequences of kDraftGroupRows block rows at most (option draft_group_rows: fewer; a sequence
// of more rows than that is a group of its own, its block as its plan runs it).  The round's sequences are one group
// where their rows fit one: the drafter's weights are read once for the round.  Where they do not, the groups are
// as few as hold the rows, each with its share of them (a group ends once it has it, or where the next sequence's
// rows would pass a group's), and go by turns to the round's stream and its side stream (option side_drafts=0: the
// round's stream alone): adjacent groups run side by side.  The same drafts whatever the groups and the streams.
void rel_draft(SharedRows& sr, std::vector<bool>*) {
  const BatchPass& bp = sr.bp;
  const std::vector<size_t>& drafting = sr.drafting;
  if (drafting.empty()) return;
  bp.own_launch();  // (the drafts read and write the sequences' own state)
  const DSparkBlock& b = std::get<DSparkBlock>(*sr.drafter);
  const bool fused = !generic_impl(bp.seq[drafting[0]].p->impl[0]);
  // The round's stream and, ahead of the rows' pass, its side stream, which is idle until then.
  const Launch& L = bp.v.L;
  const bool two = L.side && L.side->st && opts(L).side_stream && opts(L).side_drafts;
  int total = 0;
  for (const size_t i : drafting) total += block_rows(bp.seq[i]);
  const int most = std::min(kDraftGroupRows, opts(L).draft_group_rows);
  const int groups = (total + most - 1) / most, share = (total + groups - 1) / groups;
  // ends: one past each group's last sequence; row0: the group's first row of the batch's row buffers.
  std::vector<size_t> ends;
  std::vector<int> row0;
  for (size_t at = 0, row = 0; at < drafting.size();) {
    int rows = 0;
    size_t end = at;
    for (; end < drafting.size(); ++end) {
      const int r = block_rows(bp.seq[drafting[end]]);
      if (rows > 0 && (rows >= share || rows + r > most)) break;
      rows += r;
    }
    ends.push_back(end);
    row0.push_back(int(row));
    row += size_t(rows);
    at = end;
  }
  // Two groups and more with the side stream: a fork ahead of the first and a join behind the last (a group writes
  // only its own rows of the batch's buffers and what its own sequences hold: dspark_draft_group).  The round's
  // stream goes on to the rows' tokens, which are the drafts, once both are done.
  const SideStream* side = two && ends.size() >= 2 ? L.side : nullptr;
  if (side) {
    CK(cudaEventRecord(side->fork, L.st));
    CK(cudaStreamWaitEvent(side->st, side->fork, 0));
  }
  size_t at = 0;
  for (size_t k = 0; k < ends.size(); at = ends[k++]) {
    const cudaStream_t st = side && k % 2 == 1 ? side->st : L.st;
    if (ends[k] - at >= 2) {
      dspark_draft_group(bp, b, drafting.data() + at, int(ends[k] - at), fused, st, int(at), row0[k]);
    } else {  // a block of its own, as its plan runs it
      const Pass& q = bp.seq[drafting[at]];
      Pass own = q;
      own.v = rows_of(q.s);
      own.v.L.st = st;
      q.p->impl[0]->fn(own, q.p->nodes[0], q.p->block[0]);
    }
  }
  if (side) {
    CK(cudaEventRecord(side->join, side->st));
    CK(cudaStreamWaitEvent(L.st, side->join, 0));
  }
  bp.drafted = DraftGroups{int(drafting.size()), int(ends.size()), side ? int(ends.size() / 2) : 0};
}

// A sublayer's pending ShortConv lands in x ahead of a node that does not take it itself.
void rel_before(SharedRows& sr, const flyx_plan* p, size_t k) {
  if (!takes_pending(p->nodes[k], p->block[k])) flush_pending_post_conv(sr.all, true);
}

// Whether every draft node of a round's plan is DSpark's block.  Its drafts have their probability and margin in a
// round of several sequences as alone: the block's draft steps write them, in a group of the round's (rel_draft) and
// by the sequence's own node.  A group of run_batch's own (MTP's steps in lockstep, DFlash's blocks together) leaves
// its drafts without; no round with such a drafter shares on this stack (rel_round_target).
bool dspark_drafts(const flyx_plan* p) {
  for (size_t k = 0; k < target_start(p); ++k)
    if (p->nodes[k].kind == FLYX_NODE_DRAFT && !(p->block[k] && std::holds_alternative<DSparkBlock>(*p->block[k])))
      return false;
  return true;
}

// The sequences' accepts in one launch (accept_seqs), each sequence's parameters, ring entry and reply what its own
// node gives them (accept): a chain's by exact matching (rel_shares), by its own plan's width, with its drafts'
// probability and margin where its plan drafts (dspark_drafts).  False, and each sequence accepts by its own plan's
// node: a sequence with a gated delta net's state.
bool rel_accept(SharedRows& sr) {
  const BatchPass& bp = sr.bp;
  std::vector<AcceptSeq> seqs(bp.seq.size());
  for (size_t i = 0; i < bp.seq.size(); ++i) {
    const Pass& q = bp.seq[i];
    const flyx_seq* s = q.s;
    if (q.p->tree || q.p->adaptive() || q.relaxed)
      throw std::logic_error("rel_accept: a tree, an adaptive or a relaxed round among a shared round's");
    if (q.p->has_draft && !dspark_drafts(q.p))
      throw std::logic_error("rel_accept: a shared round's drafts of a drafter other than DSpark's block");
    if (!s->gdn.empty()) return false;
    const bool kept = q.p->has_draft;
    seqs[i] = {s->P, s->G, s->drafts, q.v.b.choice, s->ring_dev, s->reply, kept ? s->draft_prob : nullptr,
               kept ? s->draft_margin : nullptr, q.width()};
  }
  bp.own_launch();  // (each sequence's parameters, ring entry and reply)
  accept_seqs(seqs.data(), int(seqs.size()), bp.v.L.st);
  return true;
}

// The sequences' commits in one launch (shortconv_fold_seqs for the sequences that drafted: a plain round wrote its
// windows in the pass), each sequence's windows what its own node gives them (commit).  False, and each sequence
// commits by its own plan's node: recurrent state other than ShortConv layers laid out alike, in a sequence and
// from one to the next.
bool rel_commit(SharedRows& sr) {
  const BatchPass& bp = sr.bp;
  const flyx_seq* s0 = bp.seq[0].s;
  if (s0->sconv.empty()) return false;
  const ShortConvBuf& f = s0->sconv[0];
  for (const Pass& q : bp.seq) {
    const flyx_seq* s = q.s;
    if (!s->sconv_alike || !s->gdn.empty() || s->sconv.size() != s0->sconv.size() ||
        s->sconv[0].w_stride != f.w_stride || s->sconv[0].r_stride != f.r_stride ||
        s->sconv[0].channels != f.channels || s->sconv[0].conv != f.conv)
      return false;
  }
  bp.own_launch();  // (each sequence's windows)
  std::vector<FoldSeq> seqs;
  for (const Pass& q : bp.seq)
    if (q.p->width != 0) seqs.push_back({q.s->sconv_layers, q.s->P});
  shortconv_fold_seqs(seqs.data(), int(seqs.size()), int(s0->sconv.size()), f.w_stride, f.r_stride, kSlotLast,
                      kSlotAfterLast, kSlotLast, f.channels, f.conv, true, bp.v.L.st);
  return true;
}

// The AttnRes and loop nodes (RES_RESET, LOOP_PRELUDE, LOOP_NEXT, RES_MIX) on every row, and the sequences' accepts
// and commit (the plans' targets are the same nodes: rel_shares) in one launch each for all of them where the
// model's layers run fused (the option: these nodes have no fused override), a launch a sequence by each one's own
// node with the generic ones (fusion=0); the stack's blocks are run_batch's own (rel_attn_layer and moe_layer on
// SharedRows::all).
bool rel_node(SharedRows& sr, const flyx_node& n, const Block* b, bool) {
  if (n.kind == FLYX_NODE_ACCEPT) return sr.bp.seq[0].s->m->opt.fusion && rel_accept(sr);
  if (n.kind == FLYX_NODE_COMMIT) return sr.bp.seq[0].s->m->opt.fusion && rel_commit(sr);
  if (n.kind != FLYX_NODE_RES_RESET && n.kind != FLYX_NODE_LOOP_PRELUDE && n.kind != FLYX_NODE_LOOP_NEXT &&
      n.kind != FLYX_NODE_RES_MIX)
    return false;
  run_node(sr.all, n, b);
  return true;
}

// Whether a round plan's target is one a shared round of this stack runs: its embedding, relative attention and MoE
// blocks and its head on every row, the AttnRes bank's and the loop's nodes, a DSpark drafter's taps and context,
// each sequence's accept and commit, and no other.
bool rel_round_target(const flyx_plan* p) {
  for (size_t k = target_start(p); k < p->nodes.size(); ++k) {
    const flyx_node& n = p->nodes[k];
    const Block* b = p->block[k];
    switch (n.kind) {
      case FLYX_NODE_RUN:
        if (!b || !(std::holds_alternative<EmbedBlock>(*b) || std::holds_alternative<RelAttnBlock>(*b) ||
                    std::holds_alternative<MoeBlock>(*b) || (std::holds_alternative<HeadBlock>(*b) && !n.arg0)))
          return false;
        break;
      case FLYX_NODE_TAP:
      case FLYX_NODE_CONTEXT:
        if (!b || !std::holds_alternative<DSparkBlock>(*b)) return false;
        break;
      case FLYX_NODE_RES_RESET:
      case FLYX_NODE_LOOP_PRELUDE:
      case FLYX_NODE_LOOP_NEXT:
      case FLYX_NODE_RES_MIX:
      case FLYX_NODE_ACCEPT:
      case FLYX_NODE_COMMIT:
        break;
      default:
        return false;
    }
  }
  return true;
}

// Whether these sequences' round on this stack runs as one: the model has the round's tables (alloc_batch: each
// attention block's visit a ShortConv state of its own), as many rows as the lead sequence's buffers hold at most
// (BatchRounds::seq_rows: FLYX_MAX_ROWS, or a wide round's where the sessions are laid out for those) and
// FLYX_MAX_ROWS of a sequence, the plans' targets the same nodes and those a shared round runs (rel_round_target),
// each sequence's a chain of a fixed width under the plain acceptance rule, whose attention reads its K/V on the
// device and exactly this round (no cache in tiers, in pageable memory or behind a QSA cache, no pool shared with
// the prefill buffers, no row past the switch to a low-bit copy).
bool rel_shares(flyx_plan* const* plans, flyx_seq* const* seqs, const flyx_gen_params* const* gens, int n) {
  if (!seqs[0]->m->batch->seq_dev) return false;
  int rows = 0;
  for (int i = 0; i < n; ++i) {
    const flyx_plan* p = plans[i];
    const flyx_seq* s = seqs[i];
    if (!gens[i] || p->phase != FLYX_PHASE_ROUND || p->tree || p->adaptive() || relaxed(gens[i])) return false;
    if (i == 0 ? !rel_round_target(p) : !same_target(plans[0], p)) return false;
    if (s->strata_phase(p->width + 1) != kStrataNone || !s->page_layers.empty() || s->uses_shared_prefill())
      return false;
    for (const KvBuf& kb : s->kv)
      if (kb.vk || kb.pageable || kb.qsa_host()) return false;
    if (p->width + 1 > FLYX_MAX_ROWS) return false;
    rows += p->width + 1;
  }
  return rows <= seqs[0]->m->batch->seq_rows;
}

}  // namespace

const SharedStack kRelStack = {rel_shares, rel_before, rel_node, rel_drafts, rel_draft, rel_context};

}  // namespace flyx::cuda
