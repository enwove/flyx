// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A round of several sequences: each sequence drafts on its own buffers (or in lockstep for MTP and EAGLE-4, grouped
// for DFlash2); the target's stateless layers (embeddings, per-layer inputs, MLPs, GPU-resident/mapped MoE, head, and
// the projections of GDN and attention) and the norms and projections of MTP's, DFlash2's and EAGLE-4's contexts run
// on all the rows, the weights read once; what reads a sequence's own state (the gated delta nets' convolution and
// recurrence, rotary and the K/V append, attention, choosing and accepting tokens, the commit, the rest of a
// drafter's context) runs on its slice of the rows, from and into its own state.
// The 1..16-row kernels give a row the same bits whatever the other rows are, so every sequence gets what a round of
// its own gives it (Gate 4).  When fused, each sequence's GDN mixer, attention, MTP attention, and DFlash2 grouped
// convolutions stage directly into their slice of the shared presplit buffer before one batched output GEMM (same bits
// as the generic path, Gate 2).  A model's stack of a shared round (SharedStack, regions/layers.h) takes its own
// nodes on every row: regions/batch_rel.cpp, regions/batch_hc.cpp.  A round of more than FLYX_MAX_ROWS rows in all
// (up to the model's batch_rows, each sequence's own FLYX_MAX_ROWS at most; no stack takes one) runs the rows' nodes
// on the generic regions, as a wide round's are run: there the GEMMs give each row its 1..16-row bits
// (Launch::round_rows), so every sequence still gets what a round of its own gives it.
// Of what reads a sequence's own state, a fused gated delta net's round and a fused attention's rotary, K/V append
// and attention are one launch of each kernel for all the round's sequences (gdn_round_seqs, attn_prep_seqs,
// attention_seqs: the sequences in a table the kernel takes by value, each one's bytes those of a launch of its own)
// where one launch takes them: a gated delta net of dims gdn_round takes, each sequence's rows the ones it takes of
// one sequence (gdn_rounds_fit; a Mamba-2 block's and a gated delta product's fused rounds stay a launch a sequence:
// gdn_round_seqs' kernels are the delta rule's at one update a row), and sequences whose caches lie whole on the
// device, of one format and on the same kernels, each on the warps and blocks of its own launch (attention_seqs_takes:
// a GPU's table may give a launch of FP8 caches' rows its own).  Elsewhere, and on the generic regions, they are a
// launch a sequence.  The sequences that draft EAGLE-4 chains in lockstep are one launch of each kernel too for what a
// draft step reads and writes of their own state, and so are the round's sequences for what EAGLE-4's context does of
// theirs, where attention_seqs_takes says one launch takes their drafter caches (eagle4_draft_step,
// eagle4_context_rows).
#include "backends/cuda/regions/layers.h"
#include "backends/cuda/runtime/paged/bind_weights.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"

namespace flyx::cuda {

void abreast(const BatchPass& bp, size_t n, bool beside, const std::function<void(size_t, cudaStream_t)>& each) {
  BatchRounds& B = *bp.seq[0].s->m->batch;
  const cudaStream_t st = bp.v.L.st;
  if (!beside || n < 2 || !(B.stack && B.stack->abreast)) {
    for (size_t j = 0; j < n; ++j) each(j, st);
    return;
  }
  // The model's first round of so many sequences makes their streams: a round launched kernel by kernel, as every
  // round is before its graph is captured (BatchRounds::kGraphWarmHits).
  while (B.seq_sides.size() + 1 < n) {
    SideStream side;
    try {
      create_side(&side);
    } catch (...) {
      destroy_side(side);
      throw;
    }
    B.seq_sides.push_back(side);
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

bool gdn_rounds_fit(const BatchPass& bp, const GdnBlock& g) {
  for (const Pass& ps : bp.seq) {
    const GdnBuf& sb = ps.s->gdn[size_t(g.state)];
    if (!gdn_round_fits(g.gd, ps.rows, sb.S, sb.s_stride, bp.v.L, g.w_out.q8_inputs())) return false;
  }
  return true;
}

void gdn_seq(const BatchPass& bp, size_t i, const GdnBlock& g, bool round, const Launch& L, bool fused_recur) {
  const RowView& v = bp.v;
  const Pass& ps = bp.seq[i];
  flyx_seq* s = ps.s;
  GdnBuf& sb = s->gdn[size_t(g.state)];
  const GdnDims gd = g.gd;
  const int C = gd.C(), vd = g.v_width();
  const size_t first = size_t(bp.first[i]);
  const float* proj = v.b.proj + first * v.ld_proj;
  const cudaStream_t st = L.st;
  const bool direct = ps.p->width == 0;  // plain decoding writes the next window and state in the pass
  const int next = direct ? kSlotNext : -1;
  const GdnBufs bf = g.round_bufs(sb.replay);
  if (round) {
    GdnBufs replay = bf;
    replay.d.sigmoid_output = gd.sigmoid_output;
    replay.d.gate_first = gd.gate_first;
    replay.d.norm_per_head = gd.norm_per_head;
    gdn_round(proj, v.ld_proj, g.conv_w, sb.win, sb.w_stride, sb.S, sb.s_stride, next, g.A_log, g.dt_bias, g.gated.w,
              g.gated.eps, replay, s->P, ps.rows, nullptr, L, g.w_out.q8_inputs(), bp.rows, bp.first[i],
              g.lora.out_rank > 0 ? v.b.act + first * vd : nullptr);
    return;
  }
  if (fused_recur && gd.ssm &&
      ssm_round_recur(proj, v.ld_proj, g.conv_w, sb.win, sb.w_stride, sb.S, sb.s_stride, next, g.A_log, g.dt_bias, bf,
                      s->P, v.b.gdn_o + first * vd, ps.rows, L))
    return;
  const float* b = proj + C + vd;
  const float* a = b + gd.updates * gd.nv;  // b: a row's u nv betas' inputs
  gdn_conv(proj, v.ld_proj, g.conv_w, sb.win, sb.w_stride, kSlotCur, next, kSkipIfStopped, bf, kSlotCur, s->P, ps.rows,
           st);
  gdn_prep(bf, kSlotCur, b, a, v.ld_proj, g.A_log, g.dt_bias, s->P, ps.rows, st, opts(L).tuning);
  gdn_recur(sb.S, sb.s_stride, kSlotCur, next, bf, kSlotCur, s->P, v.b.gdn_o + first * vd, ps.rows, nullptr,
            direct ? kSkipIfStopped : kSkipNever, st);
}

void own_node(const Pass& ps, size_t k, cudaStream_t st) {
  Pass own = ps;
  own.v = rows_of(ps.s);
  own.v.L.st = st;
  ps.p->impl[k]->fn(own, ps.p->nodes[k], ps.p->block[k]);
}

namespace {

// Each sequence's rows' tokens (its anchor and its drafts), which each sequence launches itself ahead of the
// embedding of every row.
void row_tokens(const BatchPass& bp) {
  const RowView& v = bp.v;
  for (size_t i = 0; i < bp.seq.size(); ++i) {
    const Pass& ps = bp.seq[i];
    build_rows(ps.s->P, ps.s->drafts, -1, v.b.tokens + bp.first[i], ps.rows, v.L.st);
  }
}

// A gated delta net's round of every sequence's rows in one launch (gdn_round_seqs: each sequence's state, window
// and rows of the out projection's staged input what gdn_round gives it for its rows alone), for a layer whose
// sequences' rounds gdn_round takes (gdn_rounds_fit).  false: nothing launched (a Mamba-2 block, a gated delta
// product).
bool gdn_round_rows(const BatchPass& bp, const GdnBlock& g) {
  const RowView& v = bp.v;
  std::vector<GdnSeq> seqs;
  seqs.reserve(bp.seq.size());
  for (size_t i = 0; i < bp.seq.size(); ++i) {
    const Pass& ps = bp.seq[i];
    const GdnBuf& sb = ps.s->gdn[size_t(g.state)];
    GdnBufs replay = g.round_bufs(sb.replay);
    replay.d.sigmoid_output = g.gd.sigmoid_output;
    replay.d.gate_first = g.gd.gate_first;
    replay.d.norm_per_head = g.gd.norm_per_head;
    // (plain decoding writes the next window and state in the pass, as gdn_seq)
    seqs.push_back(GdnSeq{ps.s->P, sb.win, sb.S, replay, bp.first[i], ps.rows, ps.p->width == 0 ? kSlotNext : -1});
  }
  const GdnBuf& lead = bp.seq[0].s->gdn[size_t(g.state)];  // (its strides are the layer's: every sequence's)
  return gdn_round_seqs(seqs.data(), int(seqs.size()), v.b.proj, v.ld_proj, g.conv_w, lead.w_stride, lead.s_stride,
                        g.A_log, g.dt_bias, g.gated.w, g.gated.eps, nullptr, v.L, g.w_out.q8_inputs(), bp.rows,
                        g.lora.out_rank > 0 ? v.b.act : nullptr);
}

void gdn_rows(const BatchPass& bp, const GdnBlock& g, bool fused) {
  const bool fused_mixer = fused;  // adapters beside the generic producers, the mixer gdn_round's (gdn_layer)
  if (g.lora) fused = false;
  const RowView& v = bp.v;
  const GdnDims gd = g.gd;
  const int H = g.hidden, R = bp.rows, C = gd.C(), vd = g.v_width();
  const int ldu = bp.seq[0].s->m->need.lora;
  if (g.lora.in_rank > 0) {  // the producer's float32 rows (beside a fused one's staged ones) for the adapters (gdn_layer)
    norm_project_adapted(v, R, g.norm, g.w_in, g.n_in(), H, fused_mixer, g.lora, ldu);
    const int out[4] = {C, vd, gd.nv, gd.nv};
    lora_in_end(v, g.lora, 4, out, v.b.h, H, H, R, ldu, v.L);
  } else {
    norm_and_project(v, R, g.norm, g.w_in, g.n_in(), H, fused_mixer);
  }
  if (fused_mixer && gdn_rounds_fit(bp, g)) {
    if (!gdn_round_rows(bp, g))  // (one launch for the round's sequences, else each sequence's own)
      for (size_t i = 0; i < bp.seq.size(); ++i) gdn_seq(bp, i, g, true, v.L);
    if (g.lora.out_rank > 0) lora_begin(v, g.lora.down_out(), g.lora.out_rank, v.b.act, vd, vd, R, ldu, v.L);
    gemm_presplit(g.w_out, H, vd, v.b.x, H, R, true, lora_base_launch(v.L, g.lora.out_rank, R));
    if (g.lora.out_rank > 0) lora_out_end(v, g.lora, 4, v.b.act, vd, vd, H, R, ldu, v.L);
    return;
  }
  // each sequence's convolution and recurrence, as in a round of its own
  for (size_t i = 0; i < bp.seq.size(); ++i) gdn_seq(bp, i, g, false, v.L, fused_mixer);
  gdn_out_project(v, g, R, fused);
  if (g.lora.out_rank > 0) lora_out(v, g.lora, 4, v.b.act, vd, vd, H, R, ldu, v.L);
}

// Rotary, the K/V append and attention of every sequence's rows in one launch of each kernel (attn_prep_seqs,
// attention_seqs: q, the cache's entries and the output rows of each sequence what attn_round_seq gives it), where
// one launch takes the round's sequences (attention_seqs_takes) and no sequence's pass has M-RoPE positions of its
// own.  false: nothing launched.  split, split_q8: where attn_rows has the output rows go; beside staged ones, the
// float32 rows an adapter on o reads (attn_round_seq's also).
bool attn_round_rows(const BatchPass& bp, const AttnBlock& a, bool split, bool split_q8) {
  const RowView& v = bp.v;
  const int nh = a.nh, hd = a.hd, w = nh * hd;
  std::vector<AttnSeq> seqs;
  seqs.reserve(bp.seq.size());
  for (size_t i = 0; i < bp.seq.size(); ++i) {
    const Pass& ps = bp.seq[i];
    if (ps.pos_3d) return false;
    seqs.push_back(AttnSeq{ps.s->kv[size_t(a.kv)].ref(), ps.s->P, bp.first[i], ps.rows});
  }
  const int n = int(seqs.size());
  if (!attention_seqs_takes(seqs.data(), n, nh, a.nkv, hd, a.window, v.L)) return false;
  // (a block reading another's K/V preps q alone, as attn_round_prep: no K/V heads)
  attn_prep_seqs(seqs.data(), n, v.b.proj, v.ld_proj, 0, a.q_width(), a.v_off(), a.q_norm.w, a.k_norm.w,
                 a.q_norm.offset, a.q_norm.eps, a.theta, a.rot, nh, a.kv_shared ? 0 : a.nkv, hd, v.b.qbuf, v.L.st,
                 a.mrope(), a.qkv_b, a.v_eps, a.rope);
  attention_seqs(seqs.data(), n, v.b.qbuf, nh, a.nkv, hd, a.scale, a.gate ? v.b.proj + w : nullptr, v.ld_proj,
                 split ? nullptr : v.b.act, w, v.b.part, round_splits(hd, a.nkv), v.L, a.window, a.sinks, split_q8, 0,
                 split && a.lora.out_rank > 0 ? v.b.act : nullptr);
  return true;
}

void attn_rows(const BatchPass& bp, const AttnBlock& a, bool fused, ResState* res, const Block* next_block,
               bool next_fused, bool next_streamed) {
  const RowView& v = bp.v;
  const int H = a.hidden, R = bp.rows, nh = a.nh, hd = a.hd, w = nh * hd;
  const flyx_bmodel* m = bp.seq[0].s->m;
  const int ldu = m->need.lora;
  if (fused && res && res->normed == &a && !a.lora && !a.body_only)
    gemm_presplit(a.w_in, a.n_in(), H, v.b.proj, v.ld_proj, R, false, v.L);
  else
    attn_in_project(v, a, R, ldu, fused);
  if (res) {
    res->normed = nullptr;
    res->x_staged = false;
    res->x_staged_moe_q8 = false;
  }
  bool any_reads_copy = false;
  for (const Pass& ps : bp.seq)
    if (ps.reads_copy(ps.s->kv[size_t(a.kv)])) {
      any_reads_copy = true;
      break;
    }
  const bool split_q8 = fused && !any_reads_copy && a.w_out.q8_inputs() && hd % 32 == 0 &&
                        can_stage_lin(a.w_out, w, R, v.L);
  const bool split =
      (fused && !a.w_out.q8_inputs() && (!a.lora || (!any_reads_copy && can_stage_lin(a.w_out, w, R, v.L)))) ||
      split_q8;
  const bool once = fused && attn_round_rows(bp, a, split, split_q8);
  for (size_t i = 0; !once && i < bp.seq.size(); ++i) {  // rotary, the K/V append and attention: each sequence's own
    const Pass& ps = bp.seq[i];
    const float* proj = v.b.proj + size_t(bp.first[i]) * v.ld_proj;
    float* q = v.b.qbuf + size_t(bp.first[i]) * w;
    float* out = split ? nullptr : v.b.act + size_t(bp.first[i]) * w;
    float* also = split && a.lora.out_rank > 0 ? v.b.act + size_t(bp.first[i]) * w : nullptr;
    Scratch sc;
    Launch seq_L = v.L;
    if (split) {
      sc = slice_scratch(*v.L.scratch, bp.first[i], w, split_q8);
      seq_L.scratch = &sc;
    }
    attn_round_seq(ps, a, proj, v.ld_proj, q, out, v.b.part, seq_L, split_q8, also);
  }
  if (fused && res && v.L.scratch && a.post_norm.w && !a.lora && !a.body_only && next_block && next_fused &&
      !next_streamed && !(v.L.round_rows && R > FLYX_MAX_ROWS)) {
    const MlpBlock* nf = std::get_if<MlpBlock>(next_block);
    if (!nf) {
      const auto* nm = std::get_if<MoeBlock>(next_block);
      if (nm && !nm->body_only && !nm->post_conv && !nm->res_query && nm->loop_rank == 0 && !nm->lora && nm->mlp >= 0 &&
          (!paged::has_paged_weights(m) || paged::is_paged_block_dense_resident(m, nm->mlp))) {
        const auto& sm = block<MlpBlock>(m, nm->mlp);
        if (sm.hidden % 64 == 0 && sm.inter % 64 == 0) nf = &sm;
      }
    }
    if (nf && !nf->body_only && !nf->lora && !nf->paged_cpu_mlp && nf->hidden == H && nf->norm.w &&
        !(nf->w_gu.q8_inputs() && !sandwich_q8_takes(H, 0, 0))) {
      const bool next_q8 = nf->w_gu.q8_inputs();
      const bool next_hi = nf->w_gu.q != nullptr && !nf->w_gu.packed() && !nf->w_gu.round.f32 && !nf->w_gu.round.b16;
      if (split) gemm_presplit(a.w_out, H, w, v.b.h, H, R, false, v.L, a.o_b);
      else gemm(v.b.act, w, a.w_out, H, w, v.b.h, H, R, false, v.L, a.o_b);
      norm_add_rmsnorm_split(v.b.x, H, v.b.h, H, a.post_norm.w, a.post_norm.offset, a.post_norm.eps, nullptr,
                             nf->norm.w, nf->norm.offset, nf->norm.eps, R, H, v.L, next_q8, nullptr, next_hi);
      res->x_staged = true;
      res->x_staged_q8 = next_q8;
      res->x_staged_moe_q8 = false;
      return;
    }
  }
  attn_out_project(v, a, R, ldu, split);
}

// The head's logits of every row.
void head_logits_rows(const BatchPass& bp, const HeadBlock& h) {
  const RowView& v = bp.v;
  flyx_bmodel* m = bp.seq[0].s->m;
  head_logits(h, v, 0, bp.rows, false, m->opt.fusion);
  if (h.softcap > 0.f || h.logit_scale != 1.f)
    softcap_rows(v.logits, h.vocab, h.vocab, bp.rows, h.softcap, v.L.st, h.logit_scale);
}

// Each sequence's penalties and choice among its rows of those logits, which each sequence launches itself: side by
// side where the model keeps a stream a sequence (abreast).
void choose_tokens(const BatchPass& bp, const HeadBlock& h) {
  const RowView& v = bp.v;
  const int V = h.vocab;
  abreast(bp, bp.seq.size(), true, [&](size_t i, cudaStream_t on) {
    const Pass& ps = bp.seq[i];
    flyx_seq* s = ps.s;
    float* lg = v.logits + size_t(bp.first[i]) * V;
    if (ps.pen) penalize_rows(lg, V, V, ps.rows, s->G, s->reply, s->drafts, on);
    choose_rows(lg, V, V, ps.rows, s->P, 1, s->G, s->mask, s->cz, s->ci, s->argv, s->argi,
                v.b.choice + bp.first[i], on);
    if (ps.want_logprobs) logprobs_rows(lg, V, V, ps.rows, v.b.choice + bp.first[i], 0, s->lp_row_dev, on, s->G);
  });
}

// Lockstep batched MTP drafting across all sequences drafting on the same MtpBlock: reads MTP's 5 projection
// matrices once per draft step across active sequences instead of once per sequence per step, while keeping each
// sequence's attention and 1-row draft head pick identical bit for bit to solo mtp_draft().
void mtp_draft_rows(const BatchPass& bp, const MtpBlock& b, const std::vector<size_t>& members, bool fused) {
  const RowView& v = bp.v;
  const flyx_bmodel* m = bp.seq[members[0]].s->m;
  const auto& E = block<EmbedBlock>(m, b.embed);
  const auto& head = block<HeadBlock>(m, b.head);
  const int K = std::min(ops::kMtpCands, head.vocab);  // the head's best a draft step chooses from
  const auto& a = block<AttnBlock>(m, b.attn);
  const auto& f = block<MlpBlock>(m, b.mlp);
  const int H = a.hidden, q_w = a.nh * a.hd;
  cudaStream_t st = v.L.st;
  const Launch& L = v.L;

  int max_w = 0;
  bool any_kv_kq = false;
  for (size_t idx : members) {
    const Pass& ps = bp.seq[idx];
    build_rows(ps.s->P, nullptr, 0, ps.s->drafter.step.mtok, 1, st);  // mtok[0] = anchor
    max_w = std::max(max_w, ps.p->nodes[0].arg0);
    if (ps.s->kv[size_t(a.kv)].kq) any_kv_kq = true;
  }

  std::vector<size_t> active;
  active.reserve(members.size());
  for (int i = 0; i < max_w; ++i) {
    active.clear();
    for (size_t idx : members)
      if (i < bp.seq[idx].p->nodes[0].arg0) active.push_back(idx);
    const int A = static_cast<int>(active.size());
    for (int j = 0; j < A; ++j) {
      flyx_seq* s = bp.seq[active[size_t(j)]].s;
      auto& sd = s->drafter.step;
      float* hj = v.b.h + size_t(j) * H;
      if (E.blk.data) embed_blocks(sd.mtok + i, E.blk, H, hj, 1, st);
      mtp_gather(s->P, kPosPosition, false, i == 0 ? nullptr : sd.mg, s->ring, nullptr, 0, sd.mtok + i, E.table, hj,
                 b.norm_emb.w, b.norm_hidden.w, b.norm_emb.offset, b.norm_emb.eps, H, 1,
                 v.b.mcat + size_t(j) * 2 * H, st);
    }
    gemm(v.b.mcat, 2 * H, b.fc, H, 2 * H, v.b.mx, H, A, false, L);
    norm_project(v.b.mx, v.b.h, v.b.proj, v.ld_proj, A, a.norm, a.w_in, a.n_in(), H, L, fused);
    const bool split_o_q8 = fused && !any_kv_kq && a.w_out.q8_inputs() && a.hd % 32 == 0 &&
                            can_stage_lin(a.w_out, q_w, A, L);
    const bool split_o = (fused && !a.w_out.q8_inputs() && q_w % 64 == 0) || split_o_q8;
    for (int j = 0; j < A; ++j) {
      flyx_seq* s = bp.seq[active[size_t(j)]].s;
      const KvBuf& kv = s->kv[size_t(a.kv)];
      const float* proj_j = v.b.proj + size_t(j) * v.ld_proj;
      float* q_j = v.b.qbuf + size_t(j) * q_w;
      float* act_j = split_o ? nullptr : v.b.act + size_t(j) * q_w;
      Scratch sc;
      Launch seq_L = L;
      if (split_o) {
        sc = slice_scratch(*L.scratch, j, q_w, split_o_q8);
        seq_L.scratch = &sc;
      }
      mtp_draft_attention(s, a, kv, i - 1, proj_j, v.ld_proj, q_j, act_j, v.b.part, seq_L, split_o_q8);
    }
    if (split_o) gemm_presplit(a.w_out, H, q_w, v.b.mx, H, A, true, L);
    else gemm(v.b.act, q_w, a.w_out, H, q_w, v.b.mx, H, A, true, L);
    mlp_body(v.b.mx, f, A, v.b.h, v.b.proj, v.ld_proj, v.b.act, v.ld_act, L, fused);
    rmsnorm(v.b.mx, H, b.norm.w, b.norm.offset, b.norm.eps, v.b.h, H, A, H, st);
    if (A >= 2) {
      // Read the 1-bit or full draft head once across all A active sequences while keeping rough scores bit-identical
      // to 1-row solo mtp_draft() (exact_1row = true).
      draft_head_pick(head, v.b.h, A, K, v.b.mcand, v.b.mval, pick_scratch(bp.seq[active[0]].s, v.logits), L, true);
      for (int j = 0; j < A; ++j) {
        const Pass& ps = bp.seq[active[size_t(j)]];
        flyx_seq* s = ps.s;
        auto& sd = s->drafter.step;
        if (i + 1 < ps.p->nodes[0].arg0)
          CK(cudaMemcpyAsync(sd.mg, v.b.h + size_t(j) * H, size_t(H) * sizeof(float), cudaMemcpyDeviceToDevice, st));
        // each sequence's own sampling and position
        mtp_choose(s->P, s->G, s->reply.count, v.b.mcand + size_t(j) * K, v.b.mval + size_t(j) * K, K, head.vocab, i,
                   sd.mtok, st);
        mtp_oracle(s->P, s->oracle, i, sd.mtok, st);
      }
    } else {
      const Pass& ps = bp.seq[active[0]];
      flyx_seq* s = ps.s;
      auto& sd = s->drafter.step;
      if (i + 1 < ps.p->nodes[0].arg0)
        CK(cudaMemcpyAsync(sd.mg, v.b.h, size_t(H) * sizeof(float), cudaMemcpyDeviceToDevice, st));
      draft_head_pick(head, v.b.h, 1, K, sd.mcand, sd.mval, s, L);
      mtp_choose(s->P, s->G, s->reply.count, sd.mcand, sd.mval, K, head.vocab, i, sd.mtok, st);
      mtp_oracle(s->P, s->oracle, i, sd.mtok, st);
    }
  }
  for (size_t idx : members) {
    const Pass& ps = bp.seq[idx];
    copy_ints(ps.s->drafter.step.mtok + 1, ps.s->drafts, ps.p->nodes[0].arg0, st);
  }
}

// Batched DFlash2 drafting across sequences sharing a DFlashBlock: runs up to FLYX_MAX_ROWS / block sequences at once
// so all 5 DFlash2 layers' projection weights, the draft head (for nr >= 2), and the selector hidden projection are
// read once per group instead of once per sequence, while keeping per-sequence grouped_conv, attention, and
// selector_walk bit-identical to solo draft_block().
void draft_block_rows(const BatchPass& bp, const DFlashBlock& b, const std::vector<size_t>& members, bool fused) {
  const RowView& v = bp.v;
  const flyx_bmodel* m = bp.seq[members[0]].s->m;
  const BatchDFlash& df = m->batch->dflash;
  const auto& E = block<EmbedBlock>(m, b.embed);
  const auto& head = block<HeadBlock>(m, b.head);
  const int B = b.block, H = b.hidden, nh = b.nh, nkv = b.nkv, hd = b.hd, I = b.inter;
  const int Tp = b.conv_taps, G = H / b.conv_group, TG = Tp * G, nqkv = (nh + 2 * nkv) * hd;
  const size_t max_group = static_cast<size_t>(FLYX_MAX_ROWS / B);
  cudaStream_t st = v.L.st;
  const Launch& L = v.L;

  for (size_t off = 0; off < members.size();) {
    const size_t n = std::min(max_group, members.size() - off);
    if (n < 2) {
      own_node(bp.seq[members[off]], 0, st);
      ++off;
      continue;
    }
    const int R = static_cast<int>(n) * B;
    // Precompute which sequences share the batched draft head + selector hidden projection (nr >= 2: tensor-core rough
    // head, bit-identical across 2..FLYX_MAX_ROWS rows; nr == 1 uses the 1-row float32 table kernel and stays solo) so
    // the final layer's fused grouped_conv_add_rmsnorm can write and stage directly into their destination rows.
    size_t batched[FLYX_MAX_ROWS];
    int batch_off[FLYX_MAX_ROWS];
    int batch_idx[FLYX_MAX_ROWS];
    size_t n_batched = 0;
    int total_nr = 0;
    for (size_t g = 0; g < n; ++g) {
      batch_idx[g] = -1;
      const Pass& ps = bp.seq[members[off + g]];
      const int nr = std::min(ps.p->nodes[0].arg0, B - 1);
      if (nr >= 2 && total_nr + nr <= FLYX_MAX_ROWS) {
        batch_idx[g] = static_cast<int>(n_batched);
        batched[n_batched] = g;
        batch_off[n_batched] = total_nr;
        ++n_batched;
        total_nr += nr;
      }
    }
    const bool sel_presplit = fused && b.layers() > 0 && n_batched >= 2 && can_stage_lin(b.sel_hid, H, total_nr, L);
    for (size_t g = 0; g < n; ++g) {
      flyx_seq* s = bp.seq[members[off + g]].s;
      build_rows(s->P, nullptr, b.mask_token, df.dtok + g * B, B, st);
    }
    embed_block_rows(E, df.dtok, df.dh, df.dx, H, R, st, b.embed_raw);
    bool final_norm_done = false;
    for (int j = 0; j < b.layers(); ++j) {
      const auto& l = block<DFlashLayer>(m, b.first_layer + j);
      const bool norm_ready = fused && j > 0;
      auto hi_only = [](const Lin& w) { return w.q != nullptr && !w.packed() && !w.round.f32 && !w.round.b16; };
      if (fused && can_stage_lin(l.attn_proj, H, R, L)) {
        if (!norm_ready)
          rmsnorm_split(df.dx, H, l.norm.w, l.norm.offset, l.norm.eps, R, H, L, l.attn_proj.q8_inputs(), df.dh,
                        hi_only(l.attn_proj));
        gemm_presplit(l.attn_proj, 2 * TG, H, df.ddelta, 2 * TG, R, false, L);
      } else {
        if (!norm_ready) rmsnorm(df.dx, H, l.norm.w, l.norm.offset, l.norm.eps, df.dh, H, R, H, st);
        gemm(df.dh, H, l.attn_proj, 2 * TG, H, df.ddelta, 2 * TG, R, false, L);
      }
      if (fused && can_stage_lin(l.w_qkv, H, R, L)) {
        const bool q8 = l.w_qkv.q8_inputs();
        const bool qkv_hi = hi_only(l.w_qkv);
        for (size_t g = 0; g < n; ++g) {
          Scratch sc = slice_scratch(*L.scratch, int(g * B), H, q8);
          Launch seq_L = L;
          seq_L.scratch = &sc;
          grouped_conv_split(df.dh + g * B * H, H, df.ddelta + g * B * 2 * TG, 2 * TG, l.attn_base, H, Tp,
                             b.conv_group, B, seq_L, q8, qkv_hi);
        }
        gemm_presplit(l.w_qkv, nqkv, H, df.dproj, df.ld_dproj, R, false, L);
      } else {
        for (size_t g = 0; g < n; ++g)
          grouped_conv(df.dh + g * B * H, H, df.ddelta + g * B * 2 * TG, 2 * TG, l.attn_base, H, Tp, b.conv_group,
                       df.dhc + g * B * H, H, B, false, st);
        gemm(df.dhc, H, l.w_qkv, nqkv, H, df.dproj, df.ld_dproj, R, false, L);
      }
      const bool split_o_q8 = fused && l.w_o.q8_inputs() && hd % 32 == 0 && can_stage_lin(l.w_o, nh * hd, R, L);
      const bool split_o = (fused && !l.w_o.q8_inputs() && (nh * hd) % 64 == 0) || split_o_q8;
      for (size_t g = 0; g < n; ++g) {
        flyx_seq* s = bp.seq[members[off + g]].s;
        const KvBuf& kv = s->kv[size_t(b.kv)];
        const KvRef kvr = kv.draft_ref(j);
        float* q_g = df.dq + g * B * nh * hd;
        attn_prep(df.dproj + g * B * df.ld_dproj, df.ld_dproj, 0, nh * hd, (nh + nkv) * hd, l.q_norm.w, l.k_norm.w,
                  l.q_norm.offset, l.q_norm.eps, b.theta, hd, nh, nkv, hd, B, s->P, kPosPosition, false, q_g, kvr, st);
        Scratch sc;
        Launch seq_L = L;
        if (split_o) {
          sc = slice_scratch(*L.scratch, int(g * B), nh * hd, split_o_q8);
          seq_L.scratch = &sc;
        }
        attention(q_g, kvr, nh, nkv, hd, B, b.causal, b.causal ? 0 : B, 1.f / std::sqrt(float(hd)), s->P, nullptr, 0,
                  split_o ? nullptr : df.dact + g * B * df.ld_dact, df.ld_dact, v.b.part, kRoundSplits, seq_L, 0,
                  b.window, nullptr, nullptr, FlashForms{}, split_o_q8);
      }
      if (split_o) gemm_presplit(l.w_o, H, nh * hd, df.dtmp, H, R, false, L);
      else gemm(df.dact, df.ld_dact, l.w_o, H, nh * hd, df.dtmp, H, R, false, L);
      if (fused) {
        const bool stage_mlp_proj = can_stage_lin(l.mlp_proj, H, R, L);
        const bool q8 = l.mlp_proj.q8_inputs();
        const bool mp_hi = hi_only(l.mlp_proj);
        for (size_t g = 0; g < n; ++g) {
          Scratch sc;
          Launch seq_L = L;
          if (stage_mlp_proj) {
            sc = slice_scratch(*L.scratch, int(g * B), H, q8);
            seq_L.scratch = &sc;
          }
          grouped_conv_add_rmsnorm(df.dtmp + g * B * H, H, df.ddelta + g * B * 2 * TG + TG, 2 * TG,
                                   l.attn_base + size_t(Tp) * H, H, Tp, b.conv_group, df.dx + g * B * H, H, B,
                                   l.post_norm.w, l.post_norm.offset, l.post_norm.eps, 0, B, df.dh + g * B * H, H,
                                   seq_L, stage_mlp_proj, q8, mp_hi);
        }
        if (stage_mlp_proj) gemm_presplit(l.mlp_proj, 2 * TG, H, df.ddelta, 2 * TG, R, false, L);
        else gemm(df.dh, H, l.mlp_proj, 2 * TG, H, df.ddelta, 2 * TG, R, false, L);
      } else {
        for (size_t g = 0; g < n; ++g)
          grouped_conv(df.dtmp + g * B * H, H, df.ddelta + g * B * 2 * TG + TG, 2 * TG, l.attn_base + size_t(Tp) * H, H,
                       Tp, b.conv_group, df.dx + g * B * H, H, B, true, st);
        rmsnorm(df.dx, H, l.post_norm.w, l.post_norm.offset, l.post_norm.eps, df.dh, H, R, H, st);
        gemm(df.dh, H, l.mlp_proj, 2 * TG, H, df.ddelta, 2 * TG, R, false, L);
      }
      const bool gu_staged = fused && can_stage_lin(l.w_gu, H, R, L);
      if (gu_staged) {
        const bool q8 = l.w_gu.q8_inputs();
        const bool gu_hi = hi_only(l.w_gu);
        for (size_t g = 0; g < n; ++g) {
          Scratch sc = slice_scratch(*L.scratch, int(g * B), H, q8);
          Launch seq_L = L;
          seq_L.scratch = &sc;
          grouped_conv_split(df.dh + g * B * H, H, df.ddelta + g * B * 2 * TG, 2 * TG, l.mlp_base, H, Tp, b.conv_group,
                             B, seq_L, q8, gu_hi);
        }
      } else {
        for (size_t g = 0; g < n; ++g)
          grouped_conv(df.dh + g * B * H, H, df.ddelta + g * B * 2 * TG, 2 * TG, l.mlp_base, H, Tp, b.conv_group,
                       df.dhc + g * B * H, H, B, false, st);
      }
      if (fused) {  // (mlp_glu_down: the GLU in the gate|up GEMM's epilogue where it takes the rows)
        mlp_glu_down(gu_staged ? nullptr : df.dhc, H, l.w_gu, l.w_down, H, I, df.dproj, df.ld_dproj, df.dtmp, H, R,
                     false, FLYX_MOE_SWIGLU, false, L);
      } else {
        gemm(df.dhc, H, l.w_gu, 2 * I, H, df.dproj, df.ld_dproj, R, false, L);
        swiglu(df.dproj, df.ld_dproj, I, df.dact, df.ld_dact, R, st);
        gemm(df.dact, df.ld_dact, l.w_down, H, I, df.dtmp, H, R, false, L);
      }
      if (fused && j + 1 < b.layers()) {
        const auto& nl = block<DFlashLayer>(m, b.first_layer + j + 1);
        const bool stage_next = can_stage_lin(nl.attn_proj, H, R, L);
        const bool q8 = nl.attn_proj.q8_inputs();
        const bool next_hi = hi_only(nl.attn_proj);
        for (size_t g = 0; g < n; ++g) {
          Scratch sc;
          Launch seq_L = L;
          if (stage_next) {
            sc = slice_scratch(*L.scratch, int(g * B), H, q8);
            seq_L.scratch = &sc;
          }
          grouped_conv_add_rmsnorm(df.dtmp + g * B * H, H, df.ddelta + g * B * 2 * TG + TG, 2 * TG,
                                   l.mlp_base + size_t(Tp) * H, H, Tp, b.conv_group, df.dx + g * B * H, H, B, nl.norm.w,
                                   nl.norm.offset, nl.norm.eps, 0, B, df.dh + g * B * H, H, seq_L, stage_next, q8,
                                   next_hi);
        }
      } else if (fused) {
        final_norm_done = true;
        const bool sel_q8 = sel_presplit && b.sel_hid.q8_inputs();
        const bool sel_hi = sel_presplit && hi_only(b.sel_hid);
        for (size_t g = 0; g < n; ++g) {
          const Pass& ps = bp.seq[members[off + g]];
          const int nr = std::min(ps.p->nodes[0].arg0, B - 1);
          const int bi = n_batched >= 2 ? batch_idx[g] : -1;
          float* norm_dst = bi >= 0 ? df.dh + size_t(batch_off[bi]) * H : ps.s->drafter.block.dflash.dh;
          const bool stage_sel = bi >= 0 && sel_presplit;
          Scratch sc;
          Launch seq_L = L;
          if (stage_sel) {
            sc = slice_scratch(*L.scratch, batch_off[bi], H, sel_q8);
            seq_L.scratch = &sc;
          }
          grouped_conv_add_rmsnorm(df.dtmp + g * B * H, H, df.ddelta + g * B * 2 * TG + TG, 2 * TG,
                                   l.mlp_base + size_t(Tp) * H, H, Tp, b.conv_group, df.dx + g * B * H, H, B, b.norm.w,
                                   b.norm.offset, b.norm.eps, 1, nr, norm_dst, H, seq_L, stage_sel, sel_q8, sel_hi);
        }
      } else {
        for (size_t g = 0; g < n; ++g)
          grouped_conv(df.dtmp + g * B * H, H, df.ddelta + g * B * 2 * TG + TG, 2 * TG, l.mlp_base + size_t(Tp) * H, H,
                       Tp, b.conv_group, df.dx + g * B * H, H, B, true, st);
      }
    }
    if (n_batched >= 2) {
      if (!final_norm_done) {
        for (size_t bi = 0; bi < n_batched; ++bi) {
          const size_t g = batched[bi];
          const Pass& ps = bp.seq[members[off + g]];
          const int nr = std::min(ps.p->nodes[0].arg0, B - 1);
          rmsnorm(df.dx + (g * B + 1) * H, H, b.norm.w, b.norm.offset, b.norm.eps, df.dh + size_t(batch_off[bi]) * H, H,
                  nr, H, st);
        }
      }
      if (sel_presplit) gemm_presplit(b.sel_hid, b.sel_rank, H, df.hid, b.sel_rank, total_nr, false, L);
      draft_head_pick(head, df.dh, total_nr, b.sel_topk, df.cand, df.unary,
                      pick_scratch(bp.seq[members[off]].s, v.logits), L);
      if (!sel_presplit) gemm(df.dh, H, b.sel_hid, b.sel_rank, H, df.hid, b.sel_rank, total_nr, false, L);
      for (size_t bi = 0; bi < n_batched; ++bi) {
        const size_t g = batched[bi];
        const Pass& ps = bp.seq[members[off + g]];
        flyx_seq* s = ps.s;
        const int width = ps.p->nodes[0].arg0;
        const size_t row0 = static_cast<size_t>(batch_off[bi]);
        selector_walk(s->P, df.cand + row0 * b.sel_topk, df.unary + row0 * b.sel_topk, b.sel_topk,
                      df.hid + row0 * b.sel_rank, b.sel_rank, b.sel_pred, b.sel_succ, width, s->oracle, s->drafts, st,
                      b.softcap, b.softcap_mode, s->G);
      }
    }
    for (size_t g = 0; g < n; ++g) {
      if (n_batched >= 2 && batch_idx[g] >= 0) continue;
      const Pass& ps = bp.seq[members[off + g]];
      flyx_seq* s = ps.s;
      const int width = ps.p->nodes[0].arg0;
      const int nr = std::min(width, B - 1);
      float* own_dh = s->drafter.block.dflash.dh;
      if (!final_norm_done)
        rmsnorm(df.dx + (g * B + 1) * H, H, b.norm.w, b.norm.offset, b.norm.eps, own_dh, H, nr, H, st);
      draft_head_pick(head, own_dh, nr, b.sel_topk, s->cand, s->unary, s, L);
      gemm(own_dh, H, b.sel_hid, b.sel_rank, H, s->hid, b.sel_rank, nr, false, L);
      selector_walk(s->P, s->cand, s->unary, b.sel_topk, s->hid, b.sel_rank, b.sel_pred, b.sel_succ, width, s->oracle,
                    s->drafts, st, b.softcap, b.softcap_mode, s->G);
    }
    off += n;
  }
}

// The sequences that draft a chain on the same Eagle4Block, in lockstep: at draft step i the step's rows are the
// sequences whose chains reach it (eagle4_draft_step), so the layer's projections, its MLP and the candidate head's
// two factors are read once a step instead of once a sequence a step, and what the step reads and writes of the
// sequences' own state is one launch of each kernel for them where one launch takes their attention
// (attention_seqs_takes), a launch a sequence elsewhere: either way what a sequence's chain launches there
// (eagle4_draft), its drafts' probabilities and margins too, and a sequence's chain leaves its state where the chain
// of its own round leaves it.  A chain's first token and, after its last step, its output and drafts are its own
// launches.
void eagle4_draft_rows(const BatchPass& bp, const Eagle4Block& b, std::vector<size_t> members, bool fused) {
  const RowView& v = bp.v;
  const int H = b.hidden;
  cudaStream_t st = v.L.st;
  const auto width = [&](size_t idx) { return bp.seq[idx].p->nodes[0].arg0; };
  // The widest chain first: a step's sequences are then the first n, each on the row it has had from the first step.
  std::stable_sort(members.begin(), members.end(), [&](size_t x, size_t y) { return width(x) > width(y); });
  std::vector<flyx_seq*> seqs;
  for (size_t idx : members) {
    flyx_seq* s = bp.seq[idx].s;
    build_rows(s->P, nullptr, 0, s->drafter.step.mtok, 1, st);  // mtok[0] = anchor
    seqs.push_back(s);
  }
  float* g = v.b.mhn;  // the steps' normed outputs, a row a sequence: free until the context after the rows
  int n = int(seqs.size());
  for (int i = 0; i < width(members[0]); ++i) {
    while (width(members[size_t(n - 1)]) <= i) --n;
    eagle4_draft_step(b, seqs.data(), n, i, v, g, fused);
    for (int j = n - 1; j >= 0 && width(members[size_t(j)]) == i + 1; --j) {
      // its chain's last step: the step's output and its drafts where its chain leaves them
      flyx_seq* s = seqs[size_t(j)];
      auto& sd = s->drafter.step;
      CK(cudaMemcpyAsync(sd.mg, g + size_t(j) * H, size_t(H) * sizeof(float), cudaMemcpyDeviceToDevice, st));
      copy_ints(sd.mtok + 1, s->drafts, i + 1, st);
    }
  }
}

// Batched MTP context update: shares b.fc and a.w_in across all bp.rows rows (same bits as solo mtp_context()).
void mtp_context_rows(const BatchPass& bp, const MtpBlock& b, bool fused) {
  const RowView& v = bp.v;
  const flyx_bmodel* m = bp.seq[0].s->m;
  const auto& E = block<EmbedBlock>(m, b.embed);
  const auto& head = block<HeadBlock>(m, b.head);
  const auto& a = block<AttnBlock>(m, b.attn);
  const int H = a.hidden, R = bp.rows, nh = a.nh, nkv = a.nkv, hd = a.hd;
  cudaStream_t st = v.L.st;
  const Launch& L = v.L;
  head_norm(head, v, 0, R, v.b.mhn);
  if (E.blk.data) embed_blocks(v.b.tokens, E.blk, H, v.b.h, R, st);
  for (const Pass& ps : bp.seq) {
    const RowView& rv = ps.v;
    mtp_gather(ps.s->P, kPosStart, true, nullptr, ps.s->ring, rv.b.mhn, H, rv.b.tokens, E.table, rv.b.h, b.norm_emb.w,
               b.norm_hidden.w, b.norm_emb.offset, b.norm_emb.eps, H, ps.rows, rv.b.mcat, st);
    hring_put(ps.s->P, kPosStart, true, rv.b.mhn, H, ps.rows, ps.s->ring, H, st);
  }
  gemm(v.b.mcat, 2 * H, b.fc, H, 2 * H, v.b.mx, H, R, false, L);
  norm_project(v.b.mx, v.b.h, v.b.proj, v.ld_proj, R, a.norm, a.w_in, a.n_in(), H, L, fused);
  for (const Pass& ps : bp.seq) {
    const RowView& rv = ps.v;
    const KvBuf& kv = ps.s->kv[size_t(a.kv)];
    attn_prep(rv.b.proj, rv.ld_proj, 0, a.q_width(), a.q_width() + nkv * hd, a.q_norm.w, a.k_norm.w, a.q_norm.offset,
              a.q_norm.eps, a.theta, a.rot, nh, nkv, hd, ps.rows, ps.s->P, kPosStart, true, rv.b.qbuf, kv.ref(), st,
              -1, nullptr, 0, a.mrope());
  }
}

// Batched DFlash2 context update: shares b.fc and b.ctx across all bp.rows rows (same bits as solo draft_context()).
// A sequence that keeps its taps (flyx_seq::KeptTaps) comes with none kept (launch_batch: settle_kept), and has the
// step's rows up to its position after.
void draft_context_rows(const BatchPass& bp, const DFlashBlock& b, bool fused) {
  const RowView& v = bp.v;
  const int H = b.hidden, R = bp.rows, F = b.n_taps * b.target_hidden;
  cudaStream_t st = v.L.st;
  const Launch& L = v.L;
  gemm(v.b.feats + b.feats_offset, v.ld_feats, b.fc, H, F, v.b.cx, H, R, false, L);
  norm_project(v.b.cx, v.b.h, v.b.ckv, v.ld_ckv, R, b.hidden_norm, b.ctx, b.ctx_width(), H, L, fused);
  for (const Pass& ps : bp.seq) {
    const KvBuf& kv = ps.s->kv[size_t(b.kv)];
    draft_ctx_kv(ps.v.b.ckv, ps.v.ld_ckv, b.k_norms.w, b.k_norms.eps, b.theta, b.layers(), b.nkv, b.hd, ps.rows,
                 ps.s->P, kPosStart, true, kv.k16(), kv.v16(), kv.layer_stride, st, kv.ring);
    if (ps.s->kept_taps.taps) kept_context_end(ps.s->P, 0, st);
  }
}

// EAGLE-4's context of a round's rows: the taps' norms, fc over them and the q|k|v projection run once on all
// bp.rows rows (a row the bits eagle4_context gives it), and so does each kernel on the sequences' own state: their
// rows gathered from their rings' last hidden rows, put into their rings and, where one launch takes the sequences'
// caches (attention_seqs_takes; a launch a sequence elsewhere), rotated into their K/V.  Each sequence's ring and K/V
// entries are the ones eagle4_context writes them.
void eagle4_context_rows(const BatchPass& bp, const Eagle4Block& b) {
  const RowView& v = bp.v;
  const auto& E = block<EmbedBlock>(bp.seq[0].s->m, b.embed);
  const AttnBlock& a = b.attn;
  const int H = b.hidden, Ht = b.target_hidden, R = bp.rows, nh = a.nh, nkv = a.nkv, hd = a.hd, n_in = a.n_in();
  const int n = int(bp.seq.size()), v_off = a.q_width() + nkv * hd;
  cudaStream_t st = v.L.st;
  const Launch& L = v.L;
  float* taps = v.b.feats + b.feats_offset;
  for (int t = 0; t < b.n_taps; ++t)  // each tap normed in place: nothing reads the taps after the round's context
    rmsnorm(taps + size_t(t) * Ht, v.ld_feats, b.fc_norm[t].w, b.fc_norm[t].offset, b.fc_norm[t].eps,
            taps + size_t(t) * Ht, v.ld_feats, R, Ht, st);
  gemm(taps, v.ld_feats, b.fc, H, b.n_taps * Ht, v.b.mhn, H, R, false, L);
  if (E.blk.data) embed_blocks(v.b.tokens, E.blk, H, v.b.h, R, st);
  std::vector<GatherSeq> rows;
  std::vector<HringSeq> rings;
  std::vector<AttnSeq> caches;
  for (size_t i = 0; i < bp.seq.size(); ++i) {
    const Pass& ps = bp.seq[i];
    rows.push_back(GatherSeq{ps.s->P, ps.s->ring, v.b.tokens + bp.first[i], bp.first[i], ps.rows});
    rings.push_back(HringSeq{ps.s->P, ps.s->ring, bp.first[i], ps.rows});
    caches.push_back(AttnSeq{ps.s->kv[size_t(a.kv)].ref(), ps.s->P, bp.first[i], ps.rows});
  }
  mtp_gather_seqs(rows.data(), n, kPosStart, true, nullptr, v.b.mhn, H, E.table, v.b.h, b.in_norm.w, b.hidden_norm.w,
                  b.in_norm.offset, b.in_norm.eps, H, v.b.mcat, st);
  hring_put_seqs(rings.data(), n, kPosStart, true, v.b.mhn, H, H, st);
  // q|k|v into act at eagle4_context's stride (n_in): a sequence's rows start at its first row's.  q is scratch.
  gemm(v.b.mcat, 2 * H, a.w_in, n_in, 2 * H, v.b.act, n_in, R, false, L);
  if (attention_seqs_takes(caches.data(), n, nh, nkv, hd, b.window, L)) {
    attn_prep_seqs(caches.data(), n, v.b.act, n_in, 0, a.q_width(), v_off, nullptr, nullptr, 0.f, 0.f, a.theta, a.rot,
                   nh, nkv, hd, v.b.qbuf, st, a.mrope(), nullptr, 0.f, nullptr, kPosStart, true, -1);
    return;
  }
  // Caches one launch does not take: each sequence's rows into its K/V by a launch of its own, eagle4_context's.
  for (size_t i = 0; i < bp.seq.size(); ++i) {
    const Pass& ps = bp.seq[i];
    attn_prep(v.b.act + size_t(bp.first[i]) * n_in, n_in, 0, a.q_width(), v_off, nullptr, nullptr, 0.f, 0.f, a.theta,
              a.rot, nh, nkv, hd, ps.rows, ps.s->P, kPosStart, true, ps.v.b.qbuf, ps.s->kv[size_t(a.kv)].ref(), st, -1,
              nullptr, 0, a.mrope());
  }
}

}  // namespace

bool batch_takes(const flyx_plan* p) {
  for (size_t k = target_start(p); k < p->nodes.size(); ++k) {
    const flyx_node& n = p->nodes[k];
    if (n.kind == FLYX_NODE_TAP) {
      if (n.arg1 == FLYX_TAP_HC_MEAN) return false;
      continue;
    }
    if (n.kind == FLYX_NODE_CONTEXT || n.kind == FLYX_NODE_ACCEPT || n.kind == FLYX_NODE_COMMIT) continue;
    if (n.kind != FLYX_NODE_RUN) return false;  // RES_RESET, RES_MIX, LOOP_PRELUDE, LOOP_NEXT, etc.
    const Block* b = p->block[k];
    if (const auto* a = std::get_if<AttnBlock>(b)) {
      if (a->body_only || a->index_state >= 0) return false;
    } else if (const auto* g = std::get_if<GdnBlock>(b)) {
      if (g->body_only) return false;
    } else if (const auto* f = std::get_if<MlpBlock>(b)) {
      if (f->body_only) return false;
    } else if (const auto* e = std::get_if<MoeBlock>(b)) {
      // Stateless GPU-resident or GPU-mapped MoE blocks are bit-identical across R = 1..FLYX_MAX_ROWS rows (Gate 4).
      // Reject per-sequence state (HC body, ShortConv, AttnRes, loop control) and CPU/hybrid/pageable cold paths.
      if (e->body_only || e->post_conv || e->sconv >= 0 || e->res_query || e->loop_rank > 0 ||
          e->paged_any_cpu_compute || e->paged_any_pageable_cold)
        return false;
      if (!e->paged_groups.empty() && !e->paged_all_resident && p->m) {
        if (const auto* cpu = p->m->cpu_dispatch()) {
          const ColdWorkPlan plan = cpu->plan_work(ColdWorkItem{CpuWorkKind::cold_expert, e, 1, false});
          if (!plan.supported || plan.run_cpu_path || plan.hand_to_hybrid) return false;
        }
      }
    } else if (!std::holds_alternative<EmbedBlock>(*b) && !std::holds_alternative<PerLayerInputBlock>(*b) &&
               !std::holds_alternative<HeadBlock>(*b)) {
      return false;
    }
  }
  return true;
}

bool bank_node(const flyx_node& n) {
  return n.kind == FLYX_NODE_RES_RESET || n.kind == FLYX_NODE_LOOP_PRELUDE || n.kind == FLYX_NODE_LOOP_NEXT ||
         n.kind == FLYX_NODE_RES_MIX;
}

bool rows_node(const flyx_node& n) { return n.kind == FLYX_NODE_RUN || n.kind == FLYX_NODE_TAP || bank_node(n); }

DraftGroups run_batch(const BatchPass& bp, BatchPart part) {
  // The round's parts (BatchPart): what is launched on the sequences' own state ahead of the rows, the rows' pass,
  // what is launched on it after the rows; a whole round runs the three as its nodes come.
  const bool before = part & kBatchBefore, rows = part & kBatchRows, after = part & kBatchAfter;
  // Drafting: batch sequences drafting on the same MtpBlock or Eagle4Block (lockstep) or DFlashBlock (grouped up to
  // FLYX_MAX_ROWS) so drafter weights are shared across sessions; other drafters and given-draft nodes run per
  // sequence.
  const MtpBlock* mtp_blk = nullptr;
  const DFlashBlock* dflash_blk = nullptr;
  const Eagle4Block* eagle4_blk = nullptr;
  std::vector<size_t> mtp_members, dflash_members, eagle4_members;
  std::vector<bool> has_conf(bp.seq.size(), true);
  const BatchDFlash& df = bp.seq[0].s->m->batch->dflash;
  SharedRows shared(bp);  // every row at once, and the model's stack of a shared round
  const size_t drafting = before ? bp.seq.size() : 0;  // (the sequences draft ahead of the rows)
  for (size_t idx = 0; idx < drafting; ++idx) {
    const Pass& ps = bp.seq[idx];
    const size_t ts = target_start(ps.p);
    if (ts == 1 && ps.p->nodes[0].kind == FLYX_NODE_DRAFT && ps.p->nodes[0].arg0 > 0) {
      if (shared.drafts(idx)) continue;  // (the stack's drafter: its sequences are drafted for together below)
      if (const auto* t = std::get_if<MtpBlock>(ps.p->block[0]);
          t && !t->has_hc && std::holds_alternative<MlpBlock>(ps.s->m->blocks[size_t(t->mlp)]) &&
          (!mtp_blk || mtp_blk == t)) {
        mtp_blk = t;
        mtp_members.push_back(idx);
        continue;
      }
      // A grouped chain must use the same block size it uses alone: attention both ways sees later rows.
      if (const auto* d = std::get_if<DFlashBlock>(ps.p->block[0]);
          d && d->groups() && df.dx && ps.p->nodes[0].arg0 < d->block && (!dflash_blk || dflash_blk == d)) {
        dflash_blk = d;
        dflash_members.push_back(idx);
        continue;
      }
      if (const auto* e = std::get_if<Eagle4Block>(ps.p->block[0]); e && (!eagle4_blk || eagle4_blk == e)) {
        eagle4_blk = e;
        eagle4_members.push_back(idx);
        continue;
      }
    }
    for (size_t k = 0; k < ts; ++k) own_node(ps, k, bp.v.L.st);
  }
  if (mtp_members.size() >= 2) {
    const bool fused = !generic_impl(bp.seq[mtp_members[0]].p->impl[0]);
    mtp_draft_rows(bp, *mtp_blk, mtp_members, fused);
    for (size_t idx : mtp_members) has_conf[idx] = false;
  } else if (mtp_members.size() == 1) {
    own_node(bp.seq[mtp_members[0]], 0, bp.v.L.st);
  }
  if (dflash_members.size() >= 2) {
    const bool fused = !generic_impl(bp.seq[dflash_members[0]].p->impl[0]);
    draft_block_rows(bp, *dflash_blk, dflash_members, fused);
    for (size_t idx : dflash_members) has_conf[idx] = false;
  } else if (dflash_members.size() == 1) {
    own_node(bp.seq[dflash_members[0]], 0, bp.v.L.st);
  }
  if (eagle4_members.size() >= 2) {  // (their probabilities and margins are their chains': draft_conf stays set)
    const bool fused = !generic_impl(bp.seq[eagle4_members[0]].p->impl[0]);
    eagle4_draft_rows(bp, *eagle4_blk, eagle4_members, fused);
  } else if (eagle4_members.size() == 1) {
    own_node(bp.seq[eagle4_members[0]], 0, bp.v.L.st);
  }
  shared.draft();
  // The target's nodes: the first sequence's plan names them (launch_batch checked the others run the same).
  const flyx_plan* p0 = bp.seq[0].p;
  const flyx_bmodel* bm = bp.seq[0].s->m;
  const size_t t0 = target_start(p0);
  // More than FLYX_MAX_ROWS rows in all: the rows' nodes on the generic regions, as a wide round's are (lower), whose
  // GEMMs give every row its 1..16-row bits (Launch::round_rows); the fused producers stage FLYX_MAX_ROWS rows.
  const bool wide = bp.rows > FLYX_MAX_ROWS;
  const auto fused_node = [&](size_t k) { return !wide && !generic_impl(p0->impl[k]); };
  ResState res_state{};
  for (size_t k = t0; k < p0->nodes.size(); ++k) {
    const flyx_node& n = p0->nodes[k];
    const Block* b = p0->block[k];
    const bool fused = fused_node(k);
    // The rows' pass runs the rows' nodes (rows_node), the other nodes come after it.  The embedding's and the
    // head's are each sequence's own launches around the rows': its rows' tokens before, its choice after.
    if (const auto* e = n.kind == FLYX_NODE_RUN ? std::get_if<EmbedBlock>(b) : nullptr) {
      if (before) row_tokens(bp);
      if (rows) {
        shared.before(k);
        embed_block_rows(*e, bp.v.b.tokens, bp.v.b.h, bp.v.b.x, e->hidden, bp.rows, bp.v.L.st);
      }
      continue;
    }
    if (const auto* h = n.kind == FLYX_NODE_RUN && !n.arg0 ? std::get_if<HeadBlock>(b) : nullptr) {
      if (rows) {
        shared.before(k);
        head_logits_rows(bp, *h);
      }
      if (after) choose_tokens(bp, *h);
      continue;
    }
    if (!(rows_node(n) ? rows : after)) continue;
    shared.before(k);
    if (shared.node(k)) continue;  // (the stack's own node, on every row)
    const bool next_is_run =
        k + 1 < p0->nodes.size() && p0->nodes[k + 1].kind == FLYX_NODE_RUN && p0->block[k + 1] != nullptr;
    const bool next_streamed =
        next_is_run && paged::has_paged_weights(bm) && !paged::is_paged_block_dense_resident(bm, p0->nodes[k + 1].block);
    const Block* next_blk = next_is_run ? p0->block[k + 1] : nullptr;
    const bool next_fused = next_is_run && fused_node(k + 1);
    const AttnBlock* next_fused_attn =
        (next_is_run && !next_streamed && next_fused && std::holds_alternative<AttnBlock>(*next_blk))
            ? &std::get<AttnBlock>(*next_blk)
            : nullptr;
    if (n.kind == FLYX_NODE_RUN) {
      if (const auto* a = std::get_if<AttnBlock>(b)) {
        attn_rows(bp, *a, fused, &res_state, next_blk, next_fused, next_streamed);
        continue;
      }
      if (const auto* f = std::get_if<MlpBlock>(b)) {
        Pass all = bp.seq[0];  // row by row: every row at once
        all.rows = bp.rows;
        all.v = bp.v;
        all.res = &res_state;
        all.next_block = next_blk;
        all.next_fused = next_fused;
        all.next_fused_attn = next_fused_attn;
        mlp_layer(all, *f, fused);
        continue;
      }
      if (const auto* me = std::get_if<MoeBlock>(b)) {
        Pass all = bp.seq[0];  // stateless GPU-resident/mapped experts: every row at once
        all.rows = bp.rows;
        all.v = bp.v;
        all.res = &res_state;
        all.next_block = next_blk;
        all.next_fused = next_fused;
        all.next_fused_attn = next_fused_attn;
        all.direct_expert_epoch = bp.direct_expert_epoch;
        moe_layer(all, *me, fused);
        continue;
      }
      res_state.x_staged = false;
      res_state.x_staged_moe_q8 = false;
      res_state.normed = nullptr;
      if (const auto* q = std::get_if<PerLayerInputBlock>(b)) {
        Pass all = bp.seq[0];  // row by row: every row at once
        all.rows = bp.rows;
        all.v = bp.v;
        per_layer_input_layer(all, *q);
      } else if (const auto* g = std::get_if<GdnBlock>(b)) {
        gdn_rows(bp, *g, fused);
      }
      continue;
    }
    res_state.x_staged = false;
    res_state.x_staged_moe_q8 = false;
    res_state.normed = nullptr;
    if (n.kind == FLYX_NODE_TAP) {  // row by row too
      int head_idx = -1, feats_off = 0;
      if (const auto* df = std::get_if<DFlashBlock>(b)) {
        head_idx = df->head;
        feats_off = df->feats_offset;
      } else if (const auto* e = std::get_if<Eagle4Block>(b)) {
        feats_off = e->feats_offset;  // residual rows only
      } else {
        const auto& ds = std::get<DSparkBlock>(*b);
        head_idx = ds.head;
        feats_off = ds.feats_offset;
      }
      const flyx_bmodel* m = bp.seq[0].s->m;
      if (n.arg1 == FLYX_TAP_HC_MEAN) {
        tap_copy(bp.v.b.hc_wide, m->hidden, bp.v.b.feats + feats_off, bp.v.ld_feats, n.arg0, bp.rows, bp.v.L.st,
                 m->need.hc_streams);
      } else if (n.arg1 == FLYX_TAP_NORMED) {
        const auto& hb = block<HeadBlock>(m, head_idx);
        if (hb.norm.w) {
          rmsnorm(bp.v.b.x, m->hidden, hb.norm.w, hb.norm.offset, hb.norm.eps, bp.v.b.h, m->hidden, bp.rows, m->hidden,
                  bp.v.L.st);
          tap_copy(bp.v.b.h, m->hidden, bp.v.b.feats + feats_off, bp.v.ld_feats, n.arg0, bp.rows, bp.v.L.st);
        } else {
          tap_copy(bp.v.b.x, m->hidden, bp.v.b.feats + feats_off, bp.v.ld_feats, n.arg0, bp.rows, bp.v.L.st);
        }
      } else {
        tap_copy(bp.v.b.x, m->hidden, bp.v.b.feats + feats_off, bp.v.ld_feats, n.arg0, bp.rows, bp.v.L.st);
      }
      continue;
    }
    if (shared.context(n, b, k - t0)) continue;  // (the stack's drafter's, for the round's sequences)
    // Share MTP's (but an MTP layer's on hyper-connection streams: its stack's, above), DFlash2's and EAGLE-4's
    // context GEMMs across all batch rows; the other drafters' contexts (Gemma 4's assistant's) run a sequence at a
    // time below.
    if (n.kind == FLYX_NODE_CONTEXT) {
      if (const auto* t = std::get_if<MtpBlock>(b); t && !t->has_hc) {
        mtp_context_rows(bp, *t, fused);
        continue;
      }
      if (const auto* d = std::get_if<DFlashBlock>(b)) {
        draft_context_rows(bp, *d, fused);
        continue;
      }
      if (const auto* e = std::get_if<Eagle4Block>(b)) {
        eagle4_context_rows(bp, *e);
        continue;
      }
    }
    // Accept, commit: each sequence's own, by its own plan's node (accept takes its width).
    for (size_t i = 0; i < bp.seq.size(); ++i) {
      Pass ps = bp.seq[i];
      ps.draft_conf = has_conf[i];
      const size_t j = target_start(ps.p) + (k - t0);
      run_node(ps, ps.p->nodes[j], ps.p->block[j]);
    }
  }
  return shared.drafted;
}

const SharedStack* shared_stack(const flyx_bmodel* m) {
  for (const SharedStack* stack : {&kRelStack, &kHcStack})
    if (stack->model(m)) return stack;
  return nullptr;
}

bool needs_stack(const flyx_bmodel* m) {
  return m->need.hc_streams > 0 || m->need.max_bank > 0 || m->need.index_proj > 0 || m->need.index_group > 0 ||
         m->need.ple_embed > 0 || m->drafters.has(DrafterKind::kDSpark);
}

// On run_batch's own blocks, where the option asks for wide rounds (wide=1), the rows a wide round's head scores at
// once (flyx_bmodel::head_once_rows): the rows lie in the lead sequence's row buffers, which hold a wide round's, each
// sequence chooses among its rows of the lead's logits, which hold as many, and past FLYX_MAX_ROWS rows the rows'
// nodes run as a wide round's (run_batch).  FLYX_MAX_ROWS under wide=auto, whose rule (settle_rows) is of a
// sequence's own lookup rounds: the rounds of several sequences keep their fused nodes there.  A stack's rounds hold
// FLYX_MAX_ROWS (its tables of a round, its fused nodes' staged rows), and so does a model with what only a stack
// runs, whose rounds run one after the other.
int batch_row_limit(const flyx_bmodel* m, const SharedStack* stack) {
  return stack || needs_stack(m) || m->opt.wide != 2 ? FLYX_MAX_ROWS : m->head_once_rows;
}

// Whether the model's paged weights are on the device under the live decode plan, for a round of several sequences:
// every block's object and every expert group, whether a member's plan runs the block or not.  shared_round_rows asks
// first, at each launch, under launch_batch's shared hold of the model's residency lock; the plan operations place
// the weights and bind them under that lock held exclusive (enter_pass_plan's outer handler, without the lock,
// may move weights' pinned copies to pageable memory and binds nothing).  The terms, each with what it stands for:
//   decode_plan, first: the other terms read what a bind wrote (paged::bind_paged_weights), and that is the decode
//     plan's only while it is the live plan of a model whose weights are paged objects (paged::has_paged_weights).
//     A prompt pass's plan and the load's bind their own, and a cleared plan and a reserved one bind nothing.
//   experts_on_device: experts staged from pageable memory or computed on the CPU are for a sequence's own round
//     on its own stream (launch_batch asks the bind's two flags for them ahead of shares_round).  moe_layer stages
//     a pageable layer's experts into the model's one stage on whichever stream runs it
//     (paged::stage_pageable_decode_experts: no test of the stream), and the CPU's workers take a layer's cold
//     experts on a sequence's own stream alone, woken by that sequence's launch (hybrid_round, submit_round):
//     launch_batch wakes none for a round it runs as one.  A layer with a group off the device reads that group
//     where the bind leaves it (paged::bind_paged_weights), which need not be where the plan names it: a host
//     copy in pinned memory in place, one in pageable memory through the stage.
//   placed: every block's weights in an object the plan has on the device (the embedding's, the head's, a layer's
//     dense weights, a drafter's parts).  An object the plan does not place is bound to an address no round under
//     the plan is to read (bind_paged_weights); one the plan keeps in host memory the device reads is refused with
//     it, as an expert group there is.  The term does not ask for one part of a DFlash2 drafter, its selector
//     codebooks, an object that no block maps to (PagedWeightsState::block_to_dense): a round reads them where the
//     bind leaves them.
static bool round_weights_on_device(const flyx_bmodel* m) {
  const bool decode_plan =
      m->paged && m->paged->has_plan() && m->paged->plan_phase() == 1u && paged::has_paged_weights(m);
  if (!decode_plan) return false;
  const auto placed = [m](size_t i) { return paged::is_paged_block_dense_resident(m, int(i)); };
  const auto experts_on_device = [](const Block& b) {
    const auto* f = std::get_if<MoeBlock>(&b);
    const bool paged_experts = f && (f->described_experts || !f->paged_groups.empty());
    return !paged_experts || (!f->paged_groups.empty() && f->paged_all_resident);
  };
  for (size_t i = 0; i < m->blocks.size(); ++i)
    if (!placed(i) || !experts_on_device(m->blocks[i])) return false;
  return true;
}

// The plan terms of a round several sequences run as one (shares_round), for every model: each sequence's request,
// a round's plan with a chain of a fixed width under the plain acceptance rule and FLYX_MAX_ROWS rows at most (a
// sequence's choice, its accept and its own state's kernels take a round's rows, not a wide round's), the others'
// targets the first one's nodes, the model's batch_rows rows in all at most.
static bool plans_share(flyx_plan* const* plans, const flyx_gen_params* const* gens, int n) {
  int rows = 0;
  for (int i = 0; i < n; ++i) {
    const flyx_plan* p = plans[i];
    if (!gens[i] || p->phase != FLYX_PHASE_ROUND || p->tree || p->adaptive() || relaxed(gens[i])) return false;
    if (p->width + 1 > FLYX_MAX_ROWS || (i > 0 && !same_target(plans[0], p))) return false;
    rows += p->width + 1;
  }
  return rows <= plans[0]->m->batch_rows;
}

// Whether these sequences' rounds, whose plans share (plans_share), are ones a shared round of the stack takes
// (shares_round): the model's weights on the device, the first plan's target the stack's, each sequence's attention
// and ShortConv windows on the device.
static bool shared_round_rows(flyx_plan* const* plans, flyx_seq* const* seqs, int n,
                              bool (*target)(const flyx_plan* p)) {
  const flyx_bmodel* m = seqs[0]->m;
  if (!round_weights_on_device(m) || !target(plans[0])) return false;
  for (int i = 0; i < n; ++i) {
    const flyx_seq* s = seqs[i];
    if (s->strata_phase(plans[i]->width + 1) != kStrataNone || !s->page_layers.empty()) return false;
    // Its K/V planes, Strata draft and ShortConv windows on the device.  The two host-read flags are a sequence's
    // own operations' to write, not a plan operation's: this launch's sync of the members wrote them last, under
    // its shared hold of the lock, before it asks (launch_batch, paged::sync_paged_kv_pointers).  A plane or draft
    // in host memory is one whose writers fence their writes (KvRef::host_writes): a round of several sequences
    // takes none, nor a window there.
    for (const KvBuf& kb : s->kv)
      if (kb.vk || kb.pageable || kb.qsa_host() || kb.paged_kv_host_read || kb.paged_draft_host_read) return false;
    for (const ShortConvBuf& sc : s->sconv)
      if (sc.paged && sc.paged_obj_id >= 0 && m->paged->is_host_read_object(sc.paged_obj_id)) return false;
  }
  return true;
}

bool shares_round(flyx_plan* const* plans, flyx_seq* const* seqs, const flyx_gen_params* const* gens, int n) {
  if (!plans_share(plans, gens, n)) return false;
  const flyx_bmodel* m = seqs[0]->m;
  const SharedStack* stack = m->batch->stack;
  if (!stack) return !needs_stack(m) && batch_takes(plans[0]);
  return shared_round_rows(plans, seqs, n, stack->target);
}

bool rows_apart(const flyx_plan* p, const SharedStack& stack) {
  bool head = false, own = false;
  for (size_t k = target_start(p); k < p->nodes.size(); ++k) {
    const flyx_node& n = p->nodes[k];
    if (!rows_node(n)) {
      own = true;
      continue;
    }
    if (head || own) return false;  // (a node of the rows after the head, or after one of a sequence's own)
    const Block* b = p->block[k];
    if (n.kind != FLYX_NODE_RUN || !b) continue;
    if (std::holds_alternative<HeadBlock>(*b)) head = true;
    else if (!std::holds_alternative<EmbedBlock>(*b) && (generic_impl(p->impl[k]) || !stack.takes(n, b)))
      return false;
  }
  return head;
}

SharedRows::SharedRows(const BatchPass& round)
    : bp(round), stack(round.seq[0].s->m->batch->stack), all(round.seq[0]) {
  all.rows = bp.rows;
  all.v = bp.v;
  all.direct_expert_epoch = bp.direct_expert_epoch;
  all.strata = kStrataNone;
  all.batch = &bp;
  res.x_cur = bp.v.b.x;
  if (stack) all.res = &res;
}

bool SharedRows::node(size_t k) {
  if (!stack) return false;
  const flyx_node& n = all.p->nodes[k];
  const Block* b = all.p->block[k];
  if (!stack->takes(n, b)) return stack->own && stack->own(*this, k);
  all.p->impl[k]->fn(all, n, b);
  return true;
}

}  // namespace flyx::cuda
