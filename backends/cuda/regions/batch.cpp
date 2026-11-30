// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A round of several sequences: each sequence drafts on its own buffers; the target's layers run on
// all the rows, the weights read once; what reads a sequence's own state (the gated delta nets' convolution and
// recurrence, rotary and the K/V append, attention, choosing and accepting tokens, the commit, the drafters'
// contexts) runs on its slice of the rows, from and into its own state.  The 1..16-row kernels give a row the same
// bits whatever the other rows are, so every sequence gets what a round of its own gives it.  When fused, each
// sequence's GDN mixer runs gdn_round straight into its slice of the shared presplit buffer before one output GEMM;
// attention writes its slice to act before the shared output GEMM (same bits as the generic path).  With option
// seq_batch the fused regions launch the sequences' mixers that gdn_round takes once for them all (gdn_round_seqs),
// and so the attention of those whose K/V are on the device (attn_prep_seqs, attention_seqs) and the sampling of those
// that sample (sample_seqs): each sequence's blocks are the ones a launch of its own has, so its bits too.  The generic
// regions (fusion=0) launch each sequence's own.
#include "backends/cuda/regions/layers.h"

namespace flyx::cuda {
namespace {

// A batch of more than FLYX_MAX_ROWS rows on a block's fused path: its producers write the round's bf16 rows for the
// GEMMs after them (split_out; gemm_presplit on k_gemm_skinny_fold where the GPU's table has a bf16_fold rule for the
// shape and rows, else on k_gemm_skinny_mt, gemm()'s bits on the generic producers' float32 rows: numerics.md F),
// where those GEMMs are on bf16 weights (gemm_reads_split) and no adapter reads the float32 rows.
bool wide_fused(const Block& b, const Launch& L) {
  if (const auto* g = std::get_if<GdnBlock>(&b))
    return !g->lora && gemm_reads_split(nullptr, g->hidden, g->w_in, g->hidden, L) &&
           gemm_reads_split(nullptr, g->v_width(), g->w_out, g->v_width(), L);
  if (const auto* a = std::get_if<AttnBlock>(&b))  // its output projection the generic one's (attn_rows)
    return !a->lora && gemm_reads_split(nullptr, a->hidden, a->w_in, a->hidden, L);
  if (const auto* f = std::get_if<MlpBlock>(&b))
    return !f->lora && gemm_reads_split(nullptr, f->hidden, f->w_gu, f->hidden, L) &&
           gemm_reads_split(nullptr, f->inter, f->w_down, f->inter, L);
  return false;
}

void embed_rows(const BatchPass& bp, const EmbedBlock& e) {
  const RowView& v = bp.v;
  for (size_t i = 0; i < bp.seq.size(); ++i) {
    const Pass& ps = bp.seq[i];
    build_rows(ps.s->P, ps.s->drafts, -1, v.b.tokens + bp.first[i], ps.rows, v.L.st);
  }
  embed_tokens(e, v.b.tokens, v.b.x, bp.rows, v.L.st);
}

// Sequence i's part of gdn_round_seqs: its buffers laid out as the lead's (alloc_state's for the layer, so one
// launch's strides serve them all).
GdnSeq gdn_seq(const BatchPass& bp, size_t i, const GdnBlock& g) {
  const Pass& ps = bp.seq[i];
  const GdnBuf& sb = ps.s->gdn[size_t(g.state)];
  const GdnBuf& lead = bp.seq[0].s->gdn[size_t(g.state)];
  if (sb.s_stride != lead.s_stride || sb.w_stride != lead.w_stride ||
      sb.replay.slot_stride != lead.replay.slot_stride || sb.replay.rows_cap != lead.replay.rows_cap)
    std::abort();
  return {sb.win, sb.S, sb.replay.base, ps.s->P, bp.first[i], ps.rows, ps.p->width == 0 ? kSlotNext : -1};
}

// A sequence's round buffers for gdn_round with its layer's output gate (GdnDims::sigmoid_output: the block's dims
// hold it, its state's do not).
GdnBufs replay_of(const GdnBuf& sb, const GdnDims& gd) {
  GdnBufs r = sb.replay;
  r.d.sigmoid_output = gd.sigmoid_output;
  return r;
}

void gdn_rows(const BatchPass& bp, const GdnBlock& g, bool fused, bool generic) {
  const bool fused_mixer = fused;  // adapters beside the generic producers, the mixer gdn_round's (gdn_layer)
  if (g.lora) fused = false;
  const RowView& v = bp.v;
  const GdnDims gd = g.gd;
  const int H = g.hidden, R = bp.rows, C = gd.C(), vd = g.v_width();
  const int ldu = bp.seq[0].s->m->need.lora;
  const bool batch = opts(v.L).seq_batch && !g.lora;
  const GdnBuf& lead = bp.seq[0].s->gdn[size_t(g.state)];
  cudaStream_t st = v.L.st;
  if (g.lora) {  // the producer's float32 rows (beside a fused one's staged ones) for the adapters (gdn_layer)
    norm_project_adapted(v, R, g.norm, g.w_in, g.n_in(), H, fused_mixer, g.lora, 4, ldu);
    const int out[4] = {C, vd, gd.nv, gd.nv};
    lora_in_end(v, g.lora, 4, out, v.b.h, H, H, R, ldu, v.L);
  } else {
    norm_and_project(v, R, g.norm, g.w_in, g.n_in(), H, fused);
  }
  // gdn_round's gated norm writes the out GEMM's bf16 rows: not under Launch::parts3 or parts2 (parts3_rows), whose
  // GEMM takes the generic producers' float32 rows.
  if (fused_mixer && !parts3_rows(g.w_out, R, v.L)) {
    const bool q8 = g.w_out.q8_inputs();
    bool all_fit = true, one = batch;
    std::vector<GdnSeq> seqs(bp.seq.size());
    for (size_t i = 0; i < bp.seq.size(); ++i) {
      const Pass& ps = bp.seq[i];
      const GdnBuf& sb = ps.s->gdn[size_t(g.state)];
      if (!gdn_round_fits(gd, ps.rows, sb.S, sb.s_stride, v.L, q8)) {
        all_fit = false;
        break;
      }
      if (one) seqs[i] = gdn_seq(bp, i, g);
    }
    if (all_fit) {
      if (!one || !gdn_round_seqs(seqs.data(), int(seqs.size()), v.b.proj, v.ld_proj, g.conv_w, lead.w_stride,
                                  lead.s_stride, g.A_log, g.dt_bias, g.gated.w, g.gated.eps, replay_of(lead, gd),
                                  nullptr, v.L, q8, R))
        for (size_t i = 0; i < bp.seq.size(); ++i) {
          const Pass& ps = bp.seq[i];
          flyx_seq* s = ps.s;
          GdnBuf& sb = s->gdn[size_t(g.state)];
          const float* proj = v.b.proj + size_t(bp.first[i]) * v.ld_proj;
          const int next = ps.p->width == 0 ? kSlotNext : -1;
          gdn_round(proj, v.ld_proj, g.conv_w, sb.win, sb.w_stride, sb.S, sb.s_stride, next, g.A_log, g.dt_bias,
                    g.gated.w, g.gated.eps, replay_of(sb, gd), s->P, ps.rows, nullptr, v.L, q8, R, bp.first[i],
                    g.lora ? v.b.act + size_t(bp.first[i]) * vd : nullptr);
        }
      if (g.lora) lora_begin(v, g.lora.a_out, g.lora.rank, v.b.act, vd, vd, R, ldu, v.L);
      gemm_presplit(g.w_out, H, vd, v.b.x, H, R, true, v.L);
      if (g.lora) lora_out_end(v, g.lora, 4, v.b.act, vd, vd, H, R, ldu, v.L);
      return;
    }
  }
  // Past FLYX_MAX_ROWS rows on the fused paths' kernels, where the producers are not fused or a sequence's rows do not
  // fit gdn_round: each sequence's mixer gdn_round's into the float32 rows the output GEMM reads where its rows fit it
  // (the bits of the convolution, recurrence and gated norm: numerics.md F), else those kernels and the gated norm on
  // its own rows; one output GEMM for them all.
  if (!generic && (!fused || R > FLYX_MAX_ROWS) && !g.lora) {
    std::vector<GdnSeq> seqs;
    seqs.reserve(bp.seq.size());
    for (size_t i = 0; i < bp.seq.size(); ++i) {
      const Pass& ps = bp.seq[i];
      flyx_seq* s = ps.s;
      GdnBuf& sb = s->gdn[size_t(g.state)];
      const float* proj = v.b.proj + size_t(bp.first[i]) * v.ld_proj;
      const bool direct = ps.p->width == 0;
      const int next = direct ? kSlotNext : -1;
      float* act = v.b.act + size_t(bp.first[i]) * vd;
      if (gdn_round_fits(gd, ps.rows, sb.S, sb.s_stride, v.L)) {
        if (batch) {
          seqs.push_back(gdn_seq(bp, i, g));
          continue;
        }
        if (gdn_round(proj, v.ld_proj, g.conv_w, sb.win, sb.w_stride, sb.S, sb.s_stride, next, g.A_log, g.dt_bias,
                      g.gated.w, g.gated.eps, replay_of(sb, gd), s->P, ps.rows, act, v.L))
          continue;
      }
      const float* b = proj + C + vd;
      const float* a = b + gd.nv;
      const GdnBufs& bf = sb.replay;
      float* o = v.b.gdn_o + size_t(bp.first[i]) * vd;
      gdn_conv(proj, v.ld_proj, g.conv_w, sb.win, sb.w_stride, kSlotFolded, next, kSkipIfStopped, bf, kSlotCur,
               s->P, ps.rows, st);
      gdn_prep(bf, kSlotCur, b, a, v.ld_proj, g.A_log, g.dt_bias, s->P, ps.rows, st);
      gdn_recur(sb.S, sb.s_stride, kSlotFolded, next, bf, kSlotCur, s->P, o, ps.rows, nullptr,
                direct ? kSkipIfStopped : kSkipNever, st);
      gdn_gated_norm(o, proj + C, v.ld_proj, g.gated.w, g.gated.eps, act, ps.rows, gd, st);
    }
    if (!seqs.empty() && !gdn_round_seqs(seqs.data(), int(seqs.size()), v.b.proj, v.ld_proj, g.conv_w, lead.w_stride,
                                         lead.s_stride, g.A_log, g.dt_bias, g.gated.w, g.gated.eps,
                                         replay_of(lead, gd), v.b.act, v.L))
      throw std::logic_error("cuda: gdn_round_seqs refused sequences gdn_round takes");
    gemm(v.b.act, vd, g.w_out, H, vd, v.b.x, H, R, true, v.L);
    return;
  }
  for (size_t i = 0; i < bp.seq.size(); ++i) {  // each sequence's convolution and recurrence, as in a round of its own
    const Pass& ps = bp.seq[i];
    flyx_seq* s = ps.s;
    GdnBuf& sb = s->gdn[size_t(g.state)];
    const float* proj = v.b.proj + size_t(bp.first[i]) * v.ld_proj;
    const float* b = proj + C + vd;
    const float* a = b + gd.nv;
    const bool direct = ps.p->width == 0;  // plain decoding writes the next window and state in the pass
    const int next = direct ? kSlotNext : -1;
    const GdnBufs& bf = sb.replay;
    gdn_conv(proj, v.ld_proj, g.conv_w, sb.win, sb.w_stride, kSlotFolded, next, kSkipIfStopped, bf, kSlotCur, s->P,
             ps.rows, st);
    gdn_prep(bf, kSlotCur, b, a, v.ld_proj, g.A_log, g.dt_bias, s->P, ps.rows, st);
    gdn_recur(sb.S, sb.s_stride, kSlotFolded, next, bf, kSlotCur, s->P, v.b.gdn_o + size_t(bp.first[i]) * vd,
              ps.rows, nullptr, direct ? kSkipIfStopped : kSkipNever, st);
  }
  gdn_out_project(v, g, R, fused);
  if (g.lora) lora_out(v, g.lora, 4, v.b.act, vd, vd, H, R, ldu, v.L);
}

void attn_rows(const BatchPass& bp, const AttnBlock& a, bool fused, bool generic) {
  const RowView& v = bp.v;
  const int H = a.hidden, R = bp.rows, nh = a.nh, nkv = a.nkv, hd = a.hd, w = nh * hd;
  const int ldu = bp.seq[0].s->m->need.lora;
  cudaStream_t st = v.L.st;
  if (a.lora) {  // the producer's float32 rows, which the adapters read (attn_layer)
    norm_project_adapted(v, R, a.norm, a.w_in, a.n_in(), H, fused, a.lora, 3, ldu);
    const int out[3] = {a.q_width(), nkv * hd, nkv * hd};  // q's covers the gate's rows (with one)
    lora_in_end(v, a.lora, 3, out, v.b.h, H, H, R, ldu, v.L);
  } else {
    norm_and_project(v, R, a.norm, a.w_in, a.n_in(), H, fused);
  }
  const float scale = 1.f / std::sqrt(float(hd));
  // The sequences whose K/V are on the device and that hold no low-bit copy: one launch for them all.
  std::vector<AttnSeq> seqs;
  for (size_t i = 0; i < bp.seq.size(); ++i) {  // rotary, the K/V append and attention: each sequence's own
    const Pass& ps = bp.seq[i];
    flyx_seq* s = ps.s;
    const KvBuf& kb = s->kv[size_t(a.kv)];
    if (opts(v.L).seq_batch && !generic && !kb.vk && !kb.kq) {
      seqs.push_back({kb.ref(), s->P, bp.first[i], ps.rows});
      continue;
    }
    const float* proj = v.b.proj + size_t(bp.first[i]) * v.ld_proj;
    float* q = v.b.qbuf + size_t(bp.first[i]) * w;
    attn_prep(proj, v.ld_proj, 0, a.q_width(), a.q_width() + nkv * hd, a.q_norm.w, a.k_norm.w, a.q_norm.offset,
              a.q_norm.eps, a.theta, a.rot, nh, nkv, hd, ps.rows, s->P, kPosPosition, false, q, kb.ref(), st, 0,
              nullptr, 0, CanvasKeys{}, a.mrope());
    if (ps.reads_cache(kb)) {
      s->stage_before(kb, 0, ps.rows, st);  // all its positions in host memory
      attention(q, kb.staged(), nh, nkv, hd, ps.rows, true, 0, scale, s->P, a.gate ? proj + w : nullptr, v.ld_proj,
                v.b.act + size_t(bp.first[i]) * w, w, v.b.part, kRoundSplits, v.L);
    }
    if (ps.reads_copy(kb)) {
      s->check_strata_rows(ps.rows);
      // A copy in host memory through the copy ring, its chunks copied on the batch's stream; where the ring is the
      // shared prefill memory another session holds (copy_dev false), read where it is.
      const bool chunked = ps.reads_copy_only(kb) && kb.copy_hosted && (!s->uses_shared_prefill() || s->copy_dev);
      StrataChunks chunks;
      if (chunked) s->copy_chunks(kb, s->P, ps.rows, st, &chunks);
      attention_strata(q, kb.ref(), s->strata, nh, nkv, hd, ps.rows, scale, s->P,
                       a.gate ? proj + w : nullptr, v.ld_proj, v.b.act + size_t(bp.first[i]) * w, w, v.b.part,
                       kRoundSplits, v.L, ps.strata == kStrataBoth ? s->strata_from : 0, nullptr, nullptr, {},
                       chunked ? &chunks : nullptr);
    }
  }
  if (!seqs.empty()) {  // each sequence's partials its own rows of part (a round's rows of them all)
    const int n = int(seqs.size());
    attn_prep_seqs(seqs.data(), n, v.b.proj, v.ld_proj, 0, a.q_width(), a.q_width() + nkv * hd, a.q_norm.w,
                   a.k_norm.w, a.q_norm.offset, a.q_norm.eps, a.theta, a.rot, nh, nkv, hd, v.b.qbuf, st, 0,
                   a.mrope());
    const float* gate = a.gate ? v.b.proj + w : nullptr;
    if (!attention_seqs(seqs.data(), n, v.b.qbuf, nh, nkv, hd, scale, gate, v.ld_proj, v.b.act, w, v.b.part,
                        kRoundSplits, v.L))
      for (const AttnSeq& q : seqs) {
        const size_t at = size_t(q.first);
        attention(v.b.qbuf + at * w, q.kv, nh, nkv, hd, q.rows, true, 0, scale, q.P,
                  gate ? gate + at * v.ld_proj : nullptr, v.ld_proj, v.b.act + at * w, w, v.b.part, kRoundSplits, v.L);
      }
  }
  if (a.lora) lora_begin(v, a.lora.a_out, a.lora.rank, v.b.act, w, w, R, ldu, v.L);
  gemm(v.b.act, w, a.w_out, H, w, v.b.x, H, R, true, v.L);
  if (a.lora) lora_out_end(v, a.lora, FLYX_LIN_O, v.b.act, w, w, H, R, ldu, v.L);
}

// The head over all the rows at once, the weights read once; each sequence's penalties and choice on its rows.  The
// certified head when every sequence chooses with it (it gives the token the full head gives, whatever rows run with
// it), else the full head for all: every row the bits a round of 16 gives it.  The logits: the lead's (a round's
// FLYX_MAX_ROWS rows), a wide batch's the batch's (BatchRounds::logits).  With seq_batch and fusion the sequences that
// sample choose in one launch for them all (sample_seqs: each row the token choose_rows gives it), the others with
// choose_rows' greedy half (Pass::sampled, a bit of the batch graph's key, says which); fusion=0 or seq_batch=0, a
// sequence at a time (choose_rows).
void head_rows(const BatchPass& bp, const HeadBlock& h) {
  flyx_seq* lead = bp.seq[0].s;
  flyx_bmodel* m = lead->m;
  const BatchRounds& B = *m->batch;
  const bool wide = bp.rows > FLYX_MAX_ROWS;
  const int V = h.vocab;
  RowView v = bp.v;
  if (wide) v.logits = B.logits;
  std::vector<CertSeq> certified_sampled;  // the certified head's sampled rows: each sequence's own key and certificate
  for (size_t i = 0; i < bp.seq.size(); ++i)
    if (bp.seq[i].sampled) certified_sampled.push_back({bp.seq[i].s->G, bp.first[i], bp.seq[i].rows});
  head_logits(h, v, 0, bp.rows, bp.cert, wide ? B.cert : lead->cert, m->opt.kernels, certified_sampled.data(),
              int(certified_sampled.size()));
  const bool one_launch = opts(v.L).seq_batch && m->opt.fusion;  // the option: a head node has no fused override
  std::vector<SampleSeq> sampled;
  for (size_t i = 0; i < bp.seq.size(); ++i) {
    const Pass& ps = bp.seq[i];
    flyx_seq* s = ps.s;
    float* lg = v.logits + size_t(bp.first[i]) * V;
    int* out = v.b.choice + bp.first[i];
    if (ps.pen) penalize_rows(lg, V, V, ps.rows, s->G, s->reply, s->drafts, v.L.st);
    if (!one_launch)
      choose_rows(lg, V, V, ps.rows, s->P, 1, s->G, s->mask, s->cz, s->ci, s->argv, s->argi, out, v.L.st);
    else if (ps.sampled) sampled.push_back({s->P, s->G, s->mask, s->cz, s->ci, out, bp.first[i], ps.rows, 1});
    else choose_rows_greedy(lg, V, V, ps.rows, s->G, s->mask, s->argv, s->argi, out, v.L.st);
  }
  if (!sampled.empty()) sample_seqs(sampled.data(), int(sampled.size()), v.logits, V, V, v.L.st);
}

// Lockstep batched MTP drafting across the sequences drafting on the same MtpBlock, FLYX_MAX_ROWS at a time (a step's
// draft head pick reads and writes a round's rows of the lead's scratch): reads MTP's 5 projection matrices once per
// draft step across active sequences instead of once per sequence per step, while keeping each sequence's attention
// and 1-row draft head pick identical bit for bit to solo mtp_draft().
void mtp_draft_group(const BatchPass& bp, const MtpBlock& b, const std::vector<size_t>& members, bool fused) {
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
  for (size_t idx : members) {
    const Pass& ps = bp.seq[idx];
    build_rows(ps.s->P, nullptr, 0, ps.s->mtok, 1, st);  // mtok[0] = anchor
    max_w = std::max(max_w, ps.p->nodes[0].arg0);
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
      float* hj = v.b.h + size_t(j) * H;
      if (E.blk.data) embed_blocks(s->mtok + i, E.blk, H, hj, 1, st);
      mtp_gather(s->P, kPosPosition, false, i == 0 ? nullptr : s->mg, s->ring, nullptr, 0, s->mtok + i, E.table, hj,
                 b.norm_emb.w, b.norm_hidden.w, b.norm_emb.offset, b.norm_emb.eps, H, 1,
                 v.b.mcat + size_t(j) * 2 * H, st);
    }
    gemm(v.b.mcat, 2 * H, b.fc, H, 2 * H, v.b.mx, H, A, false, L);
    norm_project(v.b.mx, v.b.h, v.b.proj, v.ld_proj, A, a.norm, a.w_in, a.n_in(), H, L, fused);
    for (int j = 0; j < A; ++j) {
      flyx_seq* s = bp.seq[active[size_t(j)]].s;
      const KvBuf& kv = s->kv[size_t(a.kv)];
      const float* proj_j = v.b.proj + size_t(j) * v.ld_proj;
      float* q_j = v.b.qbuf + size_t(j) * q_w;
      float* act_j = v.b.act + size_t(j) * q_w;
      mtp_draft_attention(s, a, kv, i - 1, proj_j, v.ld_proj, q_j, act_j, v.b.part, L);
    }
    gemm(v.b.act, q_w, a.w_out, H, q_w, v.b.mx, H, A, true, L);
    mlp_body(v.b.mx, f, A, v.b.h, v.b.proj, v.ld_proj, v.b.act, v.ld_act, L, fused);
    rmsnorm(v.b.mx, H, b.norm.w, b.norm.offset, b.norm.eps, v.b.h, H, A, H, st);
    if (A >= 2) {
      // Read the 1-bit or full draft head once across all A active sequences while keeping rough scores bit-identical
      // to 1-row solo mtp_draft() (exact_1row = true).
      draft_head_pick(head, v.b.h, A, K, v.b.mcand, v.b.mval, pick_scratch(bp.seq[active[0]].s, v.logits), L, true);
      for (int j = 0; j < A; ++j) {
        const Pass& ps = bp.seq[active[size_t(j)]];
        flyx_seq* s = ps.s;
        if (i + 1 < ps.p->nodes[0].arg0)
          CK(cudaMemcpyAsync(s->mg, v.b.h + size_t(j) * H, size_t(H) * sizeof(float), cudaMemcpyDeviceToDevice, st));
        // each sequence's own sampling and position
        mtp_choose(s->P, s->G, s->reply.count, v.b.mcand + size_t(j) * K, v.b.mval + size_t(j) * K, K, head.vocab, i,
                   s->mtok, st);
        mtp_oracle(s->P, s->oracle, i, s->mtok, st);
      }
    } else {
      const Pass& ps = bp.seq[active[0]];
      flyx_seq* s = ps.s;
      if (i + 1 < ps.p->nodes[0].arg0)
        CK(cudaMemcpyAsync(s->mg, v.b.h, size_t(H) * sizeof(float), cudaMemcpyDeviceToDevice, st));
      draft_head_pick(head, v.b.h, 1, K, s->mcand, s->mval, s, L);
      mtp_choose(s->P, s->G, s->reply.count, s->mcand, s->mval, K, head.vocab, i, s->mtok, st);
      mtp_oracle(s->P, s->oracle, i, s->mtok, st);
    }
  }
  for (size_t idx : members) {
    const Pass& ps = bp.seq[idx];
    copy_ints(ps.s->mtok + 1, ps.s->drafts, ps.p->nodes[0].arg0, st);
  }
}

void mtp_draft_rows(const BatchPass& bp, const MtpBlock& b, const std::vector<size_t>& members, bool fused) {
  std::vector<size_t> group;
  for (size_t off = 0; off < members.size(); off += size_t(FLYX_MAX_ROWS)) {
    group.assign(members.begin() + std::ptrdiff_t(off),
                 members.begin() + std::ptrdiff_t(std::min(members.size(), off + size_t(FLYX_MAX_ROWS))));
    mtp_draft_group(bp, b, group, fused);
  }
}

// Lockstep batched EAGLE-4 chains across the sequences drafting with the same Eagle4Block, kEagleBeamMax at a time:
// a step's layer GEMMs (q|k|v over the pair, o, the MLP), its candidate head's low-rank GEMMs and the exact scores of
// their candidates read the drafter's weights once for every sequence, while each sequence's pair gather, rotary,
// K/V and attention, and draft choice (mtp_choose: its own sampling, counts and position) stay its own, as in
// eagle4_draft.  Drafts only: what a round verifies keeps the output plain decoding's.  With seq_batch (fused) a
// step's per-sequence kernels are one launch for the group (mtp_gather_seqs, pair_hidden_seqs, attn_prep_seqs,
// attention_seqs, mtp_choose_seqs), a step's hidden input the step before's normed row in place (no copy).
void eagle4_draft_rows(const BatchPass& bp, const Eagle4Block& b, const std::vector<size_t>& members, bool fused) {
  const RowView& v = bp.v;
  const flyx_bmodel* m = bp.seq[members[0]].s->m;
  const auto& E = block<EmbedBlock>(m, b.embed);
  const AttnBlock& a = b.attn;
  const int H = b.hidden, nh = a.nh, nkv = a.nkv, hd = a.hd, V = b.vocab, q_w = nh * hd;
  const int ld = std::max(V, kDraftPickFloats);
  const int K = std::min(ops::kMtpCands, V);
  const float scale = 1.f / std::sqrt(float(hd));
  cudaStream_t st = v.L.st;
  const Launch& L = v.L;
  for (size_t off = 0; off < members.size(); off += size_t(kEagleBeamMax)) {
    const size_t end = std::min(members.size(), off + size_t(kEagleBeamMax));
    float* ez = bp.seq[members[off]].s->ez;  // kEagleBeamMax rows of the low-rank code
    int max_w = 0;
    // The group's sequences (their caches on the device, as the one launch reads them), each one's row in the step
    // before (the normed row its next step starts from)
    bool batch = opts(L).seq_batch && fused;
    std::vector<DraftSeq> ds;
    std::vector<int> row_before(end - off, -1);
    for (size_t g = off; g < end; ++g) {
      const Pass& ps = bp.seq[members[g]];
      flyx_seq* s = ps.s;
      const KvBuf& kv = s->kv[size_t(a.kv)];
      batch = batch && !kv.vk && !kv.kq;
      ds.push_back({s->P, s->G, s->reply.count, s->oracle, nullptr, s->ring, s->mtok, s->drafts, ps.p->nodes[0].arg0});
      max_w = std::max(max_w, ps.p->nodes[0].arg0);
    }
    if (batch) draft_rows_seqs(ds.data(), int(ds.size()), false, st);  // mtok[0] = anchor
    else
      for (const DraftSeq& q : ds) build_rows(q.P, nullptr, 0, q.mtok, 1, st);
    std::vector<size_t> active;
    std::vector<DraftSeq> step;
    std::vector<AttnSeq> att;
    for (int i = 0; i < max_w; ++i) {
      active.clear();
      step.clear();
      att.clear();
      for (size_t g = off; g < end; ++g)
        if (i < bp.seq[members[g]].p->nodes[0].arg0) {
          DraftSeq q = ds[g - off];
          if (i > 0) q.h0 = v.b.mhn + size_t(row_before[g - off]) * H;
          row_before[g - off] = int(active.size());
          active.push_back(members[g]);
          step.push_back(q);
          att.push_back({bp.seq[members[g]].s->kv[size_t(a.kv)].ref(), q.P, int(att.size()), 1});
        }
      const int A = static_cast<int>(active.size());
      if (batch) {
        for (int j = 0; j < A && E.blk.data; ++j)
          embed_blocks(bp.seq[active[size_t(j)]].s->mtok + i, E.blk, H, v.b.h + size_t(j) * H, 1, st);
        mtp_gather_seqs(step.data(), A, i, E.table, v.b.h, b.in_norm.w, b.hidden_norm.w, b.in_norm.offset,
                        b.in_norm.eps, H, v.b.mcat, st);
        pair_hidden_seqs(step.data(), A, H, v.b.mx, st);
        gemm(v.b.mcat, 2 * H, a.w_in, a.n_in(), 2 * H, v.b.proj, v.ld_proj, A, false, L);
        attn_prep_seqs(att.data(), A, v.b.proj, v.ld_proj, 0, a.q_width(), a.q_width() + nkv * hd, nullptr, nullptr,
                       0.f, 0.f, a.theta, a.rot, nh, nkv, hd, v.b.qbuf, st, i - 1, a.mrope());
        if (!attention_seqs(att.data(), A, v.b.qbuf, nh, nkv, hd, scale, nullptr, 0, v.b.act, q_w, v.b.part,
                            kRoundSplits, L, i - 1, b.window))
          for (const AttnSeq& q : att)
            attention(v.b.qbuf + size_t(q.first) * q_w, q.kv, nh, nkv, hd, 1, true, 0, scale, q.P, nullptr, 0,
                      v.b.act + size_t(q.first) * q_w, q_w, v.b.part, kRoundSplits, L, i - 1, b.window);
        gemm(v.b.act, q_w, a.w_out, H, q_w, v.b.mx, H, A, true, L);
        mlp_body(v.b.mx, b.mlp, A, v.b.h, v.b.proj, v.ld_proj, v.b.act, v.ld_act, L, fused);
        rmsnorm(v.b.mx, H, b.norm.w, b.norm.offset, b.norm.eps, v.b.mhn, H, A, H, st);
        gemm(v.b.mhn, H, b.cand_down, b.cand_rank, H, ez, b.cand_rank, A, false, L);
        gemm(ez, b.cand_rank, b.cand_up, V, b.cand_rank, v.logits, ld, A, false, L);
        draft_pick_rough(v.b.mhn, H, b.head, V, H, A, b.n_cands, K, v.b.mcand, v.b.mval, v.logits, L);
        mtp_choose_seqs(step.data(), A, v.b.mcand, v.b.mval, K, V, i, st);
        continue;
      }
      for (int j = 0; j < A; ++j) {
        flyx_seq* s = bp.seq[active[size_t(j)]].s;
        float* hj = v.b.h + size_t(j) * H;
        if (E.blk.data) embed_blocks(s->mtok + i, E.blk, H, hj, 1, st);
        mtp_gather(s->P, kPosPosition, false, i == 0 ? nullptr : s->mg, s->ring, nullptr, 0, s->mtok + i, E.table, hj,
                   b.in_norm.w, b.hidden_norm.w, b.in_norm.offset, b.in_norm.eps, H, 1, v.b.mcat + size_t(j) * 2 * H,
                   st);
        pair_hidden(s->P, kPosPosition, i == 0 ? nullptr : s->mg, s->ring, H, v.b.mx + size_t(j) * H, st);
      }
      gemm(v.b.mcat, 2 * H, a.w_in, a.n_in(), 2 * H, v.b.proj, v.ld_proj, A, false, L);
      for (int j = 0; j < A; ++j) {
        flyx_seq* s = bp.seq[active[size_t(j)]].s;
        const KvBuf& kv = s->kv[size_t(a.kv)];
        float* q = v.b.qbuf + size_t(j) * q_w;
        attn_prep(v.b.proj + size_t(j) * v.ld_proj, v.ld_proj, 0, a.q_width(), a.q_width() + nkv * hd, nullptr, nullptr,
                  0.f, 0.f, a.theta, a.rot, nh, nkv, hd, 1, s->P, kPosPosition, false, q, kv.ref(), st, i - 1, nullptr,
                  0, CanvasKeys{}, a.mrope());
        s->stage_before(kv, i - 1, 1, st);
        attention(q, kv.staged(), nh, nkv, hd, 1, true, 0, scale, s->P, nullptr, 0, v.b.act + size_t(j) * q_w, q_w,
                  v.b.part, kRoundSplits, L, i - 1, b.window);
      }
      gemm(v.b.act, q_w, a.w_out, H, q_w, v.b.mx, H, A, true, L);
      mlp_body(v.b.mx, b.mlp, A, v.b.h, v.b.proj, v.ld_proj, v.b.act, v.ld_act, L, fused);
      rmsnorm(v.b.mx, H, b.norm.w, b.norm.offset, b.norm.eps, v.b.mhn, H, A, H, st);
      gemm(v.b.mhn, H, b.cand_down, b.cand_rank, H, ez, b.cand_rank, A, false, L);
      gemm(ez, b.cand_rank, b.cand_up, V, b.cand_rank, v.logits, ld, A, false, L);
      draft_pick_rough(v.b.mhn, H, b.head, V, H, A, b.n_cands, K, v.b.mcand, v.b.mval, v.logits, L);
      for (int j = 0; j < A; ++j) {
        const Pass& ps = bp.seq[active[size_t(j)]];
        flyx_seq* s = ps.s;
        if (i + 1 < ps.p->nodes[0].arg0)  // the step's normed output: the next step's hidden
          CK(cudaMemcpyAsync(s->mg, v.b.mhn + size_t(j) * H, size_t(H) * sizeof(float), cudaMemcpyDeviceToDevice, st));
        mtp_choose(s->P, s->G, s->reply.count, v.b.mcand + size_t(j) * K, v.b.mval + size_t(j) * K, K, V, i, s->mtok,
                   st);
        mtp_oracle(s->P, s->oracle, i, s->mtok, st);
      }
    }
    if (batch) {
      draft_rows_seqs(ds.data(), int(ds.size()), true, st);
      continue;
    }
    for (size_t g = off; g < end; ++g) {
      const Pass& ps = bp.seq[members[g]];
      copy_ints(ps.s->mtok + 1, ps.s->drafts, ps.p->nodes[0].arg0, st);
    }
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
      const Pass& ps = bp.seq[members[off]];
      Pass own = ps;
      own.v = rows_of(ps.s);
      own.v.L.st = st;
      ps.p->impl[0]->fn(own, ps.p->nodes[0], ps.p->block[0]);
      ++off;
      continue;
    }
    const int R = static_cast<int>(n) * B;
    for (size_t g = 0; g < n; ++g) {
      flyx_seq* s = bp.seq[members[off + g]].s;
      build_rows(s->P, nullptr, b.mask_token, df.dtok + g * B, B, st);
    }
    embed_block_rows(E, df.dtok, df.dh, df.dx, H, R, st);
    for (int j = 0; j < b.layers(); ++j) {
      const auto& l = block<DFlashLayer>(m, b.first_layer + j);
      rmsnorm(df.dx, H, l.norm.w, l.norm.offset, l.norm.eps, df.dh, H, R, H, st);
      gemm(df.dh, H, l.attn_proj, 2 * TG, H, df.ddelta, 2 * TG, R, false, L);
      for (size_t g = 0; g < n; ++g)
        grouped_conv(df.dh + g * B * H, H, df.ddelta + g * B * 2 * TG, 2 * TG, l.attn_base, H, Tp, b.conv_group,
                     df.dhc + g * B * H, H, B, false, st);
      gemm(df.dhc, H, l.w_qkv, nqkv, H, df.dproj, df.ld_dproj, R, false, L);
      for (size_t g = 0; g < n; ++g) {
        flyx_seq* s = bp.seq[members[off + g]].s;
        const KvBuf& kv = s->kv[size_t(b.kv)];
        const KvRef kvr = kv.draft_ref(j);
        float* q_g = df.dq + g * B * nh * hd;
        attn_prep(df.dproj + g * B * df.ld_dproj, df.ld_dproj, 0, nh * hd, (nh + nkv) * hd, l.q_norm.w, l.k_norm.w,
                  l.q_norm.offset, l.q_norm.eps, b.theta, hd, nh, nkv, hd, B, s->P, kPosPosition, false, q_g, kvr, st);
        attention(q_g, kvr, nh, nkv, hd, B, b.causal, b.causal ? 0 : B, 1.f / std::sqrt(float(hd)), s->P, nullptr,
                  0, df.dact + g * B * df.ld_dact, df.ld_dact, v.b.part, kRoundSplits, L, 0, b.window);
      }
      gemm(df.dact, df.ld_dact, l.w_o, H, nh * hd, df.dtmp, H, R, false, L);
      for (size_t g = 0; g < n; ++g)
        grouped_conv(df.dtmp + g * B * H, H, df.ddelta + g * B * 2 * TG + TG, 2 * TG, l.attn_base + size_t(Tp) * H, H,
                     Tp, b.conv_group, df.dx + g * B * H, H, B, true, st);
      rmsnorm(df.dx, H, l.post_norm.w, l.post_norm.offset, l.post_norm.eps, df.dh, H, R, H, st);
      gemm(df.dh, H, l.mlp_proj, 2 * TG, H, df.ddelta, 2 * TG, R, false, L);
      for (size_t g = 0; g < n; ++g)
        grouped_conv(df.dh + g * B * H, H, df.ddelta + g * B * 2 * TG, 2 * TG, l.mlp_base, H, Tp, b.conv_group,
                     df.dhc + g * B * H, H, B, false, st);
      gemm(df.dhc, H, l.w_gu, 2 * I, H, df.dproj, df.ld_dproj, R, false, L);
      if (fused && !parts3_rows(l.w_down, R, L)) {  // under Launch::parts3 or parts2 bf16 weights take float32 rows
        swiglu_split(df.dproj, df.ld_dproj, I, R, L, l.w_down.q8_inputs());
        gemm_presplit(l.w_down, H, I, df.dtmp, H, R, false, L);
      } else {
        swiglu(df.dproj, df.ld_dproj, I, df.dact, df.ld_dact, R, st);
        gemm(df.dact, df.ld_dact, l.w_down, H, I, df.dtmp, H, R, false, L);
      }
      for (size_t g = 0; g < n; ++g)
        grouped_conv(df.dtmp + g * B * H, H, df.ddelta + g * B * 2 * TG + TG, 2 * TG, l.mlp_base + size_t(Tp) * H, H,
                     Tp, b.conv_group, df.dx + g * B * H, H, B, true, st);
    }
    // Batch the draft head and selector hidden projection across all sequences in this group with nr >= 2
    // (solo nr >= 2 uses the tensor-core rough head k_gemm_sign_cols/k_gemm_sign, bit-identical across
    // 2..FLYX_MAX_ROWS rows; nr == 1 uses the float32 1-row table kernel and stays solo).
    size_t batched[FLYX_MAX_ROWS];
    int batch_off[FLYX_MAX_ROWS];
    size_t n_batched = 0;
    int total_nr = 0;
    for (size_t g = 0; g < n; ++g) {
      const Pass& ps = bp.seq[members[off + g]];
      const int nr = std::min(ps.p->nodes[0].arg0, B - 1);
      if (nr >= 2 && total_nr + nr <= FLYX_MAX_ROWS) {
        batched[n_batched] = g;
        batch_off[n_batched] = total_nr;
        ++n_batched;
        total_nr += nr;
      }
    }
    if (n_batched >= 2) {
      for (size_t bi = 0; bi < n_batched; ++bi) {
        const size_t g = batched[bi];
        const Pass& ps = bp.seq[members[off + g]];
        const int nr = std::min(ps.p->nodes[0].arg0, B - 1);
        rmsnorm(df.dx + (g * B + 1) * H, H, b.norm.w, b.norm.offset, b.norm.eps, df.dh + size_t(batch_off[bi]) * H, H,
                nr, H, st);
      }
      draft_head_pick(head, df.dh, total_nr, b.sel_topk, df.cand, df.unary,
                      pick_scratch(bp.seq[members[off]].s, v.logits), L);
      gemm(df.dh, H, b.sel_hid, b.sel_rank, H, df.hid, b.sel_rank, total_nr, false, L);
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
      if (n_batched >= 2) {
        bool done = false;
        for (size_t bi = 0; bi < n_batched; ++bi)
          if (batched[bi] == g) {
            done = true;
            break;
          }
        if (done) continue;
      }
      const Pass& ps = bp.seq[members[off + g]];
      flyx_seq* s = ps.s;
      const int width = ps.p->nodes[0].arg0;
      const int nr = std::min(width, B - 1);
      rmsnorm(df.dx + (g * B + 1) * H, H, b.norm.w, b.norm.offset, b.norm.eps, s->dh, H, nr, H, st);
      draft_head_pick(head, s->dh, nr, b.sel_topk, s->cand, s->unary, s, L);
      gemm(s->dh, H, b.sel_hid, b.sel_rank, H, s->hid, b.sel_rank, nr, false, L);
      selector_walk(s->P, s->cand, s->unary, b.sel_topk, s->hid, b.sel_rank, b.sel_pred, b.sel_succ, width, s->oracle,
                    s->drafts, st, b.softcap, b.softcap_mode, s->G);
    }
    off += n;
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
              -1, nullptr, 0, CanvasKeys{}, a.mrope());
  }
}

// Batched EAGLE-4 context update after a round: its taps' norms, b.fc and its layer's q|k|v over all bp.rows rows (each
// row the bits solo eagle4_context() gives it), each sequence's gather, ring and K/V on its own rows.
void eagle4_context_rows(const BatchPass& bp, const Eagle4Block& b) {
  const RowView& v = bp.v;
  const flyx_bmodel* m = bp.seq[0].s->m;
  const auto& E = block<EmbedBlock>(m, b.embed);
  const AttnBlock& a = b.attn;
  const int H = b.hidden, Ht = b.target_hidden, R = bp.rows, nh = a.nh, nkv = a.nkv, hd = a.hd, n_in = a.n_in();
  cudaStream_t st = v.L.st;
  const Launch& L = v.L;
  float* taps = v.b.feats + b.feats_offset;
  for (int t = 0; t < b.n_taps; ++t)
    rmsnorm(taps + size_t(t) * Ht, v.ld_feats, b.fc_norm[t].w, b.fc_norm[t].offset, b.fc_norm[t].eps,
            taps + size_t(t) * Ht, v.ld_feats, R, Ht, st);
  gemm(taps, v.ld_feats, b.fc, H, b.n_taps * Ht, v.b.mhn, H, R, false, L);
  if (E.blk.data) embed_blocks(v.b.tokens, E.blk, H, v.b.h, R, st);
  const bf16* table = E.blk.data ? nullptr : E.table;
  for (const Pass& ps : bp.seq) {
    const RowView& rv = ps.v;
    mtp_gather(ps.s->P, kPosStart, true, nullptr, ps.s->ring, rv.b.mhn, H, rv.b.tokens, table, rv.b.h, b.in_norm.w,
               b.hidden_norm.w, b.in_norm.offset, b.in_norm.eps, H, ps.rows, rv.b.mcat, st);
    hring_put(ps.s->P, kPosStart, true, rv.b.mhn, H, ps.rows, ps.s->ring, H, st);
  }
  // q|k|v into act, a row ld_act apart: each sequence's slice of it (row_needs gives act the layer's n_in at least)
  gemm(v.b.mcat, 2 * H, a.w_in, n_in, 2 * H, v.b.act, v.ld_act, R, false, L);
  for (const Pass& ps : bp.seq) {
    const RowView& rv = ps.v;
    const KvBuf& kv = ps.s->kv[size_t(a.kv)];
    attn_prep(rv.b.act, v.ld_act, 0, a.q_width(), a.q_width() + nkv * hd, nullptr, nullptr, 0.f, 0.f, a.theta, a.rot,
              nh, nkv, hd, ps.rows, ps.s->P, kPosStart, true, rv.b.qbuf, kv.ref(), st, -1, nullptr, 0, CanvasKeys{},
              a.mrope());
  }
}

// Batched DFlash2 context update: shares b.fc and b.ctx across all bp.rows rows (same bits as solo draft_context()).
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
  }
}

}  // namespace

void run_batch(const BatchPass& bp) {
  // Multi-stream HC models are serialized in launch_batch (runtime/runner.cpp) because slice() does not offset
  // per-sequence hc_wide/hc_norm buffers; fail loudly if that invariant is ever relaxed without updating slice().
  if (bp.seq[0].s->m->need.hc_streams > 0)
    throw std::runtime_error("run_batch: hyper-connection models must be serialized by launch_batch");
  // Drafting: batch sequences drafting on the same MtpBlock or Eagle4Block (lockstep chains) or DFlashBlock (grouped up
  // to FLYX_MAX_ROWS) so drafter weights are shared across sessions; other drafters and given-draft nodes run per
  // sequence.
  const MtpBlock* mtp_blk = nullptr;
  const DFlashBlock* dflash_blk = nullptr;
  const Eagle4Block* e4_blk = nullptr;
  std::vector<size_t> mtp_members, dflash_members, e4_members;
  std::vector<bool> has_conf(bp.seq.size(), true);
  const BatchDFlash& df = bp.seq[0].s->m->batch->dflash;
  for (size_t idx = 0; idx < bp.seq.size(); ++idx) {
    const Pass& ps = bp.seq[idx];
    const size_t ts = target_start(ps.p);
    if (ts == 1 && ps.p->nodes[0].kind == FLYX_NODE_DRAFT && ps.p->nodes[0].arg0 > 0) {
      if (const auto* t = std::get_if<MtpBlock>(ps.p->block[0]);
          t && !t->has_hc && std::holds_alternative<MlpBlock>(ps.s->m->blocks[size_t(t->mlp)]) &&
          (!mtp_blk || mtp_blk == t)) {
        mtp_blk = t;
        mtp_members.push_back(idx);
        continue;
      }
      if (const auto* e = std::get_if<Eagle4Block>(ps.p->block[0]);
          e && ps.p->nodes[0].arg1 != FLYX_DRAFT_TREE && (!e4_blk || e4_blk == e)) {
        e4_blk = e;
        e4_members.push_back(idx);
        continue;
      }
      // A grouped chain must use the same block size it uses alone: attention both ways sees later rows.
      if (const auto* d = std::get_if<DFlashBlock>(ps.p->block[0]);
          d && d->groups() && df.dx && ps.p->nodes[0].arg0 < d->block && (!dflash_blk || dflash_blk == d)) {
        dflash_blk = d;
        dflash_members.push_back(idx);
        continue;
      }
    }
    for (size_t k = 0; k < ts; ++k) {
      Pass own = ps;
      own.v = rows_of(ps.s);
      own.v.L.st = bp.v.L.st;
      ps.p->impl[k]->fn(own, ps.p->nodes[k], ps.p->block[k]);
    }
  }
  if (mtp_members.size() >= 2) {
    const bool fused = !generic_impl(bp.seq[mtp_members[0]].p->impl[0]);
    mtp_draft_rows(bp, *mtp_blk, mtp_members, fused);
    for (size_t idx : mtp_members) has_conf[idx] = false;
  } else if (mtp_members.size() == 1) {
    const Pass& ps = bp.seq[mtp_members[0]];
    Pass own = ps;
    own.v = rows_of(ps.s);
    own.v.L.st = bp.v.L.st;
    ps.p->impl[0]->fn(own, ps.p->nodes[0], ps.p->block[0]);
  }
  if (e4_members.size() >= 2) {
    const bool fused = !generic_impl(bp.seq[e4_members[0]].p->impl[0]);
    eagle4_draft_rows(bp, *e4_blk, e4_members, fused);
    for (size_t idx : e4_members) has_conf[idx] = false;
  } else if (e4_members.size() == 1) {
    const Pass& ps = bp.seq[e4_members[0]];
    Pass own = ps;
    own.v = rows_of(ps.s);
    own.v.L.st = bp.v.L.st;
    ps.p->impl[0]->fn(own, ps.p->nodes[0], ps.p->block[0]);
  }
  if (dflash_members.size() >= 2) {
    const bool fused = !generic_impl(bp.seq[dflash_members[0]].p->impl[0]);
    draft_block_rows(bp, *dflash_blk, dflash_members, fused);
    for (size_t idx : dflash_members) has_conf[idx] = false;
  } else if (dflash_members.size() == 1) {
    const Pass& ps = bp.seq[dflash_members[0]];
    Pass own = ps;
    own.v = rows_of(ps.s);
    own.v.L.st = bp.v.L.st;
    ps.p->impl[0]->fn(own, ps.p->nodes[0], ps.p->block[0]);
  }
  // The target's nodes: the first sequence's plan names them (launch_batch checked the others run the same).
  const flyx_plan* p0 = bp.seq[0].p;
  const size_t t0 = target_start(p0);
  for (size_t k = t0; k < p0->nodes.size(); ++k) {
    const flyx_node& n = p0->nodes[k];
    const Block* b = p0->block[k];
    // A wide batch (more than FLYX_MAX_ROWS rows): its GEMMs a wide round's (Launch::round_rows, the 1..16-row bits),
    // after the fused producers where they write bf16 rows for bf16 weights (wide_fused), else the generic ones.
    const bool fused =
        !generic_impl(p0->impl[k]) && (bp.rows <= FLYX_MAX_ROWS || (b && wide_fused(*b, bp.v.L)));
    if (n.kind == FLYX_NODE_RUN) {
      if (const auto* e = std::get_if<EmbedBlock>(b)) {
        embed_rows(bp, *e);
      } else if (const auto* g = std::get_if<GdnBlock>(b)) {
        gdn_rows(bp, *g, fused, generic_impl(p0->impl[k]));
      } else if (const auto* a = std::get_if<AttnBlock>(b)) {
        attn_rows(bp, *a, fused, generic_impl(p0->impl[k]));
      } else if (const auto* f = std::get_if<MlpBlock>(b)) {
        Pass all = bp.seq[0];  // row by row: every row at once
        all.rows = bp.rows;
        all.v = bp.v;
        mlp_layer(all, *f, fused);
      } else if (!n.arg0) {
        head_rows(bp, std::get<HeadBlock>(*b));
      }
      continue;
    }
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
    // Share drafter context GEMMs across all batch rows; DV's canvas pass (a warm-up's: its trees run alone),
    // DSpark's per-layer K/V + Markov context update and HC MTP run a sequence at a time below.
    if (n.kind == FLYX_NODE_CONTEXT && !std::holds_alternative<DvBlock>(*b) &&
        !std::holds_alternative<DSparkBlock>(*b)) {
      if (const auto* t = std::get_if<MtpBlock>(b)) {
        if (!t->has_hc) {
          mtp_context_rows(bp, *t, fused);
          continue;
        }
      } else if (const auto* e = std::get_if<Eagle4Block>(b)) {
        eagle4_context_rows(bp, *e);
        continue;
      } else {
        draft_context_rows(bp, std::get<DFlashBlock>(*b), fused);
        continue;
      }
    }
    // Accept, commit, DV's canvas pass: each sequence's own, by its own plan's node (accept takes its width).
    for (size_t i = 0; i < bp.seq.size(); ++i) {
      Pass ps = bp.seq[i];
      ps.draft_conf = has_conf[i];
      const size_t j = target_start(ps.p) + (k - t0);
      run_node(ps, ps.p->nodes[j], ps.p->block[j]);
    }
  }
}

}  // namespace flyx::cuda
