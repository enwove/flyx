// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A round of several sequences: each sequence drafts on its own buffers (or lockstep/grouped for MTP and DFlash2);
// the target's stateless layers (embeddings, per-layer inputs, MLPs, GPU-resident/mapped MoE, head, and the
// projections of GDN and attention) run on all the rows, the weights read once; what reads a sequence's own state
// (the gated delta nets' convolution and recurrence, rotary and the K/V append, attention, choosing and accepting
// tokens, the commit, the drafters' contexts) runs on its slice of the rows, from and into its own state.  The
// 1..16-row kernels give a row the same bits whatever the other rows are, so every sequence gets what a round of its
// own gives it (Gate 4).  When fused, each sequence's GDN mixer, attention, MTP attention, and DFlash2 grouped
// convolutions stage directly into their slice of the shared presplit buffer before one batched output GEMM (same bits
// as the generic path, Gate 2).
#include "backends/cuda/regions/layers.h"
#include "backends/cuda/runtime/paged/bind_weights.h"

namespace flyx::cuda {
namespace {

void embed_rows(const BatchPass& bp, const EmbedBlock& e) {
  const RowView& v = bp.v;
  for (size_t i = 0; i < bp.seq.size(); ++i) {
    const Pass& ps = bp.seq[i];
    build_rows(ps.s->P, ps.s->drafts, -1, v.b.tokens + bp.first[i], ps.rows, v.L.st);
  }
  if (e.has_norm) {
    embed_tokens(e, v.b.tokens, v.b.h, bp.rows, v.L.st);
    rmsnorm(v.b.h, e.hidden, e.norm.w, e.norm.offset, e.norm.eps, v.b.x, e.hidden, bp.rows, e.hidden, v.L.st);
  } else {
    embed_tokens(e, v.b.tokens, v.b.x, bp.rows, v.L.st);
  }
}

void gdn_rows(const BatchPass& bp, const GdnBlock& g, bool fused) {
  const bool fused_mixer = fused;  // adapters beside the generic producers, the mixer gdn_round's (gdn_layer)
  if (g.lora) fused = false;
  const RowView& v = bp.v;
  const GdnDims gd = g.gd;
  const int H = g.hidden, R = bp.rows, C = gd.C(), vd = g.v_width();
  const int ldu = bp.seq[0].s->m->need.lora;
  cudaStream_t st = v.L.st;
  if (g.lora) {  // the producer's float32 rows (beside a fused one's staged ones) for the adapters (gdn_layer)
    norm_project_adapted(v, R, g.norm, g.w_in, g.n_in(), H, fused_mixer, g.lora, 4, ldu);
    const int out[4] = {C, vd, gd.nv, gd.nv};
    lora_in_end(v, g.lora, 4, out, v.b.h, H, H, R, ldu, v.L);
  } else {
    norm_and_project(v, R, g.norm, g.w_in, g.n_in(), H, fused);
  }
  if (fused_mixer) {
    const bool q8 = g.w_out.q8_inputs();
    bool all_fit = true;
    for (const Pass& ps : bp.seq) {
      const GdnBuf& sb = ps.s->gdn[size_t(g.state)];
      if (!gdn_round_fits(gd, ps.rows, sb.S, sb.s_stride, v.L, q8)) {
        all_fit = false;
        break;
      }
    }
    if (all_fit) {
      for (size_t i = 0; i < bp.seq.size(); ++i) {
        const Pass& ps = bp.seq[i];
        flyx_seq* s = ps.s;
        GdnBuf& sb = s->gdn[size_t(g.state)];
        const float* proj = v.b.proj + size_t(bp.first[i]) * v.ld_proj;
        const int next = ps.p->width == 0 ? kSlotNext : -1;
        GdnBufs replay = sb.replay;
        replay.d.sigmoid_output = gd.sigmoid_output;
        gdn_round(proj, v.ld_proj, g.conv_w, sb.win, sb.w_stride, sb.S, sb.s_stride, next, g.A_log, g.dt_bias,
                  g.gated.w, g.gated.eps, replay, s->P, ps.rows, nullptr, v.L, q8, R, bp.first[i],
                  g.lora ? v.b.act + size_t(bp.first[i]) * vd : nullptr);
      }
      if (g.lora) lora_begin(v, g.lora.a_out, g.lora.rank, v.b.act, vd, vd, R, ldu, v.L);
      gemm_presplit(g.w_out, H, vd, v.b.x, H, R, true, v.L);
      if (g.lora) lora_out_end(v, g.lora, 4, v.b.act, vd, vd, H, R, ldu, v.L);
      return;
    }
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
    gdn_conv(proj, v.ld_proj, g.conv_w, sb.win, sb.w_stride, kSlotCur, next, kSkipIfStopped, bf, kSlotCur, s->P,
             ps.rows, st);
    gdn_prep(bf, kSlotCur, b, a, v.ld_proj, g.A_log, g.dt_bias, s->P, ps.rows, st, opts(v.L).tuning);
    gdn_recur(sb.S, sb.s_stride, kSlotCur, next, bf, kSlotCur, s->P, v.b.gdn_o + size_t(bp.first[i]) * vd, ps.rows,
              nullptr, direct ? kSkipIfStopped : kSkipNever, st);
  }
  gdn_out_project(v, g, R, fused);
  if (g.lora) lora_out(v, g.lora, 4, v.b.act, vd, vd, H, R, ldu, v.L);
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
  const bool split_q8 = fused && !a.lora && !any_reads_copy && a.w_out.q8_inputs() && hd % 32 == 0 &&
                        can_stage_lin(a.w_out, w, R, v.L);
  const bool split = (fused && !a.w_out.q8_inputs() && !a.lora) || split_q8;
  for (size_t i = 0; i < bp.seq.size(); ++i) {  // rotary, the K/V append and attention: each sequence's own
    const Pass& ps = bp.seq[i];
    const float* proj = v.b.proj + size_t(bp.first[i]) * v.ld_proj;
    float* q = v.b.qbuf + size_t(bp.first[i]) * w;
    float* out = split ? nullptr : v.b.act + size_t(bp.first[i]) * w;
    Scratch sc;
    Launch seq_L = v.L;
    if (split) {
      sc = slice_scratch(*v.L.scratch, bp.first[i], w, split_q8);
      seq_L.scratch = &sc;
    }
    attn_round_seq(ps, a, proj, v.ld_proj, q, out, v.b.part, seq_L, split_q8);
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
        !(nf->w_gu.q8_inputs() && (H > 2048 || H % 32 != 0))) {
      const bool next_q8 = nf->w_gu.q8_inputs();
      if (split) gemm_presplit(a.w_out, H, w, v.b.h, H, R, false, v.L, a.o_b);
      else gemm(v.b.act, w, a.w_out, H, w, v.b.h, H, R, false, v.L, a.o_b);
      norm_add_rmsnorm_split(v.b.x, H, v.b.h, H, a.post_norm.w, a.post_norm.offset, a.post_norm.eps, nullptr,
                             nf->norm.w, nf->norm.offset, nf->norm.eps, R, H, v.L, next_q8);
      res->x_staged = true;
      res->x_staged_q8 = next_q8;
      res->x_staged_moe_q8 = false;
      return;
    }
  }
  attn_out_project(v, a, R, ldu, split);
}

// The head over all the rows; each sequence's penalties and choice on its rows.
void head_rows(const BatchPass& bp, const HeadBlock& h) {
  const RowView& v = bp.v;
  flyx_seq* lead = bp.seq[0].s;
  flyx_bmodel* m = lead->m;
  const int V = h.vocab;
  cudaStream_t st = v.L.st;
  head_logits(h, v, 0, bp.rows, m->opt.kernels, false, m->opt.fusion);
  if (h.softcap > 0.f || h.logit_scale != 1.f) softcap_rows(v.logits, V, V, bp.rows, h.softcap, st, h.logit_scale);
  for (size_t i = 0; i < bp.seq.size(); ++i) {
    const Pass& ps = bp.seq[i];
    flyx_seq* s = ps.s;
    float* lg = v.logits + size_t(bp.first[i]) * V;
    if (ps.pen) penalize_rows(lg, V, V, ps.rows, s->G, s->reply, s->drafts, st);
    choose_rows(lg, V, V, ps.rows, s->P, 1, s->G, s->mask, s->cz, s->ci, s->argv, s->argi,
                v.b.choice + bp.first[i], st);
  }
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
      const Pass& ps = bp.seq[members[off]];
      Pass own = ps;
      own.v = rows_of(ps.s);
      own.v.L.st = st;
      ps.p->impl[0]->fn(own, ps.p->nodes[0], ps.p->block[0]);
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
      if (fused && can_stage_lin(l.attn_proj, H, R, L)) {
        if (!norm_ready)
          rmsnorm_split(df.dx, H, l.norm.w, l.norm.offset, l.norm.eps, R, H, L, l.attn_proj.q8_inputs(), df.dh);
        gemm_presplit(l.attn_proj, 2 * TG, H, df.ddelta, 2 * TG, R, false, L);
      } else {
        if (!norm_ready) rmsnorm(df.dx, H, l.norm.w, l.norm.offset, l.norm.eps, df.dh, H, R, H, st);
        gemm(df.dh, H, l.attn_proj, 2 * TG, H, df.ddelta, 2 * TG, R, false, L);
      }
      if (fused && can_stage_lin(l.w_qkv, H, R, L)) {
        const bool q8 = l.w_qkv.q8_inputs();
        for (size_t g = 0; g < n; ++g) {
          Scratch sc = slice_scratch(*L.scratch, int(g * B), H, q8);
          Launch seq_L = L;
          seq_L.scratch = &sc;
          grouped_conv_split(df.dh + g * B * H, H, df.ddelta + g * B * 2 * TG, 2 * TG, l.attn_base, H, Tp,
                             b.conv_group, B, seq_L, q8);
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
                                   seq_L, stage_mlp_proj, q8);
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
      if (fused && can_stage_lin(l.w_gu, H, R, L)) {
        const bool q8 = l.w_gu.q8_inputs();
        for (size_t g = 0; g < n; ++g) {
          Scratch sc = slice_scratch(*L.scratch, int(g * B), H, q8);
          Launch seq_L = L;
          seq_L.scratch = &sc;
          grouped_conv_split(df.dh + g * B * H, H, df.ddelta + g * B * 2 * TG, 2 * TG, l.mlp_base, H, Tp, b.conv_group,
                             B, seq_L, q8);
        }
        gemm_presplit(l.w_gu, 2 * I, H, df.dproj, df.ld_dproj, R, false, L);
      } else {
        for (size_t g = 0; g < n; ++g)
          grouped_conv(df.dh + g * B * H, H, df.ddelta + g * B * 2 * TG, 2 * TG, l.mlp_base, H, Tp, b.conv_group,
                       df.dhc + g * B * H, H, B, false, st);
        gemm(df.dhc, H, l.w_gu, 2 * I, H, df.dproj, df.ld_dproj, R, false, L);
      }
      if (fused) {
        swiglu_split(df.dproj, df.ld_dproj, I, R, L, l.w_down.q8_inputs());
        gemm_presplit(l.w_down, H, I, df.dtmp, H, R, false, L);
      } else {
        swiglu(df.dproj, df.ld_dproj, I, df.dact, df.ld_dact, R, st);
        gemm(df.dact, df.ld_dact, l.w_down, H, I, df.dtmp, H, R, false, L);
      }
      if (fused && j + 1 < b.layers()) {
        const auto& nl = block<DFlashLayer>(m, b.first_layer + j + 1);
        const bool stage_next = can_stage_lin(nl.attn_proj, H, R, L);
        const bool q8 = nl.attn_proj.q8_inputs();
        for (size_t g = 0; g < n; ++g) {
          Scratch sc;
          Launch seq_L = L;
          if (stage_next) {
            sc = slice_scratch(*L.scratch, int(g * B), H, q8);
            seq_L.scratch = &sc;
          }
          grouped_conv_add_rmsnorm(df.dtmp + g * B * H, H, df.ddelta + g * B * 2 * TG + TG, 2 * TG,
                                   l.mlp_base + size_t(Tp) * H, H, Tp, b.conv_group, df.dx + g * B * H, H, B, nl.norm.w,
                                   nl.norm.offset, nl.norm.eps, 0, B, df.dh + g * B * H, H, seq_L, stage_next, q8);
        }
      } else if (fused) {
        final_norm_done = true;
        const bool sel_q8 = sel_presplit && b.sel_hid.q8_inputs();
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
                                   b.norm.offset, b.norm.eps, 1, nr, norm_dst, H, seq_L, stage_sel, sel_q8);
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

void run_batch(const BatchPass& bp) {
  // Multi-stream HC models are serialized in launch_batch (runtime/runner.cpp) because slice() does not offset
  // per-sequence hc_wide/hc_norm buffers; fail loudly if that invariant is ever relaxed without updating slice().
  if (bp.seq[0].s->m->need.hc_streams > 0)
    throw std::runtime_error("run_batch: hyper-connection models must be serialized by launch_batch");
  // Drafting: batch sequences drafting on the same MtpBlock (lockstep) or DFlashBlock (grouped up to FLYX_MAX_ROWS)
  // so drafter weights are shared across sessions; other drafters and given-draft nodes run per sequence.
  const MtpBlock* mtp_blk = nullptr;
  const DFlashBlock* dflash_blk = nullptr;
  std::vector<size_t> mtp_members, dflash_members;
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
  const flyx_bmodel* bm = bp.seq[0].s->m;
  const size_t t0 = target_start(p0);
  ResState res_state{};
  for (size_t k = t0; k < p0->nodes.size(); ++k) {
    const flyx_node& n = p0->nodes[k];
    const Block* b = p0->block[k];
    const bool fused = !generic_impl(p0->impl[k]);
    const bool next_is_run =
        k + 1 < p0->nodes.size() && p0->nodes[k + 1].kind == FLYX_NODE_RUN && p0->block[k + 1] != nullptr;
    const bool next_streamed =
        next_is_run && paged::has_paged_weights(bm) && !paged::is_paged_block_dense_resident(bm, p0->nodes[k + 1].block);
    const Block* next_blk = next_is_run ? p0->block[k + 1] : nullptr;
    const bool next_fused = next_is_run && !generic_impl(p0->impl[k + 1]);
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
      if (const auto* e = std::get_if<EmbedBlock>(b)) {
        embed_rows(bp, *e);
      } else if (const auto* q = std::get_if<PerLayerInputBlock>(b)) {
        Pass all = bp.seq[0];  // row by row: every row at once
        all.rows = bp.rows;
        all.v = bp.v;
        per_layer_input_layer(all, *q);
      } else if (const auto* g = std::get_if<GdnBlock>(b)) {
        gdn_rows(bp, *g, fused);
      } else if (!n.arg0) {
        head_rows(bp, std::get<HeadBlock>(*b));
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
    // Share MTP's (but an MTP layer's on hyper-connection streams) and DFlash2's context GEMMs across all batch rows;
    // the other drafters' contexts (DSpark's per-layer K/V + Markov context update; HC MTP's; EAGLE-4's; Gemma 4's
    // assistant's) run a sequence at a time below.
    if (n.kind == FLYX_NODE_CONTEXT) {
      if (const auto* t = std::get_if<MtpBlock>(b); t && !t->has_hc) {
        mtp_context_rows(bp, *t, fused);
        continue;
      }
      if (const auto* d = std::get_if<DFlashBlock>(b)) {
        draft_context_rows(bp, *d, fused);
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
}

}  // namespace flyx::cuda
