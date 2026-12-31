// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The drafters' blocks, their context steps and the draft head's pick: DFlash2 (DFlash, DSpine), MTP, EAGLE-4, MTP on
// the target's K/V, DSpark.
#include <algorithm>
#include <cmath>

#include "backends/cuda/kernels/hc_prefill_fast.cuh"
#include "backends/cuda/regions/layer_parts.h"
#include "backends/cuda/regions/paged_row_banks.h"

namespace flyx::cuda {

// Draft head top-k / argmax dispatch (1-bit rough pick on a GGML-block, NVFP4 or bf16 head, else full draft logits).
// k > the pick's kDraftCands (a wide walk's): that many candidates scored exactly, laid out in a row's room (2 k + 1
// floats of max(V, kDraftPickFloats)); a vocabulary with less room reads the full draft logits.
void draft_head_pick(const HeadBlock& head, const float* x, int nr, int k, int* idx, float* val,
                     const DraftPickScratch& sc, const Launch& L, bool exact_1row, float* prob, float* margin) {
  const int H = head.hidden, V = head.vocab;
  const bool pick = head.coarse.bits && (k <= kDraftCands || 2 * k + 1 <= std::max(V, kDraftPickFloats));
  if (pick && head.wb.data) {
    draft_pick_blocks(x, H, head.coarse, head.wb, V, H, nr, k, idx, val, sc.logits, L, exact_1row, prob, margin);
  } else if (pick && head.wn.q) {
    draft_pick_fp4(x, H, head.coarse, head.wn.q, head.wn.s, head.wn.rs, V, H, nr, k, idx, val, sc.logits, L, exact_1row,
                   prob, margin);
  } else if (pick) {
    draft_pick(x, H, head.coarse, head.w, V, H, nr, k, idx, val, sc.logits, L, exact_1row, prob, margin);
  } else {
    draft_logits(head, x, H, sc.logits, nr, L);
    if (k == 1 && !val && !prob && !margin) argmax_rows(sc.logits, V, V, idx, nr, sc.argv, sc.argi, L.st);
    else topk_rows(sc.logits, V, V, k, idx, val, nr, L.st, sc.topv, sc.topi, sc.top_rows, prob, margin);
  }
}

// Gemma 4's clustered assistant head (E2B / E4B), a row: its centroids' logits, the tokens of its top_k best clusters
// scored by its bf16 head, their best k (ids and logits; prob and margin over those candidates), in the pick's room
// as cluster_pick_room lays it out.
void cluster_head_pick(const KvSharedMtpBlock& b, const HeadBlock& head, const float* x, int k, int* idx, float* val,
                       const DraftPickScratch& sc, const Launch& L, float* prob, float* margin) {
  // supported() refuses such a head at load
  if (!head.w || head.softcap > 0.f)
    throw std::logic_error("cuda: a clustered kv-shared MTP head not in bf16, or capped");
  const int H = head.hidden, per = head.vocab / b.n_centroids, C = b.top_k * per;
  const ClusterPickRoom room = cluster_pick_room(b.n_centroids, b.top_k, per, k);
  float* cscore = sc.logits + room.cscore;
  float* cval = sc.logits + room.cval;
  float* score = sc.logits + room.score;
  int* clusters = reinterpret_cast<int*>(sc.logits + room.clusters);
  int* cand = reinterpret_cast<int*>(sc.logits + room.cand);
  int* pos = reinterpret_cast<int*>(sc.logits + room.pos);
  gemm(x, H, b.centroids, b.n_centroids, H, cscore, b.n_centroids, 1, false, L);
  topk_rows(cscore, b.n_centroids, b.n_centroids, b.top_k, clusters, cval, 1, L.st);
  cluster_candidates(clusters, b.top_k, b.token_order, per, cand, L.st);
  gather_logits(head.w, H, cand, C, x, score, L.st);
  topk_rows(score, C, C, k, pos, val, 1, L.st, sc.topv, sc.topi, sc.top_rows, prob, margin);
  map_ids(pos, cand, k, idx, L.st);
}

bool draft_head_additive_ready(const HeadBlock& head, const Lin& extra, const SignHead& extra_coarse, int K_extra) {
  return head.coarse.bits && extra_coarse.bits && (head.wb.data || head.wn.q || head.w) &&
         (extra.w || (extra.packed() && extra.blk.size() == 1 && K_extra % 128 == 0));
}

void draft_head_pick_additive_step(const HeadBlock& head, const float* x_base, const Lin& extra,
                                   const SignHead& extra_coarse, const float* extra_bias, const float* x_extra,
                                   int K_extra, float softcap, float* cand_rows, int ld, float* scratch_add, int rows,
                                   const DSparkSeqs& seqs, int pos_add, int at, int* idx_out, const Launch& L) {
  const int H = head.hidden, V = head.vocab;
  cudaStream_t st = L.st;
  gemm_sign_rough_add(x_extra, K_extra, extra_coarse, extra_bias, V, K_extra, cand_rows, ld, rows, L);
  for (int r0 = 0, take = draft_select_rows(L, V, rows); r0 < rows; r0 += take)
    draft_select_cands(cand_rows + size_t(r0) * ld, ld, V, std::min(take, rows - r0), L);
  int* cand_i = reinterpret_cast<int*>(cand_rows);
  if (head.wb.data) {
    dots_blocks(head.wb, H, cand_i, cand_i + 2 * kDraftCandCap, cand_rows + kDraftCandCap, size_t(ld), kDraftCandCap,
                x_base, H, rows, st, &L);
  } else if (head.wn.q) {
    dots_fp4(head.wn.q, head.wn.s, head.wn.rs, H, cand_i, cand_i + 2 * kDraftCandCap, cand_rows + kDraftCandCap,
             size_t(ld), kDraftCandCap, x_base, H, rows, st, &L);
  } else {
    draft_score_bf16(x_base, H, head.w, nullptr, H, rows, cand_rows, ld, false, 0.f, st, kDraftCandCap, &L);
  }
  if (extra.w) {
    draft_score_bf16(x_extra, K_extra, extra.w, extra_bias, K_extra, rows, cand_rows, ld, true, softcap, st,
                     kDraftCandCap, &L);
  } else {
    // (dots_blocks reads its indices and writes its dots at one stride: a launch a row into scratch_add's rows.)
    for (int r = 0; r < rows; ++r) {
      const int* ci = cand_i + size_t(r) * ld;
      dots_blocks(extra.blk[0], K_extra, ci, ci + 2 * kDraftCandCap, scratch_add + size_t(r) * kDraftCandCap, 0,
                  kDraftCandCap, x_extra + size_t(r) * K_extra, K_extra, 1, st, &L);
    }
    draft_combine_cands(scratch_add, kDraftCandCap, extra_bias, softcap, rows, cand_rows, ld, st, &L);
  }
  draft_pick_topk_seqs(cand_rows, ld, rows, seqs, pos_add, at, idx_out, st);
}

// B rows of tokens (tok) embedded from E's table, then through its norm where it has one and the caller takes it
// (raw: a DFlash of a target with a normed embedding reads the table's rows alone): out (tmp: scratch).  The rows
// of a block drafter, and every row of a round of several sequences (regions/batch.cpp: run_batch).
void embed_block_rows(const EmbedBlock& E, const int* tok, float* tmp, float* out, int H, int B, cudaStream_t st,
                      bool raw) {
  if (E.has_norm && !raw) {
    embed_tokens(E, tok, tmp, B, st);
    rmsnorm(tmp, H, E.norm.w, E.norm.offset, E.norm.eps, out, H, B, H, st);
  } else {
    embed_tokens(E, tok, out, B, st);  // packed tables stay in host memory
  }
}

void block_layer(const DraftGroup& g, const DFlashBlock& b, int j, const Launch& L, bool fused,
                 std::span<const DraftNorm> last, cudaEvent_t context_join) {
  const flyx_bmodel* m = g.seq[0]->m;
  const auto& l = block<DFlashLayer>(m, b.first_layer + j);
  const DFlashLayerScratch& df = g.df;
  const int n = static_cast<int>(g.seq.size()), B = g.B, R = n * B;
  const int H = b.hidden, nh = b.nh, nkv = b.nkv, hd = b.hd, I = b.inter;
  const bool conv = b.conv();
  const int Tp = b.conv_taps, TG = b.conv_cols();
  const size_t out_conv = size_t(Tp) * H;  // a pair of convolutions' base weights: the one ahead, then the one after
  cudaStream_t st = L.st;
  const auto staged = [&](const Lin& w, int K) { return fused && can_stage_lin(w, K, R, L); };
  // w's GEMM over every row of x (null: of the rows staged for it).
  const auto project = [&](const float* x, const Lin& w, int N, float* y, int ldy) {
    if (x) gemm(x, H, w, N, H, y, ldy, R, false, L);
    else gemm_presplit(w, N, H, y, ldy, R, false, L);
  };
  // The normed rows of x that w's GEMM reads: into y (null: nowhere else) and stage's scratch, or into y alone.
  const auto norm_rows = [&](const float* x, const Norm& norm, int rows, const Lin& w, const Launch* stage, float* y) {
    if (stage) rmsnorm_split(x, H, norm.w, norm.offset, norm.eps, rows, H, *stage, w.q8_inputs(), y, lin_hi_only(w));
    else rmsnorm(x, H, norm.w, norm.offset, norm.eps, y, H, rows, H, st);
  };
  // The convolution ahead of w's GEMM, of the normed rows: what the GEMM reads (null: staged).
  const auto conv_in = [&](const float* base, const Lin& w) -> const float* {
    const bool stage = staged(w, H);
    for (int i = 0; i < n; ++i) {
      const size_t r = size_t(i) * B;
      const float *x = df.dh + r * H, *delta = df.ddelta + r * 2 * TG;
      if (stage) {
        const SlicedLaunch own(L, true, int(r), H, w.q8_inputs());
        grouped_conv_split(x, H, delta, 2 * TG, base, H, Tp, b.conv_group, B, own.L, w.q8_inputs(), lin_hi_only(w));
      } else {
        grouped_conv(x, H, delta, 2 * TG, base, H, Tp, b.conv_group, df.dhc + r * H, H, B, false, st);
      }
    }
    return stage ? nullptr : df.dhc;
  };
  // Sequence i's rows of dtmp, convolved, into its residual (without convolutions they are there), and the sum's norm
  // for w's GEMM.
  const auto add_norm = [&](int i, const float* base, const Norm& norm, const Lin& w, const DraftNorm& to) {
    const size_t r = size_t(i) * B;
    float* const x = df.dx + r * H;
    if (conv) {
      const float *y = df.dtmp + r * H, *delta = df.ddelta + r * 2 * TG + TG;
      if (fused)
        return grouped_conv_add_rmsnorm(y, H, delta, 2 * TG, base, H, Tp, b.conv_group, x, H, B, norm.w, norm.offset,
                                        norm.eps, to.from, to.rows, to.y, H, to.stage ? *to.stage : L,
                                        to.stage != nullptr, w.q8_inputs(), lin_hi_only(w));
      grouped_conv(y, H, delta, 2 * TG, base, H, Tp, b.conv_group, x, H, B, true, st);
    }
    norm_rows(x + size_t(to.from) * H, norm, to.rows, w, to.stage, to.y);
  };
  // The same for every row of every sequence, normed into dh: what w's GEMM reads (null: staged).
  const auto conv_out = [&](const float* base, const Norm& norm, const Lin& w) -> const float* {
    const bool stage = staged(w, H);
    for (int i = 0; i < n; ++i) {
      const SlicedLaunch own(L, stage, i * B, H, w.q8_inputs());
      add_norm(i, base, norm, w, {0, B, df.dh + size_t(i) * B * H, stage ? &own.L : nullptr});
    }
    return stage ? nullptr : df.dh;
  };

  const int nqkv = (nh + 2 * nkv) * hd;
  if (conv) {
    const bool stage = staged(l.attn_proj, H);
    if (j == 0) norm_rows(df.dx, l.norm, R, l.attn_proj, stage ? &L : nullptr, df.dh);  // later: the layer before's
    project(stage ? nullptr : df.dh, l.attn_proj, 2 * TG, df.ddelta, 2 * TG);
    project(conv_in(l.attn_base, l.w_qkv), l.w_qkv, nqkv, df.dproj, df.ld_dproj);
  } else {
    norm_project(df.dx, df.dh, df.dproj, df.ld_dproj, R, l.norm, l.w_qkv, nqkv, H, L, staged(l.w_qkv, H));
  }
  const bool split_o_q8 = l.w_o.q8_inputs() && hd % 32 == 0 && staged(l.w_o, nh * hd);
  const bool split_o = (fused && !l.w_o.q8_inputs() && (nh * hd) % 64 == 0) || split_o_q8;
  for (int i = 0; i < n; ++i) {
    flyx_seq* s = g.seq[size_t(i)];
    const size_t r = size_t(i) * B;
    const KvRef kvr = s->kv[size_t(b.kv)].draft_ref(j);
    float* const q = df.dq + r * nh * hd;
    attn_prep(df.dproj + r * df.ld_dproj, df.ld_dproj, 0, nh * hd, (nh + nkv) * hd, l.q_norm.w, l.k_norm.w,
              l.q_norm.offset, l.q_norm.eps, b.theta, hd, nh, nkv, hd, B, s->P, kPosPosition, false, q, kvr, st, 0,
              nullptr, 0, MRoPE{}, nullptr, nullptr, 0.f, nullptr, &L);
    if (j == 0 && context_join) CK(cudaStreamWaitEvent(st, context_join, 0));  // the context's K and V
    const SlicedLaunch own(L, split_o, int(r), nh * hd, split_o_q8);
    attention(q, kvr, nh, nkv, hd, B, b.causal, b.causal ? 0 : B, 1.f / std::sqrt(float(hd)), s->P, nullptr, 0,
              split_o ? nullptr : df.dact + r * df.ld_dact, df.ld_dact, g.part, kRoundSplits, own.L, 0, b.window,
              nullptr, nullptr, FlashForms{}, split_o_q8);
  }
  float* const y = conv ? df.dtmp : df.dx;  // without convolutions the projections add into the residual
  if (split_o) gemm_presplit(l.w_o, H, nh * hd, y, H, R, !conv, L);
  else gemm(df.dact, df.ld_dact, l.w_o, H, nh * hd, y, H, R, !conv, L);

  const float* gu_x = nullptr;  // the gate|up GEMM's input (null: staged)
  if (conv) {
    project(conv_out(l.attn_base + out_conv, l.post_norm, l.mlp_proj), l.mlp_proj, 2 * TG, df.ddelta, 2 * TG);
    gu_x = conv_in(l.mlp_base, l.w_gu);
  } else {
    const bool stage = staged(l.w_gu, H);
    if (!stage) gu_x = df.dh;
    norm_rows(df.dx, l.post_norm, R, l.w_gu, stage ? &L : nullptr, stage ? nullptr : df.dh);
  }
  if (fused) {
    mlp_glu_down(gu_x, H, l.w_gu, l.w_down, H, I, df.dproj, df.ld_dproj, y, H, R, !conv, FLYX_MOE_SWIGLU, false, L);
  } else {
    gemm(gu_x, H, l.w_gu, 2 * I, H, df.dproj, df.ld_dproj, R, false, L);
    swiglu(df.dproj, df.ld_dproj, I, df.dact, df.ld_dact, R, st);
    gemm(df.dact, df.ld_dact, l.w_down, H, I, y, H, R, !conv, L);
  }
  if (j + 1 == b.layers()) {
    for (int i = 0; i < static_cast<int>(last.size()); ++i)
      add_norm(i, l.mlp_base + out_conv, b.norm, b.sel_hid, last[size_t(i)]);
  } else if (conv) {
    const auto& next = block<DFlashLayer>(m, b.first_layer + j + 1);
    conv_out(l.mlp_base + out_conv, next.norm, next.attn_proj);
  }
}

// DSpine (backend_abi.h flyx_dspine_block, ops/dspine/ref.h): the rows the round's drafts need (no row reads a row
// after it: a block of fewer rows drafts the same first drafts), each layer a Qwen3 layer attending causally (within
// the window) then the bridge's write; the head's candidates for the rows after the anchor; and the walk, which redoes
// the last write with the drafted token's code: every sender's message at once (the anchor's and every candidate's but
// the last row's), its scores against the next row's candidates, the chain through the picks.
void dspine_block(flyx_seq* s, const DFlashBlock& b, int width, const Launch& L, bool fused) {
  auto& df = s->drafter.block.dflash;
  const auto* m = s->m;
  const auto& E = block<EmbedBlock>(m, b.embed);
  const auto& head = block<HeadBlock>(m, b.head);
  const DSpineBridge& br = b.dspine;
  auto& d = s->drafter.block.dspine;
  const int B = std::min(b.block, width + 1), nr = B - 1;
  const int H = b.hidden, C = br.code, R = br.rank, K = b.sel_topk, senders = 1 + (nr - 1) * K;
  cudaStream_t st = L.st;
  build_rows(s->P, nullptr, b.mask_token, s->dtok, B, st);
  embed_block_rows(E, s->dtok, df.dh, df.dx, H, B, st);
  for (int j = 0; j < b.layers(); ++j) {
    const auto& l = block<DFlashLayer>(m, b.first_layer + j);
    block_layer({{&s, 1}, B, df, s->own.part}, b, j, L, fused);
    // The bridge's write; the last one's rows before it, their rms and gate projections are what the walk redoes.
    const bool last = j == b.layers() - 1;
    dspine_normalize(df.dx, H, br.eps, B, df.dh, d.rms, st);
    gemm(df.dh, H, l.read, C, H, d.codes, C, B, false, L);
    dspine_codes(d.codes, C, br.codebook, s->P, br.eps, B, st);
    gemm(d.codes, C, br.packed, 3 * R, C, d.gates, 3 * R, B, false, L);
    dspine_message(d.gates, R, br.gate_bias, B, d.msg, last ? d.g : nullptr, st);
    gemm(d.msg, R, l.write, H, R, df.dtmp, H, B, false, L);
    dspine_apply(df.dx, df.dtmp, d.rms, H, B, last ? d.before : nullptr, st);
  }
  rmsnorm(df.dx + H, H, b.norm.w, b.norm.offset, b.norm.eps, df.dh, H, nr, H, st);
  draft_head_pick(head, df.dh, nr, K, s->cand, s->unary, s, L, s->draft_prob, s->draft_margin);
  // The walk's GEMMs, up to (block - 1) topk rows: a round's kernel, every 64 rows at once in one launch, each row's
  // inputs as three bf16 parts (float32's precision: the scores' differences are a message's against another's; bf16
  // inputs moved them by 5e-4 of a score, more than a near tie).
  Launch walk = L;
  walk.round_rows = true;
  if (head.wb.data) embed_blocks(s->cand, head.wb, H, d.heads, nr * K, st);  // a packed head's rows as float32
  else if (head.wn.q) embed_fp4(s->cand, head.wn.q, head.wn.s, head.wn.rs, H, d.heads, nr * K, st);  // an NVFP4 head's
  dspine_heads(s->cand, head.wb.data || head.wn.q ? nullptr : head.w, b.norm.w, d.before, H, K, nr * K, d.heads,
               d.base, st);
  gemm(d.heads, H, br.write_t, R, H, d.tg, R, nr * K, false, walk);
  dspine_senders(s->P, s->cand, br.codebook, C, senders, d.codes, st);
  gemm(d.codes, C, br.pv, 2 * R, C, d.gates, 2 * R, senders, false, walk);
  dspine_scores(d.g, d.gates, br.gate_bias, d.tg, d.base, d.rms, R, K, senders, d.pick, st);
  dspine_walk(s->P, s->cand, d.pick, K, std::min(width, nr), s->oracle, s->drafts, st);
}

void draft_block(flyx_seq* s, const DFlashBlock& b, int width, const Launch& L, bool tree, bool fused) {
  if (b.dspine) {
    if (tree) throw std::logic_error("cuda: DSpine drafts chains, not trees");  // lower refuses its tree rounds
    // The block joins no step beside it: kept_context_rows runs a DSpine round's ahead.
    if (s->kept_beside) throw std::logic_error("cuda: a DSpine round's context step runs ahead of its block");
    return dspine_block(s, b, width, L, fused);
  }
  // The round's context step where it runs beside the drafting (kept_context_rows): joined ahead of the first
  // attention, the first kernel that reads its K and V.
  const cudaEvent_t context_join = s->kept_beside ? L.side->join : nullptr;
  s->kept_beside = false;
  auto& df = s->drafter.block.dflash;
  const auto* m = s->m;
  const auto& E = block<EmbedBlock>(m, b.embed);
  const auto& head = block<HeadBlock>(m, b.head);
  // A chain wider than the block drafts from a wider block: width + 1 mask rows in one pass (basalt's wide block;
  // the drafter attends within its block both ways, or causally, at any count); from the anchor's row (draft_from 0)
  // every row drafts, so width rows.  Trees keep the block they were made for.
  const int off = b.draft_from;
  const int B = tree ? b.block : std::min(FLYX_MAX_ROWS, std::max(b.block, width + off));
  const int nr = std::min(width, B - off);
  const int H = b.hidden;
  cudaStream_t st = L.st;
  build_rows(s->P, nullptr, b.mask_token, s->dtok, B, st);
  embed_block_rows(E, s->dtok, df.dh, df.dx, H, B, st, b.embed_raw);
  // Selector hidden projection (when present and not unit_hid):
  // - Q8_0 on L.side->st with glu_inputs(side_scratch) overlaps draft_head_pick with disjoint scratch (q8_glu +
  //   side_parts/side_count vs draft_head_pick's planes + q8).
  // - BF16/NVFP4 on L.side->st with planes_scratch(side_scratch, df.dproj) overlaps draft_head_pick with disjoint
  //   planes (df.dproj is dead after the final layer's w_down and never touched by draft_head_pick; side_scratch
  //   clears fp4_parts so NVFP4 TMA runs whole tiles with bit-identical results; neither uses side_parts/side_count).
  // - Otherwise when stageable, stage alongside b.norm and run gemm_presplit before draft_head_pick.
  const bool has_sel_hid = b.selector() && !b.unit_hid;
  const bool sel_side_base = fused && has_sel_hid && L.side && L.side->st && opts(L).side_stream && L.scratch &&
                             can_stage_lin(b.sel_hid, H, nr, L);
  const bool sel_side_q8 = sel_side_base && b.sel_hid.q8_inputs() && b.sel_rank <= kSideColumns &&
                           L.scratch->q8_glu && L.scratch->side_parts;
  const bool sel_side_planes = sel_side_base && !b.sel_hid.packed() && df.dproj &&
                               (reinterpret_cast<uintptr_t>(df.dproj) & 15u) == 0 &&
                               size_t(B) * size_t(df.ld_dproj) * sizeof(float) >=
                                   size_t(3) * size_t(nr) * size_t(H) * sizeof(bf16);
  const bool sel_side = sel_side_q8 || sel_side_planes;
  const bool sel_presplit = fused && has_sel_hid && !sel_side && can_stage_lin(b.sel_hid, H, nr, L);
  const Scratch sel_side_scr =
      sel_side_q8       ? glu_inputs(side_scratch(*L.scratch))
      : sel_side_planes ? planes_scratch(side_scratch(*L.scratch), reinterpret_cast<bf16*>(df.dproj), nr, H)
                        : Scratch{};
  Launch L_sel_stage = L;
  if (sel_side) L_sel_stage.scratch = &sel_side_scr;
  // Rows draft_from.. predict tokens (width of them): unary top-k from the target head, then the selector walk (or
  // tree).  The layers run all B rows, the norm after them and the head only the rows whose drafts are used.
  const DraftNorm drafts{off, nr, df.dh, sel_side ? &L_sel_stage : sel_presplit ? &L : nullptr};
  for (int j = 0; j < b.layers(); ++j)
    block_layer({{&s, 1}, B, df, s->own.part}, b, j, L, fused, {&drafts, 1}, context_join);
  if (sel_presplit) gemm_presplit(b.sel_hid, b.sel_rank, H, s->hid, b.sel_rank, nr, false, L);
  if (sel_side) {
    Launch on = L_sel_stage;
    on.st = L.side->st;
    on.side = nullptr;
    CK(cudaEventRecord(L.side->fork, st));
    CK(cudaStreamWaitEvent(on.st, L.side->fork, 0));
    gemm_presplit(b.sel_hid, b.sel_rank, H, s->hid, b.sel_rank, nr, false, on);
    CK(cudaEventRecord(L.side->join, on.st));
  }
  // The selector's walk and tree write each draft's confidence (a tree's: its edge probability); the head's own pick
  // writes it where no selector follows.
  const bool sel_prob = tree || b.selector();
  draft_head_pick(head, df.dh, nr, b.sel_topk, s->cand, s->unary, s, L, sel_prob ? nullptr : s->draft_prob,
                  sel_prob ? nullptr : s->draft_margin);
  if (sel_side) CK(cudaStreamWaitEvent(st, L.side->join, 0));
  // no sel_hid: the selector's score with a unit gate; no selector (rank 0): the head's logits alone
  const float* hid = b.unit_hid ? b.unit_hid : s->hid;
  if (has_sel_hid && !sel_side && !sel_presplit)
    gemm(df.dh, H, b.sel_hid, b.sel_rank, H, s->hid, b.sel_rank, nr, false, L);
  if (tree)
    selector_tree(s->P, s->cand, s->unary, b.sel_topk, hid, b.sel_rank, b.sel_pred, b.sel_succ, width, nr,
                  s->oracle, s->drafts, s->tree, st, b.softcap, b.softcap_mode, s->tree_cal_dev, s->draft_prob,
                  s->draft_margin, s->walk_table(b));
  else
    selector_walk(s->P, s->cand, s->unary, b.sel_topk, hid, b.sel_rank, b.sel_pred, b.sel_succ, width, s->oracle,
                  s->drafts, st, b.softcap, b.softcap_mode, s->G, sel_prob ? s->draft_prob : nullptr,
                  sel_prob ? s->draft_margin : nullptr, s->walk_table(b));
}

namespace {

// A DSA attention of an MTP draft step, its row at P->position + pos_offset, from the session's own rows (w_in's in
// proj, attn_prep's queries in qbuf, dsa_inputs' in index_proj): its key cached, then the attention over the positions
// its selection picks, as a round's row of attn_layer (the same kernels and splits).  The cache is whole, on the device
// (mtp_part, and no drafter's K/V goes to host memory).  staged: the output in 8 bits where the out projection's
// gemm_presplit reads it (own.act then scratch), else in own.act.
void mtp_draft_dsa(flyx_seq* s, const AttnBlock& a, const KvBuf& kv, int pos_offset, const Launch& L, bool staged) {
  if (kv.kq || kv.vk || kv.ring) throw std::logic_error("cuda: an MTP layer's DSA over a cache that is not whole");
  const RowBufs& own = s->own;
  const int nh = a.nh, hd = a.hd;
  params_at(s->P, s->P_shift, pos_offset, L.st);
  const QsaPassTiling tiling = qsa_pass_tiling(s->cap / s->m->need.index_group + 1, s->index_tile,
                                               s->index_scores_bytes, s->index_selected_cap, a.group, s->cap, false);
  indexed_attention(sparse_index(a, nullptr, own.index_proj, own.proj, s->ld_proj), own.index_proj,
                    s->index_bufs.at(a.index_state).ref(), s->index_scores, tiling.stride, s->index_selected,
                    own.qbuf, kv.ref(), nh, a.nkv, hd, a.gate ? own.proj + a.gate_off() : nullptr, s->ld_proj, own.act, 1,
                    s->P_shift, nullptr, L.st, tiling.score_tile, own.part, kQsaDecodeSplits, false,
                    s->index_select_scratch, nullptr, qsa_decode_tc(L), tiling.attend_tile, &L, staged);
}

}  // namespace

// One MTP draft step's attention for one sequence, the step's row at P->position + pos_offset: its key and value
// written, then attention over what the sequence keeps of the cache (its low-bit copy, its gathered window, or all
// of it; a DSA layer's, the positions its indexer picks: mtp_draft_dsa, on the session's own rows alone).  out null:
// the result stays in the split scratch for a fused output projection (gemm_presplit).
void mtp_draft_attention(flyx_seq* s, const AttnBlock& a, const KvBuf& kv, int pos_offset, const float* proj,
                         int ld_proj, float* q, float* out, float* part, const Launch& L, bool split_q8) {
  auto& sd = s->drafter.step;
  const int nh = a.nh, nkv = a.nkv, hd = a.hd;
  const float* gate = a.gate ? proj + a.gate_off() : nullptr;
  attn_prep(proj, ld_proj, 0, a.k_off(), a.v_off(), a.q_norm.w, a.k_norm.w, a.q_norm.offset,
            a.q_norm.eps, a.theta, a.rot, nh, nkv, hd, 1, s->P, kPosPosition, false, q, kv.ref(), L.st, pos_offset,
            nullptr, 0, a.mrope(), nullptr, nullptr, 0.f, nullptr, &L);
  s->stage_before(kv, pos_offset, 1, L.st);
  if (a.dsa()) {
    mtp_draft_dsa(s, a, kv, pos_offset, L, split_q8);
  } else if (kv.kq) {  // its copy of every position, the last ones exact
    if (split_q8) throw std::logic_error("cuda: low-bit copy MTP attention does not stage 8-bit inputs");
    params_at(s->P, sd.P_window, pos_offset, L.st);
    attention_strata(q, kv.ref(), sd.mtp_strata, nh, nkv, hd, 1, 1.f / std::sqrt(float(hd)), sd.P_window, gate,
                     ld_proj, out, nh * hd, part, kMtpStrataSplits, L, 0, nullptr, s->P);
  } else if (kv.window > 0) {  // its last positions, gathered
    kv_window(kv.ref(), sd.mtp_window, nkv, hd, kv.window, s->P, sd.P_window, pos_offset, L.st);
    // Not a programmatic dependent: the attention kernels read a row's position before they wait for the kernel
    // before, and that kernel (kv_window) wrote it.
    KernelOptions in_order = *L.opt;
    in_order.pdl = false;
    Launch after = L;
    after.opt = &in_order;
    attention(q, sd.mtp_window, nh, nkv, hd, 1, true, 0, 1.f / std::sqrt(float(hd)), sd.P_window, gate, ld_proj,
              out, nh * hd, part, kRoundSplits, after, pos_offset, 0, nullptr, nullptr, FlashForms{}, split_q8);
  } else {
    attention(q, kv.staged(), nh, nkv, hd, 1, true, 0, 1.f / std::sqrt(float(hd)), s->P, gate, ld_proj, out, nh * hd,
              part, kRoundSplits, L, pos_offset, 0, nullptr, nullptr, FlashForms{}, split_q8);
  }
}

// MTP: one layer from (target hidden, next token) pairs, see python/reference/flyx_ref/mtp.py.
// Draft step i runs at position P->position - 1 + i.
void mtp_draft(const Pass& ps, const MtpBlock& b, int width, bool fused, int start) {
  auto* s = ps.s;
  auto& sd = s->drafter.step;
  const auto& L = ps.v.L;
  const auto* m = s->m;
  const auto& E = block<EmbedBlock>(m, b.embed);
  const auto& head = block<HeadBlock>(m, b.head);
  const auto& a = block<AttnBlock>(m, b.attn);
  const KvBuf& kv = s->kv[size_t(a.kv)];
  const RowBufs& own = s->own;
  const int H = a.hidden, nh = a.nh, hd = a.hd;
  // (a DSA layer's attention writes 8-bit inputs only, where it runs in splits: attn_layer's rule)
  const bool split_o_q8 = fused && !kv.kq && a.w_out.q8_inputs() && hd % 32 == 0 &&
                          can_stage_lin(a.w_out, nh * hd, 1, L) &&
                          (!a.dsa() || qsa_decode_splits(a.budget / a.group, a.group, kQsaDecodeSplits) > 1);
  const bool split_o = (fused && !a.dsa() && !a.w_out.q8_inputs() && (nh * hd) % 64 == 0) || split_o_q8;
  const int K = std::min(ops::kMtpCands, head.vocab);
  cudaStream_t st = L.st;
  if (start == 0) build_rows(s->P, nullptr, 0, sd.mtok, 1, st);  // mtok[0] = anchor
  ResState mres{};
  Pass mp{};
  mp.s = s;
  mp.rows = 1;
  mp.round = true;
  mp.v = rows_of(s);
  mp.v.L = L;
  mp.direct_expert_epoch = ps.direct_expert_epoch;  // a round graph's experts read at their groups' addresses
  if (b.has_hc) {
    const auto& hc_attn = block<HcBlock>(m, b.hc_attn);
    const auto& hc_ffn = block<HcBlock>(m, b.hc_ffn);
    const auto& hc_head = block<HcBlock>(m, b.hc_head);
    const int C = hc_attn.streams;
    mp.res = &mres;
    for (int i = start; i < width; ++i) {
      if (E.blk.data) embed_blocks(sd.mtok + i, E.blk, H, own.h, 1, st);
      mtp_gather(s->P, kPosPosition, false, i == 0 ? nullptr : sd.mg, s->ring, nullptr, 0, sd.mtok + i, E.table, own.h,
                 b.norm_emb.w, b.norm_hidden.w, b.norm_emb.offset, b.norm_emb.eps, H, 1, own.mcat, st, C, 0);
      gemm(own.mcat, 2 * H, b.fc, H, 2 * H, own.hc_wide, H, C, false, L);
      mp.next_block = &m->blocks[size_t(b.attn)];
      mp.next_fused = fused;
      hc_layer(mp, hc_attn, fused);
      if (fused && mres.x_staged && mres.x_staged_q8 == a.w_in.q8_inputs() && can_stage_lin(a.w_in, H, 1, L))
        gemm_presplit(a.w_in, a.n_in(), H, own.proj, s->ld_proj, 1, false, L);
      else
        gemm(own.x, H, a.w_in, a.n_in(), H, own.proj, s->ld_proj, 1, false, L);
      mres.x_staged = false;
      mres.x_staged_moe_q8 = false;
      mtp_draft_attention(s, a, kv, i - 1, own.proj, s->ld_proj, own.qbuf, split_o ? nullptr : own.act, own.part, L,
                          split_o_q8);
      if (split_o) gemm_presplit(a.w_out, H, nh * hd, own.x, H, 1, false, L);
      else gemm(own.act, nh * hd, a.w_out, H, nh * hd, own.x, H, 1, false, L);
      if (fused) {
        mres.pending_hc_scatter = true;
        mres.pending_hc_streams = C;
        mres.pending_hc_hidden = H;
        mres.pending_hc_wide_copy = nullptr;
      } else {
        hc_rows(FLYX_HC_SCATTER, own.x, own.hc_wide, nullptr, own.hc_inject, nullptr, 1, C, H, st);
      }
      mp.next_block = &m->blocks[size_t(b.mlp)];
      mp.next_fused = fused;
      hc_layer(mp, hc_ffn, fused);
      if (const auto* f_moe = std::get_if<MoeBlock>(&m->blocks[size_t(b.mlp)])) {
        mp.cur_block = b.mlp;
        moe_layer(mp, *f_moe, fused);
        mp.cur_block = -1;
      } else {
        const auto& f = block<MlpBlock>(m, b.mlp);
        if (fused && mres.x_staged && mres.x_staged_q8 == f.w_gu.q8_inputs() && can_stage_lin(f.w_gu, H, 1, L))
          gemm_presplit(f.w_gu, 2 * f.inter, H, own.proj, s->ld_proj, 1, false, L);
        else
          gemm(own.x, H, f.w_gu, 2 * f.inter, H, own.proj, s->ld_proj, 1, false, L);
        mres.x_staged = false;
        mres.x_staged_moe_q8 = false;
        swiglu(own.proj, s->ld_proj, f.inter, own.act, s->ld_act, 1, st);
        gemm(own.act, s->ld_act, f.w_down, H, f.inter, own.x, H, 1, false, L);
      }
      // Update sd.mg unconditionally: adaptive rounds invoke mtp_draft in segments and the next segment reads sd.mg.
      if (fused) {
        mres.pending_hc_scatter = true;
        mres.pending_hc_streams = C;
        mres.pending_hc_hidden = H;
        mres.pending_hc_wide_copy = sd.mg;
      } else {
        hc_rows(FLYX_HC_SCATTER, own.x, own.hc_wide, nullptr, own.hc_inject, nullptr, 1, C, H, st, sd.mg);
      }
      mp.next_block = nullptr;
      mp.next_fused = false;
      hc_layer(mp, hc_head, fused);
      const float* head_in = own.x;
      if (b.norm.w) {
        rmsnorm(own.x, H, b.norm.w, b.norm.offset, b.norm.eps, own.h, H, 1, H, st);
        head_in = own.h;
      }
      draft_head_pick(head, head_in, 1, K, sd.mcand, sd.mval, s, L, s->draft_prob + i, s->draft_margin + i);
      mtp_choose(s->P, s->G, s->reply.count, sd.mcand, sd.mval, K, head.vocab, i, sd.mtok, st);
      mtp_oracle(s->P, s->oracle, i, sd.mtok, st);
    }
    settle_experts(mp);
    copy_ints(sd.mtok + 1 + start, s->drafts + start, width - start, st);
    return;
  }
  // Its FFN is an MLP or an MoE block, a round's row of moe_layer's over the step's residual mx (the MLP beside its
  // experts there too).  With has_side the MoE routes from side_norm of the layer's input, written before the attention
  // adds to it; else from its own norm of the row after the attention.
  const auto* f = std::get_if<MlpBlock>(&m->blocks[size_t(b.mlp)]);
  const auto* f_moe = std::get_if<MoeBlock>(&m->blocks[size_t(b.mlp)]);
  mp.v.b.x = own.mx;
  // The drafter's side read can start expert transfers before attention, just as a target layer's can.
  // Its last transfers must finish here, before the verification pass uses the shared cache.
  if (b.has_side && f_moe && !f_moe->post_conv && !ps.batch) mp.res = &mres;
  for (int i = start; i < width; ++i) {
    if (E.blk.data) embed_blocks(sd.mtok + i, E.blk, H, own.h, 1, st);  // own.h is free until the layer's norm
    mtp_gather(s->P, kPosPosition, false, i == 0 ? nullptr : sd.mg, s->ring, nullptr, 0, sd.mtok + i, E.table, own.h,
               b.norm_emb.w, b.norm_hidden.w, b.norm_emb.offset, b.norm_emb.eps, H, 1, own.mcat, st);
    gemm(own.mcat, 2 * H, b.fc, H, 2 * H, own.mx, H, 1, false, L);
    if (b.has_side) {
      rmsnorm(own.mx, H, b.side_norm.w, b.side_norm.offset, b.side_norm.eps, own.side, H, 1, H, st);
      if (f_moe && moe_route_ahead(mp, *f_moe, fused)) mp.routed_ahead = f_moe;  // its copies beside the attention
    }
    norm_project(own.mx, own.h, own.proj, s->ld_proj, 1, a.norm, a.w_in, a.n_in(), H, L, fused);
    if (a.dsa()) dsa_inputs(mp.v, a, own.mx, 1);
    mtp_draft_attention(s, a, kv, i - 1, own.proj, s->ld_proj, own.qbuf, split_o ? nullptr : own.act, own.part, L,
                        split_o_q8);
    if (split_o) gemm_presplit(a.w_out, H, nh * hd, own.mx, H, 1, true, L);
    else gemm(own.act, nh * hd, a.w_out, H, nh * hd, own.mx, H, 1, true, L);
    if (f_moe) {
      mp.cur_block = b.mlp;
      moe_layer(mp, *f_moe, fused);
      mp.cur_block = -1;
    } else {
      mlp_body(own.mx, *f, 1, own.h, own.proj, s->ld_proj, own.act, s->ld_act, L, fused);
    }
    mp.routed_ahead = nullptr;
    rmsnorm(own.mx, H, b.norm.w, b.norm.offset, b.norm.eps, sd.mg, H, 1, H, st);
    // the head's best kMtpCands (at most its vocabulary), then the draft: the best, or sampling the one coupled to the
    // target's noise
    draft_head_pick(head, sd.mg, 1, K, sd.mcand, sd.mval, s, L, s->draft_prob + i, s->draft_margin + i);
    mtp_choose(s->P, s->G, s->reply.count, sd.mcand, sd.mval, K, head.vocab, i, sd.mtok, st);
    mtp_oracle(s->P, s->oracle, i, sd.mtok, st);
  }
  settle_experts(mp);
  copy_ints(sd.mtok + 1 + start, s->drafts + start, width - start, st);
}

// EAGLE-4: one layer a draft step from (h, the token before), see python/reference/flyx_ref/eagle4.py.  Draft step i
// runs at position P->position - 1 + i: h is the ring's at P->position - 1 for the first step, the step before's
// normed output (StepDrafterScratch::mg) after it.
void eagle4_draft(flyx_seq* s, const Eagle4Block& b, int width, const Launch& L, bool fused, int start) {
  auto& sd = s->drafter.step;
  const auto* m = s->m;
  const auto& E = block<EmbedBlock>(m, b.embed);
  const AttnBlock& a = b.attn;
  const KvBuf& kv = s->kv[size_t(a.kv)];
  const RowBufs& own = s->own;
  const int H = b.hidden, nh = a.nh, nkv = a.nkv, hd = a.hd, V = b.vocab;
  const int ld = std::max(V, kDraftPickFloats);
  const int K = std::min(ops::kMtpCands, V);
  cudaStream_t st = L.st;
  if (start == 0) build_rows(s->P, nullptr, 0, sd.mtok, 1, st);  // mtok[0] = anchor
  for (int i = start; i < width; ++i) {
    if (E.blk.data) embed_blocks(sd.mtok + i, E.blk, H, own.h, 1, st);  // own.h is free until the step's norm
    // [in_norm(embed[token]) | hidden_norm(h)], and h itself: the residual the attention and MLP add to
    mtp_gather(s->P, kPosPosition, false, i == 0 ? nullptr : sd.mg, s->ring, nullptr, 0, sd.mtok + i, E.table, own.h,
               b.in_norm.w, b.hidden_norm.w, b.in_norm.offset, b.in_norm.eps, H, 1, own.mcat, st);
    pair_hidden(s->P, kPosPosition, i == 0 ? nullptr : sd.mg, s->ring, H, own.mx, st);
    gemm(own.mcat, 2 * H, a.w_in, a.n_in(), 2 * H, own.proj, s->ld_proj, 1, false, L);
    attn_prep(own.proj, s->ld_proj, 0, a.k_off(), a.v_off(), nullptr, nullptr, 0.f, 0.f, a.theta,
              a.rot, nh, nkv, hd, 1, s->P, kPosPosition, false, own.qbuf, kv.ref(), st, i - 1, nullptr, 0,
              a.mrope(), nullptr, nullptr, 0.f, nullptr, &L);
    s->stage_before(kv, i - 1, 1, st);
    attention(own.qbuf, kv.staged(), nh, nkv, hd, 1, true, 0, 1.f / std::sqrt(float(hd)), s->P, nullptr, 0, own.act,
              nh * hd, own.part, kRoundSplits, L, i - 1, b.window);
    gemm(own.act, nh * hd, a.w_out, H, nh * hd, own.mx, H, 1, true, L);
    mlp_body(own.mx, b.mlp, 1, own.h, own.proj, s->ld_proj, own.act, s->ld_act, L, fused);
    rmsnorm(own.mx, H, b.norm.w, b.norm.offset, b.norm.eps, sd.mg, H, 1, H, st);
    // The candidate head: its low-rank scores over the vocabulary, their n_cands best scored exactly by the head, the
    // best kMtpCands of those; then the draft as MTP's (mtp_choose).
    gemm(sd.mg, H, b.cand_down, b.cand_rank, H, sd.ez, b.cand_rank, 1, false, L);
    gemm(sd.ez, b.cand_rank, b.cand_up, V, b.cand_rank, s->logits, ld, 1, false, L);
    draft_pick_rough(sd.mg, H, b.head, V, H, 1, b.n_cands, K, sd.mcand, sd.mval, s->logits, L,
                     s->draft_prob + i, s->draft_margin + i);
    mtp_choose(s->P, s->G, s->reply.count, sd.mcand, sd.mval, K, V, i, sd.mtok, st);
    mtp_oracle(s->P, s->oracle, i, sd.mtok, st);
  }
  copy_ints(sd.mtok + 1 + start, s->drafts + start, width - start, st);
}

int eagle4_tree_steps(const flyx_bmodel* m, int width) {
  const int beam = m->opt.eagle4_beam;
  // by default two steps for every three drafts (15: 10 steps, deeper than its trunk of kEagleTrunk; Qwen3.8-27B's
  // EAGLE-4 at beam 4 verified as many tokens a round as at 12 steps, the steps cheaper)
  const int steps = m->opt.eagle4_steps > 0 ? m->opt.eagle4_steps : 2 * width / 3;
  // the nodes: the root and beam a step; enough of them for the width
  return std::max(std::min(steps, (kEagleSlots - 1) / beam), (width + beam - 1) / beam);
}

// One step of the layer on `rows` rows (tokens tok, hidden inputs h [rows][H]) at depth d: their K/V to the slots of
// their nodes f0 .. f0 + rows - 1 (P->position - 1 + node), their attention by the tree (nullptr: the root's row, a
// chain's), their normed outputs to g [rows][H], their `beam` best candidates to cand / val, the best's probability to
// prob.
static void eagle4_tree_step(flyx_seq* s, const Eagle4Block& b, const int* tok, const float* h, int rows, int f0,
                             const TreeRows* prep, const TreeRows* att, float* g, int kc, const Launch& L,
                             bool fused) {
  auto& sd = s->drafter.step;
  const auto* m = s->m;
  const auto& E = block<EmbedBlock>(m, b.embed);
  const AttnBlock& a = b.attn;
  const KvBuf& kv = s->kv[size_t(a.kv)];
  const RowBufs& own = s->own;
  const int H = b.hidden, nh = a.nh, nkv = a.nkv, hd = a.hd, V = b.vocab;
  const int ld = std::max(V, kDraftPickFloats);
  cudaStream_t st = L.st;
  if (E.blk.data) embed_blocks(tok, E.blk, H, own.h, rows, st);
  mtp_gather(s->P, kPosPosition, false, h, s->ring, h + H, H, tok, E.table, own.h, b.in_norm.w, b.hidden_norm.w,
             b.in_norm.offset, b.in_norm.eps, H, rows, own.mcat, st);
  CK(cudaMemcpyAsync(own.mx, h, size_t(rows) * H * sizeof(float), cudaMemcpyDeviceToDevice, st));
  gemm(own.mcat, 2 * H, a.w_in, a.n_in(), 2 * H, own.proj, s->ld_proj, rows, false, L);
  attn_prep(own.proj, s->ld_proj, 0, a.k_off(), a.v_off(), nullptr, nullptr, 0.f, 0.f, a.theta, a.rot,
            nh, nkv, hd, rows, s->P, kPosPosition, false, own.qbuf, kv.ref(), st, f0 - 1, prep, 0,
            a.mrope(), nullptr, nullptr, 0.f, nullptr, &L);
  attention(own.qbuf, kv.ref(), nh, nkv, hd, rows, true, 0, 1.f / std::sqrt(float(hd)), s->P, nullptr, 0, own.act,
            nh * hd, own.part, kRoundSplits, L, att ? -1 : f0 - 1, b.window, att);
  gemm(own.act, nh * hd, a.w_out, H, nh * hd, own.mx, H, rows, true, L);
  mlp_body(own.mx, b.mlp, rows, own.h, own.proj, s->ld_proj, own.act, s->ld_act, L, fused);
  rmsnorm(own.mx, H, b.norm.w, b.norm.offset, b.norm.eps, g, H, rows, H, st);
  gemm(g, H, b.cand_down, b.cand_rank, H, sd.ez, b.cand_rank, rows, false, L);
  gemm(sd.ez, b.cand_rank, b.cand_up, V, b.cand_rank, s->logits, ld, rows, false, L);
  draft_pick_rough(g, H, b.head, V, H, rows, b.n_cands, kc, sd.ecand, sd.eval, s->logits, L, sd.eprob);
}

void eagle4_draft_tree(flyx_seq* s, const Eagle4Block& b, int width, const Launch& L, bool fused) {
  auto& sd = s->drafter.step;
  const auto* m = s->m;
  const int H = b.hidden, V = b.vocab, beam = m->opt.eagle4_beam, steps = eagle4_tree_steps(m, width);
  const int kc = eagle4_tree_cands(beam, V);  // a node's beam children, and its chain's candidates where a trunk's
  cudaStream_t st = L.st;
  build_rows(s->P, nullptr, 0, sd.mtok, 1, st);  // mtok[0] = anchor
  // the root: (the ring's h at P->position - 1, the anchor) at P->position - 1, its K/V at that slot (node 0's)
  pair_hidden(s->P, kPosPosition, nullptr, s->ring, H, sd.ehbuf, st);
  eagle4_tree_step(s, b, sd.mtok, sd.ehbuf, 1, 0, nullptr, nullptr, sd.egnode, kc, L, fused);
  eagle_tree_start(sd.etree, s->P, s->G, s->reply.count, s->oracle, sd.mtok, sd.ecand, sd.eval, sd.eprob, kc, beam, V,
                   sd.egnode, sd.ehbuf, H, st);
  for (int d = 1; d < steps; ++d) {  // the frontier: nodes 1 + beam (d - 1) .. at depth d
    const int f0 = 1 + beam * (d - 1);
    eagle4_tree_step(s, b, sd.etree->tokbuf, sd.ehbuf, beam, f0, &sd.etree->prep, &sd.etree->att,
                     sd.egnode + size_t(f0) * H, kc, L, fused);
    eagle_tree_grow(sd.etree, s->P, s->G, s->reply.count, s->oracle, sd.ecand, sd.eval, sd.eprob, kc, beam, V,
                    sd.egnode, sd.ehbuf, H, st);
  }
  eagle_tree_finish(sd.etree, width, kEagleTrunk, s->drafts, s->tree, st);
}

// MTP on the target's K/V (Gemma 4's assistant): draft step i from [embed(t) * scale | h] at the anchor's position
// P->position, its layers' queries there reading the target's K/V before it (a sliding layer's from P->position -
// window + 1: the attention at P->position - 1 over window - 1 keys), none written; h the ring's at P->position - 1
// for the first step, the step before's post_proj output (mg) after it.  The draft as MTP's: its head's best
// kMtpCands, then mtp_choose.
void kv_shared_mtp_draft(flyx_seq* s, const KvSharedMtpBlock& b, int width, const Launch& L, bool fused, int start) {
  auto& sd = s->drafter.step;
  const auto* m = s->m;
  const auto& E = block<EmbedBlock>(m, b.embed);
  const auto& head = block<HeadBlock>(m, b.head);
  const RowBufs& own = s->own;
  const int H = b.hidden, Ht = b.target_hidden;
  cudaStream_t st = L.st;
  if (start == 0) build_rows(s->P, nullptr, 0, sd.mtok, 1, st);  // mtok[0] = anchor
  for (int i = start; i < width; ++i) {
    embed_tokens(E, sd.mtok + i, own.mcat, 1, st);
    pair_hidden(s->P, kPosPosition, i == 0 ? nullptr : sd.mg, s->ring, Ht, own.mcat + Ht, st);
    gemm(own.mcat, 2 * Ht, b.pre_proj, H, 2 * Ht, own.mx, H, 1, false, L);
    bool attn_norm_staged = false;
    for (int j = 0; j < b.layers; ++j) {
      const auto& a = block<AttnBlock>(m, b.first_layer + 2 * j);
      const auto& f = block<MlpBlock>(m, b.first_layer + 2 * j + 1);
      const KvBuf& kb = s->kv[size_t(a.kv)];
      const int nh = a.nh, hd = a.hd;
      if (fused && attn_norm_staged)
        gemm_presplit(a.w_in, a.n_in(), H, own.proj, s->ld_proj, 1, false, L);
      else
        norm_project(own.mx, own.h, own.proj, s->ld_proj, 1, a.norm, a.w_in, a.n_in(), H, L, fused);
      attn_norm_staged = false;
      attn_prep(own.proj, s->ld_proj, 0, a.k_off(), a.v_off(), a.q_norm.w, nullptr, a.q_norm.offset,
                a.q_norm.eps, a.theta, a.rot, nh, 0, hd, 1, s->P, kPosPosition, false, own.qbuf, KvRef{}, st, 0,
                nullptr, 0, a.mrope(), nullptr, nullptr, 0.f, a.rope, &L);
      s->stage_before(kb, -1, 1, st);
      attention(own.qbuf, kb.staged(), nh, a.nkv, hd, 1, true, 0, a.scale, s->P, nullptr, 0, own.act, nh * hd,
                own.part, round_splits(opts(L), nh, a.nkv, hd), L, -1, a.window > 0 ? a.window - 1 : 0);
      gemm(own.act, nh * hd, a.w_out, H, nh * hd, own.h, H, 1, false, L);
      const bool fuse_mlp = fused && L.scratch && a.post_norm.w && !f.body_only && !f.lora && f.hidden == H &&
                            f.norm.w && !(f.w_gu.q8_inputs() && !sandwich_q8_takes(H, 0, 0));
      if (fuse_mlp)
        norm_add_rmsnorm_split(own.mx, H, own.h, H, a.post_norm.w, a.post_norm.offset, a.post_norm.eps, nullptr,
                               f.norm.w, f.norm.offset, f.norm.eps, 1, H, L, f.w_gu.q8_inputs(), nullptr,
                               lin_hi_only(f.w_gu));
      else
        norm_add(own.mx, H, own.h, H, a.post_norm.w, a.post_norm.offset, a.post_norm.eps, nullptr, 1, H, st);
      const AttnBlock* next_a =
          (j + 1 < b.layers) ? &block<AttnBlock>(m, b.first_layer + 2 * (j + 1)) : nullptr;
      const bool fuse_next_a = fused && L.scratch && next_a && f.post_norm.w && f.per_layer < 0 && !next_a->body_only &&
                               !next_a->lora && next_a->hidden == H && next_a->norm.w &&
                               !(next_a->w_in.q8_inputs() && !sandwich_q8_takes(H, 0, 0));
      mlp_body_impl(own.mx, f, 1, own.h, own.proj, s->ld_proj, own.act, s->ld_act, L, fused, false, nullptr, nullptr, 0,
                    fuse_mlp, fuse_next_a ? &next_a->norm : nullptr, fuse_next_a && next_a->w_in.q8_inputs(),
                    fuse_next_a && lin_hi_only(next_a->w_in));
      attn_norm_staged = fuse_next_a;
    }
    rmsnorm(own.mx, H, head.norm.w, head.norm.offset, head.norm.eps, own.h, H, 1, H, st);
    gemm(own.h, H, b.post_proj, Ht, H, sd.mg, Ht, 1, false, L);  // the next step's h
    const int K = std::min(ops::kMtpCands, head.vocab);
    if (b.n_centroids) cluster_head_pick(b, head, own.h, K, sd.mcand, sd.mval, pick_scratch(s), L, s->draft_prob + i,
                                         s->draft_margin + i);
    else draft_head_pick(head, own.h, 1, K, sd.mcand, sd.mval, s, L, s->draft_prob + i, s->draft_margin + i);
    mtp_choose(s->P, s->G, s->reply.count, sd.mcand, sd.mval, K, head.vocab, i, sd.mtok, st);
    mtp_oracle(s->P, s->oracle, i, sd.mtok, st);
  }
  copy_ints(sd.mtok + 1 + start, s->drafts + start, width - start, st);
}

namespace {

// A context pass's rows (H wide, a position's h each) into the ring (hring_put; a round's from its start), after
// keeping h[pass_snap - 1] (ring_snap) where the pass keeps a checkpoint inside it: hring_put overwrites the
// kHring-slot ring when end - pass_snap >= kHring.
void put_context_ring(const Pass& ps, const float* rows, int H) {
  auto* s = ps.s;
  cudaStream_t st = ps.v.L.st;
  if (!ps.round && s->pass_snap > 0 && s->ring_snap) {
    const int snap_row = s->pass_snap - s->position;
    const float* src = snap_row == 0 ? s->ring + size_t((s->pass_snap - 1) % kHring) * size_t(H)
                                     : rows + size_t(snap_row - 1) * size_t(H);
    CK(cudaMemcpyAsync(s->ring_snap, src, size_t(H) * sizeof(float), cudaMemcpyDeviceToDevice, st));
  }
  hring_put(s->P, ps.round ? kPosStart : kPosPosition, ps.round, rows, H, ps.rows, s->ring, H, st);
}

// Materializes token embeddings into rv.b.h when the table is packed or multimodal overrides exist, returning nullptr
// so mtp_gather reads rv.b.h; otherwise returns E.table for direct table lookup.
const bf16* context_embed_table(const Pass& ps, const EmbedBlock& E, int H) {
  const RowView& rv = ps.v;
  cudaStream_t st = rv.L.st;
  if (E.blk.data) embed_blocks(rv.b.tokens, E.blk, H, rv.b.h, ps.rows, st);
  else if (ps.n_embeds > 0) embed(rv.b.tokens, E.table, H, rv.b.h, ps.rows, st);
  else return E.table;
  if (ps.n_embeds > 0) embed_scatter(rv.b.h, nullptr, H, ps.embeds, ps.embed_rows, ps.n_embeds, st);
  return nullptr;
}

}  // namespace

// After a pass: each row's final-normed hidden (the target's head's norm) into the ring.
void kv_shared_mtp_context(const Pass& ps, const KvSharedMtpBlock& b) {
  const RowView& rv = ps.v;
  const auto& head = block<HeadBlock>(ps.s->m, b.target_head);
  head_norm(head, rv, 0, ps.rows, rv.b.mhn, residual16(ps));
  put_context_ring(ps, rv.b.mhn, b.target_hidden);
}

// After a pass: each row's h = fc([fc_norm_i(tap_i)]) into the ring, and the K/V of the positions base-1 ..
// base+rows-2 from (h at j, token at j+1), as mtp_context.  In a round the entries past the accepted rows hold
// rejected rows; they are rewritten (by the next draft steps or context pass) before anything attends to them.
void eagle4_context(const Pass& ps, const Eagle4Block& b, bool) {
  const RowView& rv = ps.v;
  auto* s = ps.s;
  const auto* m = s->m;
  const auto& E = block<EmbedBlock>(m, b.embed);
  const AttnBlock& a = b.attn;
  const KvBuf& kv = s->kv[size_t(a.kv)];
  const int H = b.hidden, Ht = b.target_hidden, R = ps.rows, nh = a.nh, nkv = a.nkv, hd = a.hd;
  const int sel = ps.round ? kPosStart : kPosPosition;
  cudaStream_t st = rv.L.st;
  const Launch& L = rv.L;
  float* taps = rv.b.feats + b.feats_offset;
  for (int t = 0; t < b.n_taps; ++t)  // each tap normed in place: nothing reads the taps after this pass's context
    rmsnorm(taps + size_t(t) * Ht, rv.ld_feats, b.fc_norm[t].w, b.fc_norm[t].offset, b.fc_norm[t].eps,
            taps + size_t(t) * Ht, rv.ld_feats, R, Ht, st);
  gemm(taps, rv.ld_feats, b.fc, H, b.n_taps * Ht, rv.b.mhn, H, R, false, L);
  const bf16* table = context_embed_table(ps, E, H);
  mtp_gather(s->P, sel, ps.round, nullptr, s->ring, rv.b.mhn, H, rv.b.tokens, table, rv.b.h, b.in_norm.w,
             b.hidden_norm.w, b.in_norm.offset, b.in_norm.eps, H, R, rv.b.mcat, st);
  put_context_ring(ps, rv.b.mhn, H);
  // q|k|v into act: in a prefill pass mcat and mhn sit in proj's slot (alloc_rows)
  const int n_in = a.n_in();
  gemm(rv.b.mcat, 2 * H, a.w_in, n_in, 2 * H, rv.b.act, n_in, R, false, L);
  attn_prep(rv.b.act, n_in, 0, a.k_off(), a.v_off(), nullptr, nullptr, 0.f, 0.f, a.theta, a.rot, nh,
            nkv, hd, R, s->P, sel, ps.round, rv.b.qbuf, kv.ref(), st, -1, nullptr, 0, a.mrope(), nullptr, nullptr, 0.f,
            nullptr, &L);
}

// After a pass: keep the rows' normalised target hidden and write the MTP K/V
// entries base-1 .. base+rows-2 from (hidden at j, token at j+1).  In a round
// the entries past the accepted rows hold rejected rows; they are rewritten
// (by the next draft steps or context pass) before anything attends to them.
void mtp_context(const Pass& ps, const MtpBlock& b, bool fused) {
  const RowView& rv = ps.v;
  auto* s = ps.s;
  const auto* m = s->m;
  const auto& E = block<EmbedBlock>(m, b.embed);
  const auto& a = block<AttnBlock>(m, b.attn);
  const KvBuf& kv = s->kv[size_t(a.kv)];
  const int H = a.hidden, R = ps.rows, nh = a.nh, nkv = a.nkv, hd = a.hd;
  const int sel = ps.round ? kPosStart : kPosPosition;
  cudaStream_t st = rv.L.st;
  const Launch& L = rv.L;
  if (b.has_hc) {
    const auto& hc_attn = block<HcBlock>(m, b.hc_attn);
    const int C = hc_attn.streams, W = C * H;
    if (ps.res && ps.res->hc_wide16) {
      // Target ran with bf16 streams in the first half of rv.b.hc_wide: widen into float32 via dead rv.b.hc_norm.
      hc_widen_bf16(reinterpret_cast<const bf16*>(rv.b.hc_wide), rv.b.hc_norm, size_t(R) * size_t(W), st);
      CK(cudaMemcpyAsync(rv.b.hc_wide, rv.b.hc_norm, size_t(R) * size_t(W) * sizeof(float), cudaMemcpyDeviceToDevice,
                         st));
      ps.res->hc_wide16 = false;
    }
    const bf16* mtp_table = context_embed_table(ps, E, H);
    const int cap = ps.round ? m->wide_rows : std::max(R, C);
    const int chunk = std::max(1, cap / C);
    for (int r0 = 0; r0 < R; r0 += chunk) {
      const int cnt = std::min(chunk, R - r0);
      mtp_gather(s->P, sel, ps.round, nullptr, s->ring, rv.b.hc_wide, W, rv.b.tokens, mtp_table, rv.b.h, b.norm_emb.w,
                 b.norm_hidden.w, b.norm_emb.offset, b.norm_emb.eps, H, cnt, rv.b.mcat, st, C, r0);
      gemm(rv.b.mcat, 2 * H, b.fc, H, 2 * H, rv.b.hc_norm + size_t(r0) * W, H, cnt * C, false, L);
    }
    put_context_ring(ps, rv.b.hc_wide, W);
    // Ordering invariant: mtp_context runs after all target HC blocks, tap nodes (feats), and hring_put have finished
    // reading the target's rv.b.hc_wide, so rv.b.hc_wide is dead scratch here; mix output goes to rv.b.mx so rv.b.x
    // stays intact for any following head node in prefill.
    const bool stacked_di = lin_present(hc_attn.down_inject);
    const Lin& down_w = stacked_di ? hc_attn.down_inject : hc_attn.down;
    const int down_n = stacked_di ? (hc_attn.rank + C) : hc_attn.rank;
    const bool up_bf16 = !hc_attn.up.packed() && !hc_attn.up.q && hc_attn.up.w;
    const bool up_q8 = hc_attn.up.packed() && hc_attn.up.blk.size() == 1 &&
                       hc_attn.up.blk[0].dtype == FLYX_DT_GGML_Q8_0 && hc_attn.up.blk[0].q8 && hc_attn.rank > 0 &&
                       hc_attn.rank % 32 == 0;
    const bool use_up_mix = fused && (R <= FLYX_MAX_ROWS || L.round_rows) && rv.b.mx != rv.b.act &&
                            (up_bf16 || up_q8) && hc_attn.rank <= 1024;
    if (fused) {
      hc_rmsnorm(rv.b.hc_norm, W, hc_attn.norm.w, hc_attn.norm.offset, hc_attn.norm.eps, rv.b.hc_wide, W, R, C, H, st);
    } else {
      for (int c = 0; c < C; ++c)
        rmsnorm(rv.b.hc_norm + c * H, W, hc_attn.norm.w + c * H, hc_attn.norm.offset, hc_attn.norm.eps,
                rv.b.hc_wide + c * H, W, R, H, st);
    }
    if (stacked_di) {
      gemm(rv.b.hc_wide, W, down_w, down_n, W, rv.b.proj, down_n, R, false, L);
      hc_down_silu_split(rv.b.proj, down_n, rv.b.act, nullptr, R, hc_attn.rank, C, st);
    } else {
      gemm(rv.b.hc_wide, W, down_w, hc_attn.rank, W, rv.b.act, hc_attn.rank, R, false, L);
      hc_down_silu(rv.b.act, int64_t(R) * hc_attn.rank, C, st);
    }
    if (use_up_mix) {
      const bool stage_in = can_stage_lin(a.w_in, H, R, L);
      if (up_bf16)
        hc_up_mix(rv.b.act, hc_attn.up.w, rv.b.hc_wide, rv.b.mx, R, C, H, hc_attn.rank, L, stage_in,
                  a.w_in.q8_inputs());
      else
        hc_up_mix_q8(rv.b.act, hc_attn.up.blk[0], rv.b.hc_wide, rv.b.mx, R, C, H, hc_attn.rank, L, stage_in,
                     a.w_in.q8_inputs());
      if (stage_in) gemm_presplit(a.w_in, a.n_in(), H, rv.b.proj, rv.ld_proj, R, false, L);
      else gemm(rv.b.mx, H, a.w_in, a.n_in(), H, rv.b.proj, rv.ld_proj, R, false, L);
    } else {
      gemm(rv.b.act, hc_attn.rank, hc_attn.up, W, hc_attn.rank, rv.b.proj, W, R, false, L);
      hc_rows(FLYX_HC_COLLAPSE, rv.b.mx, nullptr, rv.b.hc_wide, nullptr, rv.b.proj, R, C, H, st);
      gemm(rv.b.mx, H, a.w_in, a.n_in(), H, rv.b.proj, rv.ld_proj, R, false, L);
    }
  } else {
    const auto& head = block<HeadBlock>(m, b.head);
    head_norm(head, rv, 0, R, rv.b.mhn, residual16(ps));
    const bf16* mtp_table = context_embed_table(ps, E, H);
    mtp_gather(s->P, sel, ps.round, nullptr, s->ring, rv.b.mhn, H, rv.b.tokens, mtp_table, rv.b.h, b.norm_emb.w,
               b.norm_hidden.w, b.norm_emb.offset, b.norm_emb.eps, H, R, rv.b.mcat, st);
    put_context_ring(ps, rv.b.mhn, H);
    gemm(rv.b.mcat, 2 * H, b.fc, H, 2 * H, rv.b.mx, H, R, false, L);
    norm_project(rv.b.mx, rv.b.h, rv.b.proj, rv.ld_proj, R, a.norm, a.w_in, a.n_in(), H, L, fused);
  }
  auto prep_chunk = [&](int r0, int cnt, const DevParams* P) {
    const int32_t* mpos = ps.mtp_pos_3d ? ps.mtp_pos_3d + size_t(r0) * 3 : nullptr;
    // Context consumes only K/V. Keep the projection offsets and the wide pass's prep dispatch unchanged.
    const int prep_nh = fused && cnt <= FLYX_MAX_ROWS ? 0 : nh;
    attn_prep(rv.b.proj + size_t(r0) * rv.ld_proj, rv.ld_proj, 0, a.k_off(), a.v_off(), a.q_norm.w, a.k_norm.w,
              a.q_norm.offset, a.q_norm.eps, a.theta, a.rot, prep_nh, nkv, hd, cnt, P, sel, ps.round,
              rv.b.qbuf + size_t(r0) * nh * hd, kv.ref(), st, -1, nullptr, 0, a.mrope(mpos), nullptr, nullptr, 0.f,
              nullptr, &L);
  };
  const int ring_span = kv.ring > 0 ? std::max(1, kv.ring - kv.sink) : R;
  if (!ps.round && kv.ring > 0 && R > ring_span) {
    for (int r0 = 0; r0 < R; r0 += ring_span) {
      const int cnt = std::min(ring_span, R - r0);
      shift_params(s->P, s->P_shift, r0, st);
      prep_chunk(r0, cnt, s->P_shift);
    }
  } else {
    prep_chunk(0, R, s->P);
  }
  if (!b.has_hc && a.dsa()) {  // the entries' index keys at their positions too, none before position 0 or after a no-op round
    params_at(s->P, s->P_shift, -1, st, sel, ps.round);
    index_keys(sparse_index(a, nullptr, rv.b.index_proj, rv.b.proj, rv.ld_proj), rv.b.index_proj,
               s->index_bufs.at(a.index_state).ref(), R, s->P_shift, st);
  }
}

void dspark_context_layers(const flyx_bmodel* m, const DSparkBlock& b, const RowView& rv, int R, const float* feats,
                           const float* const* taps, const std::function<void()>& ring,
                           const std::function<void(const DSparkLayer&)>& cache) {
  const int H = b.hidden, nkv = b.nkv, hd = b.hd;
  cudaStream_t st = rv.L.st;
  const Launch& L = rv.L;
  auto mix_norm = [&](const float* mix, const Norm& nm) {
    if (taps)
      dspark_ctx_mix_norm_taps(taps, mix, nm.w, nm.eps, b.n_taps, R, H, rv.b.cx, st);
    else
      dspark_ctx_mix_norm(feats, rv.ld_feats, mix, nm.w, nm.eps, b.n_taps, R, H, rv.b.cx, st);
  };
  mix_norm(b.markov_ctx_mix, b.markov_ctx_norm);
  ring();

  for (int j = 0; j < b.layers(); ++j) {
    const auto& l = block<DSparkLayer>(m, b.first_layer + j);
    mix_norm(l.ctx_mix, l.ctx_norm);
    if (l.stacked_ctx_kv) {
      gemm(rv.b.cx, H, l.w_ctx_kv, 2 * nkv * hd, H, rv.b.ckv, rv.ld_ckv, R, false, L);
    } else {
      gemm(rv.b.cx, H, l.w_k_ctx, nkv * hd, H, rv.b.ckv, rv.ld_ckv, R, false, L);
      gemm(rv.b.cx, H, l.w_v_ctx, nkv * hd, H, rv.b.ckv + nkv * hd, rv.ld_ckv, R, false, L);
    }
    cache(l);
  }
}

void dspark_context(const Pass& ps, const DSparkBlock& b, bool /*fused*/) {
  const RowView& rv = ps.v;
  auto* s = ps.s;
  const auto* m = s->m;
  const int H = b.hidden, R = ps.rows, nkv = b.nkv, hd = b.hd;
  const int sel = ps.round ? kPosStart : kPosPosition;
  cudaStream_t st = rv.L.st;

  const bool paged_taps = !ps.round && ps.res && ps.res->paged_rows && !ps.res->paged_rows->tap_ptrs.empty();
  const int at = m->drafters.block_of(DrafterKind::kDSpark);
  const std::vector<const float*> taps =
      paged_taps ? ps.res->paged_rows->taps_for_block(at) : std::vector<const float*>{};
  const float* const* tap_ptrs = paged_taps ? taps.data() : nullptr;
  const float* feats = paged_taps ? nullptr : (rv.b.feats + b.feats_offset);
  auto put_ring = [&] { put_context_ring(ps, rv.b.cx, H); };
  auto put_cache = [&](const DSparkLayer& l) {
    const KvBuf& kv = s->kv[size_t(l.kv)];
    if (!ps.round && kv.ring > 0 && R > kv.ring) {
      for (int r0 = 0; r0 < R; r0 += kv.ring) {
        const int cnt = std::min(kv.ring, R - r0);
        shift_params(s->P, s->P_shift, r0, st);
        draft_ctx_kv(rv.b.ckv + size_t(r0) * rv.ld_ckv, rv.ld_ckv, l.k_ctx_norm.w, l.k_ctx_norm.eps, b.theta, 1, nkv,
                     hd, cnt, s->P_shift, sel, ps.round, kv.draft_ctx_cache(), st, &rv.L);
      }
    } else {
      draft_ctx_kv(rv.b.ckv, rv.ld_ckv, l.k_ctx_norm.w, l.k_ctx_norm.eps, b.theta, 1, nkv, hd, R, s->P, sel, ps.round,
                   kv.draft_ctx_cache(), st, &rv.L);
    }
  };
  dspark_context_layers(m, b, rv, R, feats, tap_ptrs, put_ring, put_cache);
}

void dspark_layers(const flyx_bmodel* m, const DSparkBlock& b, const DSparkLayerRows& r, const Launch& L, bool fused,
                   const std::function<void(const DSparkLayer&)>& attend) {
  const int H = b.hidden, nh = b.nh, nkv = b.nkv, hd = b.hd, I = b.inter, R = r.rows;
  const int q_dim = nh * hd, nqkv = (nh + 2 * nkv) * hd;
  cudaStream_t st = L.st;
  for (int j = 0; j < b.layers(); ++j) {
    const auto& l = block<DSparkLayer>(m, b.first_layer + j);
    if (l.stacked_qkv) {
      norm_project(r.x, r.h, r.proj, r.ld_proj, R, l.norm, l.w_qkv, nqkv, H, L, fused);
    } else {
      rmsnorm(r.x, H, l.norm.w, l.norm.offset, l.norm.eps, r.h, H, R, H, st);
      gemm(r.h, H, l.w_q, q_dim, H, r.proj, r.ld_proj, R, false, L);
      gemm(r.h, H, l.w_k, nkv * hd, H, r.proj + q_dim, r.ld_proj, R, false, L);
      gemm(r.h, H, l.w_v, nkv * hd, H, r.proj + (nh + nkv) * hd, r.ld_proj, R, false, L);
    }
    attend(l);
    gemm(r.act, q_dim, l.w_o, H, q_dim, r.x, H, R, true, L);
    if (l.stacked_gu) {
      norm_project(r.x, r.h, r.proj, r.ld_proj, R, l.post_norm, l.w_gu, 2 * I, H, L, fused);
    } else {
      rmsnorm(r.x, H, l.post_norm.w, l.post_norm.offset, l.post_norm.eps, r.h, H, R, H, st);
      gemm(r.h, H, l.w_gate, I, H, r.proj, r.ld_proj, R, false, L);
      gemm(r.h, H, l.w_up, I, H, r.proj + I, r.ld_proj, R, false, L);
    }
    if (fused) {
      swiglu_split(r.proj, r.ld_proj, I, R, L, l.w_down.q8_inputs());
      gemm_presplit(l.w_down, H, I, r.x, H, R, true, L);
    } else {
      swiglu(r.proj, r.ld_proj, I, r.act, r.ld_act, R, st);
      gemm(r.act, r.ld_act, l.w_down, H, I, r.x, H, R, true, L);
    }
  }
}

void dspark_draft(flyx_seq* s, const DSparkBlock& b, int width, const Launch& L, bool fused, int start,
                  int total_width) {
  auto& dk = s->drafter.block.dspark;
  const auto* m = s->m;
  const auto& E = block<EmbedBlock>(m, b.embed);
  const auto& head = block<HeadBlock>(m, b.head);
  const int total = total_width > 0 ? total_width : width;
  const int B = std::min(b.block, total + 1);
  const int H = b.hidden, nh = b.nh, nkv = b.nkv, hd = b.hd;
  const int V = head.vocab, Rk = b.markov_rank;
  const int nr_total = std::min(total, B - 1);
  const int nr_end = std::min(width, nr_total);
  const bool two_stage = draft_head_additive_ready(head, b.markov_w2, b.markov_coarse, Rk);
  const int ld = two_stage ? std::max(V, kDraftPickFloats) : V;
  cudaStream_t st = L.st;

  if (start == 0) {
    // Row 0: raw anchor embedding -> DSpark tok_norm; rows 1..B-1: mask_embd[0..B-2]; init prev & Markov state.
    build_rows(s->P, nullptr, 0, s->dtok, 1, st);
    embed_tokens(E, s->dtok, dk.h, 1, st);
    dspark_prep_block(s->P, dk.h, b.tok_norm.w, b.tok_norm.eps, b.mask_embd, B, H, dk.x, dk.prev, dk.state, Rk, st);

    const float scale = 1.f / std::sqrt(float(hd));
    const DSparkLayerRows rows{dk.x, dk.h, dk.proj, dk.ld_proj, dk.act, dk.ld_act, B};
    dspark_layers(m, b, rows, L, fused, [&](const DSparkLayer& l) {
      const KvBuf& kv = s->kv[size_t(l.kv)];
      const int eff_win = l.window > 0 ? l.window : kv.window;
      attn_prep(dk.proj, dk.ld_proj, 0, nh * hd, (nh + nkv) * hd, l.q_norm.w, l.k_norm.w, l.q_norm.offset,
                l.q_norm.eps, b.theta, hd, nh, nkv, hd, B, s->P, kPosPosition, false, dk.q, kv.draft_ref(0), st, 0,
                nullptr, 0, MRoPE{}, nullptr, nullptr, 0.f, nullptr, &L);
      dspark_block_attention(dk.q, kv.k16(0), kv.v16(0), nh, nkv, hd, B, eff_win, scale, s->P, dk.act, nh * hd,
                             s->own.part, kRoundSplits, L, kv.ring);
    });

    // The drafts' logits are softcap(head(hn) + markov_w2(markov) + bias), a step's Markov vector made from the draft
    // before it.  With 1-bit copies of both heads (loader/weights.cpp) the rows' rough head scores are made at once and
    // each step adds its rough Markov scores, picks its candidates from the sum and scores only those exactly on both
    // heads (draft_head_pick_additive_step); picked from the head's rough scores alone, the drafts the Markov head
    // moves up were lost.  Otherwise both heads are read whole: the head once for every row, the Markov head a step.
    // The rough head scores of one draft are those the row has among several (gemm_sign_rough_rows): a round of
    // several sequences scores its sequences' rows in one launch (regions/batch_rel.cpp), each what it is here.
    rmsnorm(dk.x + H, H, b.norm.w, b.norm.offset, b.norm.eps, dk.hn, H, nr_total, H, st);
    if (two_stage) gemm_sign_rough_rows(dk.hn, H, head.coarse, V, H, s->logits, ld, nr_total, L);
    else draft_logits(head, dk.hn, H, s->logits, nr_total, L);
  }
  DSparkSteps own{};  // its steps in its own buffers
  own.n = 1;
  own.seq[0] = s;
  own.end[0] = nr_end;
  own.prev = dk.prev;
  own.state = dk.state;
  own.joint = dk.joint;
  own.jout = dk.jout;
  own.markov = dk.markov;
  own.bias = dk.bias;
  dspark_draft_steps(b, own, start, dk.hn, s->logits, L);
}

void dspark_draft_steps(const DSparkBlock& b, const DSparkSteps& g, int start, const float* hn, float* scores,
                        const Launch& L) {
  const int n = g.n;
  if (n < 1 || n > kDraftGroupSeqs) throw std::logic_error("dspark_draft_steps: the sequences of a launch");
  const auto& head = block<HeadBlock>(g.seq[0]->m, b.head);
  const int H = b.hidden, V = head.vocab, Rk = b.markov_rank, J = 2 * Rk + 2 * H;
  const bool two_stage = draft_head_additive_ready(head, b.markov_w2, b.markov_coarse, Rk);
  const int ld = two_stage ? std::max(V, kDraftPickFloats) : V;
  cudaStream_t st = L.st;
  // Several sequences: the two-stage head's rows, the Markov embedding's rows beside the joint rows, and the order
  // that makes a step's sequences the first ones.
  int last = 0;
  DSparkSeqs seqs{};
  for (int u = 0; u < n; ++u) {
    const flyx_seq* s = g.seq[u];
    seqs.e[u] = DSparkSeq{s->P, s->G, s->ring, s->oracle, s->drafts, s->draft_prob, s->draft_margin};
    last = std::max(last, g.end[u]);
    if (n > 1 && (!two_stage || !g.w1 || g.end[u] < 1 || (u > 0 && g.end[u] > g.end[u - 1])))
      throw std::logic_error("dspark_draft_steps: sequences that share no launch");
  }
  for (int step = 0, row = 0; step < last; ++step) {
    // The step's sequences, the first m, and their rows of hn and the scores from `row`.
    int m = 0;
    while (m < n && g.end[m] > step) ++m;
    const float* hn_at = hn + size_t(row) * H;
    float* row_logits = scores + size_t(row) * ld;
    row += m;
    if (step < start) continue;
    float* w1 = g.w1 ? g.w1 : g.joint + Rk;
    if (b.markov_w1_blk.data) embed_blocks(g.prev, b.markov_w1_blk, Rk, w1, m, st);
    else embed(g.prev, b.markov_w1, Rk, w1, m, st);
    dspark_markov_pack(seqs, m, g.state, g.w1, hn_at, Rk, H, g.joint, st);
    gemm(g.joint, J, b.joint_proj, 3 * Rk, J, g.jout, 3 * Rk, m, false, L);
    dspark_markov_gate(g.jout, b.joint_proj_b, Rk, g.state, g.markov, m, st);
    if (two_stage) {
      draft_head_pick_additive_step(head, hn_at, b.markov_w2, b.markov_coarse, b.markov_w2_b, g.markov, Rk, b.softcap,
                                    row_logits, ld, g.bias, m, seqs, 1 + step, step, g.prev, L);
    } else {  // one sequence, both heads read whole
      flyx_seq* s = g.seq[0];
      gemm(g.markov, Rk, b.markov_w2, V, Rk, g.bias, V, 1, false, L);
      dspark_combine_logits(row_logits, g.bias, b.markov_w2_b, V, b.softcap, row_logits, st);
      topk_rows(row_logits, V, V, 1, g.prev, nullptr, 1, st, s->topv, s->topi, s->top_rows, s->draft_prob + step,
                s->draft_margin + step);
      sample_rows(row_logits, V, V, 1, s->P, 1 + step, s->G, nullptr, s->cz, s->ci, g.prev, st);
    }
    dspark_pick_step(seqs, m, step, g.prev, st);
  }
}

void draft_context(const Pass& ps, const DFlashBlock& b, bool fused) {
  const RowView& rv = ps.v;
  auto* s = ps.s;
  const KvBuf& kv = s->kv[size_t(b.kv)];
  const int H = b.hidden, R = ps.rows, F = b.n_taps * b.target_hidden;
  cudaStream_t st = rv.L.st;
  const Launch& L = rv.L;
  if (ps.keeps_taps) {  // the step runs on them later (kept_context_rows)
    keep_taps(rv.b.feats + b.feats_offset, rv.ld_feats, F, R, s->P, s->kept_taps.taps, s->m->kept_tap_rows, st);
    return;
  }
  const PagedRowState* paged =
      !ps.round && ps.res && ps.res->paged_rows && !ps.res->paged_rows->tap_ptrs.empty() ? ps.res->paged_rows : nullptr;
  // The pass's rows the context runs on, [first, R): a paged tap window's (the taps hold none before it), and of a
  // prefill past its ring the last ring rows of the whole pass alone (op_sizing::ring_context_rows; of a layer-major
  // sub-pass, those of its enclosing pass in it) -- every earlier row's slot (pos % ring) a later row of the same pass
  // overwrites, and each row's K and V its own taps' alone, so the ring holds the same bits either way.  The rows
  // node_rows priced this node's step and carve for (regions/plan.cpp), as the manifest's drafter_context step.
  int first = paged ? paged->tap_skip_rows : 0;
  if (paged && (paged->tap_rows <= 0 || first + paged->tap_rows != R))
    throw std::logic_error("draft_context: a paged context step over rows its taps do not hold");
  if (!ps.round) {
    const int pass_rows = ps.enclosing_rows > 0 ? ps.enclosing_rows : R;
    const int at = ps.enclosing_rows > 0 ? int(s->position - ps.enclosing_position) : 0;  // the sub-pass's first row
    first = std::max(first, pass_rows - interfaces::op_sizing::ring_context_rows(pass_rows, kv.ring) - at);
  }
  const int n = R - first;
  if (n <= 0) return;  // a sub-pass before the rows the ring keeps (node_runs_for_sub runs none)
  if (paged) {
    const auto taps = paged->taps_for_block(s->m->drafters.dflash_block());
    if (int(taps.size()) != b.n_taps) {
      throw std::logic_error("draft_context: paged tap pointer count mismatch");
    }
    if (!rv.b.tap_stage) {
      throw std::logic_error("draft_context: tap_stage workspace buffer is null on paged feature_tap path");
    }
    const int tap_row0 = first - paged->tap_skip_rows;  // the taps' row of pass row `first`
    for (int r0 = 0; r0 < n; r0 += 256) {
      const int chunk = std::min(256, n - r0);
      tap_pack_rows(taps.data(), b.n_taps, tap_row0 + r0, chunk, b.target_hidden, rv.b.tap_stage, F, st);
      gemm(rv.b.tap_stage, F, b.fc, H, F, rv.b.cx + size_t(r0) * H, H, chunk, false, L);
    }
  } else {
    gemm(rv.b.feats + b.feats_offset + size_t(first) * size_t(rv.ld_feats), rv.ld_feats, b.fc, H, F, rv.b.cx, H, n,
         false, L);
  }
  norm_project(rv.b.cx, rv.b.h, rv.b.ckv, rv.ld_ckv, n, b.hidden_norm, b.ctx, b.ctx_width(), H, L, fused);
  const DevParams* P = s->P;
  if (first > 0) {
    shift_params(s->P, s->P_shift, first, st);  // row 0 of the context at pass row `first`
    P = s->P_shift;
  }
  draft_ctx_kv(rv.b.ckv, rv.ld_ckv, b.k_norms.w, b.k_norms.eps, b.theta, b.layers(), b.nkv, b.hd, n, P,
               ps.round ? kPosStart : kPosPosition, ps.round, kv.draft_ctx_cache(), st, &L);
}

bool kept_context_rows(const Pass& ps, const DFlashBlock& b, bool fused, int leave, bool beside) {
  const RowView& rv = ps.v;
  auto* s = ps.s;
  const KvBuf& kv = s->kv[size_t(b.kv)];
  if (ps.kept_rows > FLYX_MAX_ROWS)
    throw std::logic_error("kept_context_rows: kept_rows exceeds FLYX_MAX_ROWS");
  const int H = b.hidden, F = b.n_taps * b.target_hidden;
  const int n = ps.kept_rows > 0 ? ps.kept_rows : FLYX_MAX_ROWS;
  // Beside: a DFlash2 drafter's step on the pass's side stream while the drafting's first layer runs its pre-attention
  // projections on st (draft_block joins it ahead of layer 0's attention):
  // - Q8_0 fc/ctx stage into glu_inputs(side_scratch) (q8_glu + side_parts/side_count) vs st's q8 + round_parts.
  // - BF16/NVFP4 fc/ctx stage their planes into s->logits via planes_scratch(side_scratch, s->logits, n, plane_k)
  //   (s->logits is disjoint from s->cz/s->ci/fp4_parts and untouched by draft_block's pre-attention layer 0 and
  //   fold_left; s->own.part is first written by layer 0's attention after context_join; side_scratch clears fp4_parts
  //   so NVFP4 TMA runs whole tiles with bit-identical results).
  // No table's switch was timed on a DSpine drafter's rounds: their step runs ahead.
  const bool fc_q8 = b.fc.packed(), ctx_q8 = b.ctx.packed();
  const bool need_q8 = fc_q8 || ctx_q8;
  const bool need_planes = !fc_q8 || !ctx_q8;
  const int plane_k = std::max(fc_q8 ? 0 : F, ctx_q8 ? 0 : H);
  const size_t plane_bytes = size_t(3) * size_t(n) * size_t(plane_k) * sizeof(bf16);
  const bool q8_room =
      !need_q8 || (rv.L.scratch && rv.L.scratch->q8_glu && rv.L.scratch->side_parts && rv.L.scratch->side_count);
  const bool plane_room = !need_planes ||
                          (plane_k > 0 && rv.L.round_rows && rv.logits == s->logits && s->logits &&
                           (reinterpret_cast<uintptr_t>(s->logits) & 15u) == 0 && s->logits_bytes >= plane_bytes);
  Scratch side_scr = rv.L.scratch ? glu_inputs(side_scratch(*rv.L.scratch)) : Scratch{};
  if (need_planes && plane_room) side_scr = planes_scratch(side_scr, reinterpret_cast<bf16*>(s->logits), n, plane_k);
  Launch L = rv.L;
  L.st = rv.L.side ? rv.L.side->st : nullptr;
  L.scratch = &side_scr;
  L.side = nullptr;
  beside = beside && !b.dspine && fused && !ps.capture && L.st && opts(rv.L).side_stream && rv.L.scratch && q8_room &&
           plane_room && can_stage_lin(b.fc, F, n, L) && can_stage_lin(b.ctx, H, n, L);
  if (beside) {
    CK(cudaEventRecord(rv.L.side->fork, rv.L.st));
    CK(cudaStreamWaitEvent(L.st, rv.L.side->fork, 0));
  } else {
    L = rv.L;
  }
  cudaStream_t st = L.st;
  float* taps = rv.b.feats + b.feats_offset;
  // A chunk: the rows of positions P->position - back + [0, n), as a round of n rows runs its context step on them.
  for (int back = leave + ps.kept_chunks * n; back > leave; back -= n) {
    kept_taps_rows(s->kept_taps.taps, s->m->kept_tap_rows, F, s->P, back, n, taps, rv.ld_feats, st);
    gemm(taps, rv.ld_feats, b.fc, H, F, rv.b.cx, H, n, false, L);
    norm_project(rv.b.cx, rv.b.h, rv.b.ckv, rv.ld_ckv, n, b.hidden_norm, b.ctx, b.ctx_width(), H, L, fused);
    shift_params(s->P, s->P_shift, -back, st);
    draft_ctx_kv(rv.b.ckv, rv.ld_ckv, b.k_norms.w, b.k_norms.eps, b.theta, b.layers(), b.nkv, b.hd, n, s->P_shift,
                 kPosKept, false, kv.draft_ctx_cache(), st, &L);
  }
  kept_context_end(s->P, leave, st);
  if (beside) CK(cudaEventRecord(rv.L.side->join, st));
  return beside;
}

}  // namespace flyx::cuda
