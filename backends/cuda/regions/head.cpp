// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The head: its norm and logits, the token choice, and what follows it (the accepted path, the recurrent state).
#include <algorithm>

#include "backends/cuda/regions/layer_parts.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"

namespace flyx::cuda {

void head_norm(const HeadBlock& h, const RowView& v, int r0, int n, float* dst, bool x16) {
  const int H = h.hidden;
  // A head with no norm of its own (a companion MTP file's, models/qwen4exp) reads the rows as they are.
  if (!h.norm.w && x16) tap_copy(x16_of(v) + size_t(r0) * H, H, dst, H, 0, n, v.L.st);
  else if (!h.norm.w) CK(cudaMemcpyAsync(dst, v.b.x + size_t(r0) * H, size_t(n) * H * sizeof(float), cudaMemcpyDeviceToDevice, v.L.st));
  else if (x16) rmsnorm(x16_of(v) + size_t(r0) * H, H, h.norm.w, h.norm.offset, h.norm.eps, dst, H, n, H, v.L.st);
  else rmsnorm(v.b.x + size_t(r0) * H, H, h.norm.w, h.norm.offset, h.norm.eps, dst, H, n, H, v.L.st);
}

// The logits of n rows staged for the head's packed blocks (screen: those the request can choose,
// head_screen_logits).
static void blocks_head(const HeadBlock& h, const RowView& v, int n, const HeadScreen* screen) {
  if (screen) head_screen_logits(h.wb, h.hidden, h.vocab, n, v.logits, h.vocab, *screen, v.L);
  else gemm_blocks_staged(h.wb, h.hidden, v.logits, h.vocab, n, false, v.L);
}

void head_gemm(const HeadBlock& h, const RowView& v, int n, const float* in, const HeadScreen* screen) {
  const int H = h.hidden, V = h.vocab;
  const float* x = in ? in : v.b.h;
  if (screen && (!h.screen || h.lora)) throw std::logic_error("cuda: a head screen on a head that has none");
  if (h.wb.data) {
    blocks_stage(x, H, H, n, v.L, h.wb.q8);
    blocks_head(h, v, n, screen);
  } else if (h.wn.q) {  // the file's NVFP4 planes: a round's rows each the 1..16-row bits (gemm, linear.cpp)
    gemm(x, H, h.wn, V, H, v.logits, V, n, false, v.L);
  } else {
    gemm(x, H, h.w, V, H, v.logits, V, n, false, v.L);
  }
  if (h.lora.out_rank > 0) {  // its adapter (ABI 92 / ABI 146 packed): logits += b (scale a x) before the softcap
    const int r = h.lora.out_rank;
    const int ldu = (r + 3) / 4 * 4;
    lora_down_round(x, H, h.lora.down_out(), r, H, v.b.lora, ldu, n, v.L.st);
    LoraUp up;
    up.n[0] = V;
    up.rank[0] = r;
    up.scale[0] = h.lora.scale[0];
    up.linears = 1;
    if (h.lora.packed) {
      up.packed = true;
      up.b_cols[0] = h.lora_vocab > 0 ? h.lora_vocab : V;
      up.q4[0] = h.lora.b_p[0].q4;
      up.s4[0] = h.lora.b_p[0].s4;
      up.rank4[0] = h.lora.rank4[0];
      up.u_col4[0] = 0;
      up.q8[0] = h.lora.b_p[0].q8;
      up.s8[0] = h.lora.b_p[0].s8;
      up.rank8[0] = h.lora.rank8[0];
      up.u_col8[0] = h.lora.rank4[0];
    } else {
      up.b[0] = h.lora.b[0];
    }
    lora_up(v.b.lora, ldu, up, v.logits, V, n, v.L);
  }
}

void head_logits(const HeadBlock& h, const RowView& v, int r0, int n, bool x16, bool fused, const HeadScreen* screen) {
  if (!h.norm.w && !x16) {
    head_gemm(h, v, n, v.b.x + size_t(r0) * h.hidden, screen);
    return;
  }
  if (fused && h.norm.w && !x16 && !h.lora && h.wb.data && h.wb.q8 &&
      n <= FLYX_MAX_ROWS && h.hidden % 32 == 0 && v.L.scratch &&
      size_t(n) * size_t(h.hidden) <= v.L.scratch->q8_round_cap) {
    rmsnorm_split(v.b.x + size_t(r0) * h.hidden, h.hidden, h.norm.w, h.norm.offset, h.norm.eps, n, h.hidden, v.L, true);
    blocks_head(h, v, n, screen);
    return;
  }
  head_norm(h, v, r0, n, v.b.h, x16);
  head_gemm(h, v, n, nullptr, screen);
}

void head(const Pass& ps, const HeadBlock& h, bool last_only) {
  const RowView& rv = ps.v;
  auto* s = ps.s;
  const int V = h.vocab;
  const int r0 = last_only ? ps.rows - 1 : 0, n = last_only ? 1 : ps.rows;
  cudaStream_t st = rv.L.st;
  const bool dependent = opts(rv.L).pdl;  // choose_rows' kernels as programmatic dependents
  if (ps.round && n > FLYX_MAX_ROWS) {
    // A wide round: the choice 16 rows at a time, each row's choice what a round of 16 makes; the head with it (the
    // logits hold a round's 16), or once for every row where the model's head blocks score a wide round's rows at
    // once (flyx_bmodel::head_once_rows: each of them packed, with inputs in 8 bits, whose launches take them,
    // gemm_blocks_staged; the session's logits hold them).  A tree's row chooses at its depth's position and its
    // penalties count its ancestors' drafts; for the relaxed rules each row's statistics, and each draft's logit in
    // its parent's row (child_logits: what accept_tree reads of the logits), are kept as the rows go.
    const TreeRows* tree = tree_of(ps);
    const bool once = n <= s->m->head_once_rows;
    if (once) {
      head_logits(h, rv, 0, n);
      if (h.softcap > 0.f || h.logit_scale != 1.f) softcap_rows(rv.logits, V, V, n, h.softcap, st, h.logit_scale);
    }
    for (int a = 0; a < n; a += FLYX_MAX_ROWS) {
      const int k = std::min(FLYX_MAX_ROWS, n - a);
      float* lg = rv.logits + (once ? size_t(a) * V : 0);
      if (!once) {
        head_logits(h, rv, a, k, false, s->m->opt.fusion);
        if (h.softcap > 0.f || h.logit_scale != 1.f) softcap_rows(lg, V, V, k, h.softcap, st, h.logit_scale);
      }
      if (ps.pen) penalize_rows(lg, V, V, k, s->G, s->reply, s->drafts, st, tree, a);
      choose_rows(lg, V, V, k, s->P, a + 1, s->G, a == 0 ? s->mask : nullptr, s->cz, s->ci, s->argv, s->argi,
                  rv.b.choice + a, st, tree, a, ps.choose, dependent);  // the mask is the round's first row's
      if (ps.want_logprobs) logprobs_rows(lg, V, V, k, rv.b.choice + a, 0, s->lp_row_dev + a, st, s->G);
      if (ps.relaxed) {
        row_stats(lg, V, V, k, s->G, s->accept_stats + 3 * a, st);
        child_logits(lg, V, a, k, s->drafts, ps.p->width, tree, s->child_z, st);
      }
    }
    return;
  }
  // A round with drafts of a head held as planes (Pass::screen, HeadBlock::screen; kHeadScreenRows rows at most):
  // where the request chooses among its few largest logits, the logits it can choose alone, -inf for the others
  // (backend_abi.h: a round with a drafter may reuse them as scratch).  The screen's scratch is choose_rows' cz.
  const HeadScreen screen{s->cz, s->G};
  const bool screened = ps.screen && h.screen && !last_only && !h.lora && n <= kHeadScreenRows;
  // When last_only is set (prefill head), plan.cpp copies rv.b.h into s->head_h for prompt-end replay, so keep the
  // non-fused head_norm -> rv.b.h path there; decode rounds (last_only=false) take the fused Q8 head path.
  head_logits(h, rv, r0, n, residual16(ps), s->m->opt.fusion && !last_only, screened ? &screen : nullptr);
  if (h.softcap > 0.f || h.logit_scale != 1.f) softcap_rows(rv.logits, V, V, n, h.softcap, st, h.logit_scale);
  // Penalties first (a request that has one): in a round, row r was given the
  // drafts before it, which count as the reply for it.
  // A tree's row: its ancestors' drafts, its depth's position.
  const TreeRows* tree = tree_of(ps);
  if (ps.pen) penalize_rows(rv.logits, V, V, n, s->G, s->reply, ps.round ? s->drafts : nullptr, st, tree);
  // Row r of the logits picks the token at position P->position + r0 + 1 + r.
  choose_rows(rv.logits, V, V, n, s->P, r0 + 1, s->G, s->mask, s->cz, s->ci, s->argv, s->argi, rv.b.choice, st, tree,
              0, ps.choose, dependent);
  if (ps.want_logprobs) logprobs_rows(rv.logits, V, V, n, rv.b.choice, 0, s->lp_row_dev, st, s->G);
  if (ps.relaxed) row_stats(rv.logits, V, V, n, s->G, s->accept_stats, st);
}

void head_score(const Pass& ps, const HeadBlock& h) {
  if (!ps.score || !ps.score->targets_host || !ps.score->targets_dev || !ps.score->out_dev) return;
  auto* s = ps.s;
  const int V = h.vocab;
  cudaStream_t st = ps.v.L.st;
  const bool x16 = residual16(ps);
  // Reuse the session's own 1..FLYX_MAX_ROWS buffers (s->own.h, s->own.lora, s->own.scratch, s->logits) so scoring
  // takes 0 extra VRAM and keeps prefill_workspace / manifest step budgets untouched.
  RowView score_rv = ps.v;
  score_rv.b.h = s->own.h;
  score_rv.b.lora = s->own.lora;
  score_rv.b.lora_part = s->own.lora_part;
  score_rv.L.scratch = &s->own.scratch;
  score_rv.L.round_rows = false;
  score_rv.logits = s->logits;
  const int chunk_cap = FLYX_MAX_ROWS;
  for (int r0 = 0; r0 < ps.rows; r0 += chunk_cap) {
    const int k = std::min(chunk_cap, ps.rows - r0);
    bool any_active = false;
    for (int i = 0; i < k; ++i) {
      if (ps.score->targets_host[r0 + i] >= 0) {
        any_active = true;
        break;
      }
    }
    if (!any_active) continue;
    head_logits(h, score_rv, r0, k, x16, false);
    if (h.softcap > 0.f || h.logit_scale != 1.f)
      softcap_rows(score_rv.logits, V, V, k, h.softcap, st, h.logit_scale);
    logprobs_rows(score_rv.logits, V, V, k, ps.score->targets_dev + r0, ps.score->top_logprobs,
                  ps.score->out_dev + r0, st, nullptr);
  }
}

void compact_path(const Pass& ps) {
  const RowView& rv = ps.v;
  auto* s = ps.s;
  const auto* m = s->m;
  cudaStream_t st = rv.L.st;
  for (const auto& blk : m->blocks)
    if (const auto* p = std::get_if<PleBlock>(&blk)) {
      const auto& sc = s->sconv.at(p->state);
      ple_compact({sc.win, sc.replay, sc.w_stride, sc.r_stride}, sc.channels, s->P, s->tree, st);
    }
  if (!s->index_bufs.empty()) {  // (not a drafter's keys: its context writes the accepted rows' again, as its K/V)
    std::vector<bool> compacted(s->index_bufs.size(), false);
    for (const auto& blk : m->blocks)
      if (const auto* a = std::get_if<AttnBlock>(&blk);
          a && a->index_state >= 0 && !m->states.kv[size_t(a->kv)].draft && !compacted[size_t(a->index_state)]) {
        compacted[size_t(a->index_state)] = true;
        compact_index(sparse_index(*a, nullptr), s->index_bufs.at(a->index_state).ref(), s->P, s->tree, st);
      }
  }
  compact_kv(s->tree_kv, s->n_tree_kv, s->tree_kv_bytes, s->P, s->tree, st);
  if (s->gdn_layers) {
    gdn_compact(s->gdn_layers, int(s->gdn.size()), s->gdn[0].replay, s->P, s->tree, st);
  } else {
    for (const auto& g : s->gdn) gdn_compact(nullptr, 1, g.replay, s->P, s->tree, st);
  }
  // What the drafters' context reads: the rows' tokens, final hidden states and taps.
  compact_rows(rv.b.tokens, 1, 1, s->P, s->tree, st);
  compact_rows(rv.b.x, size_t(m->hidden), m->hidden, s->P, s->tree, st);
  if (rv.b.hc_wide) {
    const int W = m->need.hc_streams * m->hidden;
    compact_rows(rv.b.hc_wide, size_t(W), W, s->P, s->tree, st);
  }
  if (rv.b.feats) compact_rows(rv.b.feats, size_t(rv.ld_feats), rv.ld_feats, s->P, s->tree, st);
}

void fold_left(flyx_seq* s, cudaStream_t st) {
  const GdnBuf& g = s->gdn.at(0);
  if (!s->gdn_layers || !gdn_fold_due(s->gdn_layers, int(s->gdn.size()), g.s_stride, g.w_stride, g.replay, s->P, st))
    throw std::logic_error("fold_left: gated delta nets that do not fold in two launches");
}

// Fold every recurrent state to the round's accepted rows (a round that leaves its gated delta nets' to the next,
// Pass::fold_ahead: its ShortConv windows').
void commit(const Pass& ps) {
  const RowView& rv = ps.v;
  auto* s = ps.s;
  if (ps.p->width == 0) return;  // plain rounds wrote the next window and state in the pass
  if (!s->sconv.empty()) {
    // s->sconv_layers holds alloc-time fixed VAs and is valid only in decode rounds (after pass-exit restore).
    if (!ps.round || (s->m->paged && s->m->paged->executor().in_pass())) {
      throw std::logic_error("shortconv_fold (commit): sconv_layers must never be read during a paged prefill pass");
    }
    // Beside the round's context step (its gated delta nets' fold left to the next round), joined at the pass's end:
    // what the next round reads.  Windows of the sequence's own memory (a paged window's pages are the executor's).
    const bool beside = s->sconv_alike && ps.fold_ahead && ps.res &&
                        std::none_of(s->sconv.begin(), s->sconv.end(), [](const ShortConvBuf& b) { return b.paged; });
    if (beside) {
      const ShortConvBuf& f = s->sconv[0];
      CK(cudaEventRecord(s->fold_side.fork, rv.L.st));
      CK(cudaStreamWaitEvent(s->fold_side.st, s->fold_side.fork, 0));
      shortconv_fold(s->sconv_layers, int(s->sconv.size()), f.w_stride, f.r_stride, kSlotLast, kSlotAfterLast,
                     kSlotLast, f.channels, f.conv, s->P, 0, &s->P->last_n, true, s->fold_side.st);
      CK(cudaEventRecord(s->fold_side.join, s->fold_side.st));
      ps.res->fold_work = true;
    } else if (s->sconv_alike) {
      const ShortConvBuf& f = s->sconv[0];
      shortconv_fold(s->sconv_layers, int(s->sconv.size()), f.w_stride, f.r_stride, kSlotLast, kSlotAfterLast,
                     kSlotLast, f.channels, f.conv, s->P, 0, &s->P->last_n, true, rv.L.st);
    } else {
      for (size_t i = 0; i < s->sconv.size(); ++i) {
        const ShortConvBuf& sc = s->sconv[i];
        shortconv_fold(s->sconv_layers + i, 1, sc.w_stride, sc.r_stride, kSlotLast, kSlotAfterLast, kSlotLast,
                       sc.channels, sc.conv, s->P, 0, &s->P->last_n, true, rv.L.st);
      }
    }
  }
  if (s->gdn.empty() || ps.fold_ahead) return;
  // Every layer in two launches when they are alike (the same arithmetic as a layer at a time).
  if (s->gdn_layers) {
    const GdnBuf& g = s->gdn[0];
    if (gdn_fold_layers(s->gdn_layers, int(s->gdn.size()), g.s_stride, g.w_stride, g.replay, kSlotLast, kSlotAfterLast,
                        kSlotLast, s->P, &s->P->last_n, rv.L.st))
      return;
  }
  for (auto& g : s->gdn) {
    gdn_recur(g.S, g.s_stride, kSlotLast, kSlotAfterLast, g.replay, kSlotLast, s->P, nullptr, 0, &s->P->last_n,
              kSkipIfNoop, rv.L.st);
    gdn_conv_fold(g.win, g.w_stride, kSlotLast, kSlotAfterLast, g.replay, kSlotLast, s->P, 0, &s->P->last_n, true,
                  rv.L.st);
  }
}

}  // namespace flyx::cuda
