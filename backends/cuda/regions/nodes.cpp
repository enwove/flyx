// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The generic implementation of every node, and a drafter's tap of the target's rows.
#include "backends/cuda/kernels/hc_prefill_fast.cuh"
#include "backends/cuda/regions/layer_parts.h"
#include "backends/cuda/regions/paged_row_banks.h"

#include <algorithm>

namespace flyx::cuda {

void run_tap(const flyx_bmodel* m, const RowView& rv, const flyx_node& n, const Block* b, int skip, int count,
             float* paged_dst, bool hc_wide16, bool res16) {
  int head_idx = -1, feats_off = 0;
  if (const auto* df = std::get_if<DFlashBlock>(b)) {
    head_idx = df->head;
    feats_off = df->feats_offset;
  } else if (const auto* e = std::get_if<Eagle4Block>(b)) {
    feats_off = e->feats_offset;  // residual rows only (block_of: no normed tap)
  } else {
    const auto& ds = std::get<DSparkBlock>(*b);
    head_idx = ds.head;
    feats_off = ds.feats_offset;
  }
  const int H = m->hidden;
  const size_t row0 = size_t(skip) * size_t(H);
  float* tap_dst = paged_dst ? paged_dst : (rv.b.feats + feats_off);
  const int tap_ld = paged_dst ? H : rv.ld_feats;
  const int tap_slot = paged_dst ? 0 : n.arg0;
  cudaStream_t st = rv.L.st;
  if (n.arg1 == FLYX_TAP_HC_MEAN) {
    const int streams = m->need.hc_streams;
    if (hc_wide16)  // the pass's streams in bf16 (hc_wide16_pass)
      tap_hc_mean_bf16(reinterpret_cast<const bf16*>(rv.b.hc_wide) + row0 * size_t(std::max(streams, 1)), H, streams,
                       tap_dst, tap_ld, tap_slot, count, st);
    else
      tap_copy(rv.b.hc_wide + row0 * size_t(std::max(streams, 1)), H, tap_dst, tap_ld, tap_slot, count, st, streams);
  } else if (n.arg1 == FLYX_TAP_NORMED) {
    const auto& hb = block<HeadBlock>(m, head_idx);
    if (hb.norm.w) {
      if (res16)
        rmsnorm(x16_of(rv) + row0, H, hb.norm.w, hb.norm.offset, hb.norm.eps, rv.b.h + row0, H, count, H, st);
      else
        rmsnorm(rv.b.x + row0, H, hb.norm.w, hb.norm.offset, hb.norm.eps, rv.b.h + row0, H, count, H, st);
      tap_copy(rv.b.h + row0, H, tap_dst, tap_ld, tap_slot, count, st);
    } else if (res16) {
      tap_copy(x16_of(rv) + row0, H, tap_dst, tap_ld, tap_slot, count, st);
    } else {
      tap_copy(rv.b.x + row0, H, tap_dst, tap_ld, tap_slot, count, st);
    }
  } else if (res16) {
    tap_copy(x16_of(rv) + row0, H, tap_dst, tap_ld, tap_slot, count, st);
  } else {
    tap_copy(rv.b.x + row0, H, tap_dst, tap_ld, tap_slot, count, st);
  }
}

void run_node(const Pass& ps, const flyx_node& n, const Block* b) {
  auto* s = ps.s;
  const RowView& rv = ps.v;
  cudaStream_t st = rv.L.st;
  switch (n.kind) {
    case FLYX_NODE_RUN:
      if (const auto* e = std::get_if<EmbedBlock>(b)) {
        if (ps.round) build_rows(s->P, s->drafts, -1, rv.b.tokens, ps.rows, st);
        // The round's PLE rows off the device: the host reads them from here on, beside the layers before the block.
        if (ps.round && ps.res && ps.res->ple_fetch) s->ple_prefetch.begin_round(ps);
        if (residual16(ps)) {
          embed(rv.b.tokens, e->table, e->hidden, x16_of(rv), ps.rows, st);
          if (ps.n_embeds > 0)
            embed_scatter(nullptr, x16_of(rv), e->hidden, ps.embeds, ps.embed_rows, ps.n_embeds, st);
        } else if (e->has_norm) {
          embed_tokens(*e, rv.b.tokens, rv.b.h, ps.rows, st);
          rmsnorm(rv.b.h, e->hidden, e->norm.w, e->norm.offset, e->norm.eps, rv.b.x, e->hidden, ps.rows, e->hidden, st);
          if (ps.n_embeds > 0) embed_scatter(rv.b.x, nullptr, e->hidden, ps.embeds, ps.embed_rows, ps.n_embeds, st);
        } else {
          embed_tokens(*e, rv.b.tokens, rv.b.x, ps.rows, st);
          if (ps.n_embeds > 0) {
            embed_scatter(rv.b.x, nullptr, e->hidden, ps.embeds, ps.embed_rows, ps.n_embeds, st);
            // fusion=0 beside a bf16 residual: the injected rows as the fused path stores them (the table's are bf16)
            if (residual16_pass(ps)) round_rows_bf16(rv.b.x, e->hidden, e->hidden, ps.rows, st);
          }
        }
      } else if (const auto* hc = std::get_if<HcBlock>(b)) {
        hc_layer(ps, *hc);
      } else if (const auto* p = std::get_if<PleBlock>(b)) {
        ple_layer(ps, *p);
      } else if (const auto* q = std::get_if<PerLayerInputBlock>(b)) {
        per_layer_input_layer(ps, *q);
      } else if (const auto* g = std::get_if<GdnBlock>(b)) {
        gdn_layer(ps, *g);
      } else if (const auto* a = std::get_if<AttnBlock>(b)) {
        attn_layer(ps, *a);
      } else if (const auto* r = std::get_if<RelAttnBlock>(b)) {
        rel_attn_layer(ps, *r);
      } else if (const auto* f = std::get_if<MlpBlock>(b)) {
        mlp_layer(ps, *f);
      } else if (const auto* me = std::get_if<MoeBlock>(b)) {
        moe_layer(ps, *me);
      } else if (!n.arg0) {
        head(ps, std::get<HeadBlock>(*b), false);
      } else {
        const auto& hb = std::get<HeadBlock>(*b);
        if (ps.score) head_score(ps, hb);
        if (ps.sample_last) {
          head(ps, hb, true);
          const float* head_src = (!hb.norm.w && !residual16(ps)) ? (rv.b.x + size_t(ps.rows - 1) * hb.hidden) : rv.b.h;
          CK(cudaMemcpyAsync(s->head_h, head_src, size_t(hb.hidden) * sizeof(float), cudaMemcpyDeviceToDevice, st));
          s->head_captured = true;
        } else if (ps.sub < 0 || ps.sub + 1 == ps.subs) {
          head_norm(hb, rv, ps.rows - 1, 1, s->head_h, residual16(ps));
          s->head_captured = true;
        }
      }
      break;
    case FLYX_NODE_TAP: {
      // A paged tap holds the slice's rows from its tap window's start on (PagedTapWindow): rows [skip, skip + count)
      // of the pass's buffers, none where the slice ends before them.
      const PagedTapWrite paged_tap = resolve_paged_tap_write(s->m, ps, n.block, n.arg0);
      if (paged_tap.paged && paged_tap.rows <= 0) break;
      const int skip = paged_tap.paged ? paged_tap.skip_rows : 0;
      const int count = paged_tap.paged ? paged_tap.rows : ps.rows;
      run_tap(s->m, rv, n, b, skip, count, paged_tap.paged ? paged_tap.dst : nullptr, ps.res && ps.res->hc_wide16,
              residual16(ps));
      break;
    }
    case FLYX_NODE_DRAFT:
      if (const auto* t = std::get_if<MtpBlock>(b)) mtp_draft(ps, *t, n.arg0);
      else if (const auto* e = std::get_if<Eagle4Block>(b))
        n.arg1 == FLYX_DRAFT_TREE ? eagle4_draft_tree(s, *e, n.arg0, rv.L) : eagle4_draft(s, *e, n.arg0, rv.L);
      else if (const auto* g = std::get_if<KvSharedMtpBlock>(b)) kv_shared_mtp_draft(s, *g, n.arg0, rv.L);
      else if (const auto* ds = std::get_if<DSparkBlock>(b)) dspark_draft(s, *ds, n.arg0, rv.L);
      else draft_block(s, std::get<DFlashBlock>(*b), n.arg0, rv.L, n.arg1 == FLYX_DRAFT_TREE);
      break;
    case FLYX_NODE_CONTEXT:
      if (const auto* t = std::get_if<MtpBlock>(b)) mtp_context(ps, *t);
      else if (const auto* e = std::get_if<Eagle4Block>(b)) eagle4_context(ps, *e);
      else if (const auto* g = std::get_if<KvSharedMtpBlock>(b)) kv_shared_mtp_context(ps, *g);
      else if (const auto* ds = std::get_if<DSparkBlock>(b)) dspark_context(ps, *ds);
      else draft_context(ps, std::get<DFlashBlock>(*b));
      break;
    case FLYX_NODE_ACCEPT: {
      // A drafted round's confidences (a selector tree's: its drafts' edge probabilities, TreeCalibration's to learn).
      const bool conf = ps.p->has_draft && (!ps.p->tree || ps.p->selector_tree) && ps.draft_conf;
      const float* dp = conf ? s->draft_prob : nullptr;
      const float* dm = conf ? s->draft_margin : nullptr;
      const int w = ps.width();
      if (ps.p->tree || ps.relaxed) {
        // A wide round's relaxed rules read each draft's logit as its head gathered it (child_logits; ld 0).
        const bool wide = ps.rows > FLYX_MAX_ROWS;
        accept_tree(s->P, s->G, s->drafts, rv.b.choice, w, s->ring_dev, s->reply,
                    ps.p->tree ? s->tree : nullptr, !ps.relaxed ? nullptr : wide ? s->child_z : rv.logits,
                    wide ? 0 : s->m->vocab, s->accept_stats, st, dp, dm);
        if (ps.want_logprobs)
          gather_accepted_logprobs(s->P, s->G, s->ring_dev, ps.p->tree ? s->tree : nullptr, s->lp_row_dev,
                                   s->lp_ring_dev, s->lp_ring_host_dev, FLYX_MAX_WIDE_ROWS, false, st);
        if (ps.p->tree) compact_path(ps);
      } else {
        accept(s->P, s->G, s->drafts, rv.b.choice, w, s->ring_dev, s->reply, st, dp, dm, ps.fold_ahead,
               opts(rv.L).pdl);
        if (ps.want_logprobs)
          gather_accepted_logprobs(s->P, s->G, s->ring_dev, nullptr, s->lp_row_dev, s->lp_ring_dev,
                                   s->lp_ring_host_dev, FLYX_MAX_WIDE_ROWS, false, st);
      }
      break;
    }
    case FLYX_NODE_COMMIT: commit(ps); break;
    case FLYX_NODE_GIVEN: given_drafts(s->P, s->oracle, n.arg0, s->drafts, st); break;
    case FLYX_NODE_RES_RESET:
      ps.res->res_n = 0;
      ps.res->prelude_n = 0;
      ps.res->loop_n = 0;
      break;
    case FLYX_NODE_LOOP_PRELUDE: {
      if (ps.res && ps.res->paged_rows) {
        auto* pr = ps.res->paged_rows;
        pr->prelude_cur_obj = pr->x_cur_obj;
        for (int k = 0; k < ps.res->res_n; ++k) pr->prelude_objs[k] = pr->res_objs[k];
        ps.res->prelude_n = ps.res->res_n;
        break;
      }
      if (!ps.round) {
        throw std::logic_error(
            "cuda: prefill LOOP_PRELUDE requires paged row_result state (no carried-row slab fallback)");
      }
      const size_t row_bytes = size_t(ps.rows) * size_t(s->m->hidden) * sizeof(float);
      CK(cudaMemcpyAsync(rv.b.prelude_cur, rv.b.x, row_bytes, cudaMemcpyDeviceToDevice, st));
      if (ps.res->res_n > 0)
        CK(cudaMemcpyAsync(rv.b.prelude_blocks, rv.b.res_bank, size_t(ps.res->res_n) * row_bytes,
                           cudaMemcpyDeviceToDevice, st));
      ps.res->prelude_n = ps.res->res_n;
      break;
    }
    case FLYX_NODE_LOOP_NEXT: {
      if (ps.res && ps.res->paged_rows) {
        auto* pr = ps.res->paged_rows;
        const int skip = ps.res->prelude_n + 1;
        const int ln = std::max(0, ps.res->res_n - skip);
        pr->loop_bank_out_obj = pr->x_cur_obj;
        for (int k = 0; k < ln; ++k) pr->loop_objs[k] = pr->res_objs[skip + k];
        ps.res->loop_n = ln;
        pr->x_cur_obj = pr->prelude_cur_obj;
        for (int k = 0; k < ps.res->prelude_n; ++k) pr->res_objs[k] = pr->prelude_objs[k];
        ps.res->res_n = ps.res->prelude_n;
        break;
      }
      if (!ps.round) {
        throw std::logic_error(
            "cuda: prefill LOOP_NEXT requires paged row_result state (no carried-row slab fallback)");
      }
      const size_t row_bytes = size_t(ps.rows) * size_t(s->m->hidden) * sizeof(float);
      const int skip = ps.res->prelude_n + 1;
      const int ln = std::max(0, ps.res->res_n - skip);
      CK(cudaMemcpyAsync(rv.b.loop_bank_out, rv.b.x, row_bytes, cudaMemcpyDeviceToDevice, st));
      if (ln > 0)
        CK(cudaMemcpyAsync(rv.b.loop_bank, rv.b.res_bank + size_t(skip) * size_t(ps.rows) * size_t(s->m->hidden),
                           size_t(ln) * row_bytes, cudaMemcpyDeviceToDevice, st));
      ps.res->loop_n = ln;
      CK(cudaMemcpyAsync(rv.b.x, rv.b.prelude_cur, row_bytes, cudaMemcpyDeviceToDevice, st));
      if (ps.res->prelude_n > 0)
        CK(cudaMemcpyAsync(rv.b.res_bank, rv.b.prelude_blocks, size_t(ps.res->prelude_n) * row_bytes,
                           cudaMemcpyDeviceToDevice, st));
      ps.res->res_n = ps.res->prelude_n;
      break;
    }
    case FLYX_NODE_RES_MIX: {
      if (!ps.round && !(ps.res && ps.res->paged_rows))
        throw std::logic_error("cuda: prefill RES_MIX requires paged row_result state (no carried-row slab fallback)");
      float* const x = residual_rows(ps);
      residual_mix(ps, x, s->m->vec_weights.at(n.arg0), 1, rv.b.h, st);
      CK(cudaMemcpyAsync(x, rv.b.h, size_t(ps.rows) * size_t(s->m->hidden) * sizeof(float), cudaMemcpyDeviceToDevice,
                         st));
      break;
    }
    default: throw std::runtime_error("cuda: unknown node kind " + std::to_string(n.kind));
  }
}

}  // namespace flyx::cuda
