// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "backends/cpu_ref/drafters.h"
#include "backends/cpu_ref/head.h"
#include "backends/cpu_ref/layers.h"
#include "backends/cpu_ref/parts.h"
#include "backends/cpu_ref/run.h"
#include "backends/cpu_ref/sequence.h"
#include "flyx/backend_abi.h"
#include "ops/ops.h"

namespace flyx::backends::cpu_ref {
using namespace ops;

namespace {

// What run_nodes' profile calls a node.
const char* node_label(const flyx_node& n, const flyx_block* b, int phase) {
  const bool pre = phase == FLYX_PHASE_PREFILL;
  switch (n.kind) {
    case FLYX_NODE_RUN:
      switch (b->kind) {
        case FLYX_BLOCK_EMBED: return pre ? "prefill embed" : "round embed";
        case FLYX_BLOCK_GDN: return pre ? "prefill gdn" : "round gdn";
        case FLYX_BLOCK_ATTN: return pre ? "prefill attention" : "round attention";
        case FLYX_BLOCK_MLP: return pre ? "prefill mlp" : "round mlp";
        case FLYX_BLOCK_REL_ATTN: return pre ? "prefill rel_attn" : "round rel_attn";
        case FLYX_BLOCK_MOE: return pre ? "prefill moe" : "round moe";
        case FLYX_BLOCK_PER_LAYER_INPUT: return pre ? "prefill per-layer inputs" : "round per-layer inputs";
        case FLYX_BLOCK_HEAD: return pre ? "prefill head" : "round head";
        default: return "run";
      }
    case FLYX_NODE_DRAFT:
      if (b->kind == FLYX_BLOCK_MTP) return "draft mtp";
      if (b->kind == FLYX_BLOCK_EAGLE4) return "draft eagle4";
      if (b->kind == FLYX_BLOCK_KV_SHARED_MTP) return "draft kv_shared_mtp";
      return b->kind == FLYX_BLOCK_DSPARK   ? "draft dspark"
             : b->kind == FLYX_BLOCK_DSPINE ? "draft dspine"
                                            : "draft dflash2";
    case FLYX_NODE_CONTEXT:
      if (b->kind == FLYX_BLOCK_MTP) return "context mtp";
      if (b->kind == FLYX_BLOCK_EAGLE4) return "context eagle4";
      if (b->kind == FLYX_BLOCK_KV_SHARED_MTP) return "context kv_shared_mtp";
      return b->kind == FLYX_BLOCK_DSPARK   ? "context dspark"
             : b->kind == FLYX_BLOCK_DSPINE ? "context dspine"
                                            : "context dflash2";
    case FLYX_NODE_ACCEPT: return "accept";
    default: return "other nodes";
  }
}

// Each row's target token under the head (prefill_ex's score spec).
void score_rows(RefSeq* s, const flyx_head_block& head) {
  const int Hh = head.hidden, Vh = head.vocab_out > 0 ? head.vocab_out : head.vocab;
  Vec shn(static_cast<size_t>(Hh));
  Vec slog(static_cast<size_t>(Vh));
  for (int sr = 0; sr < s->rows; ++sr) {
    const int32_t target = s->score->targets[sr];
    if (target < 0) continue;
    norm(s->m, head.norm, &s->x[size_t(sr) * size_t(Hh)], Hh, shn.data());
    lin(s->m, head.w, shn.data(), 1, Hh, Vh, slog.data(), 1);
    lora(s->m, head.lora, shn.data(), 1, Hh, Vh, slog.data());
    scale_and_cap(head, slog.data(), Vh);
    logprobs_ref(slog.data(), Vh, target, s->score->top_logprobs, &s->score->out[sr]);
  }
}

// Tap `index` of the drafter `b`: the pass's rows as it reads them there (kind: a FLYX_TAP_*).
void tap(RefSeq* s, const flyx_block& b, int index, int kind) {
  const auto* M = s->m;
  const int H = M->hidden;
  const int tap_off = b.kind == FLYX_BLOCK_DSPARK ? M->dspark_tap_off : M->dflash_tap_off;
  // EAGLE-4 taps residual rows only (models/drafters/eagle4.cpp: no tap after the final norm)
  const int head_idx = b.kind == FLYX_BLOCK_DSPARK   ? b.dspark.head
                       : b.kind == FLYX_BLOCK_DSPINE ? b.dspine.head
                       : b.kind == FLYX_BLOCK_EAGLE4 ? -1
                                                      : b.dflash2.head;
  if (kind == FLYX_TAP_NORMED && head_idx < 0) throw std::runtime_error("cpu_ref: a normed tap without a head");
  const int F = M->total_taps * H;
  const int col_off = (tap_off + index) * H;
  if (kind == FLYX_TAP_NORMED) {
    const auto& head = M->block(head_idx).head;
    for (int r = 0; r < s->rows; ++r)
      norm(M, head.norm, &s->x[size_t(r) * size_t(H)], H, &s->feats[size_t(r) * size_t(F) + size_t(col_off)]);
  } else if (kind == FLYX_TAP_HC_MEAN) {
    const int C = s->rows > 0 ? int(s->streams.size() / (size_t(s->rows) * size_t(H))) : 0;
    if (C <= 0 || s->streams.size() != size_t(s->rows) * size_t(C) * size_t(H))
      throw std::runtime_error("cpu_ref: FLYX_TAP_HC_MEAN without active hyper-connection streams");
    const double inv = 1.0 / double(C);
    for (int r = 0; r < s->rows; ++r) {
      double* dst = &s->feats[size_t(r) * size_t(F) + size_t(col_off)];
      std::fill_n(dst, H, 0.0);
      for (int c = 0; c < C; ++c) {
        const double* src = &s->streams[(size_t(r) * size_t(C) + size_t(c)) * size_t(H)];
        for (int d = 0; d < H; ++d) dst[d] += src[d];
      }
      for (int d = 0; d < H; ++d) dst[d] *= inv;
    }
  } else {
    for (int r = 0; r < s->rows; ++r)
      std::copy(&s->x[size_t(r) * H], &s->x[size_t(r) * H] + H, &s->feats[size_t(r) * F + size_t(col_off)]);
  }
}

}  // namespace

void run_nodes(RefPlan* p, RefSeq* s) {
  const auto* M = s->m;
  const int H = M->hidden;
  const int tap_slots = M->total_taps;
  bool skipped = false;  // blocks of FLYX_RUN_SAMPLED this pass did not run
  for (const auto& n : p->nodes) {
    const flyx_block* b = n.block >= 0 ? &M->block(n.block) : nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    switch (n.kind) {
      case FLYX_NODE_RUN:
        // a prefill pass that samples nothing skips the blocks only the head reads (unless capturing or scoring)
        if ((n.arg1 & FLYX_RUN_SAMPLED) && p->phase == FLYX_PHASE_PREFILL && !s->sample_last && !s->capture &&
            !s->score) {
          skipped = true;
          break;
        }
        switch (b->kind) {
          case FLYX_BLOCK_EMBED:
            if (p->phase == FLYX_PHASE_ROUND) {
              s->tok.assign(1, s->anchor);
              s->tok.insert(s->tok.end(), s->drafts.begin(), s->drafts.begin() + p->width);
              s->rows = p->width + 1;
              s->start = s->position;
            }
            embed_rows(s, b->embed, s->tok.data(), s->rows, &s->x, s->rows > FLYX_MAX_ROWS && M->res16);
            s->feats.assign(size_t(s->rows) * size_t(tap_slots) * size_t(H), 0.0);
            s->choice.assign(s->rows, 0);
            break;
          case FLYX_BLOCK_HC: hyper_connection(s, b->hc); break;
          case FLYX_BLOCK_PLE: ple_layer(s, b->ple, p->phase == FLYX_PHASE_ROUND); break;
          case FLYX_BLOCK_GDN: gdn_mixer(s, b->gdn, p->phase == FLYX_PHASE_ROUND, n.block); break;
          case FLYX_BLOCK_ATTN: attn_mixer(s, b->attn, n.block); break;
          case FLYX_BLOCK_MLP:
            mlp(M, b->mlp, s->x.data(), s->rows, &s->pli, p->phase == FLYX_PHASE_PREFILL ? s->capture : nullptr,
                n.block, s->start);
            break;
          case FLYX_BLOCK_PER_LAYER_INPUT: per_layer_inputs(s, b->per_layer_input); break;
          case FLYX_BLOCK_REL_ATTN: rel_attn_mixer(s, b->rel_attn, p->phase == FLYX_PHASE_ROUND); break;
          case FLYX_BLOCK_MOE: moe_ffn(s, b->moe, p->phase == FLYX_PHASE_ROUND); break;
          case FLYX_BLOCK_HEAD:
            if (n.arg0) {
              const int Hh = b->head.hidden;
              if (s->score) score_rows(s, b->head);
              const int r = s->rows - 1;
              s->head_h.resize(size_t(Hh));
              norm(s->m, b->head.norm, &s->x[size_t(r) * size_t(Hh)], Hh, s->head_h.data());
              // replay_head's pre-head vector: none from a pass that skipped blocks, whose row is not the head's input
              if (!skipped) s->head_pos = s->start + s->rows;
              if (s->sample_last)
                s->choice[r] = head_sample_one(s, b->head, s->head_h.data(), r, int64_t(s->start) + s->rows);
            } else {
              head_rows(s, b->head, 0, s->rows, true);
            }
            break;
          default: throw std::runtime_error("cpu_ref: cannot run block kind " + std::to_string(b->kind));
        }
        break;
      case FLYX_NODE_TAP: tap(s, *b, n.arg0, n.arg1); break;
      case FLYX_NODE_DRAFT: draft(s, *b, n.arg0); break;
      case FLYX_NODE_CONTEXT: {
        const int rows = p->phase == FLYX_PHASE_PREFILL ? s->rows : s->noop ? 0 : s->last_n + 1;
        if (rows) draft_context(s, *b, rows);
        break;
      }
      case FLYX_NODE_ACCEPT: accept(s, p->width); break;
      case FLYX_NODE_COMMIT: commit(s); break;
      case FLYX_NODE_GIVEN:
        for (int i = 0; i < n.arg0; ++i) s->drafts[size_t(i)] = forced_draft(s, s->position + 1 + i);
        break;
      case FLYX_NODE_RES_RESET:
        s->res_bank.clear();
        s->prelude_cur.clear();
        s->prelude_blocks.clear();
        s->loop_bank.clear();
        s->loop_bank_out.clear();
        break;
      case FLYX_NODE_LOOP_PRELUDE:
        s->prelude_cur = s->x;
        s->prelude_blocks = s->res_bank;
        break;
      case FLYX_NODE_LOOP_NEXT: {
        const size_t skip = s->prelude_blocks.size() + 1;
        s->loop_bank.clear();
        for (size_t i = skip; i < s->res_bank.size(); ++i) s->loop_bank.push_back(s->res_bank[i]);
        s->loop_bank_out = s->x;
        s->x = s->prelude_cur;
        s->res_bank = s->prelude_blocks;
        break;
      }
      case FLYX_NODE_RES_MIX: {
        const Vec& rq = M->vec(n.arg0);
        Vec mixed;
        mix_bank(s->res_bank, s->x, rq.data(), 1, s->rows, H, &mixed);
        s->x = std::move(mixed);
        break;
      }
      default: throw std::runtime_error("cpu_ref: unknown node kind " + std::to_string(n.kind));
    }
    M->timed(node_label(n, b, p->phase), t0);
  }
}

void verify_given_tree(RefPlan* plan, RefSeq* s) {
  const int width = plan->width;
  std::vector<int32_t> parents(width), draft(width), choice(width + 1), tokens(width + 1);
  std::vector<int> taken(width + 1);
  for (int i = 0; i < width; ++i) {
    parents[i] = s->gen.parents && i < s->gen.n_drafts ? s->gen.parents[i] : i - 1;
    if (parents[i] < -1 || parents[i] >= i) throw std::runtime_error("given tree: invalid parent");
    draft[i] = forced_draft(s, s->position + i + 1);
    if (draft[i] < 0 || draft[i] >= s->m->vocab) throw std::runtime_error("given tree: token outside vocabulary");
  }
  RefPlan path = *plan;
  std::erase_if(path.nodes, [](const flyx_node& n) { return n.kind != FLYX_NODE_RUN; });
  auto run_path = [&](int row) {
    s->drafts.clear();
    for (int i = row - 1; i >= 0; i = parents[i]) s->drafts.push_back(draft[i]);
    std::reverse(s->drafts.begin(), s->drafts.end());
    path.width = int(s->drafts.size());
    if (s->position + path.width >= s->max_ctx) return false;
    run_nodes(&path, s);
    return true;
  };
  for (int row = 0; row <= width; ++row)
    if (run_path(row)) choice[row] = s->choice.back();
  const auto& g = s->gen;
  int n = accept_tree(
      width + 1, [&](int r) { return parents[r - 1] + 1; }, draft.data(), choice.data(), false,
      [](int, int) { return false; }, [](int, int) { return 0.f; }, g.stop_ids,
      std::min<int>(g.n_stop_ids, FLYX_MAX_STOP_IDS), taken.data(), tokens.data(), s->max_ctx - s->position);
  if (!run_path(taken[n])) throw std::runtime_error("given tree: selected node outside context");
  accept(s, n);
  commit(s);
  auto& result = s->ring.back();
  result.n_drafts = width;
  std::copy(draft.begin(), draft.end(), result.drafts);
  std::copy(parents.begin(), parents.end(), result.parents);
}

}  // namespace flyx::backends::cpu_ref
