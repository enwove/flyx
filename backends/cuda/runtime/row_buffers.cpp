// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Row buffers: a round's set, a prompt pass's carried rows and its steps' workspace, and who holds them.
#include "backends/cuda/runtime/row_buffers.h"

#include "backends/cuda/block_weights.h"
#include "backends/cuda/kernels/attention_prefill.h"
#include "backends/cuda/kernels/moe_blocks_ops.h"
#include "backends/cuda/loader/paged_group_layout.h"
#include "backends/cuda/regions/paged_pass_gather.h"
#include "backends/cuda/runtime/checked_size.h"
#include "backends/cuda/runtime/cuda_alloc.h"
#include "backends/cuda/runtime/device_budget.h"
#include "backends/cuda/runtime/paged/bind_rows.h"
#include "backends/cuda/runtime/paged/bind_weights.h"
#include "backends/cuda/runtime/paged/class_bindings.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/paged/pool_buf.h"
#include "backends/cuda/runtime/paged/vmm.h"
#include "backends/cuda/runtime/window_ring.h"
#include "backends/cuda/variants/attention_rows.h"
#include "core/interfaces/op_sizing.h"
#include "ops/sampling/sampling.h"

#include <algorithm>
#include <exception>
#include <string>
#include <utility>
#include <vector>

namespace flyx::cuda {

// The MoE stage buffer of a set of R rows: one buffer whose views alias (q8_a with q8_d and q8_s, bf16_a, a4), as big
// as the most any expert kernel stages at once (exact layout in prefill_workspace_layout.h::compute_moe_stage_layout).
void bind_moe_stage(MoeScratch& sc, const MoeStageLayout& stage, uint8_t* base, const flyx_bmodel* m, int R) {
  sc.q8_a = reinterpret_cast<int8_t*>(base);
  sc.q8_d = reinterpret_cast<float*>(base + stage.q8_d_at);
  sc.q8_s = reinterpret_cast<float*>(base + stage.q8_s_at);
  sc.bf16_a = stage.bf16 ? reinterpret_cast<bf16*>(base) : nullptr;
  sc.stage_elems = stage.elems;
  sc.prompt_q8_elems = stage.q8_elems;
  sc.chunk_rows = stage.chunk_rows;
  sc.mxfp4_passes = m->need.moe_mxfp4_q8_passes;
  sc.mxfp8_passes = m->need.moe_mxfp4_mxfp8_passes;
  sc.group_rows = R;
  if (stage.a4) {
    sc.a4 = base;
    sc.a4_bytes = stage.bytes;
  }
  sc.max_experts = m->need.moe_experts;
  sc.max_top_k = m->need.moe_topk;
}
namespace {
// Whether a prompt pass of R rows stages its NVFP4 experts' inputs as bf16 rows of the whole pass: moe_nvfp4=1, or 2
// where moe_w4a4 does not run (any GPU but sm_120a, or a build without its FP4 tensor cores).  On sm_120a mode 2 stages
// FP4 planes beside 256-row chunks instead, and mode 0 the chunks alone.
bool nvfp4_pass_stage_bf16(const flyx_bmodel* m, int R) {
  const int mode = m->opt.kernels.moe_nvfp4;
  return m->need.moe_nvfp4 && R > FLYX_MAX_ROWS && mode >= 1 && !(mode == 2 && moe_w4a4_supported());
}
MoeStageSpec moe_stage_spec(const flyx_bmodel* m, int R, bool prefill) {
  const RowNeeds& n = m->need;
  MoeStageSpec s;
  s.hidden = m->hidden;
  s.moe_inter = n.moe_inter;
  s.moe_topk = n.moe_topk;
  s.moe_mxfp4 = n.moe_mxfp4;
  s.moe_pass = n.moe_pass;
  s.moe_nvfp4 = n.moe_nvfp4;
  s.moe_bf16 = n.moe_bf16;
  for (const Block& blk : m->blocks)
    if (const auto* e = std::get_if<MoeBlock>(&blk)) s.stage_whole_pass = s.stage_whole_pass || stage_pass_block(*e);
  s.nvfp4_pass_bf16 = nvfp4_pass_stage_bf16(m, R);
  const int mode = m->opt.kernels.moe_nvfp4;
  s.nvfp4_pass_a4 = prefill && n.moe_nvfp4 && R > FLYX_MAX_ROWS && mode >= 1 && !s.nvfp4_pass_bf16;
  s.moe_mmq_inputs = n.moe_mmq_inputs;
  return s;
}
}  // namespace
MoeStageLayout moe_stage_size(const flyx_bmodel* m, int R, bool prefill) {
  return compute_moe_stage_layout(moe_stage_spec(m, R, prefill), R, prefill);
}

void alloc_rows(const flyx_bmodel* m, int R, bool prefill, RowBufs* b, const TakeBytes& alloc, const LayerMajor* lm,
                uint64_t* carried_bytes, int enclosing_rows) {
  const RowNeeds& n = m->need;
  const int H = m->hidden;
  auto f = [&](size_t count) { return static_cast<float*>(alloc(count * sizeof(float))); };
  const size_t slots = lm ? size_t(lm->slots) : 1;
  // Count the carried fields at the same place they are allocated. Padding and DevParams are separate.
  // Layer-major sub-passes partition [0, enclosing_rows) into contiguous slices indexed by first_row, so carried
  // prefill buffers only need enclosing_rows rows (never slots * R, which adds a full phantom sub-pass on alignment).
  auto across_layers = [&](size_t bytes_per_row) {
    if (carried_bytes) *carried_bytes += bytes_per_row;
    const size_t carried_rows = prefill && lm && enclosing_rows > 0 ? size_t(enclosing_rows) : slots * size_t(R);
    return carried_rows * bytes_per_row;
  };
  auto carry_floats = [&](size_t floats_per_row) {
    return static_cast<float*>(alloc(across_layers(floats_per_row * sizeof(float))));
  };
  const size_t res_depth = lm ? size_t(std::max(lm->res_depth, 1)) : size_t(n.max_bank);
  const size_t prelude_depth = lm ? size_t(std::max(lm->prelude_depth, 1)) : size_t(n.max_bank);
  const size_t loop_depth = lm ? size_t(std::max(lm->loop_depth, 1)) : size_t(n.max_bank);

  if (prefill) {
    // Class 5 (row_result) owns prefill x and every AttnRes/loop bank entry via the
    // streaming arena / ObjectTable (bind_rows.h / paged_row_banks.h), so carried row-bank slabs (res_bank,
    // prelude_*, loop_bank*) are deleted from prefill with no fallback; b->x is skipped iff Class 5 is active (S1).
    const bool paged_rows = paged::has_paged_row_results(m);
    const bool paged_taps = paged::has_paged_feature_taps(m);
    b->tokens = static_cast<int*>(alloc(across_layers(sizeof(int))));
    b->choice = static_cast<int*>(alloc(size_t(R) * sizeof(int)));
    if (!paged_rows) b->x = carry_floats(H);
    if (n.ple_heads) {
      b->ple_ids = static_cast<int*>(alloc(across_layers(size_t(n.ple_heads) * sizeof(int))));
    }
    // hc_norm is no carry: each HC block (and PLE gate, MTP context) writes and reads it within its own node, so it
    // lives in the generic carve (carve_prefill_workspace).
    if (n.hc_streams) {
      b->hc_wide = carry_floats(size_t(n.hc_streams) * H);
      b->hc_inject = carry_floats(size_t(n.hc_streams));
    }
    // The side rows survive intervening nodes (bind_op carves the workspace anew), but the HC READ and
    // its MoE run in the same step. The next sub-pass can reuse these R rows.
    if (n.side) b->side = f(size_t(R) * H);
    if (n.feats && !paged_taps) b->feats = carry_floats(n.feats);  // DFlash2/DSpark taps live in feature_tap when paged
    if (n.per_layer) b->pli = carry_floats(n.per_layer);  // every layer reads its slice
    return;
  }

  // Decode round buffers (in session arena).
  const int scratch_rows = n.mtp && n.hc_streams ? std::max(R, n.hc_streams) : R;
  const size_t planes = n.fp4 ? gemm_tuning_nvfp4_planes_at(m->opt.kernels.tuning) : 0;
  ScratchRoom room;
  room.round_q8 = n.round_q8;  // a round's group launches (rel_attn_layer)
  room.columns = n.proj;
  // Split TMA GEMM partial sums (Scratch::fp4_parts) are bound in build_seq alongside the session's disjoint
  // transient pool (aliasing cz+ci at 0 extra VRAM on real-vocab models, or dedicated when MoE shared NVFP4 overlaps
  // gather_side), so alloc_rows keeps room.fp4_parts = 0 here.
  if (R > FLYX_MAX_ROWS && n.q8) {
    // A wide round's rows in 8 bits, staged at once (regions/linear.cpp: gemm), a group launch's inputs of them,
    // and the split kernel's partial sums of the rows one of its launches takes.
    room.round_q8 = std::max(n.round_q8 / FLYX_MAX_ROWS * size_t(R), size_t(R) * size_t(n.k_max));
    room.wide_rows = std::min(R, kRoundWideRows);
  }
  room.round_q8 = std::max(room.round_q8, n.select_q8);  // a block drafter's candidate pools
  {
    const size_t bytes = scratch_bytes(scratch_rows, n.k_max, n.q8, false, false, false, planes, room);
    b->scratch = scratch_carve(alloc(bytes), bytes, scratch_rows, n.k_max, n.q8, false, false, false, planes, room);
  }
  b->tokens = static_cast<int*>(alloc(across_layers(sizeof(int))));
  b->choice = static_cast<int*>(alloc(size_t(R) * sizeof(int)));
  if (n.mtp) {  // a batched MTP step's candidates (mtp_choose)
    b->mcand = static_cast<int*>(alloc(size_t(R) * ops::kMtpCands * sizeof(int)));
    b->mval = f(size_t(R) * ops::kMtpCands);
  }
  b->x = carry_floats(H);
  if (n.ple_heads) {
    b->ple_ids = static_cast<int*>(alloc(size_t(R) * n.ple_heads * sizeof(int)));
    b->ple_embed = f(size_t(R) * n.ple_embed);
    b->ple_input = f(size_t(R) * n.ple_input);
  }
  if (n.index_proj) b->index_proj = f(size_t(R) * n.index_proj);
  if (n.hc_streams) {
    b->hc_wide = f(size_t(R) * n.hc_streams * H);
    if (!m->hc_static) b->hc_norm = f(size_t(R) * n.hc_streams * H);  // READ and WRITE norm no stream
    b->hc_inject = f(size_t(R) * n.hc_streams);
  }
  if (n.side) b->side = carry_floats(H);  // an HC READ's side rows
  if (n.lora) b->lora = f(size_t(R) * n.lora);
  if (n.lora_part) b->lora_part = f(size_t(std::min(R, kLoraEarlyRows)) * n.lora_part);
  size_t part = 0;
  for (const Block& blk : m->blocks) {
    if (const auto* a = std::get_if<AttnBlock>(&blk)) {
      static_assert(kQsaDecodeSplits <= kRoundSplits, "a round's partials hold the QSA layers' splits");
      // up to head dim 256 strata's rounds and EAGLE-4's steps write kRoundSplits partials a row and head into these,
      // whatever count the tables name for the round (gen_gemm_tables.py refuses fewer there)
      static_assert(round_splits_rules_at_least(256, kRoundSplits),
                    "a round's partials hold strata's and EAGLE-4's kRoundSplits slots");
      const int splits =
          std::max(round_splits(m->opt.kernels, a->nh, a->nkv, a->hd), a->index_state >= 0 ? kQsaDecodeSplits : 1);
      part = std::max(part, attention_partial_floats(R, a->nh, a->hd, splits));
    } else if (const auto* r = std::get_if<RelAttnBlock>(&blk)) {
      part = std::max(part, attention_partial_floats(R, r->nh, r->hd, kRoundSplits));
    } else if (const auto* d = std::get_if<DFlashBlock>(&blk)) {
      part = std::max(part, attention_partial_floats(std::max(d->block, FLYX_MAX_ROWS), d->nh, d->hd, kRoundSplits));
    } else if (const auto* ds = std::get_if<DSparkBlock>(&blk)) {
      part = std::max(part, attention_partial_floats(ds->block, ds->nh, ds->hd, kRoundSplits));
    } else if (const auto* t = std::get_if<MtpBlock>(&blk)) {  // a draft step's row over its copy
      const auto& a = block<AttnBlock>(m, t->attn);
      part = std::max(part, attention_partial_floats(1, a.nh, a.hd, kMtpStrataSplits));
    }
  }
  if (n.feats) b->feats = carry_floats(n.feats);
  if (n.per_layer) b->pli = carry_floats(n.per_layer);
  if (n.max_bank > 0) {
    b->res_bank = carry_floats(res_depth * H);
    b->attn_in = f(size_t(3) * R * H);
    if (n.max_loop_rank > 0) {
      b->prelude_cur = carry_floats(H);
      b->prelude_blocks = carry_floats(prelude_depth * H);
      b->loop_bank = carry_floats(loop_depth * H);
      b->loop_bank_out = carry_floats(H);
      b->loop_msg = carry_floats(size_t(4) * H);
      b->ctrl_cat = f(size_t(R) * 2 * H);
      b->ctrl_gate = f(size_t(R) * n.max_loop_rank);
      b->ctrl_gf = f(size_t(R) * 2 * H);
      b->ctrl_scratch = f(size_t(kLoopGates) * R * loop_row_floats(n.max_loop_rank));
    }
  }
  if (n.rel_q > 0) {
    b->rel_q = f(size_t(R) * n.rel_q);
    b->sink = f(size_t(R) * n.sink);
    b->kv_conv = f(size_t(R) * 2 * n.kv_dim);
    if (n.kv_dyn > 0) b->kv_dyn = f(size_t(R) * 2 * n.kv_dyn);
  }
  if (n.rel_q > 0 || n.moe_experts > 0) {
    b->post_raw = f(size_t(R) * H);
    b->post_out = f(size_t(R) * H);
  }
  if (n.pending_post_conv_weights) b->pending_post_conv_weights = f(n.pending_post_conv_weights);
  if (n.moe_experts > 0) {
    b->moe_idx = static_cast<int*>(alloc(size_t(R) * n.moe_topk * sizeof(int)));
    if (n.lora_moe) b->lora_ids = static_cast<int*>(alloc(size_t(R) * n.moe_topk * sizeof(int)));
    b->moe_w = f(size_t(R) * n.moe_topk);
    if (b->gather_rows > 0) {
      const int pairs = b->gather_rows * n.moe_topk;
      const int id_rows = std::max(b->gather_rows, std::min(R, FLYX_MAX_ROWS));
      const int id_pairs = id_rows * n.moe_topk;
      b->gather_id_rows = id_rows;
      b->gather_buf_bytes = paged_gather_bytes(m, pairs);
      b->gather_ids = static_cast<int*>(alloc(size_t(id_pairs) * sizeof(int)));
      b->gather_slot = static_cast<int*>(alloc(size_t(id_pairs) * sizeof(int)));
    }
    // The experts' scores moe_prefetch guesses from, then the mixed rows moe_guess_scores reads the first of.
    b->moe_guess = f(size_t(n.moe_experts) + size_t(std::min(R, FLYX_MAX_ROWS)) * size_t(H));
    b->moe_gu_floats = size_t(ws_sizing::moe_pair_floats(R, n.moe_topk, n.moe_pair, /*prefill=*/false));
    b->moe_gu = f(b->moe_gu_floats);
    b->moe_act = f(size_t(R) * size_t(n.moe_topk) * size_t(n.moe_inter));
    b->moe_sc.pairs = static_cast<int*>(alloc(size_t(R) * size_t(n.moe_topk) * sizeof(int)));
    b->moe_sc.tasks = static_cast<MoeTask*>(
        alloc(size_t(moe_task_room(m->opt.kernels.tuning, R * n.moe_topk, n.moe_experts, R)) * sizeof(MoeTask)));
    b->moe_sc.n_tasks = static_cast<int*>(alloc(kMoeTaskClasses * sizeof(int)));
    b->moe_sc.down_buf = b->moe_gu;
    const MoeStageLayout stage = moe_stage_size(m, R, false);
    auto* stage_base = static_cast<uint8_t*>(alloc(stage.bytes));
    bind_moe_stage(b->moe_sc, stage, stage_base, m, R);
  }
  if (n.latent > 0) {  // a latent MoE's latent_down rows and routed sum (moe_layer)
    b->latent_in = f(size_t(R) * n.latent);
    b->latent_out = f(size_t(R) * n.latent);
  }
  b->h = f(size_t(R) * H);
  b->proj = f(size_t(R) * n.proj);
  b->act = f(size_t(R) * n.act);
  float* oq = f(std::max(size_t(R) * n.gdn_o, size_t(R) * n.q));
  b->gdn_o = oq;
  b->qbuf = oq;
  b->part_floats = part;
  if (n.max_rel_nh > 0 && n.max_rel_extent > 0)
    b->rel_btab = f(size_t(std::min(R, FLYX_MAX_ROWS)) * n.max_rel_nh * n.max_rel_extent);
  if (n.feats) {
    b->cx = f(size_t(R) * n.cx);
    b->ckv = f(size_t(R) * n.ckv);
  }
  if (n.mtp) {
    const int mcat_rows = n.hc_streams ? std::max(R, n.hc_streams) : R;
    b->mcat = f(size_t(mcat_rows) * 2 * H);
    b->mx = f(size_t(R) * H);
    b->mhn = f(size_t(R) * H);
  }
  if (n.shared_proj) b->shared_proj = f(size_t(std::min(R, FLYX_MAX_ROWS)) * n.shared_proj);
}

RowView rows_of(flyx_seq* s, RowBufs* bufs) {
  RowBufs& b = bufs ? *bufs : s->own;
  RowView v;
  v.b = b;
  v.logits = s->logits;
  v.ld_proj = s->ld_proj;
  v.ld_act = s->ld_act;
  v.ld_feats = s->ld_feats;
  v.ld_ckv = s->ld_ckv;
  v.ld_lora = s->m->need.lora;
  v.L = Launch{s->st, &b.scratch, &s->m->opt.kernels, nullptr, &s->side};
  v.L.round_rows = bufs == nullptr;  // the sequence's own buffers hold rounds; prefill passes borrow the shared ones
  return v;
}

const char* layer_major_refusal(const flyx_model_desc& d) {
  auto adapted = [](const auto& linears) {
    return std::any_of(std::begin(linears), std::end(linears), [](const flyx_lora& lora) { return lora.rank > 0; });
  };
  for (int i = 0; i < d.n_blocks; ++i) {
    const auto& b = d.blocks[i];
    // An MTP layer's context runs on every sub-pass in turn, as on consecutive passes: its ring takes the row before a
    // sub-pass from the one before it.
    if (b.kind == FLYX_BLOCK_KV_SHARED_MTP || b.kind == FLYX_BLOCK_EAGLE4) return "a kv-shared MTP or EAGLE-4 drafter";
    // A pass's per-layer inputs are written once and read by every later layer's MLP: no pass has run them a sub-pass
    // at a time.
    if (b.kind == FLYX_BLOCK_PER_LAYER_INPUT) return "per-layer inputs";
    if ((b.kind == FLYX_BLOCK_ATTN && (adapted(b.attn.lora) || b.attn.gate_lora.rank > 0)) ||
        (b.kind == FLYX_BLOCK_MLP && adapted(b.mlp.lora)) ||
        (b.kind == FLYX_BLOCK_REL_ATTN && adapted(b.rel_attn.lora)) || (b.kind == FLYX_BLOCK_MOE && adapted(b.moe.lora)))
      return "adapters";
  }
  return nullptr;
}

bool layer_major_model_takes(flyx_bmodel* m, std::string* why) {
  auto no = [&](const char* reason) {
    if (why) *why = reason;
    return false;
  };
  if (m->layer_major_model_refusal) return no(m->layer_major_model_refusal);
  return true;
}

RowBufs layer_major_slot(const flyx_bmodel* m, const LayerMajor& lm, const RowBufs& b, int slot, int first_row) {
  (void)lm;
  (void)slot;
  const RowNeeds& n = m->need;
  const size_t off = size_t(first_row), H = size_t(m->hidden);
  RowBufs v = b;
  if (b.tokens) v.tokens = b.tokens + off;
  if (b.x) v.x = b.x + off * H;
  if (b.feats) v.feats = b.feats + off * size_t(n.feats);
  if (b.pli) v.pli = b.pli + off * size_t(n.per_layer);
  if (b.ple_ids) v.ple_ids = b.ple_ids + off * size_t(n.ple_heads);
  if (b.hc_wide) v.hc_wide = b.hc_wide + off * size_t(n.hc_streams) * H;
  if (b.hc_inject) v.hc_inject = b.hc_inject + off * size_t(n.hc_streams);
  if (b.loop_msg) v.loop_msg = b.loop_msg + off * size_t(4) * H;
  return v;
}

namespace {
constexpr size_t kPosition3dInts = 6;  // a row's 3-D positions: two sets of three

bool has_vision_stem(const flyx_bmodel* m) {
  for (const Block& b : m->blocks)
    if (std::holds_alternative<VisionStemBlock>(b)) return true;
  return false;
}

}  // namespace

// The model's buffers for a multimodal pass's inputs where the plan's row buffers carve none (RowBufs::in_embeds: a
// model without a vision encoder given embeds), grown to hold embed_rows embedding rows with their row indices and
// position_rows rows of 3-D positions (two sets of three); 0 leaves a buffer as it is.  Under prefill_mu.
void reserve_prefill_inputs(flyx_bmodel* m, size_t embed_rows, size_t position_rows) {
  const size_t need_e = embed_rows * size_t(m->hidden);
  if (need_e > m->prefill_embeds_cap) {
    if (m->prefill_embeds) CK(cudaFree(m->prefill_embeds));
    m->prefill_embeds = nullptr;
    m->prefill_embeds_cap = 0;
    m->prefill_embeds = static_cast<float*>(device_malloc(need_e * sizeof(float)));
    m->prefill_embeds_cap = need_e;
  }
  if (embed_rows > m->prefill_embed_rows_cap) {
    if (m->prefill_embed_rows) CK(cudaFree(m->prefill_embed_rows));
    m->prefill_embed_rows = nullptr;
    m->prefill_embed_rows_cap = 0;
    m->prefill_embed_rows = static_cast<int32_t*>(device_malloc(embed_rows * sizeof(int32_t)));
    m->prefill_embed_rows_cap = embed_rows;
  }
  const size_t need_p = position_rows * kPosition3dInts;
  if (need_p > m->prefill_pos3d_cap) {
    if (m->prefill_pos3d) CK(cudaFree(m->prefill_pos3d));
    m->prefill_pos3d = nullptr;
    m->prefill_pos3d_cap = 0;
    m->prefill_pos3d = static_cast<int32_t*>(device_malloc(need_p * sizeof(int32_t)));
    m->prefill_pos3d_cap = need_p;
  }
}

LayerMajor prefill_layout(const flyx_bmodel* m, int rows, int sub_rows, LayerMajor lm) {
  lm.sub_rows = sub_rows > 0 && rows > sub_rows ? sub_rows : 0;
  lm.alignment = m->prefill_align;
  lm.slots = 0;
  lm.params = nullptr;
  // An unaligned start can shorten the first sub-pass by up to alignment - 1 rows.
  if (lm.sub_rows) lm.slots = layer_major_subs(int64_t(rows) + lm.alignment - 1, lm.sub_rows);
  return lm;
}

std::vector<int> layer_major_boundaries(int rows, const LayerMajor& lm, int position) {
  std::vector<int> ends{0};
  // Use the requested width unless a cut would split a GDN chunk or leave a tail using round kernels.
  for (int at = 0; rows - at > lm.sub_rows;) {
    const int offset = int((int64_t(position) + at + lm.sub_rows) % lm.alignment);
    int end = at + lm.sub_rows - offset;
    const int missing = FLYX_MAX_ROWS + 1 - (rows - end);
    if (missing > 0) end -= layer_major_subs(missing, lm.alignment) * lm.alignment;
    ends.push_back(end);
    at = end;
  }
  ends.push_back(rows);
  return ends;
}

namespace {
size_t pass_input_bytes(const flyx_bmodel* m, int rows) {
  return size_t(rows) * (size_t(m->hidden) * sizeof(float) + (1 + kPosition3dInts) * sizeof(int32_t));
}

}  // namespace

void carve_prefill(const flyx_bmodel* m, int rows, LayerMajor* lm, RowBufs* buffers, const TakeBytes& take,
                   uint64_t* carried_bytes) {
  alloc_rows(m, lm->sub_rows ? lm->sub_rows : rows, true, buffers, take, lm->sub_rows ? lm : nullptr,
             carried_bytes, lm->sub_rows ? rows : 0);
  if (lm->sub_rows) lm->params = static_cast<DevParams*>(take(size_t(lm->slots) * sizeof(DevParams)));
  // A vision encoder's pass inputs (RowBufs::in_embeds) for every row of the pass, sub-passes or not: in the set, so
  // every quote of it (prefill_carried_bytes: the shared buffers' and a temporary plan's own, prefill_workspace, the
  // load estimate's rows) holds them and a pass with an image's rows allocates nothing.  None without an encoder.
  if (has_vision_stem(m)) {
    // One trailing allocation. The two index arrays only require int32 alignment.
    auto* inputs = static_cast<uint8_t*>(take(pass_input_bytes(m, rows)));
    buffers->in_embeds = reinterpret_cast<float*>(inputs);
    buffers->in_embed_rows = reinterpret_cast<int32_t*>(inputs + size_t(rows) * m->hidden * sizeof(float));
    buffers->in_pos3d = buffers->in_embed_rows + rows;
  }
  // A plan's own buffers: the pass rings of its passes' rows at once (a sub-pass's in layer-major order), which its
  // passes past a session's sliding-window ring room write and read those caches through (window_pass_ring); in the
  // set, so every quote of a plan's own buffers holds them.  None in the shared buffers, nor without such a cache.
  if (lm->pass_rings) {
    const int at_once = lm->sub_rows ? lm->sub_rows : rows;
    const PassRingLayout rings = pass_ring_layout(m->need.pass_rings, int(m->states.kv.size()), at_once);
    if (rings.bytes) {
      buffers->pass_rings = static_cast<uint8_t*>(take(size_t(rings.bytes)));
      buffers->pass_ring_rows = at_once;
    }
  }
}

size_t prefill_carried_bytes(const flyx_bmodel* m, int rows, const LayerMajor& layout, uint64_t* carried_bytes) {
  LayerMajor lm = layout;
  RowBufs probe{};
  TakeFrom count{reinterpret_cast<uint8_t*>(uintptr_t(256))};
  if (carried_bytes) *carried_bytes = 0;
  carve_prefill(m, rows, &lm, &probe, std::ref(count), carried_bytes);
  return count.off;
}

namespace {

size_t prefill_part_floats(const flyx_bmodel* m, int R, int enclosing_rows) {
  size_t part = 0;
  for (const Block& blk : m->blocks) {
    if (const auto* a = std::get_if<AttnBlock>(&blk)) {
      const bool flash = m->opt.kernels.attention != kAttnSplit;
      part = std::max(part, attention_partial_floats(flash ? std::min(R, FLYX_MAX_ROWS) : R, a->nh, a->hd,
                                                     kPrefillSplits));
      if (flash && !a->window && !a->sinks && a->index_state < 0 && a->kv >= 0 &&
          size_t(a->kv) < m->states.kv.size() && m->states.kv[a->kv].fp8()) {
        part = std::max(part,
                        flash_gqa_split_partial_floats(m->opt.kernels.tuning, a->nh, a->nkv, a->hd,
                                                       enclosing_rows ? enclosing_rows : R, m->max_ctx,
                                                       enclosing_rows ? R : 0));
      }
      if (a->index_state >= 0)
        part = std::max(part, attention_partial_floats(std::min(R, FLYX_MAX_ROWS), a->nh, a->hd, kQsaDecodeSplits));
    } else if (const auto* r = std::get_if<RelAttnBlock>(&blk)) {
      const bool flash = m->opt.kernels.attention != kAttnSplit && r->d_rel <= 64;
      part = std::max(part, attention_partial_floats(flash ? std::min(R, FLYX_MAX_ROWS) : R, r->nh, r->hd,
                                                     kPrefillSplits));
    }
  }
  return part;
}

// Only the fused chunked pass reads packed rows directly. A scalar recurrence needs its full token set,
// and the unfused chunked pass also spreads those tokens into float32 pseudo-rows.
bool gdp_packs(const flyx_bmodel* m, const GdnDims& gd) {
  return gd.updates > 1 && m->opt.fusion && gdn_chunk_takes(gd.one_update());
}

static_assert(sizeof(MoeTask) == ws_sizing::kMoeTaskBytes, "MoeTask size must match op_sizing::kMoeTaskBytes");
static_assert(kMoeTaskClasses == ws_sizing::kMoeTaskClasses, "kMoeTaskClasses must match op_sizing");
static_assert(kLoopGates == ws_sizing::kLoopControlGates, "kLoopGates must match op_sizing");
static_assert(kLoraEarlyRows == ws_sizing::kLoraEarlyRows, "kLoraEarlyRows must match op_sizing");
static_assert(kQ8Tiles == ws_sizing::detail::kQ8PrefillTiles, "kQ8Tiles must match op_sizing");
static_assert(8 * kRoundCounts == ws_sizing::detail::kRoundPartsColumns, "kRoundCounts must match op_sizing");
static_assert(kSideColumns == ws_sizing::detail::kSideStreamColumns, "kSideColumns must match op_sizing");
static_assert(kPrefillSplits == ws_sizing::detail::kPrefillAttentionSplits, "kPrefillSplits must match op_sizing");
static_assert(kRoundSplits == ws_sizing::detail::kRoundAttentionSplits, "kRoundSplits must match op_sizing");
static_assert(kQsaDecodeSplits == ws_sizing::detail::kQsaDecodeSplits, "kQsaDecodeSplits must match op_sizing");

PrefillWorkspaceSpec make_prefill_workspace_spec(const flyx_bmodel* m, int R, int enclosing_rows, WorkspaceOpKind kind,
                                                 bool is_global, bool has_loop, int moe_experts) {
  const RowNeeds& n = m->need;
  PrefillWorkspaceSpec spec;
  spec.hidden = m->hidden;
  spec.k_max = n.k_max;
  spec.target_k_max = n.target_k_max;
  spec.proj = n.proj;
  spec.act = n.act;
  spec.gdn_o = n.gdn_o;
  spec.q = n.q;
  spec.attn_state = n.attn_state;
  spec.split_state = n.split_state;
  spec.lora = n.lora;
  spec.lora_part = n.lora_part;
  spec.lora_moe = n.lora_moe;
  spec.cx = n.cx;
  spec.ckv = n.ckv;
  spec.mtp = n.mtp;
  spec.glu = n.glu;
  spec.target_glu = n.target_glu;
  spec.q8 = n.q8;
  spec.f32_rows = m->opt.kernels.prefill_fp4;
  spec.has_feats = n.feats > 0;
  spec.ple_embed = n.ple_embed;
  spec.ple_input = n.ple_input;
  spec.ple_heads = n.ple_heads;
  spec.hc_streams = m->hc_static ? 0 : n.hc_streams;  // hc_norm: READ and WRITE norm no stream
  spec.index_proj = n.index_proj;
  spec.index_keep = n.index_keep;
  spec.max_bank = n.max_bank;
  spec.max_loop_rank = n.max_loop_rank;
  spec.rel_q = n.rel_q;
  spec.max_rel_extent = n.max_rel_extent;
  spec.sink = n.sink;
  spec.kv_dim = n.kv_dim;
  spec.kv_dyn = n.kv_dyn;
  spec.moe_experts = n.moe_experts;
  spec.moe_topk = n.moe_topk;
  spec.moe_inter = n.moe_inter;
  spec.moe_pair = n.moe_pair;
  spec.moe_latent = n.latent;
  spec.rows = R;
  spec.kind = kind;
  spec.is_global = is_global;
  spec.has_loop = has_loop;
  spec.op_moe_experts = moe_experts;

  const int s_rows = prefill_scratch_rows(kind, R, n.mtp, n.hc_streams);
  decode_once_stage_need(m, s_rows, &spec.decode_once_codes_bytes, &spec.decode_once_scales_bytes);

  if (kind == WorkspaceOpKind::moe || (kind == WorkspaceOpKind::generic && n.moe_experts > 0)) {
    const int mr = prefill_moe_rows(kind, R, n.moe_mxfp4);
    spec.moe_stage = moe_stage_spec(m, mr, /*prefill=*/true);
    spec.moe_task_room = size_t(moe_task_room(m->opt.kernels.tuning, mr * n.moe_topk, n.moe_experts, mr));
  }
  if (kind == WorkspaceOpKind::rel_attn || kind == WorkspaceOpKind::generic) {
    spec.part_floats = prefill_part_floats(m, R, enclosing_rows);
  }
  if (kind == WorkspaceOpKind::generic && !m->states.gdn.empty()) {
    const int Rg = std::max(R, gdn_chunk_rows());
    for (const GdnDims& gd : m->states.gdn) {
      if (gdp_packs(m, gd)) {
        const size_t packed = ws_sizing::gdp_packed_layout(Rg, gd.nk, gd.nv, gd.dk, gd.dv, gd.updates).floats;
        spec.gdp_pseudo_floats = std::max(spec.gdp_pseudo_floats, packed);
        continue;
      }
      const size_t set = GdnBufs::prefill(Rg, gd).floats();
      spec.gdn_pre_floats = std::max(spec.gdn_pre_floats, set);
      if (gd.updates > 1 && gdn_chunk_takes(gd.one_update())) {
        const GdnBufs pseudo = GdnBufs::pseudo(Rg, gd);
        spec.gdp_token_floats = std::max(spec.gdp_token_floats, set);
        spec.gdp_pseudo_floats = std::max(spec.gdp_pseudo_floats, pseudo.floats());
        spec.gdp_out_floats = std::max(spec.gdp_out_floats, size_t(pseudo.rows_cap) * size_t(gd.nv) * size_t(gd.dv));
      }
    }
  }
  if (kind == WorkspaceOpKind::drafter_context) {
    if (const int at = m->drafters.dflash_block(); at >= 0) {
      const auto& df = block<DFlashBlock>(m, at);
      spec.dflash_stage_taps = df.n_taps;
      spec.dflash_target_hidden = df.target_hidden;
    }
  }
  return spec;
}

void bind_prefill_workspace_layout(const flyx_bmodel* m, const PrefillWorkspaceSpec& spec,
                                   const PrefillWorkspaceLayout& lay, void* base, RowBufs* b) {
  if (!lay.scratch.empty()) {
    void* mem = lay.scratch.ptr<void>(base);
    b->scratch = scratch_carve(mem, lay.scratch.bytes, lay.scratch_rows, lay.scratch_k_max, spec.q8, spec.f32_rows,
                               spec.glu, spec.f32_rows, kPlanesStaged);
    // Gate 4: bound target prefill dispatch predicates (per-row INT8 scratch carving, staging gates) by the target's
    // own scratch layout, so attaching a drafter with a wider k_max (e.g. DFlash2 taps) or non-packed MLP never
    // inflates which kernels target blocks pick.
    if (spec.kind != WorkspaceOpKind::drafter_context && lay.scratch_rows > FLYX_MAX_ROWS && spec.target_k_max > 0) {
      const int target_km =
          std::min(lay.scratch_k_max, std::max(64, int(ws_sizing::round_up_64(spec.target_k_max))));
      const size_t t_bytes = scratch_bytes(lay.scratch_rows, target_km, spec.q8, spec.f32_rows, spec.target_glu,
                                           spec.f32_rows, kPlanesStaged);
      const Scratch ts = scratch_carve(reinterpret_cast<void*>(256), t_bytes, lay.scratch_rows, target_km, spec.q8,
                                       spec.f32_rows, spec.target_glu, spec.f32_rows, kPlanesStaged);
      auto up256 = [](uintptr_t v) { return (v + 255) & ~uintptr_t(255); };
      const uintptr_t t_reg_b_lo =
          up256(reinterpret_cast<uintptr_t>(ts.q8_scale) + (ts.abuf_cap / 32) * sizeof(float));
      const uintptr_t t_f32_lo = up256(reinterpret_cast<uintptr_t>(ts.q8_scale));
      uintptr_t t_hi = reinterpret_cast<uintptr_t>(ts.run_sums) + (ts.abuf_cap / 16) * sizeof(float);
      if (ts.glu) t_hi = std::max(t_hi, reinterpret_cast<uintptr_t>(ts.glu) + ts.glu_cap * sizeof(bf16));
      b->scratch.pass_abuf_cap = ts.abuf_cap;
      b->scratch.pass_reg_b_bytes = t_hi > t_reg_b_lo ? size_t(t_hi - t_reg_b_lo) : 0;
      b->scratch.pass_f32_tail_bytes = t_hi > t_f32_lo ? size_t(t_hi - t_f32_lo) : 0;
    }
    if (!lay.w_stage_scale.empty()) {
      b->scratch.w_stage_q8 = lay.w_stage_q8.ptr<int8_t>(base);
      b->scratch.w_stage_scale = lay.w_stage_scale.ptr<float>(base);
      b->scratch.w_stage_q8_cap = lay.w_stage_q8.bytes;
      b->scratch.w_stage_scale_cap = lay.w_stage_scale.bytes;
    }
  }
  if (lay.loop_msg.valid()) b->loop_msg = lay.loop_msg.ptr<float>(base);
  if (lay.index_proj.valid()) b->index_proj = lay.index_proj.ptr<float>(base);
  if (lay.index_selected.valid()) b->index_selected = lay.index_selected.ptr<int>(base);
  if (lay.lora.valid()) b->lora = lay.lora.ptr<float>(base);
  if (lay.lora_part.valid()) b->lora_part = lay.lora_part.ptr<float>(base);
  if (lay.h.valid()) b->h = lay.h.ptr<float>(base);
  if (lay.bind_cx_ckv_clear || lay.proj.valid() || spec.kind == WorkspaceOpKind::generic ||
      spec.kind == WorkspaceOpKind::moe)
    b->proj = lay.proj.ptr<float>(base);
  if (lay.bind_cx_ckv_clear || lay.act.valid() || spec.kind == WorkspaceOpKind::generic)
    b->act = lay.act.ptr<float>(base);
  if (lay.post_raw.valid()) b->post_raw = lay.post_raw.ptr<float>(base);
  if (lay.attn_in.valid()) b->attn_in = lay.attn_in.ptr<float>(base);
  if (lay.ctrl_cat.valid()) b->ctrl_cat = lay.ctrl_cat.ptr<float>(base);
  if (lay.ctrl_gf.valid()) b->ctrl_gf = lay.ctrl_gf.ptr<float>(base);
  if (lay.ctrl_gate.valid()) b->ctrl_gate = lay.ctrl_gate.ptr<float>(base);
  if (lay.ctrl_scratch.valid()) b->ctrl_scratch = lay.ctrl_scratch.ptr<float>(base);
  if (lay.rel_q.valid()) b->rel_q = lay.rel_q.ptr<float>(base);
  if (lay.sink.valid()) b->sink = lay.sink.ptr<float>(base);
  if (lay.kv_conv.valid()) b->kv_conv = lay.kv_conv.ptr<float>(base);
  if (lay.bind_kv_dyn_clear || lay.kv_dyn.valid()) b->kv_dyn = lay.kv_dyn.ptr<float>(base);
  if (lay.bind_cx_ckv_clear || lay.cx.valid()) b->cx = lay.cx.ptr<float>(base);
  if (lay.bind_cx_ckv_clear || lay.ckv.valid()) b->ckv = lay.ckv.ptr<float>(base);
  if (lay.bind_tap_stage_clear || lay.tap_stage.valid()) b->tap_stage = lay.tap_stage.ptr<float>(base);
  if (lay.mcat.valid()) b->mcat = lay.mcat.ptr<float>(base);
  if (lay.mhn.valid()) b->mhn = lay.mhn.ptr<float>(base);
  if (lay.mx.valid()) b->mx = lay.mx.ptr<float>(base);
  if (lay.ple_embed.valid()) b->ple_embed = lay.ple_embed.ptr<float>(base);
  if (lay.ple_input.valid()) b->ple_input = lay.ple_input.ptr<float>(base);
  if (lay.hc_norm.valid()) b->hc_norm = lay.hc_norm.ptr<float>(base);
  if (lay.gdn_qbuf_fallback_h) {
    b->gdn_o = b->h;
    b->qbuf = b->h;
    b->part = nullptr;
  } else {
    if (lay.gdn_o.valid()) b->gdn_o = lay.gdn_o.ptr<float>(base);
    if (lay.qbuf.valid()) b->qbuf = lay.qbuf.ptr<float>(base);
    if (lay.part.valid()) b->part = lay.part.ptr<float>(base);
  }
  if (lay.bind_part_cap) b->part_cap_floats = lay.part_cap_floats;
  if (lay.attn_state.valid()) b->attn_state = lay.attn_state.ptr<float>(base);
  if (lay.split_state.valid()) b->split_state = lay.split_state.ptr<float>(base);
  if (lay.bind_gdn_pre && !m->states.gdn.empty()) {
    const int Rg = std::max(spec.rows, gdn_chunk_rows());
    b->pre = GdnBufs::prefill(Rg, m->states.gdn[0]);
    b->pre.base = lay.act.ptr<float>(base);
    b->gdp_pseudo = {};
    b->gdp_out = nullptr;
    for (const GdnDims& gd : m->states.gdn) {
      if (gd.updates > 1 && lay.gdp_pseudo.valid()) {  // a gated delta product's pseudo set and outputs (gdn_layer)
        b->gdp_pseudo = GdnBufs::pseudo(Rg, gd);
        b->gdp_pseudo.base = lay.gdp_pseudo.ptr<float>(base);
        b->gdp_out = lay.gdp_out.ptr<float>(base);
        break;
      }
    }
  }
  if (lay.moe_idx.valid()) b->moe_idx = lay.moe_idx.ptr<int>(base);
  if (lay.bind_lora_ids_clear || lay.lora_ids.valid()) b->lora_ids = lay.lora_ids.ptr<int>(base);
  if (lay.moe_w.valid()) b->moe_w = lay.moe_w.ptr<float>(base);
  if (lay.latent_in.valid()) b->latent_in = lay.latent_in.ptr<float>(base);
  if (lay.latent_out.valid()) b->latent_out = lay.latent_out.ptr<float>(base);
  if (lay.bind_moe_stage) {
    b->moe_gu = lay.moe_gu.ptr<float>(base);
    b->moe_gu_floats = lay.moe_gu.bytes / sizeof(float);
    b->moe_act = lay.moe_act.ptr<float>(base);
    b->moe_sc.pairs = lay.moe_pairs.ptr<int>(base);
    b->moe_sc.tasks = lay.moe_tasks.ptr<MoeTask>(base);
    b->moe_sc.n_tasks = lay.moe_n_tasks.ptr<int>(base);
    b->moe_sc.down_buf = b->moe_gu;
    bind_moe_stage(b->moe_sc, lay.moe_stage, lay.moe_stage_buf.ptr<uint8_t>(base), m, lay.moe_group_rows);
  }
}

}  // namespace

size_t carve_prefill_workspace(const flyx_bmodel* m, int R, int enclosing_rows, WorkspaceOpKind kind, bool is_global,
                               bool has_loop, int moe_experts, void* base, RowBufs* b, bool* carved_scratch) {
  if (carved_scratch) *carved_scratch = false;
  if (R <= 0) return 0;
  const PrefillWorkspaceSpec spec =
      make_prefill_workspace_spec(m, R, enclosing_rows, kind, is_global, has_loop, moe_experts);
  const PrefillWorkspaceLayout lay = layout_prefill_workspace(spec);
  if (b) bind_prefill_workspace_layout(m, spec, lay, base, b);
  if (carved_scratch) *carved_scratch = b && !lay.scratch.empty();
  return lay.total_bytes;
}

size_t prefill_max_workspace_bytes(const flyx_bmodel* m, int R, int enclosing_rows) {
  if (R <= 0) return 0;
  bool only_rel_moe = !m->blocks.empty();
  bool any_rel_moe = false;
  size_t peak = 0;
  for (const Block& blk : m->blocks) {
    if (const auto* r = std::get_if<RelAttnBlock>(&blk)) {
      any_rel_moe = true;
      peak = std::max(peak, carve_prefill_workspace(m, R, enclosing_rows, WorkspaceOpKind::rel_attn, r->window == 0,
                                                    r->loop_rank > 0, 0, nullptr, nullptr));
    } else if (const auto* f = std::get_if<MoeBlock>(&blk); f && m->need.rel_q > 0 && f->mlp < 0 &&
                                                              f->shared_inter == 0 && !f->router_in && f->latent == 0) {
      any_rel_moe = true;
      peak = std::max(peak, carve_prefill_workspace(m, R, enclosing_rows, WorkspaceOpKind::moe, false,
                                                    f->loop_rank > 0, f->n_experts, nullptr, nullptr));
    } else if (std::holds_alternative<EmbedBlock>(blk) || std::holds_alternative<HeadBlock>(blk)) {
      peak = std::max(peak, carve_prefill_workspace(m, R, enclosing_rows, WorkspaceOpKind::res_mix, false, false, 0,
                                                    nullptr, nullptr));
    } else if (std::holds_alternative<DSparkBlock>(blk)) {
      peak = std::max(peak, carve_prefill_workspace(m, R, enclosing_rows, WorkspaceOpKind::drafter_context, false,
                                                    false, 0, nullptr, nullptr));
    } else if (std::holds_alternative<DSparkLayer>(blk)) {
      // DSpark layers run only in decode rounds, never in prefill workspace.
    } else {
      only_rel_moe = false;
    }
  }
  if (!any_rel_moe || !only_rel_moe) {
    peak = std::max(peak, carve_prefill_workspace(m, R, enclosing_rows, WorkspaceOpKind::generic, true,
                                                  m->need.max_loop_rank > 0, m->need.moe_experts, nullptr, nullptr));
  }
  return peak;
}

namespace {

// Whether the target's HC block of `phase` runs in a prefill step of its own (regions/step_spans.h): the embedding's
// step runs the HC EXPAND, the head's output_hc's COLLAPSE (an MTP drafter's COLLAPSE runs in its draft, not in a
// step).
bool hc_phase_in_step(const flyx_bmodel* m, int phase) {
  for (size_t i = 0; i < m->blocks.size(); ++i)
    if (const auto* h = std::get_if<HcBlock>(&m->blocks[i]); h && h->phase == phase && !m->of_drafter(i)) return true;
  return false;
}

// A drafter whose context runs as a paged prefill step (regions/pass_steps.cpp is_paged_drafter_context).
bool has_paged_drafter_context(const flyx_bmodel* m) {
  for (const Block& blk : m->blocks) {
    if (std::holds_alternative<DSparkBlock>(blk) || std::holds_alternative<DFlashBlock>(blk)) return true;
  }
  return false;
}

}  // namespace

size_t prefill_pass_workspace_bytes(const flyx_bmodel* m, int R) {
  if (R <= 0) return 0;
  size_t peak = prefill_max_workspace_bytes(m, R, 0);
  if (has_paged_drafter_context(m))
    peak = std::max(peak, carve_prefill_workspace(m, R, 0, WorkspaceOpKind::drafter_context, false, false, 0, nullptr,
                                                  nullptr));
  return std::max(peak, carve_prefill_workspace(m, 1, 0, WorkspaceOpKind::head, true, m->need.max_loop_rank > 0,
                                                m->need.moe_experts, nullptr, nullptr));
}

int bound_pass_rows(const flyx_bmodel* m, int asked, int max_pass_rows) {
  if (!m->paged || asked <= 0 || max_pass_rows <= 0) return 0;
  return std::min(asked, max_pass_rows);
}

int prefill_workspace_minimum(flyx_bmodel* m, int32_t rows, int32_t enclosing_rows, int32_t step_kind,
                              uint64_t* out_bytes) try {
  if (!m || !out_bytes) return fail("prefill_workspace_minimum: null argument");
  if (rows <= 0) return fail("prefill_workspace_minimum: rows must be positive");
  if (enclosing_rows < 0) return fail("prefill_workspace_minimum: enclosing rows must not be negative");
  if (step_kind < -1 || step_kind > FLYX_RES_STEP_DRAFTER_ROUND)
    return fail("prefill_workspace_minimum: unknown step kind");
  // Six of the backend's own choices outgrow the models' generic sizing of an op; only they name a floor, and every
  // other mode, model and width names 0 (the manifest stands).  Whether one applies is read from what the load
  // settled (RowNeeds::load_q8, decode_once_from) in O(1); how much is the real carve of the step's ops at its rows
  // (carve_prefill_workspace, the function the pass carves by), never an estimate.
  // * The forced split attention: its partials span every row, where flash caps them at a round's rows plus its
  //   split-KV bound (prefill_part_floats). A layer step names the widest carve at these rows over every op kind
  //   (prefill_max_workspace_bytes): a manifest step does not say which of its ops is the attention's, so the
  //   maximum is the one floor that covers the step holding it, at the price of also raising a layer step whose
  //   widest op is another's. The embedding's and the head's steps name the generic carve of the HC EXPAND /
  //   COLLAPSE they run (none without hyper-connections); a drafter's context carves the same under either
  //   attention and names none.
  // * 8-bit staging the load made (load_q8: hyper-connection projections made Q8_0, or a drafter's linears with
  //   8-bit inputs beside a target without any: draft_weights=q8, auto beside GGML blocks, packed blocks kept as
  //   stored): RowNeeds::q8 lands in every op's carve, so each step kind names the real carve of the ops it runs: a
  //   layer step's widest as above, the embedding's and the head's their HC generic carve, the head's also its own
  //   GEMM on the pass's last row (classify_node_workspace: a prefill head is arg0's one row), a drafter's paged
  //   context its context carve.  A target with 8-bit inputs of its own names none for a drafter's: the generic
  //   sizing has q8 from the target's activations already.
  // * Decode-once weight staging (decode_once_stage_need), from the width the GPU's tuning table first takes it
  //   for one of the model's matrices: every op's scratch at these rows holds it, so the same kinds as load_q8 name
  //   their carve, the head's own one-row GEMM aside (decode-once never takes a round's rows).  Below that width,
  //   on a GPU without such a rule, or under tuning=defaults, nothing.
  // * NVFP4 experts' inputs staged as bf16 rows of the whole pass (nvfp4_pass_stage_bf16: moe_nvfp4=1, or 2 on a GPU
  //   without sm_120a's FP4 tensor cores), where the models' sizing, which cannot see the GPU, quotes the FP4
  //   planes and 256-row chunks of sm_120a (op_sizing::moe_stage_bytes): the stage lands in the carve of every op
  //   that takes the MoE's scratch, so the same kinds as decode-once name their carve.
  // * A gated delta product without the packed scan needs its float32 token set. An unfused scan also
  //   holds every pseudo-row and its output. The layer and any HC generic steps need their actual carve.
  // * Gateless MXFP4 experts' raw up rows (RowNeeds::moe_raw_up) in a pass past a round's rows: the models' sizing
  //   quotes passes that stage the activations in 8 bits, which fusion=0, moe_mmq=0 and blocks=bf16
  //   passes do not (gateless_passes_stage_up).  The rows land in the same carves as the token set, so the same kinds name theirs.
  // -1 (any step) names the largest of its kinds' floors.
  PrefillStepFloorPolicy policy;
  policy.split_attention = m->opt.kernels.attention == kAttnSplit;
  policy.load_q8 = m->need.load_q8;
  policy.decode_once_from = m->need.decode_once_from;
  policy.nvfp4_pass_bf16 = nvfp4_pass_stage_bf16(m, rows);
  policy.has_hc_expand_step = !m->hc_static && hc_phase_in_step(m, FLYX_HC_EXPAND);  // a static one carves nothing
  policy.has_hc_collapse_step = hc_phase_in_step(m, FLYX_HC_COLLAPSE);
  policy.has_paged_drafter_context = has_paged_drafter_context(m);
  policy.has_generic_drafter_context =
      paged::paged_mtp_part_block(m) >= 0 || m->drafters.has(DrafterKind::kEagle4);
  policy.gdp_token_set = m->need.gdp && std::any_of(m->states.gdn.begin(), m->states.gdn.end(), [&](const GdnDims& gd) {
    return gd.updates > 1 && !gdp_packs(m, gd);
  });
  policy.moe_raw_up = m->need.moe_raw_up;
  *out_bytes = compute_prefill_workspace_minimum(
      rows, step_kind, policy, [&] { return uint64_t(prefill_max_workspace_bytes(m, rows, enclosing_rows)); },
      [&] {
        return uint64_t(carve_prefill_workspace(m, rows, enclosing_rows, WorkspaceOpKind::generic, true,
                                                m->need.max_loop_rank > 0, m->need.moe_experts, nullptr, nullptr));
      },
      [&] {
        return uint64_t(carve_prefill_workspace(m, 1, enclosing_rows, WorkspaceOpKind::head, true,
                                                m->need.max_loop_rank > 0, m->need.moe_experts, nullptr, nullptr));
      },
      [&] {
        return uint64_t(carve_prefill_workspace(m, rows, enclosing_rows, WorkspaceOpKind::drafter_context, false,
                                                false, 0, nullptr, nullptr));
      });
  return 0;
} catch (const std::exception& e) {
  return fail_exception(e, "prefill_workspace_minimum: ");
}

void zero_workspace_counters(const Scratch& sc, cudaStream_t st) {
  if (sc.q8_count) CK(cudaMemsetAsync(sc.q8_count, 0, kQ8Tiles * sizeof(int), st));
  if (sc.round_count && sc.round_count_cap > 0)
    CK(cudaMemsetAsync(sc.round_count, 0, size_t(sc.round_count_cap) * sizeof(int), st));
  if (sc.side_count && sc.side_count_cap > 0)
    CK(cudaMemsetAsync(sc.side_count, 0, size_t(sc.side_count_cap) * sizeof(int), st));
}

void paged::ensure_runtime(flyx_bmodel* m) {
  if (m->paged) return;
  auto on_dev = [m](int64_t delta) {
    if (delta >= 0) m->paged_dev_bytes.fetch_add(size_t(delta), std::memory_order_relaxed);
    else m->paged_dev_bytes.fetch_sub(size_t(-delta), std::memory_order_relaxed);
  };
  auto on_host = [m](int64_t delta) {
    if (delta >= 0) m->pinned_bytes.fetch_add(size_t(delta), std::memory_order_relaxed);
    else m->pinned_bytes.fetch_sub(size_t(-delta), std::memory_order_relaxed);
  };
  auto on_pageable = [m](int64_t delta) {
    if (delta >= 0) m->pageable_weight_bytes.fetch_add(size_t(delta), std::memory_order_relaxed);
    else m->pageable_weight_bytes.fetch_sub(size_t(-delta), std::memory_order_relaxed);
  };
  uint32_t classes = paged::kActivePagedClasses;
  if (m->need.max_bank == 0) {
    // Linear-residual models update one carried hidden buffer in place (no AttnRes/loop residual banks),
    // so row_result objects do not need streaming-arena VRAM or host write-backs.
    classes &= ~paged::object_class_bit(paged::ObjectClass::row_result);
  }
  if (m->need.feats == 0) {
    classes &= ~paged::object_class_bit(paged::ObjectClass::feature_tap);
  }
  m->paged.reset(new paged::PagedRuntime(/*device=*/-1, classes, std::move(on_dev),
                                         std::move(on_host), /*register_audit=*/true, std::move(on_pageable)));
  m->paged->set_pinned_ceiling([m] { return compute_live_pinned_ceiling(m); });
}

uint8_t* map_prefill_workspace(flyx_bmodel* m, size_t bytes, cudaStream_t wait_stream_on_shrink) {
  paged::ensure_runtime(m);
  int ws_id = m->paged->workspace_object();
  if (ws_id < 0) {
    // Reserve VA for the largest shape the model can run (rows up to max_ctx, as the load grid publishes):
    // VA is address space only and pages map on demand, while a later grow would move the base under every
    // pointer (session arenas, captured graphs) already carved from it.
    const int max_r = std::max(m->max_ctx, 1);
    const size_t max_ws = std::max(bytes, prefill_max_workspace_bytes(m, max_r, max_r));
    ws_id = m->paged->ensure_workspace_va(max_ws);
  }
  auto& objs = m->paged->objects();
  const size_t target = vmm::round_up(bytes, objs.granule());
  if (target > objs.get(ws_id).va_bytes) {
    if (objs.get(ws_id).mapped_bytes > 0) {
      if (wait_stream_on_shrink) CK(cudaStreamSynchronize(wait_stream_on_shrink));
      objs.unmap_device(ws_id);
    }
    m->paged->ensure_workspace_va(target);
  }
  const auto& rec = objs.get(ws_id);
  if (target < rec.mapped_bytes && wait_stream_on_shrink) {
    CK(cudaStreamSynchronize(wait_stream_on_shrink));
  }
  objs.map_device(ws_id, target);
  return objs.get(ws_id).device_ptr();
}

void unmap_prefill_workspace(flyx_bmodel* m, cudaStream_t wait_stream, bool release_to_driver) {
  if (!m || !m->paged) return;
  const int ws_id = m->paged->workspace_object();
  if (ws_id >= 0) {
    auto& objs = m->paged->objects();
    if (objs.get(ws_id).mapped_bytes > 0) {
      if (wait_stream) CK(cudaStreamSynchronize(wait_stream));
      objs.unmap_device(ws_id);
    }
  }
  // PagePool::trim(0) destroys only idle unlent granules; never gate it on lent_bytes() == 0,
  // or freed workspace granules stay stranded in the pool whenever resident objects are mapped.
  if (release_to_driver) {
    m->paged->device_pool().trim(0);
  }
}

size_t prefill_layout_bytes(const flyx_bmodel* m, int rows, const LayerMajor& layout, uint64_t* carried_bytes) {
  const size_t carried = prefill_carried_bytes(m, rows, layout, carried_bytes);
  const int step_r = layout.sub_rows ? layout.sub_rows : rows;
  const int enc_r = layout.sub_rows ? rows : 0;
  const size_t ws = prefill_max_workspace_bytes(m, step_r, enc_r);
  const size_t gran = vmm_granularity();
  const size_t ws_rounded = gran ? vmm::round_up(ws, gran) : ws;
  return size_add(carried, ws_rounded);
}

namespace {
size_t prefill_set_bytes(const flyx_bmodel* m, int rows, int sub) {
  return prefill_layout_bytes(m, rows, prefill_layout(m, rows, sub, m->layer_major), nullptr);
}

// The shared prefill buffers run passes as one: no layer-major sub-passes.
LayerMajor layer_major_for_rows(flyx_bmodel* m, int rows) { return prefill_layout(m, rows, 0, m->layer_major); }

// The buffers of `rows` rows carved from `base` (a vision model's multimodal inputs among them), the scratch header a
// strata session's use dirties noted.
void carve_prefill_rows(flyx_bmodel* m, int rows, void* base, LayerMajor lm) {
  TakeFrom slab{static_cast<uint8_t*>(base)};
  carve_prefill(m, rows, &lm, &m->prefill_bufs, std::ref(slab));
  audit::row_extents(m->prefill_bufs, base, slab.off);
  if (lm.sub_rows) {
    // The kernel a layer-major pass starts with, run once now: its module's lazy load took 1.5 s of the first
    // pass's host time on an RTX 5070 Ti (Linux, CUDA 13.0), the GPU idle.
    params_at(lm.params, lm.params, 0, nullptr);
  }
  m->layer_major = lm;
  m->prefill_lm_active = lm.sub_rows > 0;
  m->prefill_zero_ptr = nullptr;
  m->prefill_zero_bytes = 0;
  if (m->prefill_bufs.scratch.row_scale && m->prefill_bufs.scratch.q8) {
    const uintptr_t lo = reinterpret_cast<uintptr_t>(m->prefill_bufs.scratch.row_scale);
    const uintptr_t hi = reinterpret_cast<uintptr_t>(m->prefill_bufs.scratch.q8);
    if (hi > lo) {
      m->prefill_zero_ptr = m->prefill_bufs.scratch.row_scale;
      m->prefill_zero_bytes = size_t(hi - lo);
    }
  }
}

// The addresses a slab reserves: room for passes of 4,096 rows (the widest a request's plan takes on its own), or of
// `rows` where wider, so a request's plan resizes it in place.
constexpr int kSlabRows = 4096;

void clear_prefill_rows(flyx_bmodel* m) noexcept {
  if (m->prefill_vmm) m->prefill_vmm->release();
  m->prefill_vmm_ptr = nullptr;
  m->prefill_vmm_bytes.store(0, std::memory_order_relaxed);
  for (void* q : m->prefill_allocs) cudaFree(q);
  m->prefill_allocs.clear();
  m->prefill_bytes = 0;
  m->prefill_bufs = {};
  m->prefill_rows = 0;
  m->prefill_zero_ptr = nullptr;
  m->prefill_zero_bytes = 0;
  m->prefill_dirty = false;
  m->layer_major.sub_rows = m->layer_major.slots = 0;
  m->layer_major.params = nullptr;
}

// The shared prefill buffers for `rows` rows.  Over VMM they are backed by a PoolVmmBuf borrowing granules from
// PagedRuntime's DevicePool: shrinking returns excess granules to DevicePool immediately; growing reuses idle pool
// granules before asking the driver for more, and reserves VA for kSlabRows so request plans resize in place.
// Without VMM, falls back to cudaMalloc.
void make_prefill_rows(flyx_bmodel* m, int rows) {
  const audit::Scope audit_scope("workspace", "prefill rows");
  const LayerMajor lm = layer_major_for_rows(m, rows);
  const size_t total = prefill_carried_bytes(m, rows, lm, nullptr);
  const size_t need_all = prefill_layout_bytes(m, rows, lm, nullptr);
  if (vmm_supported()) {
    if (m->prefill_ev) CK(cudaEventSynchronize(m->prefill_ev));
    paged::ensure_runtime(m);
    paged::PagePool& pool = m->paged->device_pool();
    const size_t gran = pool.granule();
    const size_t cur_mapped = m->prefill_vmm ? m->prefill_vmm->mapped_bytes() : 0;
    const size_t want_mapped = (total + gran - 1) / gran * gran;
    const size_t want_all = (need_all + gran - 1) / gran * gran;
    const size_t reserve =
        rows < kSlabRows
            ? std::max(total,
                       prefill_carried_bytes(m, kSlabRows, prefill_layout(m, kSlabRows, 0, m->layer_major), nullptr))
            : total;
    if (m->prefill_vmm && !m->prefill_vmm->empty() &&
        (want_mapped < cur_mapped || want_mapped > m->prefill_vmm->va_bytes())) {
      // Wait for any in-flight work touching the old mapping before unmapping tail or relocating VA.
      CK(device_synchronize());
    }
    // Check total room (carried + peak paged workspace) beyond what is already held or idle in DevicePool.
    const size_t avail = cur_mapped + pool.free_bytes();
    if (want_all > avail) {
      device_room(want_all - avail, pieces_floor());
    }
    const void* prev_ptr = m->prefill_vmm ? m->prefill_vmm->data() : nullptr;
    if (!m->prefill_vmm) m->prefill_vmm.reset(new paged::PoolVmmBuf());
    bool recorded = false;
    try {
      m->prefill_vmm->allocate(&pool, total, /*check_wddm_room=*/true, reserve);
      void* base = m->prefill_vmm->data();
      const size_t now_mapped = m->prefill_vmm->mapped_bytes();
      if (base != prev_ptr) {
        CK(cudaMemset(base, 0, total));
      } else if (now_mapped > cur_mapped) {
        CK(cudaMemset(static_cast<uint8_t*>(base) + cur_mapped, 0, now_mapped - cur_mapped));
      }
      CK(device_synchronize());
      // Every step the driver can refuse is made: the mapping's record, the carve and the rows change together.
      recorded = true;
      m->prefill_vmm_ptr = base;
      m->prefill_vmm_bytes.store(now_mapped, std::memory_order_relaxed);
      m->prefill_bytes = now_mapped;
      m->prefill_bufs = {};
      carve_prefill_rows(m, rows, base, lm);
      m->prefill_dirty = (prev_ptr != nullptr && base == prev_ptr);
      m->prefill_rows = rows;
      return;
    } catch (...) {
      // The buffers stay as they were, carved for the rows recorded, where no record changed and their mapping is the
      // one they had: allocate left it alone, or a resize in place is put back here.  Otherwise (no buffers before, a
      // moved mapping, a resize the driver does not put back, a throw among the records) none stay.
      const void* cur_ptr = m->prefill_vmm ? m->prefill_vmm->data() : nullptr;
      const size_t now_mapped = m->prefill_vmm ? m->prefill_vmm->mapped_bytes() : 0;
      bool kept = !recorded && prev_ptr != nullptr && cur_ptr == prev_ptr;
      if (kept && now_mapped != cur_mapped) {
        try {
          m->prefill_vmm->allocate(&pool, cur_mapped, /*check_wddm_room=*/false);
        } catch (...) {
          kept = false;
        }
      }
      if (!kept) clear_prefill_rows(m);
      throw;
    }
  }
  try {
    if (m->prefill_ev) CK(cudaEventSynchronize(m->prefill_ev));
    clear_prefill_rows(m);
    const size_t gran = vmm_granularity();
    device_room((need_all + gran - 1) / gran * gran, pieces_floor());
    void* base = device_malloc(total);
    m->prefill_allocs.push_back(base);  // before its zeroing: what fails from here on frees it with the rest
    CK(cudaMemset(base, 0, total));     // as a session's buffers (flyx_seq::alloc)
    m->prefill_bytes = total;
    carve_prefill_rows(m, rows, base, lm);
    m->prefill_dirty = false;
    CK(cudaDeviceSynchronize());  // zero before any session's stream uses them: those do not wait for this one
  } catch (...) {
    clear_prefill_rows(m);
    throw;
  }
  m->prefill_rows = rows;
}
uint64_t workspace_bytes(const flyx_bmodel* m, int rows, int sub) {
  const size_t gran = vmm_granularity();
  const size_t buffers = (prefill_set_bytes(m, rows, sub) + gran - 1) / gran * gran;
  // QSA staging has its own ledger. The row slab (a vision model's pass inputs in it) grows with the plan's width.
  return buffers;
}

}  // namespace

size_t prefill_rows_bytes(const flyx_bmodel* m, int rows) {
  return size_add(workspace_bytes(m, rows, 0), m->qsa_stage_cap_bytes);
}

// The prefill buffers all sessions share, for passes of up to `rows` rows: a
// wider plan replaces them; sessions only borrow them during a pass.  Allocated
// from one VMM slab when the driver supports VMM so tiered strata pools can
// share the same physical memory during decode.
int ensure_prefill_rows(flyx_bmodel* m, int rows) {
  std::lock_guard lock(m->prefill_mu);
  if (device_lost()) return fail_device_lost();
  if (!m->prefill_plans.empty()) rows = std::max(rows, *m->prefill_plans.rbegin());
  const bool want_lm = layer_major_for_rows(m, rows).sub_rows > 0;
  // Wider: always.  Narrower: only over VMM, in place via PoolVmmBuf (make_prefill_rows); without it the
  // buffers stay as wide as the widest plan lowered (one allocation). Mode changes (layer_major vs pass_by_pass)
  // always rebuild to honor explicit program order.
  if (want_lm == m->prefill_lm_active &&
      (rows == m->prefill_rows || (rows < m->prefill_rows && (!m->prefill_vmm || m->prefill_vmm->empty()))))
    return 0;
  const int had = m->prefill_rows;
  try {
    make_prefill_rows(m, rows);
    if (m->qsa_stage_cap_bytes > 0) ensure_qsa_stage(m, /*allow_oom=*/false);
  } catch (const std::exception& e) {
    release_qsa_stage(m);
    // Refused: the buffers the plans alive had, made again where they were (a request plan's width refused while
    // serving left none, and the next prefill read a null buffer); none where even those find no room now.
    if (had > 0 && had != rows) try {
        make_prefill_rows(m, had);
      } catch (const std::exception&) {
      }
    return fail_exception(e, "prefill buffers: ");
  }
  return 0;
}

// Carves a temporary plan's carried buffers from the bytes the paged runtime's prefill plan reserves for them, the
// arena's first (0 driver allocations).  The arena's place is the published plan's, so a kept plan carves again.
void carve_pool_prefill(flyx_bmodel* m, flyx_plan* p, int rows) {
  const size_t total = prefill_carried_bytes(m, rows, p->owned_layer_major, nullptr);
  const size_t at = m->paged->carried_prefill_offset();
  uint8_t* const pool = m->paged->objects().stream_arena_ptr();
  if (!pool || total > m->paged->carried_prefill_bytes() ||
      m->paged->objects().stream_arena_mapped_bytes() < at + total) {
    throw std::out_of_range("carried prefill (" + std::to_string(total) + " B) exceeds the arena's carried bytes (" +
                            std::to_string(m->paged->carried_prefill_bytes()) + " B)");
  }
  TakeFrom arena{pool + at};
  carve_prefill(m, rows, &p->owned_layer_major, &p->owned_prefill_bufs, std::ref(arena));
  audit::row_extents(p->owned_prefill_bufs, pool + at, arena.off);
  p->owned_prefill_alloc = pool + at;
  p->owned_prefill_bytes = 0;
  p->owned_prefill_in_pool = true;
  p->owned_prefill_pool_bytes = total;
  p->owned_prefill_pieces.reset();
}

// A temporary plan's own prefill buffers (flyx_program::temporary: wider passes), leaving the shared prefill buffers
// and the sessions' mappings of them untouched.  Freed on plan_free().  In device pieces where the driver maps them,
// as the shared buffers are (ensure_prefill_rows): on Windows one allocation keeps kPagedFloor free and pieces
// kPiecesFloor.
int alloc_prefill_buffers(flyx_bmodel* m, flyx_plan* p, int rows) {
  std::lock_guard lock(m->prefill_mu);
  const audit::Scope audit_scope("workspace", "loan prefill buffers");
  void* base = nullptr;
  size_t total = 0, held = 0;
  auto pieces = std::make_unique<DevicePieces>();
  try {
    if (p->temporary && m->paged && m->paged->owns_carried_prefill_in_arena(rows, p->owned_layer_major.sub_rows)) {
      carve_pool_prefill(m, p, rows);
      return 0;
    }
    // Allocate ONLY carried buffers in owned_prefill_alloc; per-step temporaries map on demand in PagedRuntime
    // (or live in stream_arena when workspace_in_arena is active).
    const bool ws_in_arena = m->paged && m->paged->owns_prefill_workspace_in_arena(rows, p->owned_layer_major.sub_rows);
    total = prefill_carried_bytes(m, rows, p->owned_layer_major, nullptr);
    const size_t need_all = ws_in_arena ? total : prefill_layout_bytes(m, rows, p->owned_layer_major, nullptr);
    const size_t gran = vmm_granularity();
    device_room((need_all + gran - 1) / gran * gran, pieces_floor());
    base = device_pieces(total, pieces.get());
    held = pieces->bytes;
    if (!base) {
      pieces.reset();
      base = device_malloc(total);
      held = total;
    }
    CK(cudaMemset(base, 0, total));
    TakeFrom own{static_cast<uint8_t*>(base)};
    carve_prefill(m, rows, &p->owned_layer_major, &p->owned_prefill_bufs, std::ref(own));
    audit::row_extents(p->owned_prefill_bufs, base, own.off);
    CK(cudaDeviceSynchronize());
  } catch (const std::exception& e) {
    if (pieces)
      pieces.reset();  // (its release unmaps what it mapped)
    else if (base)
      cudaFree(base);
    p->owned_prefill_alloc = nullptr;
    p->owned_prefill_bytes = 0;
    p->owned_prefill_bufs = {};
    const bool oom = dynamic_cast<const OutOfDeviceMemory*>(&e) != nullptr;
    return (oom ? fail_oom : fail)(std::string("loan prefill buffers: ") + e.what());
  }
  p->owned_prefill_alloc = base;
  p->owned_prefill_bytes = held;
  p->owned_prefill_pieces = std::move(pieces);
  m->owned_prefill_bytes.fetch_add(held, std::memory_order_relaxed);
  return 0;
}

void free_prefill_buffers(flyx_bmodel* m, flyx_plan* p) {
  if (!p || !p->owned_prefill_alloc) return;
  if (p->owned_prefill_in_pool) {
    if (m) {
      std::lock_guard lock(m->prefill_mu);
      if (m->prefill_ev) cudaEventSynchronize(m->prefill_ev);
    }
    p->owned_prefill_alloc = nullptr;
    p->owned_prefill_bytes = 0;
    p->owned_prefill_in_pool = false;
    p->owned_prefill_pool_bytes = 0;
    p->owned_prefill_bufs = {};
    return;
  }
  if (m) {
    std::lock_guard lock(m->prefill_mu);
    if (m->prefill_ev) cudaEventSynchronize(m->prefill_ev);
    if (p->owned_prefill_pieces)
      p->owned_prefill_pieces.reset();
    else
      cudaFree(p->owned_prefill_alloc);
    m->owned_prefill_bytes.fetch_sub(p->owned_prefill_bytes, std::memory_order_relaxed);
    unmap_prefill_workspace(m, nullptr, /*release_to_driver=*/true);
  } else if (p->owned_prefill_pieces) {
    p->owned_prefill_pieces.reset();
  } else {
    cudaFree(p->owned_prefill_alloc);
  }
  p->owned_prefill_alloc = nullptr;
  p->owned_prefill_bytes = 0;
  p->owned_prefill_bufs = {};
}

}  // namespace flyx::cuda
