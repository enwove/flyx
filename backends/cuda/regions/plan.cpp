// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Plans: the block a node runs and its implementation (the generic one or a fused override that fits); lower()
// resolves a program into a plan.
#include "backends/cuda/kernels/hc_prefill_fast.cuh"
#include "backends/cuda/regions/layers.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "ops/vision/ref.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>

namespace flyx::cuda {

std::string node_name(const flyx_node& n, const Block* b) {
  switch (n.kind) {
    case FLYX_NODE_RUN:
      if (std::holds_alternative<EmbedBlock>(*b)) return "embed";
      if (std::holds_alternative<GdnBlock>(*b)) return "gdn mixer";
      if (std::holds_alternative<AttnBlock>(*b)) return "attention mixer";
      if (std::holds_alternative<RelAttnBlock>(*b)) return "rel attention mixer";
      if (std::holds_alternative<MlpBlock>(*b)) return "mlp";
      if (std::holds_alternative<VisionStemBlock>(*b)) return "vision stem";
      if (std::holds_alternative<VitAttnBlock>(*b)) return "vit attention";
      if (std::holds_alternative<VitMlpBlock>(*b)) return "vit mlp";
      if (std::holds_alternative<VisionMergeBlock>(*b)) return "vision merge";
      if (std::holds_alternative<MoeBlock>(*b)) return "moe";
      if (std::holds_alternative<HcBlock>(*b)) return "hc";
      if (std::holds_alternative<PleBlock>(*b)) return "ple";
      if (std::holds_alternative<PerLayerInputBlock>(*b)) return "per-layer inputs";
      return "head + choose";
    case FLYX_NODE_TAP: return "tap";
    case FLYX_NODE_DRAFT:
      if (std::holds_alternative<DSparkBlock>(*b)) return "dspark block";
      if (const auto* d = std::get_if<DFlashBlock>(b)) return std::string(d->name()) + " block";
      if (std::holds_alternative<Eagle4Block>(*b)) return "eagle4 draft";
      if (std::holds_alternative<KvSharedMtpBlock>(*b)) return "kv-shared mtp draft";
      return "mtp draft";
    case FLYX_NODE_CONTEXT:
      if (std::holds_alternative<DSparkBlock>(*b)) return "dspark context";
      if (const auto* d = std::get_if<DFlashBlock>(b)) return std::string(d->name()) + " context";
      if (std::holds_alternative<Eagle4Block>(*b)) return "eagle4 context";
      if (std::holds_alternative<KvSharedMtpBlock>(*b)) return "kv-shared mtp context";
      return "mtp context";
    case FLYX_NODE_ACCEPT: return "accept";
    case FLYX_NODE_COMMIT: return "commit (fold)";
    case FLYX_NODE_GIVEN: return "given drafts";
    case FLYX_NODE_RES_RESET: return "res reset";
    case FLYX_NODE_LOOP_PRELUDE: return "loop prelude";
    case FLYX_NODE_LOOP_NEXT: return "loop next";
    case FLYX_NODE_RES_MIX: return "res mix";
    default: return "?";
  }
}

// The block a node runs, if it is one the node can run.
const Block* block_of(const flyx_bmodel* m, const flyx_node& n, std::string* err) {
  if (n.kind == FLYX_NODE_ACCEPT || n.kind == FLYX_NODE_COMMIT || n.kind == FLYX_NODE_GIVEN ||
      n.kind == FLYX_NODE_RES_RESET || n.kind == FLYX_NODE_LOOP_PRELUDE || n.kind == FLYX_NODE_LOOP_NEXT)
    return nullptr;
  if (n.kind == FLYX_NODE_RES_MIX) {
    if (m->vec_weights.find(n.arg0) == m->vec_weights.end())
      *err = "RES_MIX references missing 1D weight " + std::to_string(n.arg0);
    return nullptr;
  }
  if (n.block < 0 || n.block >= int(m->blocks.size())) {
    *err = "node names block " + std::to_string(n.block);
    return nullptr;
  }
  const Block* b = &m->blocks[size_t(n.block)];
  const bool drafter = drafter_of(*b);
  bool fits = false;
  switch (n.kind) {
    case FLYX_NODE_RUN:
      fits = std::holds_alternative<EmbedBlock>(*b) || std::holds_alternative<AttnBlock>(*b) ||
             std::holds_alternative<GdnBlock>(*b) || std::holds_alternative<MlpBlock>(*b) ||
             std::holds_alternative<HeadBlock>(*b) || std::holds_alternative<VisionStemBlock>(*b) ||
             std::holds_alternative<VitAttnBlock>(*b) || std::holds_alternative<VitMlpBlock>(*b) ||
             std::holds_alternative<VisionMergeBlock>(*b) || std::holds_alternative<RelAttnBlock>(*b) ||
             std::holds_alternative<MoeBlock>(*b) || std::holds_alternative<HcBlock>(*b) ||
             std::holds_alternative<PleBlock>(*b) || std::holds_alternative<PerLayerInputBlock>(*b);
      break;
    case FLYX_NODE_TAP: {
      const bool ok_flag = n.arg1 == 0 || n.arg1 == FLYX_TAP_NORMED ||
                           (n.arg1 == FLYX_TAP_HC_MEAN && m->need.hc_streams > 0);
      if (const auto* d = std::get_if<DFlashBlock>(b)) fits = ok_flag && n.arg0 >= 0 && n.arg0 < d->n_taps;
      else if (const auto* ds = std::get_if<DSparkBlock>(b)) fits = ok_flag && n.arg0 >= 0 && n.arg0 < ds->n_taps;
      else if (const auto* e = std::get_if<Eagle4Block>(b))
        fits = (n.arg1 == 0 || (n.arg1 == FLYX_TAP_HC_MEAN && m->need.hc_streams > 0)) && n.arg0 >= 0 &&
               n.arg0 < e->n_taps;
      break;
    }
    case FLYX_NODE_DRAFT:
    case FLYX_NODE_CONTEXT: fits = drafter; break;
    default: *err = "unknown node kind " + std::to_string(n.kind); return nullptr;
  }
  if (!fits) *err = "node kind " + std::to_string(n.kind) + " cannot run block " + std::to_string(n.block);
  return fits ? b : nullptr;
}

// ---- implementations ------------------------------------------------------------------------
// The 1..16-row GEMMs need K % 64 (NVFP4) / % 32 (bf16) for every input the producers split.  GGML block weights
// with 8-bit inputs take them from the producers in 8 bits, rounded once from the float32 values, a
// warp a group of 32: the gated norm's heads must be whole groups.  (The attention's output for them stays float32
// and is staged: attention.cpp.)
bool fused_attn(const flyx_bmodel*, const Block& blk) {
  const auto* a = std::get_if<AttnBlock>(&blk);
  return a && a->hidden % 64 == 0 && a->nh * a->hd % 64 == 0;
}
bool fused_gdn(const flyx_bmodel*, const Block& blk) {
  const auto* g = std::get_if<GdnBlock>(&blk);
  if (!g || g->hidden % 64 != 0 || g->v_width() % 64 != 0) return false;
  return !g->w_out.q8_inputs() || (g->gd.ssm ? g->v_width() / g->gd.nk : g->gd.dv) % 32 == 0;  // Mamba-2: its norm's
}
bool fused_mlp(const flyx_bmodel*, const Block& blk) {
  const auto* f = std::get_if<MlpBlock>(&blk);
  return f && f->hidden % 64 == 0 && f->inter % 64 == 0;
}
bool fused_mtp_draft(const flyx_bmodel* m, const Block& blk) {
  const auto* t = std::get_if<MtpBlock>(&blk);
  if (!t) return false;
  const auto& a = block<AttnBlock>(m, t->attn);
  if (const auto* f = std::get_if<MlpBlock>(&m->blocks[size_t(t->mlp)]))
    return a.hidden % 64 == 0 && f->hidden % 64 == 0 && f->inter % 64 == 0;
  return std::holds_alternative<MoeBlock>(m->blocks[size_t(t->mlp)]) && a.hidden % 64 == 0;
}
bool fused_mtp_context(const flyx_bmodel* m, const Block& blk) {
  const auto* t = std::get_if<MtpBlock>(&blk);
  return t && block<AttnBlock>(m, t->attn).hidden % 64 == 0;
}
bool fused_dflash_draft(const flyx_bmodel*, const Block& blk) {
  const auto* d = std::get_if<DFlashBlock>(&blk);
  return d && d->inter % 64 == 0;
}
bool fused_dflash_context(const flyx_bmodel*, const Block& blk) {
  const auto* d = std::get_if<DFlashBlock>(&blk);
  return d && d->hidden % 64 == 0;
}
bool fused_rel_attn(const flyx_bmodel*, const Block& blk) {
  const auto* r = std::get_if<RelAttnBlock>(&blk);
  return r && (r->nh * r->hd) % 64 == 0;
}
bool fused_moe(const flyx_bmodel*, const Block& blk) { return std::holds_alternative<MoeBlock>(blk); }
bool fused_hc(const flyx_bmodel*, const Block& blk) { return std::holds_alternative<HcBlock>(blk); }
bool fused_ple(const flyx_bmodel*, const Block& blk) { return std::holds_alternative<PleBlock>(blk); }
bool fused_eagle4_draft(const flyx_bmodel*, const Block& blk) {
  const auto* e = std::get_if<Eagle4Block>(&blk);
  return e && e->hidden % 64 == 0 && e->mlp.inter % 64 == 0;
}
bool fused_kv_shared_mtp_draft(const flyx_bmodel* m, const Block& blk) {
  const auto* g = std::get_if<KvSharedMtpBlock>(&blk);
  if (!g || g->hidden % 64) return false;
  for (int j = 0; j < g->layers; ++j)
    if (block<MlpBlock>(m, g->first_layer + 2 * j + 1).inter % 64) return false;
  return true;
}
bool fused_dspark_draft(const flyx_bmodel*, const Block& blk) {
  const auto* d = std::get_if<DSparkBlock>(&blk);
  return d && d->hidden % 64 == 0 && d->inter % 64 == 0;
}

// RegionImpl (backend.h) lists an implementation; the table below is what resolve() picks from.
const RegionImpl kGeneric = {0, "generic", 1 << 30, nullptr, run_node};
const RegionImpl kOverrides[] = {
    {FLYX_NODE_RUN, "fused producers", 1 << 30, fused_gdn,
     [](const Pass& ps, const flyx_node&, const Block* b) { gdn_layer(ps, std::get<GdnBlock>(*b), true); }},
    {FLYX_NODE_RUN, "fused producers", 1 << 30, fused_attn,
     [](const Pass& ps, const flyx_node&, const Block* b) { attn_layer(ps, std::get<AttnBlock>(*b), true); }},
    {FLYX_NODE_RUN, "fused producers", 1 << 30, fused_rel_attn,
     [](const Pass& ps, const flyx_node&, const Block* b) { rel_attn_layer(ps, std::get<RelAttnBlock>(*b), true); }},
    {FLYX_NODE_RUN, "fused producers", 1 << 30, fused_mlp,
     [](const Pass& ps, const flyx_node&, const Block* b) { mlp_layer(ps, std::get<MlpBlock>(*b), true); }},
    {FLYX_NODE_RUN, "fused SiTU", 1 << 30, fused_moe,
     [](const Pass& ps, const flyx_node&, const Block* b) { moe_layer(ps, std::get<MoeBlock>(*b), true); }},
    {FLYX_NODE_RUN, "fused hc", 1 << 30, fused_hc,
     [](const Pass& ps, const flyx_node&, const Block* b) { hc_layer(ps, std::get<HcBlock>(*b), true); }},
    {FLYX_NODE_RUN, "fused ple", 1 << 30, fused_ple,
     [](const Pass& ps, const flyx_node&, const Block* b) { ple_layer(ps, std::get<PleBlock>(*b), true); }},
    {FLYX_NODE_DRAFT, "fused producers", 1 << 30, fused_mtp_draft,
     [](const Pass& ps, const flyx_node& n, const Block* b) {
       mtp_draft(ps, std::get<MtpBlock>(*b), n.arg0, true);
     }},
    {FLYX_NODE_DRAFT, "fused producers", 1 << 30, fused_dflash_draft,
     [](const Pass& ps, const flyx_node& n, const Block* b) {
       draft_block(ps.s, std::get<DFlashBlock>(*b), n.arg0, ps.v.L, n.arg1 == FLYX_DRAFT_TREE, true);
     }},
    {FLYX_NODE_DRAFT, "fused producers", 1 << 30, fused_eagle4_draft,
     [](const Pass& ps, const flyx_node& n, const Block* b) {
       if (n.arg1 == FLYX_DRAFT_TREE) eagle4_draft_tree(ps.s, std::get<Eagle4Block>(*b), n.arg0, ps.v.L, true);
       else eagle4_draft(ps.s, std::get<Eagle4Block>(*b), n.arg0, ps.v.L, true);
     }},
    {FLYX_NODE_DRAFT, "fused producers", 1 << 30, fused_kv_shared_mtp_draft,
     [](const Pass& ps, const flyx_node& n, const Block* b) {
       kv_shared_mtp_draft(ps.s, std::get<KvSharedMtpBlock>(*b), n.arg0, ps.v.L, true);
     }},
    {FLYX_NODE_DRAFT, "fused producers", 1 << 30, fused_dspark_draft,
     [](const Pass& ps, const flyx_node& n, const Block* b) {
       dspark_draft(ps.s, std::get<DSparkBlock>(*b), n.arg0, ps.v.L, true);
     }},
    {FLYX_NODE_CONTEXT, "fused producers", 1 << 30, fused_mtp_context,
     [](const Pass& ps, const flyx_node&, const Block* b) { mtp_context(ps, std::get<MtpBlock>(*b), true); }},
    {FLYX_NODE_CONTEXT, "fused producers", 1 << 30, fused_dflash_context,
     [](const Pass& ps, const flyx_node&, const Block* b) { draft_context(ps, std::get<DFlashBlock>(*b), true); }},
};

bool generic_impl(const RegionImpl* r) { return r == &kGeneric; }

bool plan_takes_hc_wide16(const flyx_bmodel* m, const flyx_plan* p) {
  if (!m || !p) return false;
  auto row_kernel_shape = [](int streams, int hidden) {
    return streams >= 1 && streams <= kHcRowMaxStreams && hidden > 0 && hidden % 32 == 0 && hidden <= kHcRowMaxHidden;
  };
  bool any_hc = false;
  for (size_t i = 0; i < p->nodes.size(); ++i) {
    const flyx_node& nd = p->nodes[i];
    const Block* blk = p->block[i];
    if (!blk || nd.kind != FLYX_NODE_RUN) continue;
    if (const auto* hc = std::get_if<HcBlock>(blk)) {
      if (!row_kernel_shape(hc->streams, hc->hidden)) return false;
      any_hc = true;
    } else if (const auto* ple = std::get_if<PleBlock>(blk)) {
      if (!row_kernel_shape(ple->dims.streams, ple->dims.hidden)) return false;
    }
  }
  return any_hc;
}

// Whether a node's fused implementation takes a wide round's rows (more than FLYX_MAX_ROWS, Launch::round_rows)
// itself, where every other node of a wide round runs the generic regions (each GEMM a part of the rows a launch):
// the hyper-connections' mixes, their PLE block and the MTP layer's context on their streams (hc_up_mix,
// hc_up_mix_q8: warp-level float32 and dp4a dots, no staging, so wide and narrow rounds have the same bits), and a
// relative attention without adapters (rel_attn_layer: its sublayer boundary, its norms and its producers in 8 bits
// a row a block, its GEMMs on them a part of the rows a launch).  A MoE's fused layer reads its paged expert groups
// on FLYX_MAX_ROWS rows at most (moe_layer): the generic layer runs a wide round's.
static bool fused_takes_wide(const flyx_node& n, const Block* b) {
  if (!b) return false;
  if (n.kind == FLYX_NODE_CONTEXT) return std::holds_alternative<MtpBlock>(*b) && std::get<MtpBlock>(*b).has_hc;
  if (n.kind != FLYX_NODE_RUN) return false;
  if (const auto* a = std::get_if<RelAttnBlock>(b)) return !a->lora;
  return std::holds_alternative<HcBlock>(*b) || std::holds_alternative<PleBlock>(*b);
}

const RegionImpl* resolve(const flyx_bmodel* m, const flyx_node& n, const Block* b, int max_rows) {
  const bool generic_only = !m->opt.fusion;
  const RegionImpl* best = &kGeneric;
  if (!generic_only)
    for (const auto& r : kOverrides)
      if (r.kind == n.kind && max_rows <= r.max_rows && (!r.fits || (b && r.fits(m, *b)))) best = &r;
  return best;
}

namespace {

// The AttnRes bank's, the prelude's and the loop bank's deepest entries a prefill plan keeps (the counters
// run_node and the attentions keep: RES_RESET, a pushing attention, LOOP_PRELUDE, LOOP_NEXT): a layer-major pass's
// slots hold these, not RowNeeds::max_bank.
int layer_major_depths(flyx_bmodel* m, const flyx_program& prog, LayerMajor* lm) {
  int res = 0, prelude = 0, loop = 0;
  for (int i = 0; i < prog.n_nodes; ++i) {
    const flyx_node& n = prog.nodes[i];
    if (n.kind == FLYX_NODE_RES_RESET) {
      res = prelude = loop = 0;
    } else if (n.kind == FLYX_NODE_LOOP_PRELUDE) {
      prelude = res;
    } else if (n.kind == FLYX_NODE_LOOP_NEXT) {
      loop = std::max(0, res - (prelude + 1));
      res = prelude;
    } else if (n.kind == FLYX_NODE_RUN) {
      std::string err;
      const Block* block = block_of(m, n, &err);
      if (!err.empty()) return fail("prefill layout: " + err);
      if (const auto* a = block ? std::get_if<RelAttnBlock>(block) : nullptr; a && a->res_push) ++res;
    }
    lm->res_depth = std::max(lm->res_depth, res);
    lm->prelude_depth = std::max(lm->prelude_depth, prelude);
    lm->loop_depth = std::max(lm->loop_depth, loop);
  }
  lm->depths = true;
  return 0;
}

bool prefill_sub_rows_valid(int rows, int sub_rows, int alignment) {
  if (rows <= sub_rows) return true;
  // Both sides of a cut must use the prefill kernels. An aligned cut may have to move by one
  // chunk when it would leave a tail on the round kernels.
  const int minimum = 2 * FLYX_MAX_ROWS + alignment;
  return sub_rows >= minimum && sub_rows % alignment == 0;
}

int explicit_prefill_layout(flyx_bmodel* m, const flyx_program& prog, LayerMajor* out) {
  if (prog.phase != FLYX_PHASE_PREFILL || prog.max_rows < 1 ||
      prog.n_nodes < 1 || !prog.nodes)
    return fail("prefill layout: invalid prefill program");
  if (prog.order == FLYX_PROGRAM_ORDER_PASS_BY_PASS) {
    if (prog.sub_rows != 0 || prog.max_rows > kMaxPrefillRows)
      return fail("prefill layout: invalid pass_by_pass width");
    return 0;
  }
  if (prog.order != FLYX_PROGRAM_ORDER_LAYER_BY_LAYER)
    return fail("prefill layout: an explicit order is required");
  std::string reason;
  if (!layer_major_model_takes(m, &reason)) return fail("prefill layout: " + reason);
  if ((m->max_ctx > 0 && prog.max_rows > m->max_ctx) || prog.sub_rows <= 0 || prog.sub_rows > kMaxPrefillRows)
    return fail("prefill layout: pass exceeds context or sub-pass exceeds kernel row capacity");
  if (!prefill_sub_rows_valid(prog.max_rows, prog.sub_rows, m->prefill_align))
    return fail("prefill layout: sub_rows cannot keep both sides of a cut on the prefill kernels and alignment");
  if (const int rc = layer_major_depths(m, prog, out); rc != 0) return rc;
  *out = prefill_layout(m, prog.max_rows, prog.sub_rows, *out);
  return 0;
}

// A prefill plan with row buffers of its own (a prefill loan's, flyx_program::temporary, or an explicit layer-by-layer
// one): lower allocates them, with the pass rings its passes past a session's sliding-window ring room take
// (LayerMajor::pass_rings), and a quote of the plan prices them.  Another borrows the shared buffers, which hold none.
bool owns_prefill_buffers(const flyx_program& prog) {
  return prog.temporary || prog.order == FLYX_PROGRAM_ORDER_LAYER_BY_LAYER;
}

}  // namespace

int prefill_workspace_quote(flyx_bmodel* m, const flyx_program* prog, bool assume_ws_in_arena, uint64_t* bytes,
                          uint64_t* carried_bytes_per_row) {
  if (!m || !prog || !bytes || !carried_bytes_per_row) return fail("prefill_workspace: missing argument");
  try {
    LayerMajor lm;
    if (const int rc = explicit_prefill_layout(m, *prog, &lm); rc != 0) return rc;
    lm.pass_rings = owns_prefill_buffers(*prog);
    // When the active prefill PagedRuntime reserves carried prefill buffers inside stream_arena [0, carried),
    // lower_prefill allocates 0 bytes outside DevicePool (prefill_workspace returns *bytes = 0 while
    // prefill_carried_workspace still reports the real carried size so core can size the arena prefix).
    if (!assume_ws_in_arena && m->paged && m->paged->owns_carried_prefill_in_arena(prog->max_rows, lm.sub_rows)) {
      (void)prefill_carried_bytes(m, prog->max_rows, lm, carried_bytes_per_row);
      *bytes = 0;
      return 0;
    }
    // When the active prefill PagedRuntime places per-step workspace inside the streaming arena, that arena
    // already holds carve_prefill_workspace; lower_prefill only allocates the carried buffers.
    const bool ws_in_arena =
        assume_ws_in_arena || (m->paged && m->paged->owns_prefill_workspace_in_arena(prog->max_rows, lm.sub_rows));
    const size_t layout_bytes = ws_in_arena
                                    ? prefill_carried_bytes(m, prog->max_rows, lm, carried_bytes_per_row)
                                    : prefill_layout_bytes(m, prog->max_rows, lm, carried_bytes_per_row);
    const size_t gran = vmm_supported() ? vmm_granularity() : 1;
    *bytes = (layout_bytes + gran - 1) / gran * gran;
    return 0;
  } catch (const std::exception& e) {
    return fail_exception(e, "prefill_workspace: ");
  }
}

int prefill_workspace(flyx_bmodel* m, const flyx_program* prog, uint64_t* bytes, uint64_t* carried_bytes_per_row) {
  return prefill_workspace_quote(m, prog, /*assume_ws_in_arena=*/false, bytes, carried_bytes_per_row);
}

int prefill_carried_workspace(flyx_bmodel* m, const flyx_program* prog, uint64_t* bytes,
                              uint64_t* carried_bytes_per_row) {
  return prefill_workspace_quote(m, prog, /*assume_ws_in_arena=*/true, bytes, carried_bytes_per_row);
}

int lower(flyx_bmodel* m, const flyx_program* prog, flyx_plan** out) {
  // ABI 90 (PR 4): the program names the exact path. 0/auto keeps the backend's old heuristic (default-off
  // identical); nonzero executes exactly that path and never auto-chooses (zero decisions: mismatch refuses).
  if (prog->cold_path < FLYX_PROGRAM_COLD_AUTO || prog->cold_path > FLYX_PROGRAM_COLD_CPU)
    return fail("lower: no such cold_path");
  if (prog->order < FLYX_PROGRAM_ORDER_AUTO || prog->order > FLYX_PROGRAM_ORDER_LAYER_BY_LAYER)
    return fail("lower: no such order");
  LayerMajor explicit_layout;
  const bool explicit_layer = prog->order == FLYX_PROGRAM_ORDER_LAYER_BY_LAYER;
  if (!explicit_layer && prog->sub_rows != 0) return fail("lower: sub_rows requires layer_by_layer order");
  if (explicit_layer) {
    if (const int rc = explicit_prefill_layout(m, *prog, &explicit_layout); rc != 0) return rc;
  }
  if (prog->phase == FLYX_PHASE_VISION) {
    if (prog->max_rows < 1 || prog->n_nodes < 1) return fail("lower: bad vision program");
    auto p = std::make_unique<flyx_plan>();
    p->m = m;
    p->phase = prog->phase;
    p->width = 0;
    p->max_rows = prog->max_rows;
    bool has_class = false;
    int window = 0;  // the windowed attention blocks' window: one an encoder (encode_vision groups its rows once)
    p->nodes.assign(prog->nodes, prog->nodes + prog->n_nodes);
    for (const auto& n : p->nodes) {
      std::string err;
      const Block* b = block_of(m, n, &err);
      if (!err.empty()) return fail("lower: " + err);
      const bool ok = n.kind == FLYX_NODE_RUN && b &&
                      (std::holds_alternative<VisionStemBlock>(*b) || std::holds_alternative<VitAttnBlock>(*b) ||
                       std::holds_alternative<VitMlpBlock>(*b) || std::holds_alternative<VisionMergeBlock>(*b));
      if (!ok) return fail("lower: vision plan contains non-vision node");
      if (const auto* stem = std::get_if<VisionStemBlock>(b)) {
        has_class = stem->cls_token.present();
        if (!ops::vision_pos_supported(stem->pos_mode, has_class)) return fail("lower: unsupported stem position mode");
      }
      if (const auto* attn = std::get_if<VitAttnBlock>(b); attn && !ops::vision_rope_supported(attn->rope_mode, has_class))
        return fail("lower: unsupported attention rotary mode");
      if (const auto* attn = std::get_if<VitAttnBlock>(b); attn && attn->window > 0) {
        if (has_class) return fail("lower: attention windows beside class rows");
        if (window && window != attn->window) return fail("lower: attention windows of more than one size");
        window = attn->window;
      }
      if (const auto* merge = std::get_if<VisionMergeBlock>(b); merge && !ops::vision_merge_supported(merge->merge_mode))
        return fail("lower: unsupported merge mode");
      p->block.push_back(b);
      p->impl.push_back(&kGeneric);
    }
    if (!std::holds_alternative<VisionStemBlock>(*p->block.front()))
      return fail("lower: vision plan must begin with a vision_stem block");
    *out = p.release();
    return 0;
  }
  // A layer-major prefill pass (LayerMajor) holds more rows: its sub-passes are kMaxPrefillRows at most.  Only an
  // explicit layer-by-layer program runs one; its plan keeps its exact layout alongside the shared buffers so lowering
  // or running another plan cannot reconfigure them.
  if (prog->phase == FLYX_PHASE_PREFILL && !explicit_layer && prog->max_rows > kMaxPrefillRows)
    return fail("prefill passes of " + std::to_string(prog->max_rows) + " rows: the CUDA backend's passes take " +
                std::to_string(kMaxPrefillRows) + " at most (--prefill-chunk 1 to " + std::to_string(kMaxPrefillRows) +
                ")");
  if (prog->max_rows < 1 || (prog->phase == FLYX_PHASE_ROUND && prog->max_rows > m->wide_rows) ||
      (!explicit_layer && prog->max_rows > kMaxPrefillRows))
    return fail("bad row count");
  // A wide round (more rows than FLYX_MAX_ROWS): given drafts in a chain or a tree, every row its 1..16-row bits
  // (Launch::round_rows), on the generic regions and the layers that take a wide round's rows themselves (below).
  const bool wide = prog->phase == FLYX_PHASE_ROUND && prog->max_rows > FLYX_MAX_ROWS;
  auto p = std::make_unique<flyx_plan>();
  p->m = m;
  p->phase = prog->phase;
  p->width = prog->width;
  p->max_rows = prog->max_rows;
  p->temporary = prog->temporary != 0;
  p->bound = prog->bound != 0;
  if (p->bound && (prog->phase != FLYX_PHASE_PREFILL || p->temporary || prog->order != FLYX_PROGRAM_ORDER_PASS_BY_PASS))
    return fail("lower: a bound plan is a pass-by-pass prefill plan of no buffers of its own");
  p->pass_by_pass = prog->order == FLYX_PROGRAM_ORDER_PASS_BY_PASS;
  p->nodes.assign(prog->nodes, prog->nodes + prog->n_nodes);
  std::map<std::string, int> used;
  int most = 0;  // drafts the round may verify: up to a full round of given ones, else what its drafter proposes
  for (const auto& n : p->nodes) {
    std::string err;
    const Block* b = block_of(m, n, &err);
    if (!err.empty()) return fail("lower: " + err);
    if (n.kind == FLYX_NODE_RES_RESET && n.arg0 > m->need.max_bank)
      return fail("lower: RES_RESET bank depth exceeds model max_bank");
    if (n.kind == FLYX_NODE_GIVEN) most = m->wide_rows - 1;
    // A wide round's drafts are given (a chain or a tree).
    if (wide && n.kind == FLYX_NODE_DRAFT) return fail("lower: a wide round verifies given drafts");
    if (n.kind == FLYX_NODE_GIVEN && n.arg1 == FLYX_GIVEN_TREE) p->tree = true;
    if (n.kind == FLYX_NODE_RUN && b) {
      if (const auto* a = std::get_if<AttnBlock>(b)) {
        if (std::find(p->tree_kv.begin(), p->tree_kv.end(), a->kv) == p->tree_kv.end()) p->tree_kv.push_back(a->kv);
      } else if (const auto* r = std::get_if<RelAttnBlock>(b)) {
        if (std::find(p->tree_kv.begin(), p->tree_kv.end(), r->kv) == p->tree_kv.end()) p->tree_kv.push_back(r->kv);
      }
    }
    if (n.kind == FLYX_NODE_DRAFT && n.arg1 == FLYX_DRAFT_TREE) {
      // The DFlash2 block's candidates make a tree (ops/draft/ref.h); MTP drafts one token a step, DSpine and DFlash
      // (one candidate a row) chains.
      const auto* f = std::get_if<DFlashBlock>(b);
      const DrafterTraits* t = drafter_of(*b);
      const bool eagle = t && t->kind == DrafterKind::kEagle4;
      if (!(t && t->has_tree && (!f || f->sel_topk > 1)))
        return fail("lower: only DFlash2's block (of more than one candidate a row) and EAGLE-4 draft trees");
      // EAGLE-4's trees verify its chain of kEagleTrunk and branches beside it: of 15 drafts (narrower ones are its
      // chain with a branch or none, which its chains price better)
      if (eagle && prog->width < FLYX_MAX_ROWS - 1)
        return fail("lower: EAGLE-4 drafts trees of " + std::to_string(FLYX_MAX_ROWS - 1) + " drafts");
      p->tree = p->drafted_tree = p->has_draft = true;
      p->selector_tree = f != nullptr;
      most = FLYX_MAX_ROWS - 1;
    } else if (n.kind == FLYX_NODE_DRAFT) {
      if (n.arg1 != 0) return fail("lower: unknown draft node option " + std::to_string(n.arg1));
      p->has_draft = true;
      most = max_drafts(*b);
    }
    p->block.push_back(b);
    p->impl.push_back(wide && !fused_takes_wide(n, b) ? &kGeneric : resolve(m, n, b, p->max_rows));
    if (p->impl.back() != &kGeneric) ++used[node_name(n, b) + ": " + p->impl.back()->name];
  }
  if (prog->phase == FLYX_PHASE_ROUND && prog->width > most)
    return fail("round width exceeds what the drafter can propose");
  // A round writes one entry of the result ring (its accept: new_entry), the one ring_publish copies to the host.
  if (prog->phase == FLYX_PHASE_ROUND &&
      std::count_if(p->nodes.begin(), p->nodes.end(), [](const flyx_node& n) { return n.kind == FLYX_NODE_ACCEPT; }) != 1)
    return fail("lower: a round has exactly one accept node");
  if (prog->n_checkpoints <= 0 && prog->stop_mode != FLYX_STOP_NONE)
    return fail("lower: a stop mode (" + std::to_string(prog->stop_mode) + ") without adaptive checkpoints");
  if (prog->n_checkpoints > 0) {
#if CUDART_VERSION < 12040
    return fail("lower: adaptive stopping plans need CUDA 12.4+");
#else
    if (!m->allows_graphs()) return fail("lower: adaptive stopping plans need CUDA graphs");
    if (prog->phase != FLYX_PHASE_ROUND || !p->has_draft || p->tree || !prog->checkpoints ||
        prog->n_checkpoints < 2 || prog->n_checkpoints > FLYX_MAX_STOP_BUCKETS || prog->width >= FLYX_MAX_ROWS)
      return fail("lower: invalid adaptive stopping checkpoints");
    const int mode = prog->stop_mode;
    if (mode != FLYX_STOP_BLOCK && mode != FLYX_STOP_STEP && mode != FLYX_STOP_STEP_EARLIER)
      return fail("lower: adaptive checkpoints without a stop mode (" + std::to_string(mode) + ")");
    // A block drafted whole may verify none of it (checkpoint 0: the anchor's row alone); a step drafts at least one.
    const int least = mode == FLYX_STOP_BLOCK ? 0 : 1;
    for (int i = 0; i < prog->n_checkpoints; ++i) {
      const int c = prog->checkpoints[i];
      if (c < least || c > prog->width || (i > 0 && c <= prog->checkpoints[i - 1]))
        return fail("lower: adaptive checkpoints must be strictly increasing within [" + std::to_string(least) +
                    ", width]");
    }
    if (prog->checkpoints[prog->n_checkpoints - 1] != prog->width)
      return fail("lower: last adaptive checkpoint must equal plan width");
    p->checkpoints.assign(prog->checkpoints, prog->checkpoints + prog->n_checkpoints);
    p->stop_mode = static_cast<flyx_stop_mode>(mode);
#endif
  }
  if (!p->tree) p->tree_kv.clear();
  if (p->tree && (p->phase != FLYX_PHASE_ROUND || p->width < 1)) return fail("lower: a tree is a round's drafts");
  // A tree's row reads its ancestors' history, not its siblings': the tree masks of attention (tree_kv) and the gated
  // delta net's tree recurrence give it that.  Relative-position attention scores row r at base + r against the rows
  // before it, and a ShortConv (relative attention's K/V and output convolutions, the MoE's) folds the round's rows
  // in order, with no replay of a fork: a draft after its sibling would read the sibling.  Such a target verifies
  // plain rounds, chains (its drafters' and lookup's) only.
  if (p->tree)
    for (const Block* b : p->block) {
      if (b && std::holds_alternative<RelAttnBlock>(*b))
        return fail("lower: tree rounds on relative-position attention (its rows are consecutive, not a tree's)");
      if (const auto* e = b ? std::get_if<MoeBlock>(b) : nullptr; e && e->sconv >= 0)
        return fail("lower: tree rounds on a ShortConv state (it folds the rows in order, no fork replay)");
    }
  if (wide && p->tree)  // a wide chain runs on a gated delta net (its replay holds the rows); a wide tree does not
    for (const Block* b : p->block)
      if (b && std::holds_alternative<GdnBlock>(*b))
        return fail("lower: tree rounds of more than " + std::to_string(FLYX_MAX_ROWS) +
                    " rows on a gated delta net (its tree recurrence stages 16 rows)");
  if (prog->phase == FLYX_PHASE_PREFILL) {
    // A temporary plan (a prefill loan's) has row buffers of its own: growing the shared ones while sessions live would
    // keep the old pieces mapped beside the new until every session let go of them (ensure_prefill_rows).  It is not
    // one of prefill_plans: the shared buffers' rows are the other plans'.
    if (p->bound) {
      // Its passes run in their sequence's own row buffers (flyx_seq::bound_bufs, laid out as one pass), or the shared
      // ones where the sequence keeps none: neither are this plan's, nor counted among prefill_plans.
      p->owned_layer_major = LayerMajor{};
    } else if (owns_prefill_buffers(*prog)) {
      p->owned_layer_major = explicit_layout;
      p->owned_layer_major.pass_rings = true;
      if (const int rc = alloc_prefill_buffers(m, p.get(), prog->max_rows); rc != 0) return rc;
      if (!p->temporary) {
        try {
          std::lock_guard lock(m->prefill_mu);
          m->owned_prefill_widths.insert(explicit_layout.sub_rows ? explicit_layout.sub_rows : p->max_rows);
        } catch (const std::exception& e) {
          free_prefill_buffers(m, p.get());
          return fail_exception(e, "lower: remember prefill sub-pass width: ");
        }
      }
    } else {
      if (const int rc = ensure_prefill_rows(m, prog->max_rows); rc != 0) return rc;
      std::lock_guard lock(m->prefill_mu);
      m->prefill_plans.insert(prog->max_rows);
    }
  }
  if (m->verbose && !used.empty()) {
    std::fprintf(stderr, "flyx-cuda: %s plan (%d rows):", p->phase == FLYX_PHASE_ROUND ? "round" : "prefill",
                 p->max_rows);
    for (const auto& [k, v] : used) std::fprintf(stderr, " %s x%d;", k.c_str(), v);
    std::fprintf(stderr, "\n");
  }
  // Its graphs' size, in every session's room (graph_room): a round plan's, but for a tree of given drafts, which the
  // engine lowers and never runs (tests and tree_bench do: a session keeps those in the room the others leave).
  if (p->phase == FLYX_PHASE_ROUND && !(p->tree && !p->drafted_tree)) plan_lowered(m, p.get());
  if (p->phase == FLYX_PHASE_ROUND) m->round_rows = std::max(m->round_rows, std::min(p->max_rows, FLYX_MAX_ROWS));
  if (p->phase == FLYX_PHASE_ROUND) {
    std::lock_guard lock(m->prefill_mu);
    m->round_plan_rows.insert(p->max_rows);
  }
  // (a wide tree reads no strata copy: validate_round)
  if (wide && !p->tree) m->wide_round = true;
  *out = p.release();
  return 0;
}

void plan_free(flyx_plan* p) {
  if (p && p->phase == FLYX_PHASE_ROUND) forget_graphs(p->m, p);
  if (p && p->phase == FLYX_PHASE_ROUND && p->m) {
    std::lock_guard lock(p->m->prefill_mu);
    if (const auto it = p->m->round_plan_rows.find(p->max_rows); it != p->m->round_plan_rows.end())
      p->m->round_plan_rows.erase(it);
  }
  if (p && p->owned_prefill_alloc) {
    if (!p->temporary) {
      const int width = p->owned_layer_major.sub_rows ? p->owned_layer_major.sub_rows : p->max_rows;
      std::lock_guard lock(p->m->prefill_mu);
      auto& widths = p->m->owned_prefill_widths;
      if (const auto at = widths.find(width); at != widths.end()) widths.erase(at);
    }
    free_prefill_buffers(p->m, p);
  } else if (p && p->phase == FLYX_PHASE_PREFILL && p->m && !p->bound) {
    // The buffers keep its rows until a narrower plan is lowered (a bound plan's passes run in their sequences').
    std::lock_guard lock(p->m->prefill_mu);
    if (const auto it = p->m->prefill_plans.find(p->max_rows); it != p->m->prefill_plans.end())
      p->m->prefill_plans.erase(it);
  }
  delete p;
}

}  // namespace flyx::cuda
