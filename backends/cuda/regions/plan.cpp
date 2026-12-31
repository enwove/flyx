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
      fits = is_a<EmbedBlock, AttnBlock, GdnBlock, MlpBlock, HeadBlock, VisionStemBlock, VitAttnBlock, VitMlpBlock,
                  VisionMergeBlock, RelAttnBlock, MoeBlock, HcBlock, PleBlock, PerLayerInputBlock>(b);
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
    const Block* blk = p->run_block(i);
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
  if (n.kind == FLYX_NODE_CONTEXT) return is_a<MtpBlock>(b) && std::get<MtpBlock>(*b).has_hc;
  if (n.kind != FLYX_NODE_RUN) return false;
  if (const auto* a = std::get_if<RelAttnBlock>(b)) return !a->lora;
  return is_a<HcBlock, PleBlock>(b);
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
      if (const auto* a = std::get_if<RelAttnBlock>(block); a && a->res_push) ++res;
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

namespace {

// A program made a plan, in steps: each returns 0, or refuses the program with its reason (fail).
class Lowering {
 public:
  Lowering(flyx_bmodel* m, const flyx_program& prog) : m_(m), prog_(prog) {
    p_->m = m;
    p_->phase = prog.phase;
    p_->max_rows = prog.max_rows;
  }

  int run(flyx_plan** out) {
    int rc = path();
    if (rc == 0) rc = prog_.phase == FLYX_PHASE_VISION ? vision() : text();
    if (rc == 0) *out = p_.release();
    return rc;
  }

 private:
  // ABI 90 (PR 4): the program names the exact path. 0/auto keeps the backend's old heuristic (default-off
  // identical); nonzero executes exactly that path and never auto-chooses (zero decisions: mismatch refuses).
  int path() {
    if (prog_.cold_path < FLYX_PROGRAM_COLD_AUTO || prog_.cold_path > FLYX_PROGRAM_COLD_CPU)
      return fail("lower: no such cold_path");
    if (prog_.order < FLYX_PROGRAM_ORDER_AUTO || prog_.order > FLYX_PROGRAM_ORDER_LAYER_BY_LAYER)
      return fail("lower: no such order");
    if (layer_by_layer_) return explicit_prefill_layout(m_, prog_, &layout_);
    return prog_.sub_rows != 0 ? fail("lower: sub_rows requires layer_by_layer order") : 0;
  }

  int vision() {
    if (prog_.max_rows < 1 || prog_.n_nodes < 1) return fail("lower: bad vision program");
    p_->width = 0;
    p_->nodes.assign(prog_.nodes, prog_.nodes + prog_.n_nodes);
    for (const flyx_node& n : p_->nodes) {
      std::string err;
      const Block* b = block_of(m_, n, &err);
      if (!err.empty()) return fail("lower: " + err);
      if (const int rc = vision_node(n, b); rc != 0) return rc;
      p_->block.push_back(b);
      p_->impl.push_back(&kGeneric);
    }
    if (!is_a<VisionStemBlock>(p_->block.front()))
      return fail("lower: vision plan must begin with a vision_stem block");
    return 0;
  }

  int vision_node(const flyx_node& n, const Block* b) {
    if (n.kind != FLYX_NODE_RUN || !is_a<VisionStemBlock, VitAttnBlock, VitMlpBlock, VisionMergeBlock>(b))
      return fail("lower: vision plan contains non-vision node");
    if (const auto* stem = std::get_if<VisionStemBlock>(b)) {
      class_rows_ = stem->cls_token.present();
      if (!ops::vision_pos_supported(stem->pos_mode, class_rows_))
        return fail("lower: unsupported stem position mode");
    } else if (const auto* attn = std::get_if<VitAttnBlock>(b)) {
      if (!ops::vision_rope_supported(attn->rope_mode, class_rows_))
        return fail("lower: unsupported attention rotary mode");
      if (attn->window > 0) {
        if (class_rows_) return fail("lower: attention windows beside class rows");
        if (window_ && window_ != attn->window) return fail("lower: attention windows of more than one size");
        window_ = attn->window;
      }
    } else if (const auto* merge = std::get_if<VisionMergeBlock>(b)) {
      if (!ops::vision_merge_supported(merge->merge_mode)) return fail("lower: unsupported merge mode");
    }
    return 0;
  }

  int text() {
    int rc = rows();
    if (rc == 0) rc = nodes();
    if (rc == 0 && round_) rc = round();
    if (rc == 0) rc = checkpoints();
    if (rc == 0) rc = tree();
    if (rc == 0 && prog_.phase == FLYX_PHASE_PREFILL) rc = prefill_buffers();
    if (rc != 0) return rc;
    log_overrides();
    if (round_) count_round();
    return 0;
  }

  // A layer-major prefill pass (LayerMajor) holds more rows: its sub-passes are kMaxPrefillRows at most.  Only an
  // explicit layer-by-layer program runs one; its plan keeps its exact layout alongside the shared buffers so lowering
  // or running another plan cannot reconfigure them.
  int rows() {
    if (prog_.phase == FLYX_PHASE_PREFILL && !layer_by_layer_ && prog_.max_rows > kMaxPrefillRows)
      return fail("prefill passes of " + std::to_string(prog_.max_rows) + " rows: the CUDA backend's passes take " +
                  std::to_string(kMaxPrefillRows) + " at most (--prefill-chunk 1 to " +
                  std::to_string(kMaxPrefillRows) + ")");
    if (prog_.max_rows < 1 || (round_ && prog_.max_rows > m_->wide_rows) ||
        (!layer_by_layer_ && prog_.max_rows > kMaxPrefillRows))
      return fail("bad row count");
    p_->width = prog_.width;
    p_->temporary = prog_.temporary != 0;
    p_->bound = prog_.bound != 0;
    p_->pass_by_pass = prog_.order == FLYX_PROGRAM_ORDER_PASS_BY_PASS;
    if (p_->bound && (prog_.phase != FLYX_PHASE_PREFILL || p_->temporary || !p_->pass_by_pass))
      return fail("lower: a bound plan is a pass-by-pass prefill plan of no buffers of its own");
    return 0;
  }

  int nodes() {
    p_->nodes.assign(prog_.nodes, prog_.nodes + prog_.n_nodes);
    for (const flyx_node& n : p_->nodes) {
      std::string err;
      const Block* b = block_of(m_, n, &err);
      if (!err.empty()) return fail("lower: " + err);
      if (n.kind == FLYX_NODE_RES_RESET && n.arg0 > m_->need.max_bank)
        return fail("lower: RES_RESET bank depth exceeds model max_bank");
      if (n.kind == FLYX_NODE_GIVEN) {
        most_drafts_ = m_->wide_rows - 1;
        if (n.arg1 == FLYX_GIVEN_TREE) p_->tree = true;
      }
      if (n.kind == FLYX_NODE_DRAFT)
        if (const int rc = draft(n, *b); rc != 0) return rc;
      if (const int kv = n.kind == FLYX_NODE_RUN ? attention_kv(b) : -1;
          kv >= 0 && std::find(p_->tree_kv.begin(), p_->tree_kv.end(), kv) == p_->tree_kv.end())
        p_->tree_kv.push_back(kv);
      p_->block.push_back(b);
      p_->impl.push_back(wide_ && !fused_takes_wide(n, b) ? &kGeneric : resolve(m_, n, b, p_->max_rows));
      if (!generic_impl(p_->impl.back())) ++overrides_[node_name(n, b) + ": " + p_->impl.back()->name];
    }
    return 0;
  }

  // A drafter's node: a chain, or a tree where its block makes one.
  int draft(const flyx_node& n, const Block& b) {
    if (wide_) return fail("lower: a wide round verifies given drafts");
    p_->has_draft = true;
    if (n.arg1 != FLYX_DRAFT_TREE) {
      most_drafts_ = max_drafts(b);
      return n.arg1 != 0 ? fail("lower: unknown draft node option " + std::to_string(n.arg1)) : 0;
    }
    // The DFlash2 block's candidates make a tree (ops/draft/ref.h); MTP drafts one token a step, DSpine and DFlash
    // (one candidate a row) chains.
    const auto* f = std::get_if<DFlashBlock>(&b);
    const DrafterTraits* t = drafter_of(b);
    if (!t || !t->has_tree || (f && f->sel_topk <= 1))
      return fail("lower: only DFlash2's block (of more than one candidate a row) and EAGLE-4 draft trees");
    // EAGLE-4's trees verify its chain of kEagleTrunk and branches beside it: of 15 drafts (narrower ones are its
    // chain with a branch or none, which its chains price better)
    if (t->kind == DrafterKind::kEagle4 && prog_.width < FLYX_MAX_ROWS - 1)
      return fail("lower: EAGLE-4 drafts trees of " + std::to_string(FLYX_MAX_ROWS - 1) + " drafts");
    p_->tree = p_->drafted_tree = true;
    p_->selector_tree = f != nullptr;
    most_drafts_ = FLYX_MAX_ROWS - 1;
    return 0;
  }

  int round() {
    if (prog_.width > most_drafts_) return fail("round width exceeds what the drafter can propose");
    // A round writes one entry of the result ring (its accept: new_entry), the one ring_publish copies to the host.
    if (std::count_if(p_->nodes.begin(), p_->nodes.end(),
                      [](const flyx_node& n) { return n.kind == FLYX_NODE_ACCEPT; }) != 1)
      return fail("lower: a round has exactly one accept node");
    return 0;
  }

  int checkpoints() {
    const int mode = prog_.stop_mode, n = prog_.n_checkpoints;
    if (n <= 0)
      return mode == FLYX_STOP_NONE
                 ? 0
                 : fail("lower: a stop mode (" + std::to_string(mode) + ") without adaptive checkpoints");
#if CUDART_VERSION < 12040
    return fail("lower: adaptive stopping plans need CUDA 12.4+");
#else
    if (!m_->allows_graphs()) return fail("lower: adaptive stopping plans need CUDA graphs");
    if (!round_ || !p_->has_draft || p_->tree || !prog_.checkpoints || n < 2 || n > FLYX_MAX_STOP_BUCKETS ||
        prog_.width >= FLYX_MAX_ROWS)
      return fail("lower: invalid adaptive stopping checkpoints");
    if (mode != FLYX_STOP_BLOCK && mode != FLYX_STOP_STEP && mode != FLYX_STOP_STEP_EARLIER)
      return fail("lower: adaptive checkpoints without a stop mode (" + std::to_string(mode) + ")");
    // A block drafted whole may verify none of it (checkpoint 0: the anchor's row alone); a step drafts at least one.
    const int least = mode == FLYX_STOP_BLOCK ? 0 : 1;
    for (int i = 0; i < n; ++i) {
      const int c = prog_.checkpoints[i];
      if (c < least || c > prog_.width || (i > 0 && c <= prog_.checkpoints[i - 1]))
        return fail("lower: adaptive checkpoints must be strictly increasing within [" + std::to_string(least) +
                    ", width]");
    }
    if (prog_.checkpoints[n - 1] != prog_.width) return fail("lower: last adaptive checkpoint must equal plan width");
    p_->checkpoints.assign(prog_.checkpoints, prog_.checkpoints + n);
    p_->stop_mode = static_cast<flyx_stop_mode>(mode);
    return 0;
#endif
  }

  // A tree's row reads its ancestors' history, not its siblings': the tree masks of attention (tree_kv) and the gated
  // delta net's tree recurrence give it that.  Relative-position attention scores row r at base + r against the rows
  // before it, and a ShortConv (relative attention's K/V and output convolutions, the MoE's) folds the round's rows
  // in order, with no replay of a fork: a draft after its sibling would read the sibling.  Such a target verifies
  // plain rounds, chains (its drafters' and lookup's) only.
  int tree() {
    if (!p_->tree) {
      p_->tree_kv.clear();
      return 0;
    }
    if (!round_ || p_->width < 1) return fail("lower: a tree is a round's drafts");
    for (const Block* b : p_->block) {
      if (is_a<RelAttnBlock>(b))
        return fail("lower: tree rounds on relative-position attention (its rows are consecutive, not a tree's)");
      if (const auto* e = std::get_if<MoeBlock>(b); e && e->sconv >= 0)
        return fail("lower: tree rounds on a ShortConv state (it folds the rows in order, no fork replay)");
      if (wide_ && is_a<GdnBlock>(b))  // (a wide chain runs on one: its replay holds the rows)
        return fail("lower: tree rounds of more than " + std::to_string(FLYX_MAX_ROWS) +
                    " rows on a gated delta net (its tree recurrence stages 16 rows)");
    }
    return 0;
  }

  // The row buffers the plan's passes run in: its own (a temporary plan's, a prefill loan's: growing the shared ones
  // while sessions live would keep the old pieces mapped beside the new until every session let go of them,
  // ensure_prefill_rows), the shared ones, or a bound plan's: its sequence's (flyx_seq::bound_bufs, laid out as one
  // pass) or the shared ones where that keeps none, neither counted for the plan.
  int prefill_buffers() {
    if (p_->bound) return 0;
    if (!owns_prefill_buffers(prog_)) {
      if (const int rc = ensure_prefill_rows(m_, prog_.max_rows); rc != 0) return rc;
      std::lock_guard lock(m_->prefill_mu);
      m_->prefill_plans.insert(prog_.max_rows);
      return 0;
    }
    p_->owned_layer_major = layout_;
    p_->owned_layer_major.pass_rings = true;
    if (const int rc = alloc_prefill_buffers(m_, p_.get(), prog_.max_rows); rc != 0) return rc;
    if (p_->temporary) return 0;
    try {
      std::lock_guard lock(m_->prefill_mu);
      m_->owned_prefill_widths.insert(layout_.sub_rows ? layout_.sub_rows : p_->max_rows);
    } catch (const std::exception& e) {
      free_prefill_buffers(m_, p_.get());
      return fail_exception(e, "lower: remember prefill sub-pass width: ");
    }
    return 0;
  }

  void log_overrides() const {
    if (!m_->verbose || overrides_.empty()) return;
    std::fprintf(stderr, "flyx-cuda: %s plan (%d rows):", round_ ? "round" : "prefill", p_->max_rows);
    for (const auto& [name, count] : overrides_) std::fprintf(stderr, " %s x%d;", name.c_str(), count);
    std::fprintf(stderr, "\n");
  }

  // What the model keeps of its round plans.  Their graphs' size is in every session's room (graph_room), but for a
  // tree of given drafts, which the engine lowers and never runs (tests and tree_bench do: a session keeps those in
  // the room the others leave).
  void count_round() {
    if (!p_->tree || p_->drafted_tree) plan_lowered(m_, p_.get());
    m_->round_rows = std::max(m_->round_rows, std::min(p_->max_rows, FLYX_MAX_ROWS));
    {
      std::lock_guard lock(m_->prefill_mu);
      m_->round_plan_rows.insert(p_->max_rows);
    }
    if (wide_ && !p_->tree) m_->wide_round = true;  // (a wide tree reads no strata copy: validate_round)
  }

  flyx_bmodel* const m_;
  const flyx_program& prog_;
  const bool round_ = prog_.phase == FLYX_PHASE_ROUND;
  // A wide round (more rows than FLYX_MAX_ROWS): given drafts in a chain or a tree, every row its 1..16-row bits
  // (Launch::round_rows), on the generic regions and the layers that take a wide round's rows themselves
  // (fused_takes_wide).
  const bool wide_ = round_ && prog_.max_rows > FLYX_MAX_ROWS;
  const bool layer_by_layer_ = prog_.order == FLYX_PROGRAM_ORDER_LAYER_BY_LAYER;
  LayerMajor layout_;  // of an explicit layer-by-layer program
  std::unique_ptr<flyx_plan> p_ = std::make_unique<flyx_plan>();
  bool class_rows_ = false;  // a vision plan's stem adds class rows
  int window_ = 0;           // its windowed attentions' window: one an encoder (encode_vision groups its rows once)
  int most_drafts_ = 0;      // the round may verify: up to a full round of given ones, else what its drafter proposes
  std::map<std::string, int> overrides_;  // the fused implementations the nodes got, for the log
};

}  // namespace

int lower(flyx_bmodel* m, const flyx_program* prog, flyx_plan** out) { return Lowering(m, *prog).run(out); }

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
