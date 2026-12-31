// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/inkling2/model_tree.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "core/interfaces/op_sizing.h"
#include "models/common/decoder_tree.h"
#include "models/common/model_tree_builder.h"
#include "models/drafters/drafter_tree.h"

namespace flyx::models::inkling2 {
namespace {

using interfaces::GeneratedManifest;
using interfaces::HiddenVector;
using interfaces::KvCache;
using interfaces::ManifestGenOptions;
using interfaces::ManifestPhase;
using interfaces::ManifestRequest;
using interfaces::ModuleKind;
using interfaces::ModuleNode;
using interfaces::ObjectKind;
using interfaces::Probabilities;
using interfaces::RecurrentState;
using interfaces::TokenIds;
using interfaces::WorkspaceItem;
using interfaces::WorkspaceOp;
namespace op_sizing = interfaces::op_sizing;
using op_sizing::GenericWorkspaceDims;

using common::sizing::align256;
using common::sizing::u;

uint64_t items_total(const std::vector<WorkspaceItem>& items) {
  uint64_t sum = 0;
  for (const auto& it : items) sum += it.bytes;
  return sum;
}

// A looped visit's loop control on `rows` rows: its concatenated and gated inputs, the gate and the gate's scratch.
std::vector<WorkspaceItem> loop_control_items(int rows, int hidden, int loop_rank) {
  const uint64_t ctrl_half = align256(u(rows) * 2 * u(hidden) * sizeof(float));
  return {
      {"concatenated inputs", ctrl_half},
      {"gated inputs", ctrl_half},
      {"gate", align256(u(rows) * u(loop_rank) * sizeof(float))},
      {"gate scratch", align256(op_sizing::loop_control_gate_scratch_bytes(rows, loop_rank))},
  };
}

// The model's adapters (LoRA) on `r` rows: their projections, and their partials (at most kLoraEarlyRows rows at a time).
void add_adapter_items(std::vector<WorkspaceItem>* items, uint64_t r, const GenericWorkspaceDims& ws) {
  if (ws.lora > 0) items->push_back({"adapter projections", align256(r * u(ws.lora) * sizeof(float))});
  if (ws.lora_part > 0)
    items->push_back({"adapter partials",
                      align256(std::min<uint64_t>(r, op_sizing::kLoraEarlyRows) * u(ws.lora_part) * sizeof(float))});
}

// The staging a step's GEMMs share.  Its input formats are the model's, whichever layer the step runs: the backend lays
// out one form of it for every step.
uint64_t gemm_staging_bytes(int rows, int k_max, const GenericWorkspaceDims& ws, bool prefill) {
  return op_sizing::gemm_scratch_bytes(rows, k_max, ws.q8_parts, ws.f32_rows, /*need_glu=*/false, ws.f32_rows, true, 0,
                                       prefill ? 0 : ws.proj);
}

// Compute attention leaf workspace ops using shared op_sizing functions (zero magic constants).
std::vector<WorkspaceOp> attention_workspace_ops(const PhysicalLayerSpec& l, int hidden, int loop_rank, int rows,
                                                 bool prefill, const GenericWorkspaceDims& ws) {
  const uint64_t r = u(rows), H = u(hidden);
  const uint64_t nh = u(l.n_heads), hd = u(l.head_dim), kv_dim = u(l.n_kv) * hd, q_dim = nh * hd;
  const bool global = l.window == 0;
  const bool looped = loop_rank > 0;
  const uint64_t nq = (global || looped) ? 3 : 1;

  const uint64_t proj = std::max<uint64_t>({2 * q_dim + nh * u(l.d_rel), kv_dim, nh});
  const uint64_t q_buf_dim = std::max<uint64_t>(q_dim, H);  // state.cpp:871 (qbuf aliases h)
  const uint64_t attn_k_max =
      looped ? std::max<uint64_t>({2 * H, q_dim, u(ws.k_max)}) : std::max<uint64_t>(H, q_dim);

  std::vector<WorkspaceItem> loop_items;
  if (looped) loop_items = loop_control_items(rows, hidden, loop_rank);
  const uint64_t ctrl_total_b = items_total(loop_items);
  const uint64_t proj_b = align256(r * proj * sizeof(float));
  const uint64_t act_b = align256(r * q_dim * sizeof(float));
  const uint64_t sk_b = align256(r * nh * sizeof(float));
  const uint64_t kc_b = align256(r * 2 * kv_dim * sizeof(float));
  const uint64_t kd_b = global ? align256(r * 2 * u(l.n_kv) * u(l.conv) * sizeof(float)) : 0;
  const uint64_t lm_dead_b = 3 * r * H * sizeof(float);
  const bool reuse_lm_dead = looped && (act_b + sk_b + kc_b + kd_b <= lm_dead_b);
  const uint64_t shared_proj_b = std::max(reuse_lm_dead ? proj_b : (proj_b + act_b), ctrl_total_b);
  const uint64_t ai_b = align256(r * nq * H * sizeof(float));
  const uint64_t post_qkv_b =
      align256(op_sizing::rel_attention_partial_bytes(rows, l.n_heads, l.head_dim, l.d_rel, prefill)) +
      align256(op_sizing::flash_state_bytes(rows, l.n_heads, l.head_dim)) +
      align256(r * nh * u(l.d_rel) * sizeof(float));
  std::vector<WorkspaceItem> attn_items = {
      {"projections and output rows (or loop control)", shared_proj_b},
      {"queries", align256(r * q_buf_dim * sizeof(float))},
      {"mixed inputs (or post-QKV attention scratch)", std::max(ai_b, post_qkv_b)},
  };
  if (!reuse_lm_dead) {
    attn_items.push_back({"sinks", sk_b});
    attn_items.push_back({"K/V shortconv inputs", kc_b});
    if (global) attn_items.push_back({"dynamic shortconv taps", kd_b});
  }
  add_adapter_items(&attn_items, r, ws);
  attn_items.push_back({"GEMM staging", gemm_staging_bytes(rows, int(attn_k_max), ws, prefill)});

  std::vector<WorkspaceOp> ops;
  if (looped) {
    ops.push_back({"loop control", ctrl_total_b, std::move(loop_items)});
  }
  ops.push_back({"attention", items_total(attn_items), std::move(attn_items)});
  return ops;
}

// Compute MoE leaf workspace ops using shared op_sizing functions (zero magic constants).
WorkspaceOp moe_workspace_op(const PhysicalLayerSpec& l, int hidden, int loop_rank, int rows, bool prefill,
                             const GenericWorkspaceDims& ws) {
  const uint64_t r = u(rows), H = u(hidden);
  const bool is_mxfp4 = (l.expert_dtype == FLYX_DT_GGML_MXFP4);
  const int mr = (prefill && !is_mxfp4 && rows > op_sizing::kMoePrefillSliceRows) ? op_sizing::kMoePrefillSliceRows : rows;
  const uint64_t mru = u(mr);
  const uint64_t top_k = u(l.top_k), inter = u(l.inter);
  const bool looped = loop_rank > 0;
  const uint64_t moe_k_max = looped ? std::max<uint64_t>(2 * H, u(ws.k_max)) : H;
  const uint64_t moe_stage = op_sizing::moe_stage_bytes(mr, hidden, l.top_k, l.inter, ws.moe_stage);
  const uint64_t ctrl_total_b = looped ? items_total(loop_control_items(rows, hidden, loop_rank)) : 0;
  op_sizing::MoePairWidths pair;
  pair.take(hidden, /*latent=*/0, l.inter, /*gateless=*/false, /*stages_up=*/false);
  const uint64_t gu_b = align256(op_sizing::moe_pair_floats(mr, l.top_k, pair, prefill) * sizeof(float));
  const uint64_t act_b = align256(mru * top_k * inter * sizeof(float));
  const uint64_t pt_b = op_sizing::moe_pairs_and_tasks_bytes(mr, l.top_k, l.n_experts);
  const uint64_t stage_b = align256(moe_stage);
  const uint64_t moe_exec_b = gu_b + act_b + pt_b + stage_b;
  const uint64_t ai_b = align256(r * H * sizeof(float));
  const uint64_t hp_b = align256(r * H * sizeof(float));
  const uint64_t rproj_b = align256(r * u(l.n_experts) * sizeof(float));
  const bool reuse_lm_dead = looped && (ai_b + hp_b + rproj_b <= 3 * r * H * sizeof(float));
  std::vector<WorkspaceItem> moe_items = {
      {"expert ids", align256(r * top_k * sizeof(int32_t))},
      {"expert weights", align256(r * top_k * sizeof(float))},
      {"MoE execution buffers (or loop control)", std::max(moe_exec_b, ctrl_total_b)},
      {"GEMM staging", gemm_staging_bytes(rows, int(moe_k_max), ws, prefill)},
  };
  if (!reuse_lm_dead) {
    moe_items.push_back({"router logits", rproj_b});
    moe_items.push_back({"mixed input", ai_b});
    moe_items.push_back({"normed input", hp_b});
  }
  if (ws.moe_lora) moe_items.push_back({"expert adapter ids", align256(r * top_k * sizeof(int32_t))});
  add_adapter_items(&moe_items, r, ws);
  return {"moe", items_total(moe_items), std::move(moe_items)};
}

// What a layer's workspace and edges are sized from, as its nodes hold it.
PhysicalLayerSpec layer_spec_from_nodes(const ModuleNode& attn, const ModuleNode& moe) {
  PhysicalLayerSpec s;
  s.n_heads = attn.dims.n_heads;
  s.n_kv = attn.dims.n_kv;
  s.head_dim = attn.dims.head_dim;
  s.window = attn.dims.sliding_window;
  s.d_rel = attn.dims.gdn_dk;   // stored on LayerDims when building Inkling Attention
  s.conv = attn.dims.gdn_conv;  // ShortConv tap count
  s.res_push = attn.dims.residual_bank_depth != 0;
  s.n_experts = moe.dims.n_experts;
  s.top_k = moe.dims.top_k;
  s.inter = moe.dims.expert_inter;
  for (const auto& child : moe.children)
    if (child.kind == ModuleKind::expert && !child.weights.empty()) s.expert_dtype = child.weights[0].dtype;
  return s;
}

}  // namespace

bool classify_layer_tensor(const char* name, int n_phys, LayerTensorInfo* out) {
  if (!name || !out || std::strncmp(name, "blk.", 4) != 0) return false;
  const char* after_blk = name + 4;
  char* dot = nullptr;
  const long p = std::strtol(after_blk, &dot, 10);
  if (!dot || dot == after_blk || *dot != '.' || p < 0 || p >= n_phys) return false;
  const char* suffix = dot + 1;
  out->layer = int(p);
  out->suffix = suffix;
  if (std::strstr(suffix, "_exps") != nullptr) {
    out->kind = LayerWeightKind::expert;
    out->is_primary_expert_weight = std::strstr(suffix, "gate_up_exps.weight") != nullptr ||
                                    std::strstr(suffix, "gate_exps.weight") != nullptr;
  } else if (std::strncmp(suffix, "ffn_", 4) == 0 || std::strncmp(suffix, "exp_probs_", 10) == 0 ||
             std::strncmp(suffix, "loop_ffn_", 9) == 0) {
    out->kind = LayerWeightKind::moe_dense;
    out->is_primary_expert_weight = false;
  } else {
    out->kind = LayerWeightKind::attn_dense;
    out->is_primary_expert_weight = false;
  }
  return true;
}

void account_layer_tensor(const LayerTensorInfo& info, int32_t dtype, uint64_t bytes, PhysicalLayerSpec* layer) {
  if (!layer) return;
  switch (info.kind) {
    case LayerWeightKind::expert:
      layer->expert_bytes += bytes;
      if (info.is_primary_expert_weight) layer->expert_dtype = static_cast<flyx_dtype>(dtype);
      break;
    case LayerWeightKind::moe_dense:
      layer->moe_dense_bytes += bytes;
      break;
    case LayerWeightKind::attn_dense:
      layer->attn_dense_bytes += bytes;
      break;
  }
}

ModuleNode build_inkling_model_tree(const InklingTreeSpec& spec, const flyx_model_desc& desc) {
  common::ModelTreeBuilder tb;
  const int H = spec.hidden;

  // What the backend sizes for the whole model, whichever layer runs: input formats, the widest GEMM input, adapters.
  GenericWorkspaceDims ws = common::target_workspace(desc);
  drafters::widen_workspace(desc, &ws);
  ws.decode_once_codes_bytes = ws.decode_once_scales_bytes = 0;  // the backend names what it stages of these itself
  for (const PhysicalLayerSpec& l : spec.layers) ws.q8_parts |= l.has_q8_dense;

  ModuleNode root = tb.make_node("Inkling-2", ModuleKind::model);
  root.dims.hidden = H;
  root.dims.inter = spec.vocab_unpadded;
  root.dims.loop_rank = spec.gate_rank;
  root.workspace = std::make_shared<const GenericWorkspaceDims>(ws);
  root.inputs.push_back({"tokens", TokenIds{0, FLYX_DT_I32}, ObjectKind::row_result, false, 0});
  root.outputs.push_back(
      {"probabilities", Probabilities{spec.vocab_unpadded, FLYX_DT_F32}, ObjectKind::row_result, false, 0});

  // 1. Embed leaf
  root.children.push_back(tb.make_embed(H, spec.vocab_padded, spec.embed_bytes, FLYX_DT_GGML_Q8_0));

  // Helper: build one physical Layer node -> Attention leaf + MoE composite (with E per-expert leaves).
  auto build_layer = [&](const PhysicalLayerSpec& ls, bool in_loop) -> ModuleNode {
    const int p = ls.physical_layer;
    const std::string lp = "L" + std::to_string(p);
    ModuleNode layer = tb.make_node(lp, ModuleKind::layer, p);
    layer.dims.hidden = H;
    layer.dims.loop_rank = in_loop ? spec.gate_rank : 0;

    // Attention leaf
    ModuleNode attn = tb.make_node(lp + ".attention", ModuleKind::attention, p);
    attn.dims.hidden = H;
    attn.dims.n_heads = ls.n_heads;
    attn.dims.n_kv = ls.n_kv;
    attn.dims.head_dim = ls.head_dim;
    attn.dims.sliding_window = ls.window;
    attn.dims.loop_rank = in_loop ? spec.gate_rank : 0;
    attn.dims.gdn_dk = ls.d_rel;
    attn.dims.gdn_conv = ls.conv;
    attn.dims.residual_bank_depth = ls.res_push ? 1 : 0;
    attn.dims.attn_qkv_bytes = double(ls.attn_dense_bytes);

    const flyx_dtype dense_dtype = ls.has_q8_dense ? FLYX_DT_GGML_Q8_0 : FLYX_DT_BF16;
    common::ModelTreeBuilder::add_dense_weights(attn, lp + " attn dense", ls.attn_dense_bytes, dense_dtype, 0);

    KvCache kv;
    kv.n_kv = ls.n_kv;
    kv.head_dim = ls.head_dim;
    kv.window = ls.window;
    kv.ring_session_rows_cap = op_sizing::kDefaultRingSessionRowsCap;
    kv.allow_scaled = true;  // RelAttnBlock supports FP8 K/V on both global and SWA layers
    common::ModelTreeBuilder::add_kv_states(attn, kv, /*attach_rebuildable_draft_2bit=*/true);

    const int channels = 2 * ls.n_kv * ls.head_dim + 2 * H;
    common::ModelTreeBuilder::add_recurrent_state(attn, "shortconv", RecurrentState{channels, ls.conv, FLYX_DT_F32});

    attn.inputs.push_back({"hidden_in", HiddenVector{H, FLYX_DT_F32}, ObjectKind::row_result, false, 0});
    attn.outputs.push_back({"attn_out", HiddenVector{H, FLYX_DT_F32}, ObjectKind::row_result, false, 2});
    if (in_loop) {
      attn.outputs.push_back({"loop_msg_ffn", HiddenVector{H, FLYX_DT_F32}, ObjectKind::row_result, false, 3});
    }
    attn.scratch_fn = [ls, H, ws](int rows, bool prefill) {
      return attention_workspace_ops(ls, H, 0, rows, prefill, ws);
    };
    layer.children.push_back(std::move(attn));

    // MoE composite node with per-expert child leaves
    ModuleNode moe = tb.make_node(lp + ".moe", ModuleKind::moe, p);
    moe.dims.hidden = H;
    moe.dims.n_experts = ls.n_experts;
    moe.dims.top_k = ls.top_k;
    moe.dims.expert_inter = ls.inter;
    moe.dims.loop_rank = in_loop ? spec.gate_rank : 0;
    moe.dims.moe_router_bytes = double(ls.moe_dense_bytes);
    if (ls.n_experts > 0) moe.dims.moe_expert_one_bytes = double(ls.expert_bytes) / double(ls.n_experts);

    common::ModelTreeBuilder::add_dense_weights(moe, lp + " moe dense", ls.moe_dense_bytes, dense_dtype, 1);

    moe.inputs.push_back({"attn_out", HiddenVector{H, FLYX_DT_F32}, ObjectKind::row_result, false, 2});
    moe.outputs.push_back({"hidden_out", HiddenVector{H, FLYX_DT_F32}, ObjectKind::row_result, false, 0});
    moe.scratch_fn = [ls, H, ws](int rows, bool prefill) -> std::vector<WorkspaceOp> {
      return {moe_workspace_op(ls, H, 0, rows, prefill, ws)};
    };
    tb.add_packed_experts(moe, p, lp, ls.n_experts, ls.top_k, ls.expert_bytes, ls.expert_dtype, ls.expert_prior);

    layer.children.push_back(std::move(moe));
    return layer;
  };

  // 2. Prelude sequence [0 .. core_start)
  {
    ModuleNode prelude = tb.make_node("prelude", ModuleKind::sequence);
    for (int p = 0; p < spec.core_start && p < int(spec.layers.size()); ++p) {
      prelude.children.push_back(build_layer(spec.layers[size_t(p)], false));
    }
    root.children.push_back(std::move(prelude));
  }

  // 3. CoreLoop [core_start .. core_end) x n_passes
  {
    ModuleNode loop = tb.make_node("core_loop", ModuleKind::loop);
    loop.iterations = std::max(spec.n_passes, 1);
    loop.dims.loop_rank = spec.gate_rank;
    for (int p = spec.core_start; p < spec.core_end && p < int(spec.layers.size()); ++p) {
      loop.children.push_back(build_layer(spec.layers[size_t(p)], true));
    }
    root.children.push_back(std::move(loop));
  }

  // 4. Coda sequence [core_end .. n_phys)
  {
    ModuleNode coda = tb.make_node("coda", ModuleKind::sequence);
    for (int p = spec.core_end; p < int(spec.layers.size()); ++p) {
      coda.children.push_back(build_layer(spec.layers[size_t(p)], false));
    }
    root.children.push_back(std::move(coda));
  }

  // 5. Optional drafter leaf
  ModuleNode dr;
  if (drafters::paged_drafter_node(desc, ws, spec.vocab_unpadded, FLYX_DT_GGML_Q8_0, tb, &dr)) {
    for (size_t t = 0; t < spec.taps.size(); ++t)
      common::ModelTreeBuilder::add_feature_tap_input(dr, "tap_" + std::to_string(t), H, spec.taps[t].after_visits,
                                                      spec.taps[t].normed);
    dr.outputs.push_back({"draft_tokens", TokenIds{dr.dims.top_k, FLYX_DT_I32}, ObjectKind::row_result, false, 0});
    root.children.push_back(std::move(dr));
  }

  // 6. Head leaf
  root.children.push_back(tb.make_head(H, spec.vocab_unpadded, spec.head_bytes, spec.head_tied, ws.q8_parts,
                                       FLYX_DT_GGML_Q8_0));
  return root;
}

GeneratedManifest generate_manifest(const ModuleNode& tree, const ManifestRequest& req, const ManifestGenOptions& opts) {
  const int H = tree.dims.hidden;
  const common::UnfoldedTree unfolded = common::unfold_model_tree(tree);

  const GenericWorkspaceDims& ws = *tree.workspace;
  std::map<int, PhysicalLayerSpec> phys_specs;
  for (const auto& [p, layer_node] : unfolded.phys_layer_nodes) {
    const ModuleNode* attn = common::find_child(*layer_node, ModuleKind::attention);
    const ModuleNode* moe = common::find_child(*layer_node, ModuleKind::moe);
    if (attn && moe) phys_specs[p] = layer_spec_from_nodes(*attn, *moe);
  }

  // Supply only Inkling-2-specific edges (AttnRes bank, loop_in, ShortConv pending carry) and workspace formulas.
  common::ManifestHooks hooks;
  hooks.recurrent_state_label = "ShortConv";

  hooks.compute_edges = [&phys_specs, H](const common::UnfoldedTree& ut, const ManifestRequest& r,
                                         common::ManifestDataflowEdges* edges) {
    const int V = int(ut.visits.size());
    edges->has_pending_post_conv =
        (r.phase != ManifestPhase::prefill) && r.round_rows <= FLYX_MAX_ROWS && H <= 5120;

    std::vector<int> res, loop_bank;
    int prelude_n = 0, loop_out = -1;
    for (int v = 0; v < V; ++v) {
      const common::UnfoldedVisit& uv = ut.visits[size_t(v)];
      const auto it = phys_specs.find(uv.physical_layer);
      const bool res_push = it != phys_specs.end() && it->second.res_push;
      if (uv.is_loop_prelude) prelude_n = int(res.size());
      if (uv.is_loop_next) {
        const int skip = prelude_n + 1;
        loop_bank.assign(res.begin() + std::min<size_t>(size_t(skip), res.size()), res.end());
        loop_out = v;
        res.resize(size_t(prelude_n));
      }
      edges->input_of[size_t(v)] = uv.is_loop_next ? ut.core_start_visit : v;
      if (res_push) res.push_back(edges->input_of[size_t(v)]);
      edges->attn_extra_reads[size_t(v)] = res;
      if (uv.active_loop_rank > 0) {
        auto& dst = edges->attn_extra_reads[size_t(v)];
        dst.insert(dst.end(), loop_bank.begin(), loop_bank.end());
        if (loop_out >= 0) dst.push_back(loop_out);
      }
    }
    edges->head_extra_reads = res;
  };

  hooks.attn_workspace_ops = [&](const common::UnfoldedVisit& uv, int rows, bool prefill, const ManifestGenOptions&) {
    const PhysicalLayerSpec& ps = phys_specs.at(uv.physical_layer);
    return attention_workspace_ops(ps, H, uv.active_loop_rank, rows, prefill, ws);
  };

  hooks.ffn_workspace_ops = [&](const common::UnfoldedVisit& uv, int rows, bool prefill,
                                const ManifestGenOptions&) -> std::vector<WorkspaceOp> {
    const PhysicalLayerSpec& ps = phys_specs.at(uv.physical_layer);
    return {moe_workspace_op(ps, H, uv.active_loop_rank, rows, prefill, ws)};
  };

  hooks.mode_a_carry_bytes = [H](const common::UnfoldedVisit& uv, int rows, bool) -> uint64_t {
    return uv.active_loop_rank > 0 ? 4ull * u(rows) * u(H) * sizeof(float) : 0;
  };

  hooks.adjust_head_workspace_ops = [&ws](int rows, bool prefill, bool is_last_slice, std::vector<WorkspaceOp>& ops) {
    if (!is_last_slice || ops.size() <= 1) return;
    const size_t first = ops[1].items.size();
    add_adapter_items(&ops[1].items, u(prefill ? 1 : rows), ws);
    for (size_t i = first; i < ops[1].items.size(); ++i) ops[1].bytes += ops[1].items[i].bytes;
  };

  return common::generate_tree_manifest(tree, req, opts, &hooks);
}

}  // namespace flyx::models::inkling2
