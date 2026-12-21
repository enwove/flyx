// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/inkling2/model_tree.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/interfaces/op_sizing.h"
#include "core/modelfile/modelfile.h"
#include "models/common/decoder_tree.h"
#include "models/common/model_tree_builder.h"
#include "models/drafters/drafter_tree.h"
#include "models/gguf.h"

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
void add_adapter_items(std::vector<WorkspaceItem>* items, uint64_t r, int lora_floats, int lora_part_floats) {
  if (lora_floats > 0) items->push_back({"adapter projections", align256(r * u(lora_floats) * sizeof(float))});
  if (lora_part_floats > 0)
    items->push_back({"adapter partials",
                      align256(std::min<uint64_t>(r, op_sizing::kLoraEarlyRows) * u(lora_part_floats) * sizeof(float))});
}

// Compute attention leaf workspace ops using shared op_sizing functions (zero magic constants).
std::vector<WorkspaceOp> attention_workspace_ops(const PhysicalLayerSpec& l, int hidden, int loop_rank, int rows,
                                                 bool prefill, bool model_has_q8_gemm, int model_k_max = 0,
                                                 int model_lora_floats = 0, int model_lora_part_floats = 0) {
  const uint64_t r = u(rows), H = u(hidden);
  const uint64_t nh = u(l.n_heads), hd = u(l.head_dim), kv_dim = u(l.n_kv) * hd, q_dim = nh * hd;
  const bool global = l.window == 0;
  const bool looped = loop_rank > 0;
  const uint64_t nq = (global || looped) ? 3 : 1;

  const uint64_t proj = std::max<uint64_t>({2 * q_dim + nh * u(l.d_rel), kv_dim, nh});
  const uint64_t q_buf_dim = std::max<uint64_t>(q_dim, H);  // state.cpp:871 (qbuf aliases h)
  const uint64_t attn_k_max =
      looped ? std::max<uint64_t>({2 * H, q_dim, u(model_k_max)}) : std::max<uint64_t>(H, q_dim);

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
  add_adapter_items(&attn_items, r, model_lora_floats, model_lora_part_floats);
  // Backend scratch_bytes uses model-wide RowNeeds::q8 (true whenever any dense or expert weight is a GGML block type).
  attn_items.push_back(
      {"GEMM staging", op_sizing::gemm_scratch_bytes(rows, int(attn_k_max), l.has_q8_dense || model_has_q8_gemm)});

  std::vector<WorkspaceOp> ops;
  if (looped) {
    ops.push_back({"loop control", ctrl_total_b, std::move(loop_items)});
  }
  ops.push_back({"attention", items_total(attn_items), std::move(attn_items)});
  return ops;
}

// Compute MoE leaf workspace ops using shared op_sizing functions (zero magic constants).
WorkspaceOp moe_workspace_op(const PhysicalLayerSpec& l, int hidden, int loop_rank, int rows, bool prefill,
                             bool model_has_q8_experts, bool model_has_q8_gemm, int model_k_max = 0,
                             int model_lora_floats = 0, int model_lora_part_floats = 0,
                             bool model_has_moe_lora = false) {
  const uint64_t r = u(rows), H = u(hidden);
  const bool is_mxfp4 = (l.expert_dtype == FLYX_DT_GGML_MXFP4);
  const int mr = (prefill && !is_mxfp4 && rows > op_sizing::kMoePrefillSliceRows) ? op_sizing::kMoePrefillSliceRows : rows;
  const uint64_t mru = u(mr);
  const uint64_t top_k = u(l.top_k), inter = u(l.inter);
  const bool looped = loop_rank > 0;
  const uint64_t moe_k_max = looped ? std::max<uint64_t>(2 * H, u(model_k_max)) : H;
  const uint64_t moe_scratch =
      op_sizing::gemm_scratch_bytes(rows, int(moe_k_max), l.has_q8_dense || model_has_q8_gemm);
  const uint64_t moe_stage =
      op_sizing::moe_stage_bytes(mr, hidden, l.top_k, l.inter, prefill, l.expert_dtype, model_has_q8_experts);
  const uint64_t ctrl_total_b = looped ? items_total(loop_control_items(rows, hidden, loop_rank)) : 0;
  const uint64_t gu_b = align256(mru * top_k * std::max<uint64_t>(2 * inter, H) * sizeof(float));
  const uint64_t act_b = align256(mru * top_k * inter * sizeof(float));
  const uint64_t pt_b = op_sizing::moe_pairs_and_tasks_bytes(mr, l.top_k);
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
      {"GEMM staging", moe_scratch},
  };
  if (!reuse_lm_dead) {
    moe_items.push_back({"router logits", rproj_b});
    moe_items.push_back({"mixed input", ai_b});
    moe_items.push_back({"normed input", hp_b});
  }
  if (model_has_moe_lora) moe_items.push_back({"expert adapter ids", align256(r * top_k * sizeof(int32_t))});
  add_adapter_items(&moe_items, r, model_lora_floats, model_lora_part_floats);
  return {"moe", items_total(moe_items), std::move(moe_items)};
}

PhysicalLayerSpec layer_spec_from_nodes(const ModuleNode& layer, const ModuleNode& attn, const ModuleNode& moe) {
  PhysicalLayerSpec s;
  s.physical_layer = layer.physical_layer;
  s.n_heads = attn.dims.n_heads;
  s.n_kv = attn.dims.n_kv;
  s.head_dim = attn.dims.head_dim;
  s.window = attn.dims.sliding_window;
  s.is_swa = s.window > 0;
  s.d_rel = attn.dims.gdn_dk;   // stored on LayerDims when building Inkling Attention
  s.conv = attn.dims.gdn_conv;  // ShortConv tap count
  s.res_push = attn.dims.residual_bank_depth != 0;
  s.n_experts = moe.dims.n_experts;
  s.top_k = moe.dims.top_k;
  s.inter = moe.dims.expert_inter;
  s.has_q8_dense = attn.dims.hc;  // carried flag: whether dense weights use Q8 block inputs
  s.lora_rank = attn.dims.lora_rank;
  s.moe_lora_rank = moe.dims.lora_rank;
  s.attn_dense_bytes = common::sum_node_weight_bytes(attn);
  s.moe_dense_bytes = common::sum_node_weight_bytes(moe);
  for (const auto& child : moe.children) {
    if (child.kind == ModuleKind::expert && !child.weights.empty()) {
      s.expert_bytes += child.weights[0].bytes;
      s.expert_dtype = child.weights[0].dtype;
    }
  }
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

bool read_inkling_tree_spec(const ModelFile& file, InklingTreeSpec* out, std::string* err) {
  if (!out) return false;
  *out = {};
  try {
    if (!GgufMeta::is(file)) throw std::runtime_error("inkling2_loop requires a GGUF file");
    const GgufMeta m(file);
    const int n_phys = m.count("block_count");
    out->hidden = m.count("embedding_length");
    const auto* embed = file.tensor("token_embd.weight");
    if (!embed || embed->ndim != 2) throw std::runtime_error("GGUF missing token_embd.weight");
    out->vocab_padded = m.count_or("vocab_size", int(embed->shape[0]));
    out->vocab_unpadded = m.count_or("vocab_size_unpadded", out->vocab_padded);
    out->embed_bytes = embed->nbytes;
    const auto* head_w = file.tensor("output.weight");
    out->head_tied = (head_w == nullptr);
    out->head_bytes = head_w ? head_w->nbytes : 0;

    const int n_heads = m.count_or_uniform("attention.head_count", n_phys);
    const int n_kv = m.count_or_uniform("attention.head_count_kv", n_phys);
    const int head_dim = m.count_or("attention.key_length", out->hidden / n_heads);
    const int inter = m.count_or_uniform("expert_feed_forward_length", n_phys);
    const int n_experts = m.count("expert_count");
    const int top_k = m.count("expert_used_count");
    const int d_rel = m.count("attention.relative_length");
    const int window = m.count("attention.sliding_window");
    const int conv = m.count("shortconv.l_cache", 2);
    out->attn_res_block = m.count("attn_res.block_size");
    out->core_start = m.count("loop.start");
    out->core_end = m.count("loop.end");
    out->n_passes = m.count("loop.count");
    out->gate_rank = m.count("loop.gate_rank");

    const auto& pat = m.at("attention.sliding_window_pattern");
    if (!pat.is_array() || pat.size() != size_t(n_phys))
      throw std::runtime_error("sliding_window_pattern length mismatch");

    out->layers.resize(size_t(n_phys));
    for (int p = 0; p < n_phys; ++p) {
      PhysicalLayerSpec& ls = out->layers[size_t(p)];
      ls.physical_layer = p;
      ls.is_swa = pat[size_t(p)].get<bool>();
      ls.window = ls.is_swa ? window : 0;
      ls.res_push = (p % out->attn_res_block == 0);
      ls.n_heads = n_heads;
      ls.n_kv = n_kv;
      ls.head_dim = head_dim;
      ls.d_rel = d_rel;
      ls.conv = conv;
      ls.n_experts = n_experts;
      ls.top_k = top_k;
      ls.inter = inter;
      ls.has_q8_dense = false;
    }

    for (const std::string& name : file.tensor_names()) {
      LayerTensorInfo info;
      if (!classify_layer_tensor(name.c_str(), n_phys, &info)) continue;
      const auto* tv = file.tensor(name);
      if (!tv) continue;
      PhysicalLayerSpec& ls = out->layers[size_t(info.layer)];
      account_layer_tensor(info, tv->dtype, tv->nbytes, &ls);
      // Any GGML block-quantized tensor (dense or expert, e.g. Q8_0 down alongside NVFP4 gate_up) makes
      // backend RowNeeds::q8 true, adding 24 MiB kQ8PrefillPartsFloats to GEMM scratch.
      if (common::is_q8_block_dtype(tv->dtype)) ls.has_q8_dense = true;
    }
    if (common::is_q8_block_dtype(embed->dtype) || (head_w && common::is_q8_block_dtype(head_w->dtype))) {
      for (auto& ls : out->layers) ls.has_q8_dense = true;
    }
    return true;
  } catch (const std::exception& e) {
    if (err) *err = e.what();
    return false;
  }
}

InklingTreeSpec spec_from_layout(const Layout& L) {
  InklingTreeSpec spec;
  spec.hidden = L.hidden;
  spec.vocab_padded = L.vocab;
  spec.vocab_unpadded = L.vocab;
  spec.core_start = L.core_start;
  spec.core_end = L.core_end;
  spec.n_passes = L.n_passes;
  spec.embed_bytes = L.embed_bytes;
  spec.head_bytes = L.head_bytes;
  spec.head_tied = (L.head_bytes == 0);
  spec.taps = L.taps;
  spec.drafter = L.drafter;

  const int n_phys = int(L.dense_bytes.size());
  spec.layers.resize(size_t(n_phys));
  std::vector<bool> seen(size_t(n_phys), false);
  for (const VisitShape& v : L.visits) {
    if (v.loop_rank > spec.gate_rank) spec.gate_rank = v.loop_rank;
    const int p = v.physical_layer;
    if (p < 0 || p >= n_phys) continue;
    PhysicalLayerSpec& ls = spec.layers[size_t(p)];
    if (!seen[size_t(p)]) {
      seen[size_t(p)] = true;
      ls.physical_layer = p;
      ls.is_swa = v.window > 0;
      ls.window = v.window;
      ls.res_push = v.res_push;
      ls.n_heads = v.n_heads;
      ls.n_kv = v.n_kv;
      ls.head_dim = v.head_dim;
      ls.d_rel = v.d_rel;
      ls.conv = v.conv;
      ls.n_experts = v.n_experts;
      ls.top_k = v.top_k;
      ls.inter = v.inter;
      // Synthetic Layout combines dense bytes; attribute to attention dense when unsplit.
      ls.attn_dense_bytes = L.dense_bytes[size_t(p)];
      ls.moe_dense_bytes = 0;
      ls.expert_bytes = L.expert_bytes[size_t(p)];
      ls.expert_dtype = FLYX_DT_GGML_Q8_0;
      ls.has_q8_dense = true;
    } else if (v.res_push) {
      ls.res_push = true;
    }
  }
  return spec;
}

ModuleNode build_inkling_model_tree(const InklingTreeSpec& spec, const flyx_model_desc* desc) {
  common::ModelTreeBuilder tb;
  const int H = spec.hidden;

  op_sizing::GenericWorkspaceDims draft_ws{};
  draft_ws.hidden = H;
  if (desc) drafters::widen_workspace(*desc, &draft_ws);

  bool model_has_q8_experts = false;
  bool model_has_q8_gemm = draft_ws.q8_parts;
  for (const auto& ls : spec.layers) {
    if (ls.expert_dtype != FLYX_DT_NVFP4 && ls.expert_dtype != FLYX_DT_GGML_NVFP4) model_has_q8_experts = true;
    if (ls.has_q8_dense || common::is_q8_block_dtype(ls.expert_dtype)) model_has_q8_gemm = true;
  }
  if (desc) {
    for (int w = 0; w < desc->n_weights; ++w) {
      if (desc->weights[w].t && common::is_q8_block_dtype(desc->weights[w].t->dtype)) model_has_q8_gemm = true;
    }
  }
  draft_ws.q8_parts = model_has_q8_gemm;

  ModuleNode root = tb.make_node("Inkling-2", ModuleKind::model);
  root.dims.hidden = H;
  root.dims.inter = spec.vocab_unpadded;
  root.dims.loop_rank = spec.gate_rank;
  root.dims.hc = model_has_q8_gemm;
  root.dims.qsa_index_dim = draft_ws.k_max;
  root.dims.gdn_nk = draft_ws.cx;
  root.dims.gdn_nv = draft_ws.ckv;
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
    attn.dims.lora_rank = ls.lora_rank;
    attn.dims.hc = ls.has_q8_dense;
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
    attn.scratch_fn = [ls, H, model_has_q8_gemm](int rows, bool prefill) {
      return attention_workspace_ops(ls, H, 0, rows, prefill, model_has_q8_gemm);
    };
    layer.children.push_back(std::move(attn));

    // MoE composite node with per-expert child leaves
    ModuleNode moe = tb.make_node(lp + ".moe", ModuleKind::moe, p);
    moe.dims.hidden = H;
    moe.dims.n_experts = ls.n_experts;
    moe.dims.top_k = ls.top_k;
    moe.dims.expert_inter = ls.inter;
    moe.dims.loop_rank = in_loop ? spec.gate_rank : 0;
    moe.dims.lora_rank = ls.moe_lora_rank;
    moe.dims.moe_router_bytes = double(ls.moe_dense_bytes);
    if (ls.n_experts > 0) moe.dims.moe_expert_one_bytes = double(ls.expert_bytes) / double(ls.n_experts);

    common::ModelTreeBuilder::add_dense_weights(moe, lp + " moe dense", ls.moe_dense_bytes, dense_dtype, 1);

    moe.inputs.push_back({"attn_out", HiddenVector{H, FLYX_DT_F32}, ObjectKind::row_result, false, 2});
    moe.outputs.push_back({"hidden_out", HiddenVector{H, FLYX_DT_F32}, ObjectKind::row_result, false, 0});
    moe.scratch_fn = [ls, H, model_has_q8_experts, model_has_q8_gemm](int rows, bool prefill) -> std::vector<WorkspaceOp> {
      return {moe_workspace_op(ls, H, 0, rows, prefill, model_has_q8_experts, model_has_q8_gemm)};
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
  bool has_drafter = false;
  if (desc) {
    has_drafter = drafters::paged_drafter_node(*desc, draft_ws, spec.vocab_unpadded, FLYX_DT_GGML_Q8_0, tb, &dr);
  } else if (spec.drafter.present) {
    const DrafterShape& d = spec.drafter;
    dr = tb.make_node("drafter", ModuleKind::drafter);
    dr.dims.hidden = d.hidden;
    dr.dims.n_heads = d.n_heads;
    dr.dims.n_kv = d.n_kv;
    dr.dims.head_dim = d.head_dim;
    dr.dims.inter = d.inter;
    dr.dims.n_experts = d.layers;
    dr.dims.top_k = d.block;
    dr.dims.shared_inter = d.vocab_out;
    dr.dims.loop_rank = d.markov_rank;
    dr.dims.lora_rank = d.stage_taps;
    common::ModelTreeBuilder::add_drafter_weight_blocks(dr, d.parts, FLYX_DT_GGML_Q8_0);
    for (int i = 0; i < d.layers; ++i)
      common::ModelTreeBuilder::add_drafter_kv_state(dr, d.n_kv, d.head_dim,
                                                     i < int(d.window.size()) ? d.window[size_t(i)] : 0);
    has_drafter = true;
  }
  if (has_drafter) {
    for (size_t t = 0; t < spec.taps.size(); ++t)
      common::ModelTreeBuilder::add_feature_tap_input(dr, "tap_" + std::to_string(t), H, spec.taps[t].after_visits,
                                                      spec.taps[t].normed);
    dr.outputs.push_back({"draft_tokens", TokenIds{dr.dims.top_k, FLYX_DT_I32}, ObjectKind::row_result, false, 0});
    root.children.push_back(std::move(dr));
  }

  // 6. Head leaf
  root.children.push_back(tb.make_head(H, spec.vocab_unpadded, spec.head_bytes, spec.head_tied, spec.head_lora_rank,
                                       model_has_q8_gemm, FLYX_DT_GGML_Q8_0));
  return root;
}

GeneratedManifest generate_manifest(const ModuleNode& tree, const ManifestRequest& req, const ManifestGenOptions& opts) {
  const int H = tree.dims.hidden;
  const common::UnfoldedTree unfolded = common::unfold_model_tree(tree);

  // Precompute Inkling-2 per-physical-layer specs and model-wide scratch upper bounds (LoRA, Q8 GEMM, k_max).
  std::map<int, PhysicalLayerSpec> phys_specs;
  bool model_has_q8_experts = false;
  bool model_has_q8_gemm = tree.dims.hc;
  for (const auto& [p, layer_node] : unfolded.phys_layer_nodes) {
    const ModuleNode* attn = common::find_child(*layer_node, ModuleKind::attention);
    const ModuleNode* moe = common::find_child(*layer_node, ModuleKind::moe);
    if (!attn || !moe) continue;
    PhysicalLayerSpec ps = layer_spec_from_nodes(*layer_node, *attn, *moe);
    if (ps.expert_dtype != FLYX_DT_NVFP4 && ps.expert_dtype != FLYX_DT_GGML_NVFP4) model_has_q8_experts = true;
    if (ps.has_q8_dense || common::is_q8_block_dtype(ps.expert_dtype)) model_has_q8_gemm = true;
    phys_specs[p] = ps;
  }

  int model_k_max = std::max(H, tree.dims.qsa_index_dim);
  int model_lora_floats = 0;
  int model_lora_part_floats = 0;
  bool model_has_moe_lora = false;
  for (const auto& [p, spec_l] : phys_specs) {
    (void)p;
    const int q_dim = spec_l.n_heads * spec_l.head_dim;
    model_k_max = std::max({model_k_max, q_dim, spec_l.inter, 2 * H, spec_l.lora_rank, spec_l.moe_lora_rank});
    if (spec_l.lora_rank > 0) {
      model_lora_floats = std::max(model_lora_floats, 3 * spec_l.lora_rank);
      model_lora_part_floats = std::max({model_lora_part_floats,
                                         op_sizing::lora_down_part_floats(3 * spec_l.lora_rank, H, 1),
                                         op_sizing::lora_down_part_floats(spec_l.lora_rank, q_dim, 1)});
    }
    if (spec_l.moe_lora_rank > 0) {
      model_has_moe_lora = true;
      model_lora_floats = std::max(model_lora_floats, 2 * spec_l.moe_lora_rank);
      model_lora_part_floats = std::max({model_lora_part_floats,
                                         op_sizing::lora_down_part_floats(2 * spec_l.moe_lora_rank, H, 1),
                                         op_sizing::lora_down_part_floats(spec_l.moe_lora_rank, H, 1)});
    }
  }
  if (unfolded.head_node && unfolded.head_node->dims.lora_rank > 0) {
    model_lora_floats = std::max(model_lora_floats, unfolded.head_node->dims.lora_rank);
  }
  if (unfolded.drafter_node) {
    const auto& dd = unfolded.drafter_node->dims;
    model_k_max = std::max({model_k_max, dd.hidden, dd.inter, dd.n_heads * dd.head_dim,
                            2 * dd.hidden + 2 * dd.loop_rank, dd.loop_rank});
  }
  model_k_max = op_sizing::round_up_64(model_k_max);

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
    return attention_workspace_ops(ps, H, uv.active_loop_rank, rows, prefill, model_has_q8_gemm, model_k_max,
                                   model_lora_floats, model_lora_part_floats);
  };

  hooks.ffn_workspace_ops = [&](const common::UnfoldedVisit& uv, int rows, bool prefill,
                                const ManifestGenOptions&) -> std::vector<WorkspaceOp> {
    const PhysicalLayerSpec& ps = phys_specs.at(uv.physical_layer);
    return {moe_workspace_op(ps, H, uv.active_loop_rank, rows, prefill, model_has_q8_experts, model_has_q8_gemm,
                             model_k_max, model_lora_floats, model_lora_part_floats, model_has_moe_lora)};
  };

  hooks.mode_a_carry_bytes = [H](const common::UnfoldedVisit& uv, int rows, bool) -> uint64_t {
    return uv.active_loop_rank > 0 ? 4ull * u(rows) * u(H) * sizeof(float) : 0;
  };

  hooks.adjust_head_workspace_ops = [model_lora_floats, model_lora_part_floats](int rows, bool prefill,
                                                                                bool is_last_slice,
                                                                                std::vector<WorkspaceOp>& ops) {
    if (!is_last_slice || ops.size() <= 1) return;
    const size_t first = ops[1].items.size();
    add_adapter_items(&ops[1].items, u(prefill ? 1 : rows), model_lora_floats, model_lora_part_floats);
    for (size_t i = first; i < ops[1].items.size(); ++i) ops[1].bytes += ops[1].items[i].bytes;
  };

  // A block drafter's context, its GEMMs over the model's widest inputs.
  hooks.drafter_context_workspace_ops = [H, model_k_max, model_has_q8_gemm](const ModuleNode& t, const ModuleNode& dr,
                                                                            int rows) {
    return common::drafter_context_workspace_ops(t, dr, rows, std::max({dr.dims.hidden, H, model_k_max}),
                                                 model_has_q8_gemm);
  };

  return common::generate_tree_manifest(tree, req, opts, &hooks);
}

}  // namespace flyx::models::inkling2
