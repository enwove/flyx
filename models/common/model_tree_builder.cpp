// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/common/model_tree_builder.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

#include "core/interfaces/op_sizing.h"

namespace flyx::models::common {
namespace {

using interfaces::EmbedRead;
using interfaces::HiddenVector;
using interfaces::KvCache;
using interfaces::ModuleKind;
using interfaces::ModuleNode;
using interfaces::ObjectKind;
using interfaces::Probabilities;
using interfaces::RecurrentState;
using interfaces::TokenIds;
using interfaces::WeightBlock;
using interfaces::WorkspaceOp;
namespace op_sizing = interfaces::op_sizing;

using sizing::u;

}  // namespace

ModuleNode ModelTreeBuilder::make_node(std::string name, ModuleKind kind, int physical_layer, int expert_index) {
  ModuleNode n;
  n.id = next_id_++;
  n.name = std::move(name);
  n.kind = kind;
  n.physical_layer = physical_layer;
  n.expert_index = expert_index;
  layers_ = std::max(layers_, physical_layer + 1);
  return n;
}

ModuleNode ModelTreeBuilder::make_embed(int hidden, int vocab_padded, uint64_t bytes, flyx_dtype dtype,
                                        interfaces::ScratchSizingFn scratch_fn) {
  ModuleNode emb = make_node("embed", ModuleKind::embed);
  emb.dims.hidden = hidden;
  emb.dims.inter = vocab_padded;
  WeightBlock w;
  w.name = "embed";
  w.kind = ObjectKind::embed_weights;
  w.bytes = bytes;
  w.dtype = dtype;
  w.vocab_rows = vocab_padded;
  emb.weights.push_back(std::move(w));
  emb.inputs.push_back({"tokens", TokenIds{0, FLYX_DT_I32}, ObjectKind::row_result, false, 0});
  emb.outputs.push_back({"hidden", HiddenVector{hidden, FLYX_DT_F32}, ObjectKind::row_result, false, 0});
  if (scratch_fn) {
    emb.scratch_fn = std::move(scratch_fn);
  } else {
    emb.scratch_fn = [hidden](int rows, bool) -> std::vector<WorkspaceOp> {
      const uint64_t b = op_sizing::align_up(u(rows) * u(hidden) * sizeof(float), op_sizing::kBufferAlignBytes);
      return {{"embed norm", b, {{"embed norm", b}}}};
    };
  }
  return emb;
}

ModuleNode ModelTreeBuilder::make_head(int hidden, int vocab_unpadded, uint64_t bytes, bool tied, int lora_rank,
                                       bool has_q8_gemm, flyx_dtype dtype, interfaces::ScratchSizingFn scratch_fn) {
  ModuleNode head = make_node("head", ModuleKind::head);
  head.dims.hidden = hidden;
  head.dims.inter = vocab_unpadded;
  head.dims.lora_rank = lora_rank;
  head.dims.hc = has_q8_gemm;
  WeightBlock hw;
  hw.name = "head";
  hw.kind = ObjectKind::head_weights;
  hw.bytes = bytes;
  // A tied head's GEMM reads the embedding's table, every row: its step names the one embed object (whose bytes hold
  // the table), and `bytes` is the head's own (its norm, an adapter), never a copy of the table.
  hw.embed_read = tied ? interfaces::EmbedRead::whole_table : interfaces::EmbedRead::none;
  hw.dtype = dtype;
  head.weights.push_back(std::move(hw));
  head.inputs.push_back({"hidden_in", HiddenVector{hidden, FLYX_DT_F32}, ObjectKind::row_result, false, 0});
  head.outputs.push_back(
      {"probabilities", Probabilities{vocab_unpadded, FLYX_DT_F32}, ObjectKind::row_result, false, 0});
  if (scratch_fn) {
    head.scratch_fn = std::move(scratch_fn);
  } else {
    head.scratch_fn = [hidden, has_q8_gemm](int rows, bool prefill) -> std::vector<WorkspaceOp> {
      const uint64_t mix_b = op_sizing::align_up(u(rows) * u(hidden) * sizeof(float), op_sizing::kBufferAlignBytes);
      const int head_rows = prefill ? 1 : rows;
      const uint64_t gemm_sc = op_sizing::gemm_scratch_bytes(head_rows, hidden, has_q8_gemm);
      const uint64_t norm_h =
          op_sizing::align_up(u(head_rows) * u(hidden) * sizeof(float), op_sizing::kBufferAlignBytes);
      return {{"bank mix", mix_b, {{"bank mix", mix_b}}},
              {"head", gemm_sc + norm_h, {{"GEMM staging", gemm_sc}, {"normed input", norm_h}}}};
    };
  }
  return head;
}

void ModelTreeBuilder::add_packed_experts(ModuleNode& moe, int physical_layer, const std::string& layer_prefix,
                                          int n_experts, int top_k, uint64_t total_expert_bytes, flyx_dtype dtype,
                                          std::span<const uint16_t> expert_prior) {
  const int E = std::max(n_experts, 0);
  const uint64_t one_bytes = E > 0 ? total_expert_bytes / u(E) : 0;
  const uint64_t rem = E > 0 ? total_expert_bytes % u(E) : 0;
  const bool has_prior = (int(expert_prior.size()) == E);
  uint64_t packed_off = 0;
  for (int e = 0; e < E; ++e) {
    ModuleNode exp = make_node(layer_prefix + ".moe.expert." + std::to_string(e), ModuleKind::expert, physical_layer, e);
    exp.dims = moe.dims;
    const uint64_t eb = one_bytes + (uint64_t(e) < rem ? 1ull : 0ull);
    WeightBlock ew;
    ew.name = layer_prefix + " expert " + std::to_string(e);
    ew.kind = ObjectKind::expert_group;
    ew.bytes = eb;
    ew.dtype = dtype;
    ew.part = e;
    ew.packed_group_id = physical_layer;
    ew.packed_offset = packed_off;
    ew.n_experts = E;
    ew.top_k = top_k;
    ew.expert_index = e;
    if (has_prior) ew.prior_heat = double(expert_prior[size_t(e)]);
    packed_off += eb;
    exp.weights.push_back(std::move(ew));
    moe.children.push_back(std::move(exp));
  }
}

void ModelTreeBuilder::add_kv_states(ModuleNode& attn, const KvCache& exact_kv, bool attach_rebuildable_draft_2bit) {
  attn.states.push_back({"kv_exact", exact_kv, ObjectKind::kv_exact, true, 0});
  if (attach_rebuildable_draft_2bit && exact_kv.is_global()) {
    KvCache draft_kv = exact_kv;
    draft_kv.is_draft_2bit = true;
    draft_kv.rebuildable_from_kv = true;
    draft_kv.indexer_bits = 2;
    attn.states.push_back({"kv_draft", draft_kv, ObjectKind::kv_draft, true, 0});
  }
}

void ModelTreeBuilder::add_kv_source(ModuleNode& attn, const KvCache& source_kv, int source_layer) {
  attn.inputs.push_back({"kv_exact", source_kv, ObjectKind::kv_exact, true, source_layer,
                         interfaces::ObjectScope::session});
}

void ModelTreeBuilder::add_recurrent_state(ModuleNode& attn, std::string name, const RecurrentState& state) {
  attn.states.push_back({std::move(name), state, ObjectKind::recurrent_state, true, 0});
}

void ModelTreeBuilder::add_dense_weights(ModuleNode& node, std::string name, uint64_t bytes, flyx_dtype dtype,
                                         int part) {
  WeightBlock w;
  w.name = std::move(name);
  w.kind = ObjectKind::dense_weights;
  w.bytes = bytes;
  w.dtype = dtype;
  w.part = part;
  node.weights.push_back(std::move(w));
}

void ModelTreeBuilder::add_drafter_kv_state(ModuleNode& drafter, int n_kv, int head_dim, int window, int layers,
                                            int ordinal, bool allow_scaled) {
  KvCache kv;
  kv.n_kv = n_kv;
  kv.head_dim = head_dim;
  kv.window = window;
  kv.layers = layers;
  kv.allow_scaled = allow_scaled;
  drafter.states.push_back({"drafter K/V " + std::to_string(ordinal), kv, ObjectKind::kv_exact, true, ordinal});
}

void ModelTreeBuilder::add_feature_tap_input(ModuleNode& drafter, std::string name, int hidden, int after_visits,
                                             bool normed) {
  drafter.inputs.push_back({std::move(name), HiddenVector{hidden, FLYX_DT_F32}, ObjectKind::feature_tap, false,
                            encode_feature_tap(after_visits, normed)});
}

const ModuleNode* find_child(const ModuleNode& node, ModuleKind kind) {
  for (const auto& c : node.children) {
    if (c.kind == kind) return &c;
  }
  return nullptr;
}

const ModuleNode* layer_mixer(const ModuleNode& layer) {
  const ModuleNode* m = find_child(layer, ModuleKind::attention);
  return m ? m : find_child(layer, ModuleKind::gdn);
}

const ModuleNode* layer_ffn(const ModuleNode& layer) {
  const ModuleNode* f = find_child(layer, ModuleKind::moe);
  return f ? f : find_child(layer, ModuleKind::mlp);
}

uint64_t sum_node_weight_bytes(const ModuleNode& node) {
  uint64_t total = 0;
  for (const auto& w : node.weights) total += w.bytes;
  return total;
}

std::vector<WorkspaceOp> drafter_context_workspace_ops(const ModuleNode& tree, const ModuleNode& drafter, int rows,
                                                       int gemm_k, bool q8_gemm) {
  const auto& dd = drafter.dims;
  const uint64_t H = u(tree.dims.hidden);
  const uint64_t eff_cx = std::max(u(dd.hidden), u(tree.dims.gdn_nk));
  const uint64_t eff_ckv = std::max(2 * u(dd.n_kv) * u(dd.head_dim), u(tree.dims.gdn_nv));
  const uint64_t cx_b = sizing::align256(u(rows) * eff_cx * sizeof(float));
  const uint64_t ckv_b = sizing::align256(u(rows) * eff_ckv * sizeof(float));
  const uint64_t hp_b = sizing::align256(u(rows) * H * sizeof(float));
  const uint64_t stage_b =
      dd.lora_rank > 0
          ? sizing::align256(std::min<uint64_t>(u(rows), 256) * u(dd.lora_rank) * H * sizeof(float))
          : 0;
  const uint64_t ctx_bufs = cx_b + ckv_b + hp_b + stage_b;
  const uint64_t ctx_scratch = op_sizing::gemm_scratch_bytes(rows, gemm_k, q8_gemm);
  const uint64_t ws_b = ctx_bufs + ctx_scratch;
  return {{"context", ws_b, {{"context", ctx_bufs}, {"GEMM staging", ctx_scratch}}}};
}

UnfoldedTree unfold_model_tree(const ModuleNode& tree) {
  UnfoldedTree out;

  auto record_layer_visit = [&](const ModuleNode& layer, int pass, bool in_loop, bool is_prelude_entry,
                                bool is_next_entry) {
    const ModuleNode* attn = layer_mixer(layer);
    const ModuleNode* ffn = layer_ffn(layer);
    if (!attn && !ffn) return;

    UnfoldedVisit uv;
    uv.visit = int(out.visits.size());
    uv.physical_layer = layer.physical_layer;
    uv.pass = pass;
    uv.is_loop_prelude = is_prelude_entry;
    uv.is_loop_next = is_next_entry;
    uv.layer_node = &layer;
    uv.attn_node = attn;
    uv.ffn_node = ffn;
    uv.active_loop_rank = (in_loop && pass > 0) ? layer.dims.loop_rank : 0;

    if (attn) {
      for (const auto& st : attn->states) {
        if (st.object_kind == ObjectKind::kv_exact && std::holds_alternative<KvCache>(st.data)) {
          uv.has_kv = true;
          uv.kv_cache = out.kv_caches++;
          uv.kv_spec = std::get<KvCache>(st.data);
        } else if (st.object_kind == ObjectKind::kv_draft && std::holds_alternative<KvCache>(st.data)) {
          uv.has_kv_draft = true;
          uv.kv_draft_spec = std::get<KvCache>(st.data);
        } else if (st.object_kind == ObjectKind::recurrent_state && std::holds_alternative<RecurrentState>(st.data)) {
          uv.has_recurrent = true;
          uv.recurrent_spec = std::get<RecurrentState>(st.data);
        }
      }
      // A cache another layer's attention holds (add_kv_source): the last visit of that layer before this one.
      for (const auto& in : attn->inputs) {
        if (in.object_kind != ObjectKind::kv_exact || !std::holds_alternative<KvCache>(in.data)) continue;
        if (uv.has_kv)
          throw std::invalid_argument("model tree: " + attn->name + " holds a K/V cache and reads another layer's");
        for (auto it = out.visits.rbegin(); it != out.visits.rend() && uv.kv_source_visit < 0; ++it)
          if (it->physical_layer == in.part && it->has_kv) uv.kv_source_visit = it->visit;
        if (uv.kv_source_visit < 0)
          throw std::invalid_argument("model tree: " + attn->name + " reads the K/V of layer " +
                                      std::to_string(in.part) + ", which no visit before it holds");
      }
    }

    if (out.phys_layer_nodes.find(layer.physical_layer) == out.phys_layer_nodes.end()) {
      out.phys_layer_nodes[layer.physical_layer] = &layer;
    }
    if (is_prelude_entry && out.core_start_visit < 0) out.core_start_visit = uv.visit;
    out.visits.push_back(std::move(uv));
  };

  for (const ModuleNode& child : tree.children) {
    if (child.kind == ModuleKind::embed) {
      out.embed_node = &child;
    } else if (child.kind == ModuleKind::head) {
      out.head_node = &child;
    } else if (child.kind == ModuleKind::drafter) {
      out.drafter_node = &child;
    } else if (child.kind == ModuleKind::sequence || child.kind == ModuleKind::region) {
      for (const ModuleNode& layer : child.children) {
        if (layer.kind == ModuleKind::layer) record_layer_visit(layer, 0, false, false, false);
      }
    } else if (child.kind == ModuleKind::loop) {
      const int iters = std::max(child.iterations, 1);
      for (int pass = 0; pass < iters; ++pass) {
        bool first_in_pass = true;
        for (const ModuleNode& layer : child.children) {
          if (layer.kind != ModuleKind::layer) continue;
          record_layer_visit(layer, pass, true, pass == 0 && first_in_pass, pass > 0 && first_in_pass);
          first_in_pass = false;
        }
      }
    } else if (child.kind == ModuleKind::layer) {
      record_layer_visit(child, 0, false, false, false);
    }
  }
  return out;
}

}  // namespace flyx::models::common
