// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/common/model_tree_builder.h"

#include <algorithm>
#include <limits>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "core/interfaces/drafter_kv.h"
#include "core/interfaces/op_sizing.h"

namespace flyx::models::common {
namespace {

using interfaces::Access;
using interfaces::EmbedRead;
using interfaces::GeneratedManifest;
using interfaces::HiddenVector;
using interfaces::KvCache;
using interfaces::ManifestGenOptions;
using interfaces::ManifestOrder;
using interfaces::ManifestPhase;
using interfaces::ManifestRequest;
using interfaces::ModuleKind;
using interfaces::ModuleNode;
using interfaces::ObjectKind;
using interfaces::ObjectOwner;
using interfaces::OwnerKind;
using interfaces::Probabilities;
using interfaces::RecurrentState;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::ResourceStep;
using interfaces::StepContext;
using interfaces::StepKind;
using interfaces::StepUse;
using interfaces::TokenIds;
using interfaces::ValidSpan;
using interfaces::WeightBlock;
using interfaces::WorkspaceOp;
namespace op_sizing = interfaces::op_sizing;

using sizing::u;

EmbedRead wider_embed_read(EmbedRead a, EmbedRead b) { return uint8_t(a) >= uint8_t(b) ? a : b; }

std::vector<int> slice_rows(int rows, int sub) {
  std::vector<int> out;
  if (sub <= 0 || rows <= sub) return {rows};
  for (int at = 0; at < rows; at += sub) out.push_back(std::min(sub, rows - at));
  return out;
}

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

GeneratedManifest generate_tree_manifest(const ModuleNode& tree, const ManifestRequest& req,
                                         const ManifestGenOptions& opts, const ManifestHooks* hooks) {
  GeneratedManifest gen;
  ResourceManifest& m = gen.manifest;

  const int H = tree.dims.hidden;
  const bool prefill = req.phase == ManifestPhase::prefill;
  const bool lbl = prefill && req.order == ManifestOrder::layer_by_layer;
  const int expert_group = opts.target_weights_only ? 1 :
      std::max(opts.expert_group_size > 0 ? opts.expert_group_size : req.expert_group, 1);
  const std::string recurrent_label = (hooks && !hooks->recurrent_state_label.empty()) ? hooks->recurrent_state_label : "State";

  // ---- 1. Unfold the tree in execution order
  const UnfoldedTree unfolded = unfold_model_tree(tree);
  const auto& visits = unfolded.visits;
  const int V = int(visits.size());
  // A bound request's K/V geometry sizes every cache below (KvCache): one that cannot is refused before any object is
  // stated.  Which home each one has is the backend's (and a model's own manifest's), never inferred here from a layer.
  //
  // An explicit FLYX_PAGED_KV_OFF geometry (PagedKvMode::off, frozen by its successful dry quote in
  // core/exec/seq_geometry.h) states no visit K/V, draft or recurrent objects below: the quote already priced them
  // in the session's own memory, so publishing them under the slots' keys would charge them twice.  Under any other
  // geometry the same holds for a cache in tiers (KvHome::tiered) and its low-bit copy, which never take the slots; an
  // arena home alone says nothing (the session's caches may still move to the slots).  A caller that wraps this builder
  // and filters by home itself afterwards (Qwen4) keeps its own filtering.
  const bool paged_off = req.kv_geometry && req.kv_geometry->paged_kv_off();
  {
    std::string why = interfaces::kv_geometry_refusal(req, size_t(unfolded.kv_caches));
    if (!why.empty()) {
      m.refusal = std::move(why);
      return gen;
    }
    if (paged_off) {
      why = interfaces::paged_kv_off_refusal(*req.kv_geometry);
      if (!why.empty()) {
        m.refusal = std::move(why);
        return gen;
      }
      // Indexed sparse attention reads a kv_draft plane, and under OFF there is none to publish: the backend builds
      // no paged draft object for a session that never takes the slots, and an arena cache carries no independent
      // copy (a tiered cache's copy lives in the session's own pools, which no manifest object here prices either).
      // Refuse rather than let the planner proceed as if the indexed read ran; it must not select kv_indexed for an
      // OFF session.  (Qwen4 refuses kv_indexed itself, before calling here, and never reaches this.)
      bool indexed_visit = false;
      for (const UnfoldedVisit& uv : visits)
        indexed_visit = indexed_visit || (uv.has_kv && uv.kv_spec.is_global() && uv.has_kv_draft &&
                                          kv_storage::copy_takes(uv.kv_spec.head_dim, uv.kv_spec.format(req)));
      if (!prefill && req.kv_indexed && indexed_visit) {
        m.refusal =
            "bound K/V geometry: indexed attention under FLYX_PAGED_KV_OFF has no draft plane to read (no paged "
            "kv_draft object is built for a session that never takes the slots); the planner must not select "
            "kv_indexed for an OFF session";
        return gen;
      }
    }
  }
  m.visits = V;

  auto add_obj = [&](const std::string& name, ObjectKind kind, ObjectOwner owner, uint64_t bytes, int slices,
                     bool persistent, int part, int expert_first = -1, int expert_count = 0) -> int {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = owner;
    o.scope = interfaces::default_object_scope(kind);
    if (o.scope == interfaces::ObjectScope::session) o.session_id = req.session_id;
    o.bytes = bytes;
    o.slices = std::max(slices, 1);
    o.persistent = persistent;
    o.part = part;
    if (kind == ObjectKind::expert_group && expert_first >= 0 && expert_count > 0) {
      o.expert_first = uint32_t(expert_first);
      o.expert_count = uint32_t(expert_count);
    }
    return m.add_object(std::move(o));
  };

  // ---- 2. Model-owned, mover-owned, and region-owned objects
  int embed_w = -1;
  WeightBlock embed_weight_meta{};
  if (unfolded.embed_node && !unfolded.embed_node->weights.empty()) {
    embed_weight_meta = unfolded.embed_node->weights[0];
    embed_w = add_obj("embed", ObjectKind::embed_weights, {OwnerKind::model, 0}, embed_weight_meta.bytes, 1, false, 0);
  }

  int head_w = -1;
  uint64_t head_weight_bytes = 0;
  EmbedRead head_embed_read = EmbedRead::none;  // a tied head's step reads the embed object too
  if (unfolded.head_node && !unfolded.head_node->weights.empty()) {
    head_weight_bytes = unfolded.head_node->weights[0].bytes;
    head_embed_read = unfolded.head_node->weights[0].embed_read;
    head_w = add_obj("head", ObjectKind::head_weights, {OwnerKind::model, 0}, head_weight_bytes, 1, false, 0);
  }

  // One drafter_weights object per weight block of the drafter node (part = its index there): a drafter's shared
  // weights and each of its layers are placed, streamed and budgeted on their own, like a target layer's.
  std::vector<int> drafter_w;
  bool any_drafter_context_part = false;
  bool drafter_context_reads_target_head = false;
  // A drafter that picks its drafts through the target's untied head: its round reads what a pick reads of the head,
  // once a draft step where a part of it is read a step at a time (WeightBlock::draft_reads_target_head).
  bool drafter_round_reads_target_head = false, drafter_steps_read_target_head = false;
  // What a pick of `rows` drafted rows reads of a head of `bytes` and `vocab` rows: where the backend scans a 1-bit
  // copy of it (held in a drafter part's bound bytes), the rows it scores exactly for each; else the whole head.
  const auto pick_read = [&](uint64_t bytes, int vocab, int rows) -> uint64_t {
    if (opts.draft_pick_rows <= 0 || vocab <= 0) return bytes;
    const double share = double(opts.draft_pick_rows) * double(std::max(rows, 1)) / double(vocab);
    return share >= 1.0 ? bytes : std::max<uint64_t>(1, uint64_t(std::ceil(double(bytes) * share)));
  };
  // The head's rows: its vocabulary (make_head), or where it names none (a head block's vocab_out 0: all of them) the
  // embedding table's.
  const int head_rows = unfolded.head_node && unfolded.head_node->dims.inter > 0 ? unfolded.head_node->dims.inter
                        : unfolded.embed_node                                    ? unfolded.embed_node->dims.inter
                                                                                 : 0;
  // The target's embedding table a drafter reads (its token gather, a tied target head's pick): the widest of its
  // parts', one use a step of the one embed object.  The context step's only from parts it reads.
  EmbedRead drafter_round_embed_read = EmbedRead::none, drafter_context_embed_read = EmbedRead::none;
  // A drafter cache's K and V plane objects, each its layers stacked: layer l's data slots from l x slots x row, and
  // when scaled (scale_row > 0) layer l's scales from layers x slots x row + l x slots x scale_row.
  struct DrafterKv {
    int k = -1, v = -1;
    int layers = 1;
    uint64_t slots = 0, row = 0, scale_row = 0;  // a layer's slots, and a slot's data and scale bytes in one plane
    uint64_t layer_base(int l) const { return uint64_t(l) * slots * row; }
    uint64_t scale_base(int l) const { return uint64_t(layers) * slots * row + uint64_t(l) * slots * scale_row; }
  };
  std::vector<DrafterKv> drafter_kv;
  int drafter_lead_rows = 0;  // rows past a round's own its block writes (drafter_kv_lead_rows)
  int64_t tap_ring_rows = 0;
  std::vector<FeatureTap> taps_spec;
  if (unfolded.drafter_node) {
    for (const auto& inp : unfolded.drafter_node->inputs) {
      if (inp.object_kind == ObjectKind::feature_tap) taps_spec.push_back(decode_feature_tap(inp.part));
    }
  }
  if (!opts.target_weights_only && req.speculation && unfolded.drafter_node && !unfolded.drafter_node->weights.empty()) {
    for (size_t k = 0; k < unfolded.drafter_node->weights.size(); ++k) {
      const WeightBlock& w = unfolded.drafter_node->weights[k];
      if (w.kind != ObjectKind::drafter_weights || w.part != int(k))
        throw std::invalid_argument("manifest: the drafter's weight block " + std::to_string(k) + " ('" + w.name +
                                    "') is not drafter_weights part " + std::to_string(k));
      drafter_w.push_back(add_obj(w.name.empty() ? "drafter weights" : w.name, ObjectKind::drafter_weights,
                                  {OwnerKind::model, 0}, w.bytes, 1, false, int(k)));
      m.objects[size_t(drafter_w.back())].read_by_context = w.read_by_context;
      m.objects[size_t(drafter_w.back())].context_may_wait = w.context_may_wait;
      // A step's pick through a head of the drafter's own reads what the backend's pick does of it.
      m.objects[size_t(drafter_w.back())].draft_step_bytes =
          w.draft_step_bytes > 0 && w.draft_head_bytes > 0 && w.draft_head_bytes <= w.draft_step_bytes
              ? w.draft_step_bytes - w.draft_head_bytes + pick_read(w.draft_head_bytes, w.draft_head_rows, 1)
              : w.draft_step_bytes;
      any_drafter_context_part = any_drafter_context_part || w.read_by_context;
      drafter_context_reads_target_head = drafter_context_reads_target_head || w.context_reads_target_head;
      drafter_round_reads_target_head = drafter_round_reads_target_head || w.draft_reads_target_head;
      drafter_steps_read_target_head =
          drafter_steps_read_target_head || (w.draft_reads_target_head && w.draft_step_bytes > 0);
      drafter_round_embed_read = wider_embed_read(drafter_round_embed_read, w.embed_read);
      if (w.read_by_context)
        drafter_context_embed_read = wider_embed_read(drafter_context_embed_read, w.context_embed_read);
    }
    if (drafter_steps_read_target_head && head_w >= 0)
      m.objects[size_t(head_w)].draft_step_bytes = pick_read(m.objects[size_t(head_w)].bytes, head_rows, 1);
    // A sliding block drafter computes each context row from that row's taps alone. The
    // session tells us which rows can survive this pass. A window does not imply a ring.
    const auto* g = unfolded.drafter_node->dims.sliding_window > 0 ? interfaces::bound_kv_geometry(req) : nullptr;
    // Each drafter cache (its state's part its drafter ordinal) is two objects of one shape, its K and V planes: the
    // drafter's own where the session binds the cache to the paged slots (the geometry's draft_home), so the slots
    // commit the rows in use; the model's where the session keeps it in its own memory, which no plan places
    // (held_by_session).
    const interfaces::SessionKvGeometry* bound = interfaces::bound_kv_geometry(req);
    drafter_lead_rows = interfaces::drafter_kv_lead_rows(bound ? bound->wide_rows : std::max(req.round_rows, 1));
    for (const auto& st : unfolded.drafter_node->states) {
      if (!std::holds_alternative<KvCache>(st.data)) continue;
      const KvCache& dkv = std::get<KvCache>(st.data);
      const int ordinal = st.part;
      DrafterKv c;
      c.layers = dkv.layers;
      c.slots = g ? uint64_t(g->draft_ring_slots ? g->draft_ring_slots : g->kv_cap)
                  : uint64_t(std::max<int64_t>(dkv.total_slots(req), 0));
      const auto [prow, srow] = kv_plane_rows(dkv.n_kv, dkv.head_dim, dkv.format(req));
      c.row = prow;
      c.scale_row = srow;
      const bool paged = bound && size_t(ordinal) < bound->draft_home.size() &&
                         bound->draft_home[size_t(ordinal)] == interfaces::KvHome::paged;
      const ObjectOwner owner = paged ? ObjectOwner{OwnerKind::drafter, ordinal} : ObjectOwner{OwnerKind::model, 0};
      const uint64_t plane_bytes = uint64_t(c.layers) * c.slots * (c.row + c.scale_row);
      c.k = add_obj(st.name + " K", ObjectKind::kv_exact, owner, plane_bytes, 1, true,
                    interfaces::drafter_kv_part(ordinal, 0));
      c.v = add_obj(st.name + " V", ObjectKind::kv_exact, owner, plane_bytes, 1, true,
                    interfaces::drafter_kv_part(ordinal, 1));
      if (prefill && req.pos_begin > 0 && c.slots > 0) {
        // Each layer's rows before the pass (data, then scales when scaled), written back by chunks/rounds before it.
        const uint64_t prior_slots = std::min<uint64_t>(uint64_t(req.pos_begin), c.slots);
        const uint64_t prior = prior_slots * c.row;
        const uint64_t prior_scale = prior_slots * c.scale_row;
        for (const int obj : {c.k, c.v}) {
          for (int l = 0; l < c.layers; ++l)
            m.objects[size_t(obj)].prior_host_valid.push_back({c.layer_base(l), c.layer_base(l) + prior});
          if (prior_scale > 0)
            for (int l = 0; l < c.layers; ++l)
              m.objects[size_t(obj)].prior_host_valid.push_back({c.scale_base(l), c.scale_base(l) + prior_scale});
        }
      }
      drafter_kv.push_back(c);
    }
    if (prefill && g && !drafter_kv.empty()) tap_ring_rows = g->draft_ring_slots;
  }

  int gather = -1, ring = -1;
  if (!opts.target_weights_only && req.gather_rows > 0) {
    uint64_t largest = 0;
    int top_k = 0;
    for (const auto& [p, layer_node] : unfolded.phys_layer_nodes) {
      (void)p;
      const ModuleNode* moe_node = find_child(*layer_node, ModuleKind::moe);
      if (!moe_node) continue;
      uint64_t exp_total = 0;
      int exp_n = 0;
      for (const auto& c : moe_node->children) {
        if (c.kind == ModuleKind::expert && !c.weights.empty()) {
          exp_total += c.weights[0].bytes;
          ++exp_n;
        }
      }
      if (exp_n > 0) largest = std::max(largest, exp_total / u(exp_n));
      top_k = std::max(top_k, moe_node->dims.top_k);
    }
    gather = add_obj("expert gather buffer", ObjectKind::staging, {OwnerKind::mover, 0},
                     u(req.gather_rows) * u(top_k) * largest, 1, false, 0);
  }
  if (!opts.target_weights_only && req.ring_slots > 0) {
    ring = add_obj("layer streaming ring", ObjectKind::staging, {OwnerKind::mover, 0},
                   u(req.ring_slots) * req.ring_slot_bytes, 1, false, 1);
  }
  // No "round graph" object: a decode round's CUDA graph is the driver's memory, outside every planned pool, and the
  // session already pays for it once (flyx_seq_size.unpaged_device's graph room, which the device budget takes off
  // before the walk).  An object here was priced a second time in the walk (a whole granule of held peak) and mapped
  // a pool slot nothing reads.  ObjectKind::graph stays for hand-written manifests (resource_walk, hand plans).

  // ---- 3. Per physical layer weights (shared across loop iterations)
  std::map<int, int> dense_combined_obj;
  // A group's effective bytes are already in the manifest. Borrow the layer's immutable
  // routing parameters instead of copying each weight block and its name into every pass.
  struct ExpertUse {
    int id;
    const WeightBlock* block;
  };
  std::map<int, std::vector<ExpertUse>> experts;
  size_t estimate = m.objects.size() + unfolded.phys_layer_nodes.size() * 2 + visits.size() * 4;
  for (const auto& [p, layer] : unfolded.phys_layer_nodes) {
    if (const auto* moe = find_child(*layer, ModuleKind::moe))
      estimate += (moe->children.size() + expert_group - 1) / expert_group;
  }
  if (!drafter_w.empty()) {
    for (const ModuleNode& c : unfolded.drafter_node->children)
      if (c.kind == ModuleKind::moe) estimate += (c.children.size() + expert_group - 1) / expert_group;
  }
  m.objects.reserve(estimate);

  // Group a layer's ModuleKind::expert leaves (the children of its ModuleKind::moe node) by `expert_group`.
  const auto add_layer_experts = [&](int p, const ModuleNode* ffn_node) {
    std::vector<const ModuleNode*> exp_leaves;
    if (ffn_node && ffn_node->kind == ModuleKind::moe) {
      exp_leaves.reserve(ffn_node->children.size());
      for (const auto& c : ffn_node->children) {
        if (c.kind == ModuleKind::expert && !c.weights.empty()) exp_leaves.push_back(&c);
      }
    }
    const int E = int(exp_leaves.size());
    auto& layer_experts = experts[p];
    layer_experts.reserve((exp_leaves.size() + expert_group - 1) / expert_group);
    const std::string prefix = "L" + std::to_string(p) + (expert_group == 1 ? " expert " : " experts ");
    for (int first = 0, part = 0; first < E; first += expert_group, ++part) {
      const int n = std::min(expert_group, E - first);
      const int first_expert =
          exp_leaves[size_t(first)]->expert_index >= 0 ? exp_leaves[size_t(first)]->expert_index : first;
      uint64_t gbytes = 0;
      double gprior = 0.0;
      for (int i = 0; i < n; ++i) {
        gbytes += exp_leaves[size_t(first + i)]->weights[0].bytes;
        gprior += exp_leaves[size_t(first + i)]->weights[0].prior_heat;
      }

      std::string ename = prefix + std::to_string(first_expert);
      if (expert_group != 1) ename += "-" + std::to_string(first_expert + n - 1);

      const int eid =
          add_obj(ename, ObjectKind::expert_group, {OwnerKind::layer, p}, gbytes, 1, false, part, first_expert, n);
      m.objects[size_t(eid)].prior_heat = gprior;
      layer_experts.push_back({eid, &exp_leaves[size_t(first)]->weights[0]});
    }
  };
  for (const auto& [p, layer_node] : unfolded.phys_layer_nodes) {
    const ModuleNode* attn_node = layer_mixer(*layer_node);
    const ModuleNode* ffn_node = layer_ffn(*layer_node);

    const uint64_t attn_dense_bytes = attn_node ? sum_node_weight_bytes(*attn_node) : 0;
    const uint64_t ffn_dense_bytes = ffn_node ? sum_node_weight_bytes(*ffn_node) : 0;

    dense_combined_obj[p] = add_obj("L" + std::to_string(p) + " dense", ObjectKind::dense_weights,
                                    {OwnerKind::layer, p}, attn_dense_bytes + ffn_dense_bytes, 1, false, 0);
    add_layer_experts(p, ffn_node);
  }
  // A drafter's routed experts (an MTP's MoE: drafters::mtp_routed_experts) are an expert layer of their own past the
  // target's, grouped as a target layer's and held wherever the drafter's weights are (a prompt's manifest too, unread,
  // so that the load reserves and places them); the drafter's round alone reads them.
  std::vector<int> drafter_expert_layers;
  if (!drafter_w.empty()) {
    for (const ModuleNode& c : unfolded.drafter_node->children) {
      if (c.kind != ModuleKind::moe || c.physical_layer < 0 || experts.count(c.physical_layer)) continue;
      add_layer_experts(c.physical_layer, &c);
      drafter_expert_layers.push_back(c.physical_layer);
    }
  }

  if (opts.target_weights_only) {
    gen.target_visits.reserve(visits.size());
    for (const auto& v : visits) {
      auto& shape = gen.target_visits.emplace_back();
      shape.physical_layer = v.physical_layer;
      if (v.ffn_node && v.ffn_node->kind == ModuleKind::moe) {
        shape.experts = v.ffn_node->dims.n_experts;
        shape.top_k = v.ffn_node->dims.top_k;
      }
      if (v.has_kv) {
        shape.kv_row_bytes = v.kv_spec.row_bytes(req);
        shape.window = v.kv_spec.window;
        const auto& d = v.attn_node->dims;
        const int64_t budget = int64_t(d.qsa_keep) * d.qsa_group;
        if (budget < 0 || budget > std::numeric_limits<int>::max() || !shape.kv_row_bytes) {
          m.refusal = "invalid target cache dimensions";
          return gen;
        }
        shape.index_budget = int(budget);
      }
    }
    return gen;
  }

  // ---- 4. Per-visit persistent state objects (KV, optional 2-bit KV draft, recurrent state), but those the session
  // keeps in its own memory (see above); the model-owned drafter K/V of section 2 and every other object stand.
  const auto kv_in_slots = [&](const UnfoldedVisit& uv) {
    const bool tiered = req.kv_geometry && uv.kv_cache >= 0 &&
                        req.kv_geometry->cache_home[size_t(uv.kv_cache)] == interfaces::KvHome::tiered;
    return !paged_off && !tiered;
  };
  std::vector<int> kv_obj(size_t(V), -1), kv_obj_v(size_t(V), -1), kv_draft_obj(size_t(V), -1), sc_obj(size_t(V), -1);
  std::vector<KvCache> kv_draft_specs(static_cast<size_t>(V));
  for (int v = 0; v < V; ++v) {
    const UnfoldedVisit& uv = visits[size_t(v)];
    const std::string at = " visit " + std::to_string(v) + " (L" + std::to_string(uv.physical_layer) + ")";

    if (uv.has_kv && kv_in_slots(uv)) {
      // K and V are separate objects (part 0/1), each [data plane slots][scale plane slots]: the backend's
      // KvRef holds one pointer per plane, so the walk's ranges and the kernels' slot indexing name the same bytes.
      const kv_storage::KvFormat fmt = uv.kv_spec.format(req);
      const auto [prow, srow] = kv_plane_rows(uv.kv_spec.n_kv, uv.kv_spec.head_dim, fmt);
      const int64_t slots = std::max<int64_t>(uv.kv_spec.total_slots(req), 0);
      const uint64_t plane_bytes = uint64_t(slots) * (prow + srow);
      const int slices = 1;
      kv_obj[size_t(v)] = add_obj("K/V" + at + " K", ObjectKind::kv_exact, {OwnerKind::visit, v}, plane_bytes, slices,
                                  true, 0);
      kv_obj_v[size_t(v)] =
          add_obj("K/V" + at + " V", ObjectKind::kv_exact, {OwnerKind::visit, v}, plane_bytes, slices, true, 1);
      if (prefill && req.pos_begin > 0 && slots > 0) {
        // The rows before the pass in each plane: the data plane's, then the scale plane's after every data slot.
        const uint64_t prev_slots = uint64_t(std::min<int64_t>(req.pos_begin, slots));
        std::vector<std::pair<uint64_t, uint64_t>> prior{{0, prev_slots * prow}};
        if (srow > 0) prior.push_back({uint64_t(slots) * prow, uint64_t(slots) * prow + prev_slots * srow});
        m.objects[size_t(kv_obj[size_t(v)])].prior_host_valid = prior;
        m.objects[size_t(kv_obj_v[size_t(v)])].prior_host_valid = std::move(prior);
      }
    }
    if (req.kv_draft && uv.has_kv_draft && kv_storage::copy_takes(uv.kv_spec.head_dim, uv.kv_spec.format(req))) {
      kv_draft_specs[size_t(v)] = uv.kv_draft_spec;
      if (kv_in_slots(uv)) {
        kv_draft_obj[size_t(v)] = add_obj("2-bit draft" + at, ObjectKind::kv_draft, {OwnerKind::visit, v},
                                          uv.kv_draft_spec.capacity_bytes(req), 1, true, 0);
      }
    }
    if (uv.has_recurrent && !paged_off) {
      const uint64_t sc_bytes = uv.recurrent_spec.capacity_bytes(req);
      sc_obj[size_t(v)] =
          add_obj(recurrent_label + at, ObjectKind::recurrent_state, {OwnerKind::visit, v}, sc_bytes, 1, true, 0);
      if (prefill && req.pos_begin > 0) {
        m.objects[size_t(sc_obj[size_t(v)])].prior_host_valid = {{0, sc_bytes}};
      }
    }
  }

  // ---- 5. Producer-consumer activation edges across unfolded visits
  ManifestDataflowEdges edges;
  edges.input_of.resize(size_t(V));
  for (int v = 0; v < V; ++v) edges.input_of[size_t(v)] = v;
  edges.attn_extra_reads.resize(size_t(V));
  if (hooks && hooks->compute_edges) {
    hooks->compute_edges(unfolded, req, &edges);
  }

  // ---- 6. Per chunk: create row-result / feature-tap objects
  const int chunk_rows_all =
      prefill ? (req.pass_rows > 0 ? std::min(req.pass_rows, req.rows) : req.rows) : req.round_rows;
  const int chunks =
      prefill ? std::max(1, (req.rows + std::max(chunk_rows_all, 1) - 1) / std::max(chunk_rows_all, 1)) : 1;

  struct ChunkObjects {
    int chunk_rows = 0;
    std::vector<int> rows;
    std::vector<int> hidden;   // [V + 1]
    std::vector<int> pending;  // [V], -1 unless edges.has_pending_post_conv
    std::vector<int> taps;
    // The chunk's rows the taps hold: [tap_start, chunk_rows), tap_rows of them (every row without a ring to trim to).
    int tap_rows = 0;
    int tap_start = 0;
  };
  std::vector<ChunkObjects> chunk_objs(static_cast<size_t>(chunks));
  const HiddenVector hv_hidden{H, FLYX_DT_F32};

  for (int c = 0; c < chunks; ++c) {
    ChunkObjects& co = chunk_objs[size_t(c)];
    co.chunk_rows = prefill ? std::min(chunk_rows_all, req.rows - c * chunk_rows_all) : req.round_rows;
    co.rows = lbl ? slice_rows(co.chunk_rows, req.sub_rows) : std::vector<int>{co.chunk_rows};
    const int S = int(co.rows.size());
    const std::string cn = chunks > 1 ? " chunk " + std::to_string(c) : "";
    const uint64_t chunk_hv_bytes = hv_hidden.capacity_bytes(req, co.chunk_rows);
    co.tap_rows = op_sizing::ring_context_rows(co.chunk_rows, tap_ring_rows);
    co.tap_start = co.chunk_rows - co.tap_rows;

    co.hidden.assign(size_t(V) + 1, -1);
    co.pending.assign(size_t(V), -1);

    constexpr int part_stride = 2;
    co.hidden[0] =
        add_obj("embedding output" + cn, ObjectKind::row_result, {OwnerKind::model, 0}, chunk_hv_bytes, S, false,
                c * part_stride);

    for (int v = 0; v < V; ++v) {
      co.hidden[size_t(v) + 1] = add_obj("output of visit " + std::to_string(v) + cn, ObjectKind::row_result,
                                         {OwnerKind::visit, v}, chunk_hv_bytes, S, false, c * part_stride);
      if (edges.has_pending_post_conv) {
        co.pending[size_t(v)] = add_obj("pending rows of visit " + std::to_string(v) + cn, ObjectKind::row_result,
                                        {OwnerKind::visit, v}, chunk_hv_bytes, S, false, c * part_stride + 1);
      }
    }

    if (req.speculation && unfolded.drafter_node) {
      for (size_t t = 0; t < taps_spec.size(); ++t) {
        const int owner_visit = std::max(taps_spec[t].after_visits - 1, 0);
        co.taps.push_back(add_obj("feature tap " + std::to_string(t) + cn, ObjectKind::feature_tap,
                                  {OwnerKind::visit, owner_visit}, uint64_t(co.tap_rows) * hv_hidden.row_bytes(), S,
                                  false, c * int(taps_spec.size()) + int(t)));
      }
    }
  }

  // A use of the whole object (a weight read every step, the mover's staging).
  auto add_whole_use = [&](ResourceStep& st, int obj, Access acc = Access::read) {
    st.uses.push_back({obj, 0, m.objects[size_t(obj)].bytes, acc, 0, 0, 0, 0});
  };

  auto add_experts = [&](ResourceStep& st, int layer, const StepContext& ctx) {
    const auto& uses = experts[layer];
    if (uses.empty()) return;
    st.uses.reserve(st.uses.size() + uses.size() + 8);
    WeightBlock last;
    uint64_t read = 0;
    for (const auto& [id, block] : uses) {
      const uint64_t bytes = m.objects[size_t(id)].bytes;
      if (last.bytes != bytes || last.kind != block->kind || last.top_k != block->top_k ||
          last.n_experts != block->n_experts || last.vocab_rows != block->vocab_rows) {
        last = *block;
        last.bytes = bytes;
        read = last.read_in_place_bytes(ctx);
      }
      st.uses.push_back({id, 0, bytes, Access::read, 0, read, 0, 0});
    }
  };

  // A step that reads the embedding table beside its own weights (a tied head, a drafter's gather or pick) names the
  // same embed object as the embedding step: the table is the model's one copy, so no object and no bytes are added.
  // token_rows reads in place the rows of `rows` tokens, as the embedding step; whole_table states every byte read in
  // place (not 0), so a host-read choice for the table counts the whole-table reader.
  auto add_embed_read = [&](ResourceStep& st, EmbedRead how, int rows) {
    if (embed_w < 0 || how == EmbedRead::none) return;
    const uint64_t bytes = embed_weight_meta.bytes;
    uint64_t in_place = bytes;
    if (how == EmbedRead::token_rows) {
      StepContext gather;
      gather.rows = std::max(rows, 1);
      const uint64_t r = embed_weight_meta.read_in_place_bytes(gather);
      if (r > 0) in_place = std::min(r, bytes);
    }
    st.uses.push_back({embed_w, 0, bytes, Access::read, 0, in_place, 0, 0});
  };

  auto compute_attn_ws = [&](const UnfoldedVisit& uv, int rows) -> std::vector<WorkspaceOp> {
    if (hooks && hooks->attn_workspace_ops) return hooks->attn_workspace_ops(uv, rows, prefill, opts);
    if (uv.attn_node && uv.attn_node->scratch_fn) return uv.attn_node->scratch_fn(rows, prefill);
    return {};
  };
  auto compute_ffn_ws = [&](const UnfoldedVisit& uv, int rows) -> std::vector<WorkspaceOp> {
    if (hooks && hooks->ffn_workspace_ops) return hooks->ffn_workspace_ops(uv, rows, prefill, opts);
    if (uv.ffn_node && uv.ffn_node->scratch_fn) return uv.ffn_node->scratch_fn(rows, prefill);
    return {};
  };

  // ---- 7. Emit steps in execution order
  for (int c = 0; c < chunks; ++c) {
    const ChunkObjects& co = chunk_objs[size_t(c)];
    const int S = int(co.rows.size());
    const std::string cn = chunks > 1 ? " chunk " + std::to_string(c) : "";

    auto begin_of = [&](int s) {
      int b = 0;
      for (int i = 0; i < s; ++i) b += co.rows[size_t(i)];
      return b;
    };
    auto make_step_ctx = [&](int s, int v, int pass) {
      StepContext ctx;
      ctx.phase = req.phase;
      ctx.chunk = c;
      ctx.slice = s;
      ctx.rows = co.rows[size_t(s)];
      ctx.slice_row_begin = begin_of(s);
      ctx.pos_end = prefill
                        ? (req.pos_begin + int64_t(c) * chunk_rows_all + ctx.slice_row_begin + ctx.rows)
                        : (req.pos_begin > 0 ? std::min<int64_t>(req.context, req.pos_begin + ctx.rows) : req.context);
      ctx.pos_begin = std::max<int64_t>(ctx.pos_end - ctx.rows, 0);
      ctx.visit = v;
      ctx.pass = pass;
      ctx.is_last_slice = (s + 1 == S);
      return ctx;
    };
    // Every step states the position and phase of the context its spans were cut from (pricing reads them back).
    auto stamp_position = [](ResourceStep& st, const StepContext& ctx) {
      st.pos_begin = ctx.pos_begin;
      st.phase = ctx.phase;
    };
    // A drafter cache in a step that reads its positions [0, end) and writes [begin, end): one use a layer of each
    // plane (plus one scale use a layer when scaled), so the walk and the paged slots hold each layer's rows in use
    // alone.  A ring's slots wrap: it reads at most its slots, and its written rows are the last it reads.
    auto add_drafter_kv_uses = [&](ResourceStep& st, const DrafterKv& c, int64_t begin, int64_t end) {
      const uint64_t seen = std::min<uint64_t>(c.slots, uint64_t(std::max<int64_t>(end, 0)));
      const int64_t rows = end - std::max<int64_t>(begin, 0);
      const uint64_t written = std::min<uint64_t>(seen, uint64_t(std::max<int64_t>(rows, 0)));
      const Access acc = written > 0 ? Access::read_write : Access::read;
      for (const int obj : {c.k, c.v}) {
        for (int l = 0; l < c.layers; ++l)
          st.uses.push_back({obj, 0, seen * c.row, acc, written * c.row, 0, c.layer_base(l),
                             c.layer_base(l) + (seen - written) * c.row});
        if (c.scale_row > 0)
          for (int l = 0; l < c.layers; ++l)
            st.uses.push_back({obj, 0, seen * c.scale_row, acc, written * c.scale_row, 0, c.scale_base(l),
                               c.scale_base(l) + (seen - written) * c.scale_row});
      }
    };
    auto add_hv_use = [&](ResourceStep& st, int obj, const HiddenVector& hv, const StepContext& ctx, Access acc) {
      const auto spans = hv.valid_spans(req, ctx, acc != Access::read);
      for (const ValidSpan& sp : spans) {
        st.uses.push_back({obj, sp.slice, sp.bytes, acc, sp.write_bytes, 0, sp.offset, sp.write_offset});
      }
    };
    // The slice's rows the chunk's taps hold, [lo, hi) of the chunk (empty where the slice ends before tap_start),
    // and where they sit in a tap: (lo - tap_start) rows in.
    struct TapRows {
      int lo = 0, hi = 0;
      bool empty() const { return lo >= hi; }
      int rows() const { return hi - lo; }
    };
    auto tap_rows_of = [&](const StepContext& ctx) {
      return TapRows{std::max(ctx.slice_row_begin, co.tap_start), ctx.slice_row_begin + ctx.rows};
    };
    auto add_tap_use = [&](ResourceStep& st, int obj, const StepContext& ctx, Access acc) {
      const TapRows tr = tap_rows_of(ctx);
      if (tr.empty()) return;
      const uint64_t off = uint64_t(tr.lo - co.tap_start) * hv_hidden.row_bytes();
      const uint64_t bytes = uint64_t(tr.rows()) * hv_hidden.row_bytes();
      const bool write = acc != Access::read;
      st.uses.push_back({obj, ctx.slice, bytes, acc, write ? bytes : 0, 0, off, write ? off : 0});
    };
    auto add_tap_uses = [&](ResourceStep& st, int after_visits, bool normed, const StepContext& ctx) {
      for (size_t t = 0; t < taps_spec.size() && t < co.taps.size(); ++t) {
        if (taps_spec[t].after_visits == after_visits && taps_spec[t].normed == normed) {
          add_tap_use(st, co.taps[t], ctx, Access::write);
        }
      }
    };
    auto add_kv_and_sc_uses = [&](ResourceStep& st, int v, const StepContext& ctx) {
      const UnfoldedVisit& uv = visits[size_t(v)];
      const bool visit_indexed =
          !prefill && req.kv_indexed && uv.has_kv && uv.kv_spec.is_global() && kv_draft_obj[size_t(v)] >= 0;
      const double sparse_ratio =
          visit_indexed ? kv_draft_specs[size_t(v)].sparse_read_ratio(std::max<int64_t>(ctx.pos_end, 1)) : 1.0;
      // The planes of visit `owner`'s cache over the positions this step's rows attend: read and written by the
      // visit that holds them, read alone (what its owner wrote this pass among them) by one whose attention reads
      // another layer's (kv_source_visit).
      auto add_plane_uses = [&](int owner, bool writes) {
        const UnfoldedVisit& ov = visits[size_t(owner)];
        if (!ov.has_kv || kv_obj[size_t(owner)] < 0) return;
        const uint64_t rb = ov.kv_spec.row_bytes(req);
        const auto [prow, srow] = kv_plane_rows(ov.kv_spec.n_kv, ov.kv_spec.head_dim, ov.kv_spec.format(req));
        const uint64_t scale_base = uint64_t(std::max<int64_t>(ov.kv_spec.total_slots(req), 0)) * prow;
        for (const ValidSpan& sp : ov.kv_spec.valid_spans(req, ctx)) {
          if (rb == 0) continue;
          const bool has_write = writes && sp.has_write;
          const int64_t slot_begin = int64_t(sp.offset / rb), len = int64_t(sp.bytes / rb);
          const int64_t w_begin = has_write ? int64_t(sp.write_offset / rb) : slot_begin;
          const int64_t w_len = has_write ? int64_t(sp.write_bytes / rb) : 0;
          for (int object : {kv_obj[size_t(owner)], kv_obj_v[size_t(owner)]}) {
            for (int plane = 0; plane < 2; ++plane) {
              if (plane == 1 && srow == 0) continue;
              const uint64_t row = plane == 0 ? prow : srow;
              const uint64_t base = plane == 0 ? 0 : scale_base;
              const uint64_t use_bytes = uint64_t(len) * row;
              const uint64_t w_bytes = uint64_t(w_len) * row;
              const uint64_t sparse_in_place =
                  visit_indexed ? std::max<uint64_t>(std::max<uint64_t>(row, w_bytes),
                                                     uint64_t(std::ceil(double(use_bytes) * sparse_ratio)))
                                : 0;
              st.uses.push_back({object, 0, use_bytes, has_write ? Access::read_write : Access::read, w_bytes,
                                 sparse_in_place, base + uint64_t(slot_begin) * row, base + uint64_t(w_begin) * row});
            }
          }
        }
      };
      add_plane_uses(v, /*writes=*/true);
      if (uv.kv_source_visit >= 0) add_plane_uses(uv.kv_source_visit, /*writes=*/false);
      if (kv_draft_obj[size_t(v)] >= 0 && (visit_indexed || !kv_draft_specs[size_t(v)].rebuildable_from_kv)) {
        for (const ValidSpan& sp : kv_draft_specs[size_t(v)].valid_spans(req, ctx)) {
          st.uses.push_back({kv_draft_obj[size_t(v)], sp.slice, sp.bytes,
                             sp.has_write ? Access::read_write : Access::read, sp.write_bytes, 0, sp.offset,
                             sp.write_offset});
        }
      }
      if (uv.has_recurrent && sc_obj[size_t(v)] >= 0) {
        for (const ValidSpan& sp : uv.recurrent_spec.valid_spans(req, ctx)) {
          st.uses.push_back({sc_obj[size_t(v)], sp.slice, sp.bytes, Access::read_write, sp.write_bytes, 0, sp.offset,
                             sp.write_offset});
        }
      }
    };

    // (a) Drafter round step (decode + speculation)
    if (!prefill && req.speculation && unfolded.drafter_node && !drafter_w.empty()) {
      const auto& dd = unfolded.drafter_node->dims;
      const int B = dd.top_k;
      const int dh = dd.hidden;
      const int dnh = dd.n_heads;
      const int dnkv = dd.n_kv;
      const int dhd = dd.head_dim;
      const int dinter = dd.inter;
      const int dvocab = dd.shared_inter;
      ResourceStep st;
      st.kind = StepKind::drafter_round;
      st.name = "drafter round";
      st.rows = B;
      const StepContext ctx0 = make_step_ctx(0, -1, 0);
      stamp_position(st, ctx0);
      // The round reads every drafter part; sparse lookup parts (e.g. DFlash2 selector codebooks) state their
      // per-round in-place bytes so the planner prices host_read accurately.
      StepContext draft_ctx = ctx0;
      draft_ctx.rows = std::max({B, req.round_rows, 1});
      for (size_t k = 0; k < drafter_w.size(); ++k) {
        const uint64_t obj_b = m.objects[size_t(drafter_w[k])].bytes;
        const uint64_t in_place = unfolded.drafter_node->weights[k].read_in_place_bytes(draft_ctx);
        st.uses.push_back({drafter_w[k], 0, obj_b, Access::read, 0, in_place, 0, 0});
      }
      // Its routed experts, read in place as a layer step of the round's rows reads its own: an MTP's one-row draft
      // steps touch, between them, about what that many rows routed at once do.
      for (int p : drafter_expert_layers) add_experts(st, p, draft_ctx);
      // The round's rows and the block its drafter writes past them.
      for (const DrafterKv& c : drafter_kv)
        add_drafter_kv_uses(st, c, ctx0.pos_begin, ctx0.pos_end + drafter_lead_rows);
      // Its draft steps attend over K/V the backend keeps in the sequence (an MTP layer's own), each step all of it.
      for (const KvCache& kv : unfolded.drafter_node->draft_step_kv)
        for (const ValidSpan& sp : kv.valid_spans(req, ctx0)) st.draft_step_kv_bytes += sp.bytes;
      // The round gathers its tokens' rows (a block of B, or an MTP chain as wide as the round) from the target's
      // table, or reads it whole through a tied target head.
      add_embed_read(st, drafter_round_embed_read, std::max(B, req.round_rows));
      // ... and picks its drafts through the target's untied head: the rows the pick of each of its first step's rows
      // scores, read in place, or the whole head.
      if (drafter_round_reads_target_head && head_w >= 0) {
        const uint64_t hb = m.objects[size_t(head_w)].bytes;
        st.uses.push_back({head_w, 0, hb, Access::read, 0, pick_read(hb, head_rows, B), 0, 0});
      }
      for (int t : co.taps) add_hv_use(st, t, hv_hidden, ctx0, Access::read);
      const uint64_t proj = std::max<uint64_t>(u(dnh + 2 * dnkv) * u(dhd), 2 * u(dinter));
      const uint64_t ws_b = u(B) * (2 * u(dh) + proj + std::max<uint64_t>(u(dnh) * u(dhd), u(dinter)) +
                                    u(dnh) * u(dhd) + u(dh)) *
                                sizeof(float) +
                            u(B) * u(dvocab) * sizeof(float);
      st.workspace_ops = {{"drafter block", ws_b, {{"drafter block", ws_b}}}};
      m.steps.push_back(std::move(st));
    }

    // (b) Embedding steps
    if (unfolded.embed_node && embed_w >= 0) {
      for (int s = 0; s < S; ++s) {
        const StepContext ctx = make_step_ctx(s, -1, 0);
        ResourceStep st;
        st.kind = StepKind::embed;
        st.name = "embedding" + (S > 1 ? " sub-batch " + std::to_string(s) : std::string()) + cn;
        st.chunk = c;
        st.slice = s;
        st.rows = ctx.rows;
        stamp_position(st, ctx);
        st.uses.push_back({embed_w, 0, embed_weight_meta.bytes, Access::read, 0,
                           embed_weight_meta.read_in_place_bytes(ctx), 0, 0});
        add_hv_use(st, co.hidden[0], hv_hidden, ctx, Access::write);
        add_tap_uses(st, 0, false, ctx);
        if (unfolded.embed_node->scratch_fn) st.workspace_ops = unfolded.embed_node->scratch_fn(ctx.rows, prefill);
        m.steps.push_back(std::move(st));
      }
    }

    // (c) Layer steps: one step per visit per sub-batch
    for (int v = 0; v < V; ++v) {
      for (int s = 0; s < S; ++s) {
        const UnfoldedVisit& uv = visits[size_t(v)];
        const int p = uv.physical_layer;
        const StepContext ctx = make_step_ctx(s, v, uv.pass);
        ResourceStep st;
        st.kind = StepKind::layer;
        st.name = "visit " + std::to_string(v) + " L" + std::to_string(p) +
                  (uv.pass ? " pass " + std::to_string(uv.pass) : "") +
                  (S > 1 ? " sub-batch " + std::to_string(s) : "") + cn;
        st.visit = v;
        st.physical_layer = p;
        st.chunk = c;
        st.slice = s;
        st.rows = ctx.rows;
        stamp_position(st, ctx);

        add_whole_use(st, dense_combined_obj[p]);

        add_experts(st, p, ctx);

        add_kv_and_sc_uses(st, v, ctx);

        add_hv_use(st, co.hidden[size_t(edges.input_of[size_t(v)])], hv_hidden, ctx, Access::read);
        if (edges.has_pending_post_conv && v > 0 && !uv.is_loop_prelude && !uv.is_loop_next &&
            co.pending[size_t(v) - 1] >= 0) {
          add_hv_use(st, co.pending[size_t(v) - 1], hv_hidden, ctx, Access::read);
        }
        for (int h : edges.attn_extra_reads[size_t(v)]) add_hv_use(st, co.hidden[size_t(h)], hv_hidden, ctx, Access::read);
        add_hv_use(st, co.hidden[size_t(v) + 1], hv_hidden, ctx, Access::write);
        if (edges.has_pending_post_conv && co.pending[size_t(v)] >= 0) {
          add_hv_use(st, co.pending[size_t(v)], hv_hidden, ctx, Access::write);
        }
        add_tap_uses(st, v + 1, false, ctx);

        if (gather >= 0) add_whole_use(st, gather, Access::read_write);
        if (ring >= 0) add_whole_use(st, ring, Access::read_write);

        st.workspace_ops = compute_attn_ws(uv, ctx.rows);
        for (auto& op : compute_ffn_ws(uv, ctx.rows)) st.workspace_ops.push_back(std::move(op));
        if (hooks && hooks->mode_a_carry_bytes) {
          st.workspace_carry_bytes = hooks->mode_a_carry_bytes(uv, ctx.rows, prefill);
        } else if (uv.layer_node && uv.layer_node->carry_fn) {
          st.workspace_carry_bytes = uv.layer_node->carry_fn(ctx.rows, prefill);
        }
        m.steps.push_back(std::move(st));
      }
    }

    auto emit_head_steps = [&]() {
      if (!unfolded.head_node) return;
      bool has_post_norm_tap = false;
      for (const auto& t : taps_spec) {
        if (t.after_visits == V && t.normed) has_post_norm_tap = true;
      }
      const bool head_all_slices = !edges.head_extra_reads.empty() || edges.has_pending_post_conv || has_post_norm_tap;
      const int head_s0 = (prefill && S > 1 && !head_all_slices) ? (S - 1) : 0;
      for (int s = head_s0; s < S; ++s) {
        const StepContext ctx = make_step_ctx(s, -1, 0);
        ResourceStep st;
        st.kind = StepKind::head;
        st.name = "head" + (S > 1 ? " sub-batch " + std::to_string(s) : std::string()) + cn;
        st.chunk = c;
        st.slice = s;
        st.rows = ctx.rows;
        stamp_position(st, ctx);
        for (int h : edges.head_extra_reads) add_hv_use(st, co.hidden[size_t(h)], hv_hidden, ctx, Access::read);
        add_hv_use(st, co.hidden[size_t(V)], hv_hidden, ctx, Access::read);
        if (edges.has_pending_post_conv && V > 0 && co.pending[size_t(V) - 1] >= 0) {
          add_hv_use(st, co.pending[size_t(V) - 1], hv_hidden, ctx, Access::read);
        }
        add_tap_uses(st, V, true, ctx);
        if ((ctx.is_last_slice || has_post_norm_tap) && head_w >= 0) add_whole_use(st, head_w);
        if (ctx.is_last_slice) add_embed_read(st, head_embed_read, ctx.rows);
        std::vector<WorkspaceOp> ops;
        if (unfolded.head_node->scratch_fn) ops = unfolded.head_node->scratch_fn(ctx.rows, prefill);
        if (!ctx.is_last_slice && ops.size() > 1) {
          ops[1].bytes = 0;
          ops[1].items.clear();
        }
        if (hooks && hooks->adjust_head_workspace_ops) {
          hooks->adjust_head_workspace_ops(ctx.rows, prefill, ctx.is_last_slice, ops);
        }
        st.workspace_ops = std::move(ops);
        m.steps.push_back(std::move(st));
      }
    };

    auto emit_drafter_context_steps = [&]() {
      if (!(prefill && req.speculation && unfolded.drafter_node && !drafter_w.empty())) return;
      if (!any_drafter_context_part && !drafter_context_reads_target_head && drafter_kv.empty() && co.taps.empty())
        return;
      for (int s = 0; s < S; ++s) {
        StepContext ctx = make_step_ctx(s, -1, 0);
        // A slice before the rows the taps hold runs no context (the ring keeps none of its rows); one across their
        // start runs it on the held rows alone, from the first of them.
        const TapRows tr = tap_rows_of(ctx);
        if (tr.empty()) continue;
        ctx.pos_begin += tr.lo - ctx.slice_row_begin;
        ctx.rows = tr.rows();
        ResourceStep st;
        st.kind = StepKind::drafter_context;
        st.name = "drafter context" + (S > 1 ? " sub-batch " + std::to_string(s) : std::string()) + cn;
        st.chunk = c;
        st.slice = s;
        st.rows = ctx.rows;
        stamp_position(st, ctx);
        for (const int w : drafter_w)  // only the parts the context step reads
          if (m.objects[size_t(w)].read_by_context) add_whole_use(st, w);
        if (drafter_context_reads_target_head && head_w >= 0) add_whole_use(st, head_w);
        add_embed_read(st, drafter_context_embed_read, ctx.rows);  // an MTP context gathers its rows' tokens
        for (const DrafterKv& c : drafter_kv) add_drafter_kv_uses(st, c, ctx.pos_begin, ctx.pos_end);
        for (int t : co.taps) add_tap_use(st, t, make_step_ctx(s, -1, 0), Access::read);
        if (hooks && hooks->drafter_context_workspace_ops) {
          st.workspace_ops = hooks->drafter_context_workspace_ops(tree, *unfolded.drafter_node, ctx.rows);
        } else if (unfolded.drafter_node->scratch_fn) {
          st.workspace_ops = unfolded.drafter_node->scratch_fn(ctx.rows, prefill);
        } else {
          st.workspace_ops = drafter_context_workspace_ops(tree, *unfolded.drafter_node, ctx.rows,
                                                           std::max(unfolded.drafter_node->dims.hidden, H),
                                                           tree.dims.hc);
        }
        m.steps.push_back(std::move(st));
      }
    };

    // (d) & (e) Head and drafter context steps in program order.
    if (opts.drafter_context_before_head) {
      emit_drafter_context_steps();
      emit_head_steps();
    } else {
      emit_head_steps();
      emit_drafter_context_steps();
    }
  }

  return gen;
}

}  // namespace flyx::models::common
