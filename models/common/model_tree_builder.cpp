// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/common/model_tree_builder.h"

#include <algorithm>
#include <limits>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "core/interfaces/op_sizing.h"

namespace flyx::models::common {
namespace {

using interfaces::Access;
using interfaces::ComputeDevice;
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
using interfaces::ObjectLocation;
using interfaces::ObjectOwner;
using interfaces::ObjectProvenance;
using interfaces::OwnerKind;
using interfaces::Probabilities;
using interfaces::RecurrentState;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::ResourceStep;
using interfaces::StepComputeSplit;
using interfaces::StepContext;
using interfaces::StepGranularity;
using interfaces::StepKind;
using interfaces::StepUse;
using interfaces::TokenIds;
using interfaces::TreePlacementSpec;
using interfaces::ValidSpan;
using interfaces::WeightBlock;
using interfaces::WorkspaceOp;
namespace op_sizing = interfaces::op_sizing;

uint64_t u(int64_t v) { return v > 0 ? uint64_t(v) : 0; }

EmbedRead wider_embed_read(EmbedRead a, EmbedRead b) { return uint8_t(a) >= uint8_t(b) ? a : b; }

std::vector<int> slice_rows(int rows, int sub) {
  std::vector<int> out;
  if (sub <= 0 || rows <= sub) return {rows};
  for (int at = 0; at < rows; at += sub) out.push_back(std::min(sub, rows - at));
  return out;
}

struct EncodedTap {
  int after_visits = 0;
  bool normed = false;
};

}  // namespace

ModuleNode ModelTreeBuilder::make_node(std::string name, ModuleKind kind, int physical_layer, int expert_index) {
  ModuleNode n;
  n.id = next_id_++;
  n.name = std::move(name);
  n.kind = kind;
  n.physical_layer = physical_layer;
  n.expert_index = expert_index;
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

void ModelTreeBuilder::add_recurrent_state(ModuleNode& attn, std::string name, const RecurrentState& state) {
  attn.states.push_back({std::move(name), state, ObjectKind::recurrent_state, true, 0});
}

const ModuleNode* find_child(const ModuleNode& node, ModuleKind kind) {
  for (const auto& c : node.children) {
    if (c.kind == kind) return &c;
  }
  return nullptr;
}

uint64_t sum_node_weight_bytes(const ModuleNode& node) {
  uint64_t total = 0;
  for (const auto& w : node.weights) total += w.bytes;
  return total;
}

UnfoldedTree unfold_model_tree(const ModuleNode& tree) {
  UnfoldedTree out;

  auto record_layer_visit = [&](const ModuleNode& layer, const std::vector<int>& anc, int pass, bool in_loop,
                                bool is_prelude_entry, bool is_next_entry) {
    const ModuleNode* attn = find_child(layer, ModuleKind::attention);
    if (!attn) attn = find_child(layer, ModuleKind::gdn);
    const ModuleNode* ffn = find_child(layer, ModuleKind::moe);
    if (!ffn) ffn = find_child(layer, ModuleKind::mlp);
    if (!attn && !ffn) return;

    UnfoldedVisit uv;
    uv.visit = int(out.visits.size());
    uv.physical_layer = layer.physical_layer;
    uv.pass = pass;
    uv.is_loop_body = in_loop;
    uv.is_loop_prelude = is_prelude_entry;
    uv.is_loop_next = is_next_entry;
    uv.layer_node = &layer;
    uv.attn_node = attn;
    uv.ffn_node = ffn;
    uv.layer_ancestors = anc;
    uv.layer_ancestors.push_back(layer.id);
    uv.attn_ancestors = uv.layer_ancestors;
    if (attn) uv.attn_ancestors.push_back(attn->id);
    uv.ffn_ancestors = uv.layer_ancestors;
    if (ffn) uv.ffn_ancestors.push_back(ffn->id);
    uv.active_loop_rank = (in_loop && pass > 0) ? layer.dims.loop_rank : 0;

    if (attn) {
      for (const auto& st : attn->states) {
        if (st.object_kind == ObjectKind::kv_exact && std::holds_alternative<KvCache>(st.data)) {
          uv.has_kv = true;
          uv.kv_spec = std::get<KvCache>(st.data);
        } else if (st.object_kind == ObjectKind::kv_draft && std::holds_alternative<KvCache>(st.data)) {
          uv.has_kv_draft = true;
          uv.kv_draft_spec = std::get<KvCache>(st.data);
        } else if (st.object_kind == ObjectKind::recurrent_state && std::holds_alternative<RecurrentState>(st.data)) {
          uv.has_recurrent = true;
          uv.recurrent_spec = std::get<RecurrentState>(st.data);
        }
      }
    }

    if (out.phys_layer_nodes.find(layer.physical_layer) == out.phys_layer_nodes.end()) {
      out.phys_layer_nodes[layer.physical_layer] = &layer;
      out.phys_layer_ancestors[layer.physical_layer] = uv.layer_ancestors;
    }
    if (is_prelude_entry && out.core_start_visit < 0) out.core_start_visit = uv.visit;
    out.visits.push_back(std::move(uv));
  };

  const std::vector<int> root_anc = {tree.id};
  for (const ModuleNode& child : tree.children) {
    if (child.kind == ModuleKind::embed) {
      out.embed_node = &child;
      out.embed_anc = root_anc;
      out.embed_anc.push_back(child.id);
    } else if (child.kind == ModuleKind::head) {
      out.head_node = &child;
      out.head_anc = root_anc;
      out.head_anc.push_back(child.id);
    } else if (child.kind == ModuleKind::drafter) {
      out.drafter_node = &child;
      out.drafter_anc = root_anc;
      out.drafter_anc.push_back(child.id);
    } else if (child.kind == ModuleKind::sequence || child.kind == ModuleKind::region) {
      std::vector<int> seq_anc = root_anc;
      seq_anc.push_back(child.id);
      for (const ModuleNode& layer : child.children) {
        if (layer.kind == ModuleKind::layer) record_layer_visit(layer, seq_anc, 0, false, false, false);
      }
    } else if (child.kind == ModuleKind::loop) {
      std::vector<int> loop_anc = root_anc;
      loop_anc.push_back(child.id);
      const int iters = std::max(child.iterations, 1);
      for (int pass = 0; pass < iters; ++pass) {
        bool first_in_pass = true;
        for (const ModuleNode& layer : child.children) {
          if (layer.kind != ModuleKind::layer) continue;
          record_layer_visit(layer, loop_anc, pass, true, pass == 0 && first_in_pass, pass > 0 && first_in_pass);
          first_in_pass = false;
        }
      }
    } else if (child.kind == ModuleKind::layer) {
      record_layer_visit(child, root_anc, 0, false, false, false);
    }
  }
  return out;
}

GeneratedManifest generate_tree_manifest(const ModuleNode& tree, const ManifestRequest& req,
                                         const ManifestGenOptions& opts, const TreePlacementSpec* placement,
                                         const ManifestHooks* hooks) {
  GeneratedManifest gen;
  ResourceManifest& m = gen.manifest;

  const int H = tree.dims.hidden;
  const bool prefill = req.phase == ManifestPhase::prefill;
  const bool lbl = prefill && req.order == ManifestOrder::layer_by_layer;
  const bool leaf_mode = opts.granularity == StepGranularity::leaf;
  const int expert_group = opts.target_weights_only ? 1 :
      std::max(opts.expert_group_size > 0 ? opts.expert_group_size : req.expert_group, 1);
  const std::string recurrent_label = (hooks && !hooks->recurrent_state_label.empty()) ? hooks->recurrent_state_label : "State";

  // ---- 1. Unfold the tree in execution order
  const UnfoldedTree unfolded = unfold_model_tree(tree);
  const auto& visits = unfolded.visits;
  const int V = int(visits.size());
  // A bound request's K/V geometry sizes every cache below (KvCache): one that cannot is refused before any object is
  // stated.  Only the count of the target caches declared here is checked against cache_home: which home each one has
  // is the backend's (and a model's own manifest's), never inferred here from a layer.
  //
  // An explicit FLYX_PAGED_KV_OFF geometry (PagedKvMode::off, frozen by its successful dry quote in
  // core/exec/seq_geometry.h) states no visit K/V, draft or recurrent objects below: the quote already priced them
  // in the session's own memory, so publishing them under the slots' keys would charge them twice.  Unknown (the
  // default), owner and live publish exactly as before, whatever the homes say; a caller that wraps this builder and
  // filters by home itself afterwards (Qwen4) is unaffected, and keeps its own filtering.
  const bool paged_off = req.kv_geometry && req.kv_geometry->paged_kv_off();
  {
    size_t target_caches = 0;
    for (const UnfoldedVisit& uv : visits) target_caches += uv.has_kv ? 1 : 0;
    std::string why = interfaces::kv_geometry_refusal(req, target_caches);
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
        indexed_visit = indexed_visit || (uv.has_kv && uv.kv_spec.is_global() && uv.has_kv_draft);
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
  const std::vector<int> root_anc = {tree.id};

  auto add_obj = [&](const std::string& name, ObjectKind kind, ObjectOwner owner, uint64_t bytes, int slices,
                     bool persistent, int part, ObjectProvenance prov) -> int {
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
    if (kind == ObjectKind::expert_group && prov.expert_begin >= 0 && prov.expert_count > 0) {
      o.expert_first = uint32_t(prov.expert_begin);
      o.expert_count = uint32_t(prov.expert_count);
    }
    const int id = m.add_object(std::move(o));
    prov.object_id = id;
    gen.provenance.push_back(std::move(prov));
    return id;
  };

  // ---- 2. Model-owned, mover-owned, and region-owned objects
  int embed_w = -1;
  WeightBlock embed_weight_meta{};
  if (unfolded.embed_node && !unfolded.embed_node->weights.empty()) {
    embed_weight_meta = unfolded.embed_node->weights[0];
    ObjectProvenance prov;
    prov.node_id = unfolded.embed_node->id;
    prov.node_kind = ModuleKind::embed;
    prov.ancestor_node_ids = unfolded.embed_anc;
    embed_w = add_obj("embed", ObjectKind::embed_weights, {OwnerKind::model, 0}, embed_weight_meta.bytes, 1, false, 0,
                      std::move(prov));
  }

  int head_w = -1;
  uint64_t head_weight_bytes = 0;
  EmbedRead head_embed_read = EmbedRead::none;  // a tied head's step reads the embed object too
  if (unfolded.head_node && !unfolded.head_node->weights.empty()) {
    head_weight_bytes = unfolded.head_node->weights[0].bytes;
    head_embed_read = unfolded.head_node->weights[0].embed_read;
    ObjectProvenance prov;
    prov.node_id = unfolded.head_node->id;
    prov.node_kind = ModuleKind::head;
    prov.ancestor_node_ids = unfolded.head_anc;
    head_w = add_obj("head", ObjectKind::head_weights, {OwnerKind::model, 0}, head_weight_bytes, 1, false, 0,
                     std::move(prov));
  }

  // One drafter_weights object per weight block of the drafter node (part = its index there): a drafter's shared
  // weights and each of its layers are placed, streamed and budgeted on their own, like a target layer's.
  std::vector<int> drafter_w;
  std::vector<uint8_t> drafter_w_context;  // [drafter_w]: the prefill context step reads it
  bool any_drafter_context_part = false;
  bool drafter_context_reads_target_head = false;
  // The target's embedding table a drafter reads (its token gather, a tied target head's pick): the widest of its
  // parts', one use a step of the one embed object.  The context step's only from parts it reads.
  EmbedRead drafter_round_embed_read = EmbedRead::none, drafter_context_embed_read = EmbedRead::none;
  std::vector<int> drafter_kv;
  std::vector<KvCache> drafter_kv_specs;
  std::vector<EncodedTap> taps_spec;
  if (unfolded.drafter_node) {
    for (const auto& inp : unfolded.drafter_node->inputs) {
      if (inp.object_kind == ObjectKind::feature_tap) {
        taps_spec.push_back({inp.part / 2, (inp.part & 1) != 0});
      }
    }
  }
  if (!opts.target_weights_only && req.speculation && unfolded.drafter_node && !unfolded.drafter_node->weights.empty()) {
    ObjectProvenance dprov;
    dprov.node_id = unfolded.drafter_node->id;
    dprov.node_kind = ModuleKind::drafter;
    dprov.ancestor_node_ids = unfolded.drafter_anc;
    for (size_t k = 0; k < unfolded.drafter_node->weights.size(); ++k) {
      const WeightBlock& w = unfolded.drafter_node->weights[k];
      if (w.kind != ObjectKind::drafter_weights || w.part != int(k))
        throw std::invalid_argument("manifest: the drafter's weight block " + std::to_string(k) + " ('" + w.name +
                                    "') is not drafter_weights part " + std::to_string(k));
      drafter_w.push_back(add_obj(w.name.empty() ? "drafter weights" : w.name, ObjectKind::drafter_weights,
                                  {OwnerKind::model, 0}, w.bytes, 1, false, int(k), dprov));
      drafter_w_context.push_back(w.read_by_context ? 1 : 0);
      any_drafter_context_part = any_drafter_context_part || w.read_by_context;
      drafter_context_reads_target_head = drafter_context_reads_target_head || w.context_reads_target_head;
      drafter_round_embed_read = wider_embed_read(drafter_round_embed_read, w.embed_read);
      if (w.read_by_context)
        drafter_context_embed_read = wider_embed_read(drafter_context_embed_read, w.context_embed_read);
    }
    for (const auto& st : unfolded.drafter_node->states) {
      if (!std::holds_alternative<KvCache>(st.data)) continue;
      const KvCache& dkv = std::get<KvCache>(st.data);
      drafter_kv_specs.push_back(dkv);
      drafter_kv.push_back(add_obj(st.name, ObjectKind::kv_exact, {OwnerKind::model, 0}, dkv.capacity_bytes(req), 1,
                                   true, st.part, dprov));
    }
  }

  // A drafter whose context keeps only a prefill pass's last ring of rows (every block a sliding-window DFlash2,
  // drafters::paged_drafter_node's dims.sliding_window): each row's context is its own taps' (fc, hidden norm, its K
  // and V), and the ring's later rows overwrite every earlier one's slots within the pass, so the pass's taps hold its
  // last tap_ring_rows rows alone and its context steps read only those (the cache the same bit for bit).  The ring is
  // the larger of the bound cache sizing's and the backend's block drafter ring (op_sizing::block_drafter_ring_slots,
  // which CUDA's dflash_ring_slots takes), never fewer rows than the cache keeps; a cache either sizing leaves flat (a
  // slot a position), or an unbound request, keeps every row (0).
  int64_t tap_ring_rows = 0;
  if (prefill && req.speculation && unfolded.drafter_node && unfolded.drafter_node->dims.sliding_window > 0 &&
      !drafter_kv_specs.empty()) {
    if (const interfaces::SessionKvGeometry* g = interfaces::bound_kv_geometry(req)) {
      const int block = unfolded.drafter_node->dims.top_k;
      for (const KvCache& dkv : drafter_kv_specs) {
        const int64_t cache_ring = dkv.ring_slots(req);
        const int64_t drafter_ring =
            op_sizing::block_drafter_ring_slots(dkv.window, block, g->rows_cap, g->wide_rows, g->kv_cap);
        if (cache_ring <= 0 || drafter_ring <= 0) {
          tap_ring_rows = 0;
          break;
        }
        tap_ring_rows = std::max({tap_ring_rows, cache_ring, drafter_ring});
      }
    }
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
    ObjectProvenance prov;
    prov.node_id = tree.id;
    prov.node_kind = ModuleKind::model;
    prov.ancestor_node_ids = root_anc;
    gather = add_obj("expert gather buffer", ObjectKind::staging, {OwnerKind::mover, 0},
                     u(req.gather_rows) * u(top_k) * largest, 1, false, 0, std::move(prov));
  }
  if (!opts.target_weights_only && req.ring_slots > 0) {
    ObjectProvenance prov;
    prov.node_id = tree.id;
    prov.node_kind = ModuleKind::model;
    prov.ancestor_node_ids = root_anc;
    ring = add_obj("layer streaming ring", ObjectKind::staging, {OwnerKind::mover, 0},
                   u(req.ring_slots) * req.ring_slot_bytes, 1, false, 1, std::move(prov));
  }
  // No "round graph" object: a decode round's CUDA graph is the driver's memory, outside every planned pool, and the
  // session already pays for it once (flyx_seq_size.unpaged_device's graph room, which the device budget takes off
  // before the walk).  An object here was priced a second time in the walk (a whole granule of held peak) and mapped
  // a pool slot nothing reads.  ObjectKind::graph stays for hand-written manifests (resource_walk, hand plans).

  // ---- 3. Per physical layer weights (shared across loop iterations)
  const bool split_dense = leaf_mode && opts.split_layer_dense_in_leaf_mode;
  std::map<int, int> dense_combined_obj;
  std::map<int, int> attn_dense_obj;
  std::map<int, int> ffn_dense_obj;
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
  m.objects.reserve(estimate);
  gen.provenance.reserve(estimate);

  for (const auto& [p, layer_node] : unfolded.phys_layer_nodes) {
    const auto& layer_anc = unfolded.phys_layer_ancestors.at(p);
    const ModuleNode* attn_node = find_child(*layer_node, ModuleKind::attention);
    if (!attn_node) attn_node = find_child(*layer_node, ModuleKind::gdn);
    const ModuleNode* ffn_node = find_child(*layer_node, ModuleKind::moe);
    if (!ffn_node) ffn_node = find_child(*layer_node, ModuleKind::mlp);

    std::vector<int> attn_anc = layer_anc;
    if (attn_node) attn_anc.push_back(attn_node->id);
    std::vector<int> ffn_anc = layer_anc;
    if (ffn_node) ffn_anc.push_back(ffn_node->id);

    const uint64_t attn_dense_bytes = attn_node ? sum_node_weight_bytes(*attn_node) : 0;
    const uint64_t ffn_dense_bytes = ffn_node ? sum_node_weight_bytes(*ffn_node) : 0;

    if (split_dense) {
      ObjectProvenance aprov;
      aprov.node_id = attn_node ? attn_node->id : layer_node->id;
      aprov.node_kind = attn_node ? attn_node->kind : ModuleKind::attention;
      aprov.ancestor_node_ids = attn_anc;
      aprov.physical_layer = p;
      attn_dense_obj[p] = add_obj("L" + std::to_string(p) + " attn dense", ObjectKind::dense_weights,
                                  {OwnerKind::layer, p}, attn_dense_bytes, 1, false, 0, std::move(aprov));
      if (ffn_dense_bytes > 0) {
        const bool is_moe = ffn_node && ffn_node->kind == ModuleKind::moe;
        ObjectProvenance mprov;
        mprov.node_id = ffn_node ? ffn_node->id : layer_node->id;
        mprov.node_kind = ffn_node ? ffn_node->kind : ModuleKind::moe;
        mprov.ancestor_node_ids = ffn_anc;
        mprov.physical_layer = p;
        ffn_dense_obj[p] = add_obj("L" + std::to_string(p) + (is_moe ? " moe dense" : " mlp dense"),
                                   ObjectKind::dense_weights, {OwnerKind::layer, p}, ffn_dense_bytes, 1, false, 1,
                                   std::move(mprov));
      } else {
        ffn_dense_obj[p] = -1;
      }
    } else {
      ObjectProvenance dprov;
      dprov.node_id = layer_node->id;
      dprov.node_kind = ModuleKind::layer;
      dprov.ancestor_node_ids = layer_anc;
      dprov.physical_layer = p;
      dense_combined_obj[p] = add_obj("L" + std::to_string(p) + " dense", ObjectKind::dense_weights,
                                      {OwnerKind::layer, p}, attn_dense_bytes + ffn_dense_bytes, 1, false, 0,
                                      std::move(dprov));
    }

    // Group any child ModuleKind::expert leaves by `expert_group`.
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
      const uint64_t packed_off = exp_leaves[size_t(first)]->weights[0].packed_offset;
      const int packed_gid = exp_leaves[size_t(first)]->weights[0].packed_group_id;

      std::string ename = prefix + std::to_string(first_expert);
      if (expert_group != 1) ename += "-" + std::to_string(first_expert + n - 1);
      ObjectProvenance eprov;
      if (n == 1) {
        eprov.node_id = exp_leaves[size_t(first)]->id;
        eprov.node_kind = ModuleKind::expert;
        eprov.ancestor_node_ids.reserve(ffn_anc.size() + 1);
        eprov.ancestor_node_ids.assign(ffn_anc.begin(), ffn_anc.end());
        eprov.ancestor_node_ids.push_back(exp_leaves[size_t(first)]->id);
      } else {
        eprov.node_id = ffn_node ? ffn_node->id : layer_node->id;
        eprov.node_kind = ModuleKind::moe;
        eprov.ancestor_node_ids = ffn_anc;
      }
      eprov.physical_layer = p;
      eprov.expert_begin = first_expert;
      eprov.expert_count = n;
      eprov.packed_group_id = packed_gid;
      eprov.packed_offset = packed_off;

      const int eid = add_obj(ename, ObjectKind::expert_group, {OwnerKind::layer, p}, gbytes, 1, false, part,
                              std::move(eprov));
      m.objects[size_t(eid)].prior_heat = gprior;
      layer_experts.push_back({eid, &exp_leaves[size_t(first)]->weights[0]});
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

  // ---- 4. Per-visit persistent state objects (KV, optional 2-bit KV draft, recurrent state).  Under an explicit
  // OFF geometry none is stated (see above); the model-owned drafter K/V of section 2 and every other object stand.
  std::vector<int> kv_obj(size_t(V), -1), kv_obj_v(size_t(V), -1), kv_draft_obj(size_t(V), -1), sc_obj(size_t(V), -1);
  std::vector<KvCache> kv_draft_specs(static_cast<size_t>(V));
  for (int v = 0; v < V; ++v) {
    const UnfoldedVisit& uv = visits[size_t(v)];
    const std::string at = " visit " + std::to_string(v) + " (L" + std::to_string(uv.physical_layer) + ")";
    ObjectProvenance vprov;
    vprov.node_id = uv.attn_node ? uv.attn_node->id : uv.layer_node->id;
    vprov.node_kind = uv.attn_node ? uv.attn_node->kind : ModuleKind::attention;
    vprov.ancestor_node_ids = uv.attn_node ? uv.attn_ancestors : uv.layer_ancestors;
    vprov.physical_layer = uv.physical_layer;
    vprov.visit = v;
    vprov.pass = uv.pass;

    if (uv.has_kv && !paged_off) {
      // K and V are separate objects (part 0/1), each [data plane slots][scale plane slots]: the backend's
      // KvRef holds one pointer per plane, so the walk's ranges and the kernels' slot indexing name the same bytes.
      const bool fp8 = uv.kv_spec.uses_fp8(req);
      const uint64_t prow =
          uint64_t(std::max(uv.kv_spec.n_kv, 0)) * uint64_t(std::max(uv.kv_spec.head_dim, 0)) * (fp8 ? 1 : 2);
      const uint64_t srow = fp8 ? uint64_t(std::max(uv.kv_spec.n_kv, 0)) * sizeof(float) : 0;
      const int64_t slots = std::max<int64_t>(uv.kv_spec.total_slots(req), 0);
      const uint64_t plane_bytes = uint64_t(slots) * (prow + srow);
      const int slices = 1;
      kv_obj[size_t(v)] = add_obj("K/V" + at + " K", ObjectKind::kv_exact, {OwnerKind::visit, v}, plane_bytes, slices,
                                  true, 0, vprov);
      kv_obj_v[size_t(v)] = add_obj("K/V" + at + " V", ObjectKind::kv_exact, {OwnerKind::visit, v}, plane_bytes,
                                    slices, true, 1, vprov);
      if (prefill && req.pos_begin > 0 && slots > 0) {
        const int64_t prev_slots = std::min<int64_t>(req.pos_begin, slots);
        const uint64_t prior_bytes =
            fp8 ? (uint64_t(slots) * prow + uint64_t(prev_slots) * srow) : (uint64_t(prev_slots) * prow);
        m.objects[size_t(kv_obj[size_t(v)])].prior_host_valid_bytes = prior_bytes;
        m.objects[size_t(kv_obj_v[size_t(v)])].prior_host_valid_bytes = prior_bytes;
      }
    }
    if (req.kv_draft && uv.has_kv_draft) {
      kv_draft_specs[size_t(v)] = uv.kv_draft_spec;
      if (!paged_off) {
        kv_draft_obj[size_t(v)] = add_obj("2-bit draft" + at, ObjectKind::kv_draft, {OwnerKind::visit, v},
                                          uv.kv_draft_spec.capacity_bytes(req), 1, true, 0, vprov);
      }
    }
    if (uv.has_recurrent && !paged_off) {
      const uint64_t sc_bytes = uv.recurrent_spec.capacity_bytes(req);
      sc_obj[size_t(v)] = add_obj(recurrent_label + at, ObjectKind::recurrent_state, {OwnerKind::visit, v}, sc_bytes, 1,
                                  true, 0, vprov);
      if (prefill && req.pos_begin > 0) {
        m.objects[size_t(sc_obj[size_t(v)])].prior_host_valid_bytes = sc_bytes;
      }
    }
  }

  // ---- 5. Producer-consumer activation edges across unfolded visits
  ManifestDataflowEdges edges;
  edges.input_of.resize(size_t(V));
  for (int v = 0; v < V; ++v) edges.input_of[size_t(v)] = v;
  edges.attn_extra_reads.resize(size_t(V));
  edges.ffn_extra_reads.resize(size_t(V));
  if (hooks && hooks->compute_edges) {
    hooks->compute_edges(unfolded, req, &edges);
  }

  // ---- 6. Per chunk: create row-result / feature-tap objects first (so placement resolves over ALL objects)
  const int chunk_rows_all =
      prefill ? (req.pass_rows > 0 ? std::min(req.pass_rows, req.rows) : req.rows) : req.round_rows;
  const int chunks =
      prefill ? std::max(1, (req.rows + std::max(chunk_rows_all, 1) - 1) / std::max(chunk_rows_all, 1)) : 1;

  struct ChunkObjects {
    int chunk_rows = 0;
    std::vector<int> rows;
    std::vector<int> hidden;        // [V + 1]
    std::vector<int> pending;       // [V], -1 unless edges.has_pending_post_conv
    std::vector<int> attn_out;      // [V], Mode B Attention -> FFN/MoE edge
    std::vector<int> loop_msg_ffn;  // [V], Mode B Attention -> FFN/MoE loop message edge
    std::vector<int> taps;
    // The chunk's rows the taps hold: [tap_start, chunk_rows), tap_rows of them (every row without a ring to trim to).
    int tap_rows = 0;
    int tap_start = 0;
  };
  std::vector<ChunkObjects> chunk_objs(static_cast<size_t>(chunks));
  const HiddenVector hv_hidden{H, FLYX_DT_F32};
  const HiddenVector hv_loop_msg{opts.compact_loop_msg_in_leaf_mode ? H : 4 * H, FLYX_DT_F32};

  for (int c = 0; c < chunks; ++c) {
    ChunkObjects& co = chunk_objs[size_t(c)];
    co.chunk_rows = prefill ? std::min(chunk_rows_all, req.rows - c * chunk_rows_all) : req.round_rows;
    co.rows = lbl ? slice_rows(co.chunk_rows, req.sub_rows) : std::vector<int>{co.chunk_rows};
    const int S = int(co.rows.size());
    const std::string cn = chunks > 1 ? " chunk " + std::to_string(c) : "";
    const uint64_t chunk_hv_bytes = hv_hidden.capacity_bytes(req, co.chunk_rows);
    co.tap_rows = tap_ring_rows > 0 ? int(std::min<int64_t>(co.chunk_rows, tap_ring_rows)) : co.chunk_rows;
    co.tap_start = co.chunk_rows - co.tap_rows;

    co.hidden.assign(size_t(V) + 1, -1);
    co.pending.assign(size_t(V), -1);
    co.attn_out.assign(size_t(V), -1);
    co.loop_msg_ffn.assign(size_t(V), -1);

    const int part_stride = leaf_mode ? 4 : 2;
    {
      ObjectProvenance eprov;
      eprov.node_id = unfolded.embed_node ? unfolded.embed_node->id : tree.id;
      eprov.node_kind = ModuleKind::embed;
      eprov.ancestor_node_ids = unfolded.embed_node ? unfolded.embed_anc : root_anc;
      co.hidden[0] = add_obj("embedding output" + cn, ObjectKind::row_result, {OwnerKind::model, 0}, chunk_hv_bytes, S,
                             false, c * part_stride, std::move(eprov));
    }

    for (int v = 0; v < V; ++v) {
      const UnfoldedVisit& uv = visits[size_t(v)];
      const ModuleNode* out_node = uv.ffn_node ? uv.ffn_node : uv.layer_node;
      ObjectProvenance mprov;
      mprov.node_id = out_node->id;
      mprov.node_kind = out_node->kind;
      mprov.ancestor_node_ids = uv.ffn_node ? uv.ffn_ancestors : uv.layer_ancestors;
      mprov.physical_layer = uv.physical_layer;
      mprov.visit = v;
      mprov.pass = uv.pass;

      co.hidden[size_t(v) + 1] = add_obj("output of visit " + std::to_string(v) + cn, ObjectKind::row_result,
                                         {OwnerKind::visit, v}, chunk_hv_bytes, S, false, c * part_stride, mprov);
      if (edges.has_pending_post_conv) {
        co.pending[size_t(v)] = add_obj("pending rows of visit " + std::to_string(v) + cn, ObjectKind::row_result,
                                        {OwnerKind::visit, v}, chunk_hv_bytes, S, false, c * part_stride + 1, mprov);
      }
      if (leaf_mode) {
        ObjectProvenance aprov;
        aprov.node_id = uv.attn_node ? uv.attn_node->id : uv.layer_node->id;
        aprov.node_kind = uv.attn_node ? uv.attn_node->kind : ModuleKind::attention;
        aprov.ancestor_node_ids = uv.attn_node ? uv.attn_ancestors : uv.layer_ancestors;
        aprov.physical_layer = uv.physical_layer;
        aprov.visit = v;
        aprov.pass = uv.pass;
        co.attn_out[size_t(v)] = add_obj("attention output of visit " + std::to_string(v) + cn, ObjectKind::row_result,
                                         {OwnerKind::visit, v}, chunk_hv_bytes, S, false, c * part_stride + 2, aprov);
        if (uv.active_loop_rank > 0) {
          const uint64_t msg_bytes = hv_loop_msg.capacity_bytes(req, co.chunk_rows);
          co.loop_msg_ffn[size_t(v)] =
              add_obj("loop message of visit " + std::to_string(v) + cn, ObjectKind::row_result, {OwnerKind::visit, v},
                      msg_bytes, S, false, c * part_stride + 3, aprov);
        }
      }
    }

    if (req.speculation && unfolded.drafter_node) {
      for (size_t t = 0; t < taps_spec.size(); ++t) {
        const int owner_visit = std::max(taps_spec[t].after_visits - 1, 0);
        ObjectProvenance tprov;
        if (taps_spec[t].after_visits == 0 && unfolded.embed_node) {
          tprov.node_id = unfolded.embed_node->id;
          tprov.node_kind = ModuleKind::embed;
          tprov.ancestor_node_ids = unfolded.embed_anc;
        } else if (owner_visit < V) {
          const UnfoldedVisit& tv = visits[size_t(owner_visit)];
          const ModuleNode* tn = tv.ffn_node ? tv.ffn_node : tv.layer_node;
          tprov.node_id = tn->id;
          tprov.node_kind = tn->kind;
          tprov.ancestor_node_ids = tv.ffn_node ? tv.ffn_ancestors : tv.layer_ancestors;
          tprov.physical_layer = tv.physical_layer;
          tprov.visit = owner_visit;
          tprov.pass = tv.pass;
        }
        co.taps.push_back(add_obj("feature tap " + std::to_string(t) + cn, ObjectKind::feature_tap,
                                  {OwnerKind::visit, owner_visit}, uint64_t(co.tap_rows) * hv_hidden.row_bytes(), S,
                                  false,
                                  c * int(taps_spec.size()) + int(t), std::move(tprov)));
      }
    }
  }

  // ---- 7. Resolve subtree-inherited TreePlacementSpec (if provided)
  const bool has_placement = placement != nullptr;
  if (has_placement) {
    gen.placement = resolve_tree_placement(gen, *placement);
  }
  auto is_host_compute = [&](int obj_id) -> bool {
    return has_placement && obj_id >= 0 && size_t(obj_id) < gen.placement.locations.size() &&
           gen.placement.locations[size_t(obj_id)] == ObjectLocation::host_compute;
  };

  auto push_step = [&](ResourceStep st, StepComputeSplit split) {
    split.step_index = int(m.steps.size());
    m.steps.push_back(std::move(st));
    gen.step_splits.push_back(std::move(split));
  };

  auto add_use_or_cpu = [&](ResourceStep& st, StepComputeSplit& split, StepUse use, bool is_weight_obj) {
    if (is_host_compute(use.object)) {
      split.cpu_objects.push_back(use.object);
      if (is_weight_obj) {
        split.cpu_weight_bytes += use.bytes;
        split.cpu_expected_read_bytes += (use.read_in_place_bytes > 0 ? use.read_in_place_bytes : use.bytes);
      }
      return;
    }
    st.uses.push_back(use);
    if (is_weight_obj) split.gpu_objects.push_back(use.object);
  };

  auto add_experts = [&](ResourceStep& st, StepComputeSplit& split, int layer, const StepContext& ctx) {
    const auto& uses = experts[layer];
    if (uses.empty()) return;
    st.uses.reserve(st.uses.size() + uses.size() + 8);
    split.gpu_objects.reserve(split.gpu_objects.size() + uses.size());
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
      add_use_or_cpu(st, split, {id, 0, bytes, Access::read, 0, read, 0, 0}, true);
    }
  };

  // A step that reads the embedding table beside its own weights (a tied head, a drafter's gather or pick) names the
  // same embed object as the embedding step: the table is the model's one copy, so no object and no bytes are added.
  // token_rows reads in place the rows of `rows` tokens, as the embedding step; whole_table states every byte read in
  // place (not 0), so a host-read choice for the table counts the whole-table reader.
  auto add_embed_read = [&](ResourceStep& st, StepComputeSplit& split, EmbedRead how, int rows) {
    if (embed_w < 0 || how == EmbedRead::none) return;
    const uint64_t bytes = embed_weight_meta.bytes;
    uint64_t in_place = bytes;
    if (how == EmbedRead::token_rows) {
      StepContext gather;
      gather.rows = std::max(rows, 1);
      const uint64_t r = embed_weight_meta.read_in_place_bytes(gather);
      if (r > 0) in_place = std::min(r, bytes);
    }
    add_use_or_cpu(st, split, {embed_w, 0, bytes, Access::read, 0, in_place, 0, 0}, true);
  };

  auto finalize_split = [&](StepComputeSplit& split, int rows) {
    if (split.cpu_objects.empty()) {
      split.device = ComputeDevice::gpu;
    } else if (!split.gpu_objects.empty()) {
      split.device = ComputeDevice::split_gpu_cpu;
      split.row_handoff_bytes = 2ull * u(rows) * u(H) * sizeof(float);
    } else {
      split.device = ComputeDevice::cpu;
      split.row_handoff_bytes = 2ull * u(rows) * u(H) * sizeof(float);
    }
  };

  auto compute_attn_ws = [&](const UnfoldedVisit& uv, int rows) -> std::vector<WorkspaceOp> {
    if (hooks && hooks->attn_workspace_ops) return hooks->attn_workspace_ops(uv, rows, prefill, leaf_mode, opts);
    if (uv.attn_node && uv.attn_node->scratch_fn) return uv.attn_node->scratch_fn(rows, prefill);
    return {};
  };
  auto compute_ffn_ws = [&](const UnfoldedVisit& uv, int rows) -> std::vector<WorkspaceOp> {
    if (hooks && hooks->ffn_workspace_ops) return hooks->ffn_workspace_ops(uv, rows, prefill, leaf_mode, opts);
    if (uv.ffn_node && uv.ffn_node->scratch_fn) return uv.ffn_node->scratch_fn(rows, prefill);
    return {};
  };

  // ---- 8. Emit steps in execution order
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
      if (uv.has_kv && kv_obj[size_t(v)] >= 0) {
        const uint64_t rb = uv.kv_spec.row_bytes(req);
        const bool fp8 = uv.kv_spec.uses_fp8(req);
        const uint64_t prow =
            uint64_t(std::max(uv.kv_spec.n_kv, 0)) * uint64_t(std::max(uv.kv_spec.head_dim, 0)) * (fp8 ? 1 : 2);
        const uint64_t srow = fp8 ? uint64_t(std::max(uv.kv_spec.n_kv, 0)) * sizeof(float) : 0;
        const uint64_t scale_base = uint64_t(std::max<int64_t>(uv.kv_spec.total_slots(req), 0)) * prow;
        for (const ValidSpan& sp : uv.kv_spec.valid_spans(req, ctx)) {
          if (rb == 0) continue;
          const int64_t slot_begin = int64_t(sp.offset / rb), len = int64_t(sp.bytes / rb);
          const int64_t w_begin = int64_t(sp.write_offset / rb), w_len = int64_t(sp.write_bytes / rb);
          for (int object : {kv_obj[size_t(v)], kv_obj_v[size_t(v)]}) {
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
              st.uses.push_back({object, 0, use_bytes, sp.has_write ? Access::read_write : Access::read, w_bytes,
                                 sparse_in_place, base + uint64_t(slot_begin) * row, base + uint64_t(w_begin) * row});
            }
          }
        }
      }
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
      StepComputeSplit split;
      st.kind = StepKind::drafter_round;
      st.name = "drafter round";
      st.rows = B;
      for (int w : drafter_w)  // the round runs every drafter layer: it reads every part
        add_use_or_cpu(st, split, {w, 0, m.objects[size_t(w)].bytes, Access::read, 0, 0, 0, 0}, true);
      for (size_t ki = 0; ki < drafter_kv.size(); ++ki) {
        const uint64_t d_row = drafter_kv_specs[ki].row_bytes(req);
        const uint64_t d_bytes = m.objects[size_t(drafter_kv[ki])].bytes;
        const uint64_t d_wb = std::min<uint64_t>(u(B) * d_row, d_bytes);
        st.uses.push_back({drafter_kv[ki], 0, d_bytes, Access::read_write, d_wb, 0, 0, d_bytes - d_wb});
      }
      // The round gathers its tokens' rows (a block of B, or an MTP chain as wide as the round) from the target's
      // table, or reads it whole through a tied target head.
      add_embed_read(st, split, drafter_round_embed_read, std::max(B, req.round_rows));
      const StepContext ctx0 = make_step_ctx(0, -1, 0);
      stamp_position(st, ctx0);
      for (int t : co.taps) add_hv_use(st, t, hv_hidden, ctx0, Access::read);
      const uint64_t proj = std::max<uint64_t>(u(dnh + 2 * dnkv) * u(dhd), 2 * u(dinter));
      const uint64_t ws_b = u(B) * (2 * u(dh) + proj + std::max<uint64_t>(u(dnh) * u(dhd), u(dinter)) +
                                    u(dnh) * u(dhd) + u(dh)) *
                                sizeof(float) +
                            u(B) * u(dvocab) * sizeof(float);
      st.workspace_ops = {{"drafter block", ws_b, {{"drafter block", ws_b}}}};
      finalize_split(split, B);
      push_step(std::move(st), std::move(split));
    }

    // (b) Embedding steps
    if (unfolded.embed_node && embed_w >= 0) {
      for (int s = 0; s < S; ++s) {
        const StepContext ctx = make_step_ctx(s, -1, 0);
        ResourceStep st;
        StepComputeSplit split;
        st.kind = StepKind::embed;
        st.name = "embedding" + (S > 1 ? " sub-batch " + std::to_string(s) : std::string()) + cn;
        st.chunk = c;
        st.slice = s;
        st.rows = ctx.rows;
        stamp_position(st, ctx);
        StepUse emb_use{embed_w, 0, embed_weight_meta.bytes, Access::read, 0,
                        embed_weight_meta.read_in_place_bytes(ctx), 0, 0};
        add_use_or_cpu(st, split, emb_use, true);
        add_hv_use(st, co.hidden[0], hv_hidden, ctx, Access::write);
        add_tap_uses(st, 0, false, ctx);
        if (unfolded.embed_node->scratch_fn) st.workspace_ops = unfolded.embed_node->scratch_fn(ctx.rows, prefill);
        finalize_split(split, ctx.rows);
        push_step(std::move(st), std::move(split));
      }
    }

    // (c) Layer steps: Mode A (one step per visit per slice) OR Mode B (Attention step then FFN/MoE step)
    auto emit_mode_a_visit_slice = [&](int v, int s) {
      const UnfoldedVisit& uv = visits[size_t(v)];
      const int p = uv.physical_layer;
      const StepContext ctx = make_step_ctx(s, v, uv.pass);
      ResourceStep st;
      StepComputeSplit split;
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

      const int d_obj = dense_combined_obj[p];
      add_use_or_cpu(st, split, {d_obj, 0, m.objects[size_t(d_obj)].bytes, Access::read, 0, 0, 0, 0}, true);

      add_experts(st, split, p, ctx);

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

      if (gather >= 0) st.uses.push_back({gather, 0, m.objects[size_t(gather)].bytes, Access::read_write, 0, 0, 0, 0});
      if (ring >= 0) st.uses.push_back({ring, 0, m.objects[size_t(ring)].bytes, Access::read_write, 0, 0, 0, 0});

      st.workspace_ops = compute_attn_ws(uv, ctx.rows);
      for (auto& op : compute_ffn_ws(uv, ctx.rows)) st.workspace_ops.push_back(std::move(op));
      if (hooks && hooks->mode_a_carry_bytes) {
        st.workspace_carry_bytes = hooks->mode_a_carry_bytes(uv, ctx.rows, prefill);
      } else if (uv.layer_node && uv.layer_node->carry_fn) {
        st.workspace_carry_bytes = uv.layer_node->carry_fn(ctx.rows, prefill);
      }
      finalize_split(split, ctx.rows);
      push_step(std::move(st), std::move(split));
    };

    auto emit_mode_b_attn = [&](int v, int s) {
      const UnfoldedVisit& uv = visits[size_t(v)];
      const int p = uv.physical_layer;
      const StepContext ctx = make_step_ctx(s, v, uv.pass);
      ResourceStep st;
      StepComputeSplit split;
      st.kind = StepKind::layer;
      st.name = "visit " + std::to_string(v) + " L" + std::to_string(p) +
                (uv.pass ? " pass " + std::to_string(uv.pass) : "") +
                (S > 1 ? " sub-batch " + std::to_string(s) : "") + cn + " attn";
      st.visit = v;
      st.physical_layer = p;
      st.chunk = c;
      st.slice = s;
      st.rows = ctx.rows;
      stamp_position(st, ctx);

      const int d_obj = split_dense ? attn_dense_obj[p] : dense_combined_obj[p];
      add_use_or_cpu(st, split, {d_obj, 0, m.objects[size_t(d_obj)].bytes, Access::read, 0, 0, 0, 0}, true);

      add_kv_and_sc_uses(st, v, ctx);

      add_hv_use(st, co.hidden[size_t(edges.input_of[size_t(v)])], hv_hidden, ctx, Access::read);
      if (edges.has_pending_post_conv && v > 0 && !uv.is_loop_prelude && !uv.is_loop_next &&
          co.pending[size_t(v) - 1] >= 0) {
        add_hv_use(st, co.pending[size_t(v) - 1], hv_hidden, ctx, Access::read);
      }
      for (int h : edges.attn_extra_reads[size_t(v)]) add_hv_use(st, co.hidden[size_t(h)], hv_hidden, ctx, Access::read);

      add_hv_use(st, co.attn_out[size_t(v)], hv_hidden, ctx, Access::write);
      if (co.loop_msg_ffn[size_t(v)] >= 0) {
        add_hv_use(st, co.loop_msg_ffn[size_t(v)], hv_loop_msg, ctx, Access::write);
      }
      if (ring >= 0) st.uses.push_back({ring, 0, m.objects[size_t(ring)].bytes, Access::read_write, 0, 0, 0, 0});

      st.workspace_ops = compute_attn_ws(uv, ctx.rows);
      st.workspace_carry_bytes = 0;
      finalize_split(split, ctx.rows);
      push_step(std::move(st), std::move(split));
    };

    auto emit_mode_b_ffn = [&](int v, int s) {
      const UnfoldedVisit& uv = visits[size_t(v)];
      const int p = uv.physical_layer;
      const StepContext ctx = make_step_ctx(s, v, uv.pass);
      const bool is_moe = uv.ffn_node && uv.ffn_node->kind == ModuleKind::moe;
      ResourceStep st;
      StepComputeSplit split;
      st.kind = StepKind::layer;
      st.name = "visit " + std::to_string(v) + " L" + std::to_string(p) +
                (uv.pass ? " pass " + std::to_string(uv.pass) : "") +
                (S > 1 ? " sub-batch " + std::to_string(s) : "") + cn + (is_moe ? " moe" : " mlp");
      st.visit = v;
      st.physical_layer = p;
      st.chunk = c;
      st.slice = s;
      st.rows = ctx.rows;
      stamp_position(st, ctx);

      if (split_dense) {
        if (ffn_dense_obj[p] >= 0) {
          const int md = ffn_dense_obj[p];
          add_use_or_cpu(st, split, {md, 0, m.objects[size_t(md)].bytes, Access::read, 0, 0, 0, 0}, true);
        }
      } else {
        const int d_obj = dense_combined_obj[p];
        add_use_or_cpu(st, split, {d_obj, 0, m.objects[size_t(d_obj)].bytes, Access::read, 0, 0, 0, 0}, true);
      }

      add_experts(st, split, p, ctx);

      if (edges.ffn_updates_recurrent_state && uv.has_recurrent && sc_obj[size_t(v)] >= 0) {
        for (const ValidSpan& sp : uv.recurrent_spec.valid_spans(req, ctx)) {
          st.uses.push_back({sc_obj[size_t(v)], sp.slice, sp.bytes, Access::read_write, sp.write_bytes, 0, sp.offset,
                             sp.write_offset});
        }
      }

      add_hv_use(st, co.attn_out[size_t(v)], hv_hidden, ctx, Access::read);
      if (co.loop_msg_ffn[size_t(v)] >= 0) {
        add_hv_use(st, co.loop_msg_ffn[size_t(v)], hv_loop_msg, ctx, Access::read);
      }
      for (int h : edges.ffn_extra_reads[size_t(v)]) add_hv_use(st, co.hidden[size_t(h)], hv_hidden, ctx, Access::read);

      add_hv_use(st, co.hidden[size_t(v) + 1], hv_hidden, ctx, Access::write);
      if (edges.has_pending_post_conv && co.pending[size_t(v)] >= 0) {
        add_hv_use(st, co.pending[size_t(v)], hv_hidden, ctx, Access::write);
      }
      add_tap_uses(st, v + 1, false, ctx);

      if (gather >= 0) st.uses.push_back({gather, 0, m.objects[size_t(gather)].bytes, Access::read_write, 0, 0, 0, 0});
      if (ring >= 0) st.uses.push_back({ring, 0, m.objects[size_t(ring)].bytes, Access::read_write, 0, 0, 0, 0});

      st.workspace_ops = compute_ffn_ws(uv, ctx.rows);
      st.workspace_carry_bytes = 0;
      finalize_split(split, ctx.rows);
      push_step(std::move(st), std::move(split));
    };

    if (leaf_mode) {
      for (int v = 0; v < V; ++v) {
        for (int s = 0; s < S; ++s) emit_mode_b_attn(v, s);
        for (int s = 0; s < S; ++s) emit_mode_b_ffn(v, s);
      }
    } else {
      for (int v = 0; v < V; ++v) {
        for (int s = 0; s < S; ++s) emit_mode_a_visit_slice(v, s);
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
        StepComputeSplit split;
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
        if ((ctx.is_last_slice || has_post_norm_tap) && head_w >= 0) {
          add_use_or_cpu(st, split, {head_w, 0, head_weight_bytes, Access::read, 0, 0, 0, 0}, true);
        }
        if (ctx.is_last_slice) add_embed_read(st, split, head_embed_read, ctx.rows);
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
        finalize_split(split, ctx.rows);
        push_step(std::move(st), std::move(split));
      }
    };

    auto emit_drafter_context_steps = [&]() {
      if (!(prefill && req.speculation && unfolded.drafter_node && !drafter_w.empty())) return;
      if (!any_drafter_context_part && !drafter_context_reads_target_head && drafter_kv.empty() && co.taps.empty())
        return;
      const auto& dd = unfolded.drafter_node->dims;
      const int dh = dd.hidden;
      const int dnkv = dd.n_kv;
      const int dhd = dd.head_dim;
      for (int s = 0; s < S; ++s) {
        StepContext ctx = make_step_ctx(s, -1, 0);
        // A slice before the rows the taps hold runs no context (the ring keeps none of its rows); one across their
        // start runs it on the held rows alone, from the first of them.
        const TapRows tr = tap_rows_of(ctx);
        if (tr.empty()) continue;
        ctx.pos_begin += tr.lo - ctx.slice_row_begin;
        ctx.rows = tr.rows();
        ResourceStep st;
        StepComputeSplit split;
        st.kind = StepKind::drafter_context;
        st.name = "drafter context" + (S > 1 ? " sub-batch " + std::to_string(s) : std::string()) + cn;
        st.chunk = c;
        st.slice = s;
        st.rows = ctx.rows;
        stamp_position(st, ctx);
        for (size_t k = 0; k < drafter_w.size(); ++k) {  // only the parts the context step reads
          if (!drafter_w_context[k]) continue;
          const int w = drafter_w[k];
          add_use_or_cpu(st, split, {w, 0, m.objects[size_t(w)].bytes, Access::read, 0, 0, 0, 0}, true);
        }
        if (drafter_context_reads_target_head && head_w >= 0) {
          add_use_or_cpu(st, split, {head_w, 0, m.objects[size_t(head_w)].bytes, Access::read, 0, 0, 0, 0}, true);
        }
        add_embed_read(st, split, drafter_context_embed_read, ctx.rows);  // an MTP context gathers its rows' tokens
        for (size_t ki = 0; ki < drafter_kv.size(); ++ki) {
          const uint64_t d_row = drafter_kv_specs[ki].row_bytes(req);
          const uint64_t d_seen = std::min<uint64_t>(m.objects[size_t(drafter_kv[ki])].bytes, u(ctx.pos_end) * d_row);
          const uint64_t d_wb = std::min<uint64_t>(u(ctx.rows) * d_row, d_seen);
          st.uses.push_back({drafter_kv[ki], 0, d_seen, Access::read_write, d_wb, 0, 0, d_seen - d_wb});
        }
        for (int t : co.taps) add_tap_use(st, t, make_step_ctx(s, -1, 0), Access::read);
        if (hooks && hooks->drafter_context_workspace_ops) {
          st.workspace_ops = hooks->drafter_context_workspace_ops(tree, *unfolded.drafter_node, ctx.rows);
        } else if (unfolded.drafter_node->scratch_fn) {
          st.workspace_ops = unfolded.drafter_node->scratch_fn(ctx.rows, prefill);
        } else {
          const uint64_t eff_cx = std::max(u(dh), u(tree.dims.gdn_nk));
          const uint64_t eff_ckv = std::max(2 * u(dnkv) * u(dhd), u(tree.dims.gdn_nv));
          const uint64_t cx_b = op_sizing::align_up(u(ctx.rows) * eff_cx * sizeof(float), op_sizing::kBufferAlignBytes);
          const uint64_t ckv_b =
              op_sizing::align_up(u(ctx.rows) * eff_ckv * sizeof(float), op_sizing::kBufferAlignBytes);
          const uint64_t hp_b = op_sizing::align_up(u(ctx.rows) * u(H) * sizeof(float), op_sizing::kBufferAlignBytes);
          const uint64_t stage_b =
              dd.lora_rank > 0 ? op_sizing::align_up(std::min<uint64_t>(u(ctx.rows), 256) * u(dd.lora_rank) * u(H) *
                                                         sizeof(float),
                                                     op_sizing::kBufferAlignBytes)
                               : 0;
          const uint64_t ctx_bufs = cx_b + ckv_b + hp_b + stage_b;
          const uint64_t ctx_scratch =
              op_sizing::gemm_scratch_bytes(ctx.rows, std::max(dh, H), tree.dims.hc);
          const uint64_t ws_b = ctx_bufs + ctx_scratch;
          st.workspace_ops = {{"context", ws_b, {{"context", ctx_bufs}, {"GEMM staging", ctx_scratch}}}};
        }
        finalize_split(split, ctx.rows);
        push_step(std::move(st), std::move(split));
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
