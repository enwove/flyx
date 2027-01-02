// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

#include "core/interfaces/drafter_kv.h"
#include "core/interfaces/op_sizing.h"
#include "models/common/tree_manifest.h"

namespace flyx::models::common {
namespace {

using interfaces::EmbedRead;
using interfaces::HiddenVector;
using interfaces::KvCache;
using interfaces::ManifestOrder;
using interfaces::ModuleKind;
using interfaces::ModuleNode;
using interfaces::ObjectKind;
using interfaces::ObjectOwner;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::WeightBlock;
namespace op_sizing = interfaces::op_sizing;

using sizing::u;

EmbedRead wider(EmbedRead a, EmbedRead b) { return uint8_t(a) >= uint8_t(b) ? a : b; }

class ObjectWriter {
 public:
  ObjectWriter(const ManifestInput& in, ResourceManifest& m) : in_(in), m_(m) {}

  TreeObjects weights() {
    TreeObjects t;
    if (const ModuleNode* embed = in_.unfolded.embed_node; embed && !embed->weights.empty()) {
      t.embed = add("embed", ObjectKind::embed_weights, kModel, embed->weights[0].bytes, 0);
    }
    if (const ModuleNode* head = in_.unfolded.head_node; head && !head->weights.empty()) {
      t.head = add("head", ObjectKind::head_weights, kModel, head->weights[0].bytes, 0);
    }
    if (in_.drafter) {
      add_drafter_parts(t);
      add_drafter_caches(t.drafter);
    }
    add_staging(t);
    reserve_layers();
    for (const auto& [p, layer] : in_.unfolded.phys_layer_nodes) {
      const ModuleNode *mixer = layer_mixer(*layer), *ffn = layer_ffn(*layer);
      const uint64_t lead = mixer ? sum_node_weight_bytes(*mixer) : 0, rest = ffn ? sum_node_weight_bytes(*ffn) : 0;
      t.dense[p] =
          add("L" + std::to_string(p) + " dense", ObjectKind::dense_weights, {OwnerKind::layer, p}, lead + rest, 0);
      if (rest > 0) m_.objects[size_t(t.dense[p])].lead_bytes = lead;
      if (ffn && ffn->kind == ModuleKind::moe) add_experts(p, *ffn, t);
    }
    if (in_.drafter) add_drafter_experts(t);
    return t;
  }

  VisitObjects visit_state(const UnfoldedVisit& uv) {
    VisitObjects o;
    const interfaces::ManifestRequest& req = in_.req;
    const ObjectOwner owner{OwnerKind::visit, uv.visit};
    const std::string at = " visit " + std::to_string(uv.visit) + " (L" + std::to_string(uv.physical_layer) + ")";
    if (uv.has_kv && in_slots(uv)) {
      const auto [row, scale_row] = kv_plane_rows(uv.kv_spec.n_kv, uv.kv_spec.head_dim, uv.kv_spec.format(req));
      const uint64_t slots = uint64_t(std::max<int64_t>(uv.kv_spec.total_slots(req), 0));
      o.kv_k = add("K/V" + at + " K", ObjectKind::kv_exact, owner, slots * (row + scale_row), 0, true);
      o.kv_v = add("K/V" + at + " V", ObjectKind::kv_exact, owner, slots * (row + scale_row), 1, true);
      if (const uint64_t prior = prior_slots(slots); prior > 0) {
        for (const int id : {o.kv_k, o.kv_v}) {
          hold_prior(id, 0, prior * row);
          if (scale_row > 0) hold_prior(id, slots * row, prior * scale_row);
        }
      }
    }
    if (req.kv_draft && uv.has_kv_draft && kv_storage::copy_takes(uv.kv_spec.head_dim, uv.kv_spec.format(req)) &&
        in_slots(uv)) {
      o.kv_draft = add("2-bit draft" + at, ObjectKind::kv_draft, owner, uv.kv_draft_spec.capacity_bytes(req), 0, true);
    }
    if (uv.has_recurrent && !in_.paged_off) {
      const std::string& label = in_.hooks.recurrent_state_label;
      const uint64_t bytes = uv.recurrent_spec.capacity_bytes(req);
      o.recurrent = add((label.empty() ? "State" : label) + at, ObjectKind::recurrent_state, owner, bytes, 0, true);
      if (in_.prefill && req.pos_begin > 0) hold_prior(o.recurrent, 0, bytes);
    }
    return o;
  }

  // A chunk's rows: what each visit hands on, and what the drafter taps of it.
  ChunkObjects chunk(int c, int chunks, int64_t begin, int rows, int64_t tap_ring_rows, bool pending) {
    ChunkObjects co;
    co.begin = begin;
    co.rows = rows;
    const bool sliced = in_.prefill && in_.req.order == ManifestOrder::layer_by_layer && in_.req.sub_rows > 0;
    const int sub = sliced ? in_.req.sub_rows : std::max(rows, 1);
    int at = 0;
    do {
      co.slices.push_back({at, std::min(sub, rows - at)});
      at += sub;
    } while (at < rows);
    co.tap_rows = op_sizing::ring_context_rows(rows, tap_ring_rows);
    co.tap_start = rows - co.tap_rows;

    const int visits = int(in_.unfolded.visits.size()), slices = int(co.slices.size());
    const HiddenVector hidden{in_.tree.dims.hidden, FLYX_DT_F32};
    const uint64_t bytes = hidden.capacity_bytes(in_.req, rows);
    const std::string of_chunk = chunks > 1 ? " chunk " + std::to_string(c) : "";
    constexpr int kParts = 2;  // a visit's output and its pending rows
    const auto add_rows = [&](const std::string& name, ObjectOwner owner, int part) {
      return add(name + of_chunk, ObjectKind::row_result, owner, bytes, c * kParts + part, false, slices);
    };
    co.hidden.push_back(add_rows("embedding output", kModel, 0));
    co.pending.assign(size_t(visits), -1);
    for (int v = 0; v < visits; ++v) {
      co.hidden.push_back(add_rows("output of visit " + std::to_string(v), {OwnerKind::visit, v}, 0));
      if (pending) {
        co.pending[size_t(v)] = add_rows("pending rows of visit " + std::to_string(v), {OwnerKind::visit, v}, 1);
      }
    }
    if (!in_.req.speculation) return co;
    const int n_taps = int(in_.taps.size());
    for (int t = 0; t < n_taps; ++t) {
      co.taps.push_back(add("feature tap " + std::to_string(t) + of_chunk, ObjectKind::feature_tap,
                            {OwnerKind::visit, std::max(in_.taps[size_t(t)].after_visits - 1, 0)},
                            uint64_t(co.tap_rows) * hidden.row_bytes(), c * n_taps + t, false, slices));
    }
    return co;
  }

 private:
  static constexpr ObjectOwner kModel{OwnerKind::model, 0};

  int add(std::string name, ObjectKind kind, ObjectOwner owner, uint64_t bytes, int part, bool persistent = false,
          int slices = 1) {
    ResourceObject o;
    o.name = std::move(name);
    o.kind = kind;
    o.owner = owner;
    o.session_id = in_.req.session_id;  // kept on a session's objects alone (add_object)
    o.bytes = bytes;
    o.slices = slices;
    o.persistent = persistent;
    o.part = part;
    return m_.add_object(std::move(o));
  }

  ResourceObject& object(int id) { return m_.objects[size_t(id)]; }

  // A cache's slots chunks or rounds before this pass wrote back.
  uint64_t prior_slots(uint64_t slots) const {
    return in_.prefill && in_.req.pos_begin > 0 ? std::min(uint64_t(in_.req.pos_begin), slots) : 0;
  }
  void hold_prior(int id, uint64_t begin, uint64_t bytes) {
    object(id).prior_host_valid.push_back({begin, begin + bytes});
  }

  // The session keeps a cache in tiers (KvHome::tiered) and its low-bit copy, or a cache's positions in host memory
  // beside cells on the device (KvHome::hosted_qsa), in its own memory: they never take the slots.  An arena home alone
  // says nothing (the session's caches may still move to the slots).
  bool in_slots(const UnfoldedVisit& uv) const {
    if (in_.paged_off) return false;
    if (!in_.req.kv_geometry || uv.kv_cache < 0) return true;
    const interfaces::KvHome home = in_.req.kv_geometry->cache_home[size_t(uv.kv_cache)];
    return home != interfaces::KvHome::tiered && home != interfaces::KvHome::hosted_qsa;
  }

  void add_drafter_parts(TreeObjects& t) {
    DrafterObjects& d = t.drafter;
    bool steps_read_head = false;
    for (size_t k = 0; k < in_.drafter->weights.size(); ++k) {
      const WeightBlock& w = in_.drafter->weights[k];
      if (w.kind != ObjectKind::drafter_weights || w.part != int(k)) {
        throw std::invalid_argument("manifest: the drafter's weight block " + std::to_string(k) + " ('" + w.name +
                                    "') is not drafter_weights part " + std::to_string(k));
      }
      d.weights.push_back(
          add(w.name.empty() ? "drafter weights" : w.name, ObjectKind::drafter_weights, kModel, w.bytes, int(k)));
      ResourceObject& o = object(d.weights.back());
      o.read_by_context = w.read_by_context;
      o.context_may_wait = w.context_may_wait;
      o.draft_step_bytes = w.draft_step_bytes;
      // A step's pick through a head of the drafter's own reads what the backend's pick does of it.
      if (w.draft_step_bytes > 0 && w.draft_head_bytes > 0 && w.draft_head_bytes <= w.draft_step_bytes) {
        o.draft_step_bytes += in_.pick_read_bytes(w.draft_head_bytes, w.draft_head_rows, 1) - w.draft_head_bytes;
      }
      d.context_reads_parts |= w.read_by_context;
      d.context_reads_head |= w.context_reads_target_head;
      d.round_reads_head |= w.draft_reads_target_head;
      steps_read_head |= w.draft_reads_target_head && w.draft_step_bytes > 0;
      d.round_embed_read = wider(d.round_embed_read, w.embed_read);
      if (w.read_by_context) d.context_embed_read = wider(d.context_embed_read, w.context_embed_read);
    }
    // A drafter that picks its drafts through the target's untied head reads what a pick reads of it, once a draft step
    // where a part of it is read a step at a time (WeightBlock::draft_reads_target_head).
    if (steps_read_head && t.head >= 0) {
      object(t.head).draft_step_bytes = in_.pick_read_bytes(object(t.head).bytes, in_.head_rows(), 1);
    }
  }

  // Each drafter cache (its state's part its drafter ordinal) is two objects of one shape, its K and V planes: the
  // drafter's own where the session binds the cache to the paged slots (the geometry's draft_home), so the slots commit
  // the rows in use; the model's where the session keeps it in its own memory, which no plan places (held_by_session).
  void add_drafter_caches(DrafterObjects& d) {
    const interfaces::ManifestRequest& req = in_.req;
    const interfaces::SessionKvGeometry* bound = interfaces::bound_kv_geometry(req);
    // A sliding block drafter computes each context row from that row's taps alone. The session tells us which rows can
    // survive this pass. A window does not imply a ring.
    const auto* ring = in_.drafter->dims.sliding_window > 0 ? bound : nullptr;
    d.lead_rows = interfaces::drafter_kv_lead_rows(bound ? bound->wide_rows : std::max(req.round_rows, 1));
    for (const auto& st : in_.drafter->states) {
      if (!std::holds_alternative<KvCache>(st.data)) continue;
      const KvCache& kv = std::get<KvCache>(st.data);
      const size_t ordinal = size_t(st.part);
      DrafterKv c;
      c.layers = kv.layers;
      c.slots = ring ? uint64_t(ring->draft_ring_slots ? ring->draft_ring_slots : ring->kv_cap)
                     : uint64_t(std::max<int64_t>(kv.total_slots(req), 0));
      const KvPlaneRows rows = kv_plane_rows(kv.n_kv, kv.head_dim, kv.format(req));
      c.row = rows.data;
      c.scale_row = rows.scale;
      const bool paged = bound && ordinal < bound->draft_home.size() &&
                         bound->draft_home[ordinal] == interfaces::KvHome::paged;
      const ObjectOwner owner = paged ? ObjectOwner{OwnerKind::drafter, st.part} : kModel;
      const uint64_t bytes = uint64_t(c.layers) * c.slots * (c.row + c.scale_row);
      c.k = add(st.name + " K", ObjectKind::kv_exact, owner, bytes, interfaces::drafter_kv_part(st.part, 0), true);
      c.v = add(st.name + " V", ObjectKind::kv_exact, owner, bytes, interfaces::drafter_kv_part(st.part, 1), true);
      if (const uint64_t prior = prior_slots(c.slots); prior > 0) {
        for (const int id : {c.k, c.v}) {
          for (int l = 0; l < c.layers; ++l) hold_prior(id, c.layer_base(l), prior * c.row);
          for (int l = 0; c.scale_row > 0 && l < c.layers; ++l) hold_prior(id, c.scale_base(l), prior * c.scale_row);
        }
      }
      d.caches.push_back(c);
    }
    if (in_.prefill && ring && !d.caches.empty()) d.tap_ring_rows = ring->draft_ring_slots;
  }

  // No "round graph" object: a decode round's CUDA graph is the driver's memory, outside every planned pool, and the
  // session already pays for it once (flyx_seq_size.unpaged_device's graph room, which the device budget takes off
  // before the walk).  An object here was priced a second time in the walk (a whole granule of held peak) and mapped a
  // pool slot nothing reads.  ObjectKind::graph stays for hand-written manifests (resource_walk, hand plans).
  void add_staging(TreeObjects& t) {
    if (in_.opts.target_weights_only) return;
    const interfaces::ManifestRequest& req = in_.req;
    if (req.gather_rows > 0) {
      uint64_t largest = 0;  // a layer's mean expert
      int top_k = 0;
      for (const auto& [p, layer] : in_.unfolded.phys_layer_nodes) {
        const ModuleNode* moe = find_child(*layer, ModuleKind::moe);
        if (!moe) continue;
        const std::vector<const WeightBlock*> experts = experts_of(*moe);
        uint64_t bytes = 0;
        for (const WeightBlock* w : experts) bytes += w->bytes;
        if (!experts.empty()) largest = std::max(largest, bytes / experts.size());
        top_k = std::max(top_k, moe->dims.top_k);
      }
      t.gather = add("expert gather buffer", ObjectKind::staging, {OwnerKind::mover, 0},
                     u(req.gather_rows) * u(top_k) * largest, 0);
    }
    if (req.ring_slots > 0) {
      t.ring = add("layer streaming ring", ObjectKind::staging, {OwnerKind::mover, 0},
                   u(req.ring_slots) * req.ring_slot_bytes, 1);
    }
  }

  // The weights of a MoE node's experts (its ModuleKind::expert children).
  static std::vector<const WeightBlock*> experts_of(const ModuleNode& moe) {
    std::vector<const WeightBlock*> out;
    out.reserve(moe.children.size());
    for (const ModuleNode& c : moe.children) {
      if (c.kind == ModuleKind::expert && !c.weights.empty()) out.push_back(&c.weights[0]);
    }
    return out;
  }

  // The experts each object of a layer of `experts` holds: as many as the request asks for, or the next fewer that
  // divide the layer evenly (the backend finds an expert's object by dividing its index by them).
  size_t group_size(size_t experts) const {
    if (in_.opts.target_weights_only) return 1;
    size_t n = size_t(std::max(in_.opts.expert_group_size > 0 ? in_.opts.expert_group_size : in_.req.expert_group, 1));
    while (experts % n) --n;
    return n;
  }

  // Room for the layers' objects and the visits' after them.
  void reserve_layers() {
    const auto groups = [&](const ModuleNode& moe) { return moe.children.size() / group_size(moe.children.size()); };
    size_t n = m_.objects.size() + in_.unfolded.phys_layer_nodes.size() * 2 + in_.unfolded.visits.size() * 4;
    for (const auto& [p, layer] : in_.unfolded.phys_layer_nodes) {
      if (const ModuleNode* moe = find_child(*layer, ModuleKind::moe)) n += groups(*moe);
    }
    if (in_.drafter) {
      for (const ModuleNode& c : in_.drafter->children) n += c.kind == ModuleKind::moe ? groups(c) : 0;
    }
    m_.objects.reserve(n);
  }

  // Layer p's experts, an object for each group of them.
  void add_experts(int p, const ModuleNode& moe, TreeObjects& t) {
    std::vector<const ModuleNode*> leaves;
    leaves.reserve(moe.children.size());
    for (const ModuleNode& c : moe.children) {
      if (c.kind == ModuleKind::expert && !c.weights.empty()) leaves.push_back(&c);
    }
    std::vector<ExpertUse>& uses = t.experts[p];
    const size_t group = group_size(leaves.size());
    uses.reserve(leaves.size() / group);
    const std::string prefix = "L" + std::to_string(p) + (group == 1 ? " expert " : " experts ");
    for (size_t at = 0; at < leaves.size(); at += group) {
      const std::span<const ModuleNode* const> members = std::span(leaves).subspan(at, group);
      const int first = members[0]->expert_index >= 0 ? members[0]->expert_index : int(at);
      const int count = int(members.size());
      uint64_t bytes = 0;
      double heat = 0.0;
      for (const ModuleNode* e : members) {
        bytes += e->weights[0].bytes;
        heat += e->weights[0].prior_heat;
      }
      std::string name = prefix + std::to_string(first);
      if (group != 1) name += "-" + std::to_string(first + count - 1);
      const int id = add(std::move(name), ObjectKind::expert_group, {OwnerKind::layer, p}, bytes, int(uses.size()));
      object(id).expert_first = uint32_t(first);
      object(id).expert_count = uint32_t(count);
      object(id).prior_heat = heat;
      uses.push_back({id, &members[0]->weights[0]});
    }
  }

  // A drafter's routed experts (an MTP's MoE: drafters::mtp_routed_experts) are an expert layer of their own past the
  // target's, grouped as a target layer's and held wherever the drafter's weights are (a prompt's manifest too, unread,
  // so that the load reserves and places them); the drafter's round alone reads them.
  void add_drafter_experts(TreeObjects& t) {
    for (const ModuleNode& c : in_.drafter->children) {
      const int p = c.physical_layer;
      if (c.kind != ModuleKind::moe || p < 0 || t.experts.count(p) || t.dense.count(p)) continue;
      add_experts(p, c, t);
      t.drafter.expert_layers.push_back(p);
    }
  }

  const ManifestInput& in_;
  ResourceManifest& m_;
};

}  // namespace

TreeObjects add_weight_objects(const ManifestInput& in, ResourceManifest& m) { return ObjectWriter(in, m).weights(); }

void add_visit_objects(const ManifestInput& in, ResourceManifest& m, TreeObjects& objects) {
  ObjectWriter writer(in, m);
  objects.visits.reserve(in.unfolded.visits.size());
  for (const UnfoldedVisit& uv : in.unfolded.visits) objects.visits.push_back(writer.visit_state(uv));
}

void add_chunk_objects(const ManifestInput& in, const ManifestDataflowEdges& edges, ResourceManifest& m,
                       TreeObjects& objects) {
  ObjectWriter writer(in, m);
  const interfaces::ManifestRequest& req = in.req;
  const bool pending = edges.has_pending_post_conv;
  const int64_t ring = objects.drafter.tap_ring_rows;
  if (!in.prefill) {
    objects.chunks.push_back(writer.chunk(0, 1, 0, req.round_rows, ring, pending));
    return;
  }
  const int pass = req.pass_rows > 0 ? std::min(req.pass_rows, req.rows) : req.rows;
  const int chunks = std::max(1, (req.rows + std::max(pass, 1) - 1) / std::max(pass, 1));
  for (int c = 0; c < chunks; ++c) {
    const int begin = c * pass;
    objects.chunks.push_back(writer.chunk(c, chunks, begin, std::min(pass, req.rows - begin), ring, pending));
  }
}

}  // namespace flyx::models::common
