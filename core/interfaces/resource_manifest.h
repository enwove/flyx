// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The resource manifest: what a model says it needs at every step of a request, in its own code, so one walk
// (core/plan/resource_walk.h) can say what must be on the card at each step.  Generic: no model, backend or kernel
// is named here; the sizes are the model's, as functions of the plan's variables (ManifestRequest).
//
// Objects and owners.  Every byte the model needs belongs to exactly one object, and every object to exactly one
// owner: weights to their physical layer (shared by its visits), KV pages and a visit's per-row results to the
// visit that produces them (readers name the object, they never copy it), a feature tap to the tapped visit, graphs
// to their region.  A step's workspace is not an object: it belongs to the step.
//
// Steps.  A step is one visit of one layer for the rows it is given (one sub-batch in layer-by-layer order, one row
// chunk in pass-by-pass order, one round in generation), or the embedding, the head or the drafter.  A step
// declares everything it reads or writes (`uses`), each a reference to the producer's object, and one workspace:
// the largest of its internal ops (they run in turn and reuse it) beside what lives through the whole layer.
#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/interfaces/kv_indexer.h"
#include "flyx/kv_storage.h"

namespace flyx::interfaces {

enum class ObjectKind {
  dense_weights,    // a physical layer's attention projections, router, norms, shortconv, loop controllers
  expert_group,     // a residency group of a layer's routed experts (today 8 experts)
  embed_weights,
  head_weights,
  drafter_weights,
  kv_exact,         // a visit's K/V pages (a sliding-window layer: its ring)
  kv_draft,         // a visit's 2-bit draft of the K/V (strata), where used
  recurrent_state,  // a visit's ShortConv window
  row_result,       // a visit's output rows (hidden) and pending post-convolution rows
  feature_tap,      // rows tapped for the drafter: read by the drafter step only
  staging,          // the mover's: expert gather buffer, layer streaming ring
  graph,            // a region's or a round's CUDA graph
};

// FLYX_RES_OWNER_*'s values.  drafter: a drafter's K/V cache in the paged slots, its index the cache's place among the
// description's drafter caches (drafter_kv_ordinal in core/interfaces/drafter_kv.h); a drafter cache the session keeps
// in its own memory is the model's.
enum class OwnerKind { model, layer, visit, region, mover, drafter };

// Lifecycle & ownership scope of a resource object declared on a ModelTree node:
//   shared  - model-global immutable weights & compiled graphs (shared across all sessions)
//   session - per-session persistent state (kv_exact, kv_draft, recurrent_state), bound via model_tree.bind(session)
//   pass    - pass-local dataflow objects (row_result, feature_tap, staging), released automatically at last consumer
enum class ObjectScope : uint8_t { shared = 0, session = 1, pass = 2 };

inline ObjectScope default_object_scope(ObjectKind kind) {
  switch (kind) {
    case ObjectKind::dense_weights:
    case ObjectKind::expert_group:
    case ObjectKind::embed_weights:
    case ObjectKind::head_weights:
    case ObjectKind::drafter_weights:
    case ObjectKind::graph:
      return ObjectScope::shared;
    case ObjectKind::kv_exact:
    case ObjectKind::kv_draft:
    case ObjectKind::recurrent_state:
      return ObjectScope::session;
    case ObjectKind::row_result:
    case ObjectKind::feature_tap:
    case ObjectKind::staging:
      return ObjectScope::pass;
  }
  return ObjectScope::shared;
}

struct ObjectOwner {
  OwnerKind kind = OwnerKind::model;
  int index = 0;  // layer: the physical layer; visit: the logical visit (0..47 on Inkling); region: its first visit;
                  // drafter: the cache's drafter ordinal
};

// These model-wide stores have a single home for the load's lifetime. The backend owns
// their placement and row/layer cache. Their bytes describe the file weights, not a second
// allocation in each session or an invitation to move them in a text pass.
enum class FixedWeightRole : uint8_t { none, ple_table, vision_encoder };

struct ResourceObject {
  int id = 0;
  std::string name;
  ObjectKind kind = ObjectKind::dense_weights;
  ObjectOwner owner;
  ObjectScope scope = ObjectScope::shared;
  uint64_t session_id = 0;  // 0: default/shared; >0: owning session id for ObjectScope::session objects
  uint64_t bytes = 0;  // the whole object, every slice of it
  int part = 0;        // distinguishes sibling objects with the same (kind, owner)
  int slices = 1;      // a row result: the sub-batches (or chunks) its rows come in; bytes covers all of them
  // Written before the request's end and needed after it (KV, recurrent state): a streamed piece is written back.
  bool persistent = false;
  // Stable cross-shape identity key owned by the model (0: auto-derived from kind, owner, and part in add_object).
  uint64_t key = 0;
  // For expert_group objects: exact routed-expert range [expert_first, expert_first + expert_count) declared by the
  // manifest/model tree so residency walks and backend binders never assume a fixed group size (0 for other kinds).
  uint32_t expert_first = 0;
  uint32_t expert_count = 0;
  // Model-declared routing prior weight summed over [expert_first, expert_first + expert_count) (0 = uniform/unknown).
  double prior_heat = 0.0;
  // Byte ranges [begin, end) already valid in host memory before step 0 of this manifest: persistent K/V and recurrent
  // state written back by earlier chunks or decode turns before a continuation prefill pass, each plane's and each
  // stacked layer's rows before the pass apart, so a pass pulls those rows alone.
  std::vector<std::pair<uint64_t, uint64_t>> prior_host_valid;
  // Fixed objects stay out of the paging walk. A session state's bytes are its minimum
  // footprint in the backend quote. A model store names the source once across all sessions.
  bool fixed = false;
  // The description state (flyx_model_desc::states index) a fixed object is the backend's allocation of; -1: none.
  int state = -1;
  FixedWeightRole fixed_role = FixedWeightRole::none;
  // A drafter's weights its context step reads (WeightBlock::read_by_context): every decode round reads them, a plain
  // one too, where the parts its draft step alone reads are read by the rounds that draft.
  bool read_by_context = false;
  // ... unless a round's context step of them may wait for a later round that drafts (WeightBlock::context_may_wait):
  // where the backend keeps a round's taps for it (flyx_backend_abilities::context_kept_rows), the rounds that draft
  // read them, and the rounds of no drafts once in so many of their rows (flyx_backend_abilities::context_read_rows).
  bool context_may_wait = false;
  // > 0 on a part of a drafter that drafts a step at a time (an MTP's, EAGLE-4's), and on the target's head where such
  // a drafter picks its drafts through it (WeightBlock::draft_reads_target_head): what each of a round's draft steps
  // reads of it (WeightBlock::draft_step_bytes, a pick's head reads as the backend binds them), its first step priced
  // in the drafter's round step beside every other part, each further one by these bytes (WorkBatch::draft_steps).
  // Scaled with bytes where the backend binds the object at another size.  0: a block drafter's part, read by its one
  // pass.
  uint64_t draft_step_bytes = 0;
  // A layer's dense weights: the bytes of its mixer's (its attention's), which a round reads before the rest, so the
  // decode dense ring copies the two apart.  The packing's own split once placed.  0: one piece.
  uint64_t lead_bytes = 0;
};

inline uint64_t default_object_key(ObjectKind kind, ObjectOwner owner, int part) {
  const uint64_t k = uint64_t(uint8_t(kind)) & 0xFFu;
  const uint64_t ok = uint64_t(uint8_t(owner.kind)) & 0xFFu;
  const uint64_t oi = uint64_t(uint32_t(owner.index)) & 0xFFFFFFu;
  const uint64_t pt = uint64_t(uint32_t(part)) & 0xFFFFFFu;
  return (k << 56) | (ok << 48) | (oi << 24) | pt;
}

inline uint64_t scoped_object_key(ObjectKind kind, ObjectOwner owner, int part, ObjectScope scope,
                                  uint64_t session_id) {
  const uint64_t base = default_object_key(kind, owner, part);
  if (scope != ObjectScope::session || session_id == 0) return base;
  // Mix session_id via splitmix64 while preserving the top kind byte so keys stay human-debuggable and disjoint
  // from session_id == 0 primary keys.
  uint64_t z = session_id + 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  z = z ^ (z >> 31);
  const uint64_t kind_bits = base & 0xFF00000000000000ull;
  return kind_bits | ((base ^ (z & 0x00FFFFFFFFFFFFFFull)) & 0x00FFFFFFFFFFFFFFull);
}

enum class Access : uint8_t { read = 1, write = 2, read_write = 3 };

// One use of a piece of an object by a step.  The piece is (object, slice): two uses of the same piece in
// consecutive steps are one copy on the card.
struct StepUse {
  int object = 0;
  int slice = 0;
  uint64_t bytes = 0;        // what must be on the card for this use
  Access access = Access::read;
  uint64_t write_bytes = 0;  // of those, what the step changes (written back when the piece lives in host memory)
  // The use reads this many bytes in place from host memory when the object is read in place (decode's experts:
  // the routed ones only); 0: `bytes`.
  uint64_t read_in_place_bytes = 0;
  // Byte offset inside the object for this use's read/live span, and separate byte offset for its written span
  // (e.g. KV reads [0, seen*row) and writes [(seen-r)*row, seen*row); row_result slice s lives at begin_of(s)*H*4).
  uint64_t offset = 0;
  uint64_t write_offset = 0;
};

enum class StepKind { layer, embed, head, drafter_context, drafter_round };
enum class ManifestPhase { prefill, decode };

// One op inside a step's workspace, for the per-op detail the audit shows; its items name the buffers the op needs.
struct WorkspaceItem {
  std::string name;
  uint64_t bytes = 0;
};

struct WorkspaceOp {
  std::string name;
  uint64_t bytes = 0;
  std::vector<WorkspaceItem> items;  // what the op's bytes are made of (they sum to `bytes`)
};

struct ResourceStep {
  StepKind kind = StepKind::layer;
  std::string name;
  int visit = -1;           // logical visit; -1 for embed, head and the drafter
  int physical_layer = -1;
  int chunk = 0;            // row chunk (pass-by-pass: a pass; layer-by-layer: an outer group)
  int slice = 0;            // sub-batch inside the chunk
  int rows = 0;
  std::vector<StepUse> uses;
  // What lives through the whole layer step beside the ops (loop messages the attention writes and the MoE reads).
  uint64_t workspace_carry_bytes = 0;
  // StepKind::drafter_round: what each draft step of a drafter that drafts a step at a time reads of the K/V it attends
  // over that the backend keeps in the sequence (ModuleNode::draft_step_kv: an MTP layer's own, over the context), from
  // device memory: the step's first draft step once, each further one by WorkBatch::draft_steps.
  uint64_t draft_step_kv_bytes = 0;
  std::vector<WorkspaceOp> workspace_ops;  // run in turn: the workspace holds the largest
  uint64_t workspace_bytes() const {
    uint64_t most = 0;
    for (const auto& op : workspace_ops) most = op.bytes > most ? op.bytes : most;
    return workspace_carry_bytes + most;
  }
  // Absolute KV position of the step's first row: the session's tokens before the request plus the rows before this
  // slice, from the same StepContext the step's KV spans come from, so every visit of one slice carries the same
  // value.  -1: not stated (a hand-built or synthetic manifest), and pricing keeps its own estimate; 0 is a real start
  // (a fresh prompt).  On a decode step it is the manifest's own (built at the request's context), and pricing uses
  // the caller's live context instead.
  int64_t pos_begin = -1;
  ManifestPhase phase = ManifestPhase::prefill;  // meaningful only where pos_begin is stated
  bool stated_prefill() const { return pos_begin >= 0 && phase == ManifestPhase::prefill; }
  // The native indexer this visit's attention reads its exact K/V by (an index into ResourceManifest::kv_indexers):
  // the model's math, whatever the cache's home, and never the optional low-bit copy (kv_draft).  -1: the step reads
  // every K/V position it sees.
  int kv_indexer = -1;
  // Target cache ordinal in SessionKvGeometry, independent of the physical layer and visit.
  // A synthetic manifest can leave it unknown if it cannot distinguish cache homes.
  int indexed_cache = -1;
};

struct ResourceManifest {
  std::vector<ResourceObject> objects;
  std::vector<ResourceStep> steps;
  int visits = 0;  // logical visits in one execution of the layers (Inkling: 48)
  int add_object(ResourceObject o) {
    o.id = int(objects.size());
    o.scope = default_object_scope(o.kind);
    if (o.scope != ObjectScope::session) o.session_id = 0;
    if (o.key == 0) o.key = scoped_object_key(o.kind, o.owner, o.part, o.scope, o.session_id);
    objects.push_back(std::move(o));
    return objects.back().id;
  }
  // Fixed objects (ResourceObject::fixed), apart from `objects` so that nothing which walks, prices,
  // places or maps `objects` ever sees them.  Their ids number this list (0..n-1), never `objects`; a StepUse never
  // names one.  Keys share one space with `objects` (no key in both).
  std::vector<ResourceObject> fixed_objects;
  int add_fixed_object(ResourceObject o) {
    o.id = int(fixed_objects.size());
    o.fixed = true;
    o.scope = default_object_scope(o.kind);
    o.persistent = true;
    if (o.scope != ObjectScope::session) o.session_id = 0;
    if (o.key == 0) o.key = scoped_object_key(o.kind, o.owner, o.part, o.scope, o.session_id);
    fixed_objects.push_back(std::move(o));
    return fixed_objects.back().id;
  }
  void add_fixed_weight(FixedWeightRole role, uint64_t bytes, std::string name) {
    ResourceObject o;
    o.name = std::move(name);
    o.kind = ObjectKind::dense_weights;
    o.owner = {OwnerKind::model, 0};
    o.fixed_role = role;
    o.part = int(role);
    o.bytes = bytes;
    add_fixed_object(std::move(o));
  }
  // Only session state counts against the session's own quote.
  uint64_t fixed_floor_bytes() const {
    uint64_t sum = 0;
    for (const ResourceObject& o : fixed_objects)
      if (o.scope == ObjectScope::session) sum += o.bytes;
    return sum;
  }
  // Non-empty: the model refuses this request (its first reason) and states no objects or steps for it.  Empty with no
  // objects: the model declares no manifest.  Nothing is priced, walked or published from a refused manifest.
  std::string refusal;
  // The native K/V indexers (KvIndexerSpec::native) the visits' attention reads by, each distinct selection once; a
  // step names its own (ResourceStep::kv_indexer).  Layers of one model may differ (budgets per layer) or have none.
  std::vector<KvIndexerSpec> kv_indexers;
  const KvIndexerSpec* kv_indexer_of(const ResourceStep& st) const {
    return st.kv_indexer >= 0 && size_t(st.kv_indexer) < kv_indexers.size() ? &kv_indexers[size_t(st.kv_indexer)]
                                                                            : nullptr;
  }
  // The smallest visible count at which a native indexer of this manifest reads fewer positions than it sees
  // (KvIndexerSpec::sparse_from_tokens), the dense prefix a session's hosted cells keep on the device; 0: none.
  int64_t native_sparse_from_tokens() const {
    int64_t from = 0;
    for (const KvIndexerSpec& s : kv_indexers) {
      const int64_t f = s.native ? s.sparse_from_tokens() : 0;
      if (f > 0) from = from == 0 ? f : std::min(from, f);
    }
    return from;
  }
};

// The plan's variables a manifest's sizes depend on.
enum class ManifestOrder { pass_by_pass, layer_by_layer };

// Where a bound session keeps one of the target's K/V caches: the values of FLYX_KV_HOME_* (ABI 113 seq_kv_geometry's
// homes, checked in core/interfaces/model_tree.h).  unknown (0, never written there): not stated, which a bound
// geometry refuses.
enum class KvHome { unknown, paged, arena, hosted_qsa, tiered };

// What a successful dry quote (ABI 113 seq_kv_geometry) settled about the paged K/V slots for this session
// (flyx_seq_layout::paged_kv).  unknown (0, never written by a quote): not stated -- a handmade or static geometry,
// compatible with the legacy publishing behaviour.  off: the quote was FLYX_PAGED_KV_OFF, so the session never
// takes the slots: its K/V lives in its own memory, already priced by that quote.  Only the off fact is frozen;
// a live/owner quote publishes exactly as unknown does (its homes already say paged where they bind).  The fact is
// never inferred from the homes (all arena) or from flyx_seq_size::paged == 0, which other quotes also produce.
enum class PagedKvMode : uint8_t { unknown, off };

// The K/V geometry the backend gave one bound session (ABI 113 flyx_seq_size::{kv_cap, rows_cap, wide_rows} and
// seq_kv_geometry's homes), read from the session's build rather than recomputed from a request, so that every
// manifest of the session (any phase, pass, sub-batch or round width) sizes its caches alike.
struct SessionKvGeometry {
  // Positions a full (linear) K/V cache of the session holds: the context and the rows a round writes past it (CUDA
  // flyx_seq::cap).  It also sizes the packed 2-bit Strata copy (op_sizing::kv_draft_layout(kv_cap)).
  int64_t kv_cap = 0;
  // The most rows a prompt pass writes into the session's rings (CUDA flyx_seq::rows_cap; layer by layer, a
  // sub-pass's); INT32_MAX where nothing bounds a pass (no window cache is then a ring).
  int rows_cap = 0;
  // Rows of the session's widest round (CUDA flyx_bmodel::wide_rows).
  int wide_rows = 0;
  // Slots the block drafter actually retains. A flat cache needs every row of each pass.
  int draft_ring_slots = 0;
  // One entry per K/V cache the target reads, in the ABI 90 per-cache order (flyx_seq_layout's per-cache arrays).  An
  // index is a cache, never a physical layer or a visit.
  std::vector<KvHome> cache_home;
  // One entry per drafter K/V cache, by its drafter ordinal (core/interfaces/drafter_kv.h): paged where it binds the
  // FLYX_RES_OWNER_DRAFTER planes, arena where the session keeps it in its own memory.  Empty: every drafter cache is
  // the session's own (a backend without the slots).
  std::vector<KvHome> draft_home;
  // The slots mode the successful FLYX_PAGED_KV_OFF dry quote settled (see PagedKvMode); unknown keeps the legacy
  // behaviour (visit objects published).  Part of the geometry's identity (core/plan/kv_geometry_key.h).
  PagedKvMode paged_kv_mode = PagedKvMode::unknown;
  bool paged_kv_off() const { return paged_kv_mode == PagedKvMode::off; }

  // ---- A price, not layout: never part of the geometry's identity (core/plan/kv_geometry_key.h compares and interns
  // the fields above only, so a new quote rebinds nothing; planner caches key the price apart, kv_price_hash) ----
  // What the session's hosted caches (KvHome::hosted_qsa: device cells, every position in host memory, no manifest
  // object) fetch from host memory, all of them together, for one row past the native indexers' dense prefix
  // (ResourceManifest::native_sparse_from_tokens): the backend's own quote of the session (ABI 74
  // flyx_seq_size::qsa_round_bytes for a decode round's row, qsa_prompt_bytes for a prompt row; its packed store and
  // cell reuse included).  0 is an answer (nothing fetched), never "unknown": the raw K/V is never priced instead.
  uint64_t hosted_round_row_bytes = 0;
  uint64_t hosted_prompt_row_bytes = 0;
  bool has_hosted_cache() const {
    return std::find(cache_home.begin(), cache_home.end(), KvHome::hosted_qsa) != cache_home.end();
  }
  // ---- Neither identity nor price: the dry build's own quote of the session (flyx_seq_size.unpaged_device and .host,
  // read with the geometry, core/exec/seq_geometry.h), what the session allocates outside the paged slots.  It already
  // pays for the manifest's fixed objects (ResourceManifest::fixed_objects), which fixed_objects_quote_refusal holds
  // their floor to.  0 both: not stated (a handmade geometry, or a backend that sizes no session: cpu_ref). ----
  uint64_t own_device_bytes = 0;
  uint64_t own_host_bytes = 0;
  // The bytes the hosted caches fetch for the rows at positions [pos, pos + rows): each row at or past `dense_prefix`
  // (the rows before it run dense on device cells; 0: every row fetches) at the decode or the prompt quote.  The old
  // chooser's clamp(length - qsa_sink, 0, R) and after_sink, counted once for the whole model, never per layer.
  double hosted_fetch_bytes(int64_t dense_prefix, int64_t pos, int64_t rows, bool decode) const {
    const uint64_t per_row = decode ? hosted_round_row_bytes : hosted_prompt_row_bytes;
    if (per_row == 0 || rows <= 0 || !has_hosted_cache()) return 0.0;
    pos = std::max<int64_t>(pos, 0);
    const int64_t from = std::max(pos, std::max<int64_t>(dense_prefix, 0));
    const int64_t fetched = from - pos >= rows ? 0 : rows - (from - pos);
    return double(per_row) * double(fetched);
  }
};

// Why a geometry stating FLYX_PAGED_KV_OFF cannot be honoured: "" when it can.  An OFF session's caches live in its
// own memory (arena, hosted QSA cells or tiers), never in the slots, so a paged home contradicts the quote.
inline std::string paged_kv_off_refusal(const SessionKvGeometry& g) {
  if (!g.paged_kv_off()) return "";
  const auto refusal = [](const std::string& cache) {
    return "bound K/V geometry: " + cache +
           " is paged, contradicting the FLYX_PAGED_KV_OFF quote that settled this session (it never takes the slots)";
  };
  for (size_t i = 0; i < g.cache_home.size(); ++i)
    if (g.cache_home[i] == KvHome::paged) return refusal("cache " + std::to_string(i));
  for (size_t i = 0; i < g.draft_home.size(); ++i)
    if (g.draft_home[i] == KvHome::paged) return refusal("drafter cache " + std::to_string(i));
  return "";
}

// Fixed states and fixed model stores have separate payers. They share the identity
// space with movable objects but must never also appear in the walk.
inline std::string fixed_objects_refusal(const ResourceManifest& m) {
  for (const ResourceObject& o : m.objects)
    if (o.fixed) return "object " + std::to_string(o.id) + " (" + o.name + ") is fixed but listed among the planned "
                        "objects: a fixed allocation cannot also be planned";
  std::vector<uint64_t> keys;
  keys.reserve(m.objects.size() + m.fixed_objects.size());
  for (const ResourceObject& o : m.objects) keys.push_back(o.key);
  for (size_t i = 0; i < m.fixed_objects.size(); ++i) {
    const ResourceObject& o = m.fixed_objects[i];
    const std::string at = "fixed object " + std::to_string(i) + " (" + o.name + ")";
    if (!o.fixed) return at + ": not marked fixed";
    if (o.id != int(i)) return at + ": id " + std::to_string(o.id) + " outside its list's numbering";
    if (o.fixed_role != FixedWeightRole::none) {
      if ((o.fixed_role != FixedWeightRole::ple_table && o.fixed_role != FixedWeightRole::vision_encoder) ||
          o.scope != ObjectScope::shared || o.session_id != 0 || o.kind != ObjectKind::dense_weights ||
          o.owner.kind != OwnerKind::model || o.owner.index != 0 || o.state != -1 || o.bytes == 0 ||
          !o.persistent || o.part != int(o.fixed_role) || o.key != default_object_key(o.kind, o.owner, o.part))
        return at + ": invalid fixed model weight";
      keys.push_back(o.key);
      continue;
    }
    if (o.scope != ObjectScope::session) return at + ": not the session's (a state lives and dies with it)";
    if (!o.persistent) return at + ": not persistent (the session keeps it across requests)";
    if (o.state < 0) return at + ": names no description state (the backend's allocation it stands for)";
    keys.push_back(o.key);
  }
  std::sort(keys.begin(), keys.end());
  if (std::adjacent_find(keys.begin(), keys.end()) != keys.end())
    return "an object key named twice among the planned and fixed objects";
  return "";
}

// Why the session's own quote cannot hold a manifest's fixed objects: "" when it can, or when the geometry states no
// quote (own_device_bytes and own_host_bytes 0).  The fixed objects are paid by that quote alone, so their floor past it
// means the quote leaves a state out (or the model's floor is wrong): either way one of them would be unpaid.
inline std::string fixed_objects_quote_refusal(const ResourceManifest& m, const SessionKvGeometry* g) {
  if (!g || (g->own_device_bytes == 0 && g->own_host_bytes == 0)) return "";
  const uint64_t floor = m.fixed_floor_bytes();
  const uint64_t own = g->own_device_bytes + g->own_host_bytes;
  if (floor <= own) return "";
  return "fixed objects: their floor " + std::to_string(floor) + " B is past the session's own quote " +
         std::to_string(own) + " B (unpaged_device " + std::to_string(g->own_device_bytes) + " + host " +
         std::to_string(g->own_host_bytes) + "), which alone pays for them";
}

struct ManifestRequest {
  ManifestPhase phase = ManifestPhase::prefill;
  ManifestOrder order = ManifestOrder::pass_by_pass;
  int rows = 0;             // prefill: tokens the request puts through the layers
  int pass_rows = 0;        // prefill: rows of one pass (chunk); 0: all of them
  int sub_rows = 0;         // layer-by-layer: rows of one sub-batch; 0: the pass's
  int64_t context = 0;      // KV positions the sessions holds at the end of the request (cap)
  int64_t pos_begin = 0;    // prefill: starting KV position for this pass (0 for fresh prompt; >0 for continuation chunks/turns)
  // Prefill: where the prompt begins whose passes, up to this one, share its bind: the K/V spans also hold every
  // position those passes read (a sliding window's earlier rows).  -1: this pass's own reads.
  int64_t prompt_begin = -1;
  uint64_t session_id = 0;  // 0: primary/default session; >0: session id stamped onto ObjectScope::session objects
  int round_rows = 0;       // decode: rows of one round (width + 1)
  bool speculation = false; // a drafter takes part (feature taps exist; the drafter is a step)
  bool kv_draft = false;    // session may declare a KV indexer (e.g. Strata 2-bit draft) on global layers
  bool kv_indexed = false;  // this pass/round actively runs indexed sparse attention (reads kv_draft + sparse kv_exact)
  kv_storage::KvFormat kv_format = kv_storage::KvFormat::fp8;  // global layers' exact K/V format
  int expert_group = 8;     // experts a residency group holds
  int graph_kernel_nodes = 0;  // plan key only, graph storage is in flyx_seq_size.unpaged_device
  // The mover's staging, as the plan sizes it (objects of the mover, priced like any other).
  int gather_rows = 0;         // rows of the expert gather buffer (decode): rows x top_k experts of the largest layer
  int ring_slots = 0;          // layer streaming ring: slots ...
  uint64_t ring_slot_bytes = 0;  // ... of this many bytes
  // The bound session's K/V geometry (BoundModelTree::make_request passes its binding's).  Null: an unbound static
  // tree or a synthetic request; caches are sized from `context` and `round_rows` as before (KvCache::context_cap).
  // Set: every K/V cache, its 2-bit draft and its ring are sized from it alone, and a generator refuses a geometry
  // with no kv_cap, rows_cap or wide_rows, a cache_home short of the caches it declares or naming one unknown, or one
  // too small for the request (kv_geometry_refusal in core/interfaces/model_tree.h).  A geometry whose quote was
  // FLYX_PAGED_KV_OFF (paged_kv_mode) states no visit K/V, draft or recurrent objects at all: the quote priced them
  // in the session's own memory already.
  std::shared_ptr<const SessionKvGeometry> kv_geometry;
};

}  // namespace flyx::interfaces
