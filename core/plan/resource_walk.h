// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The walk: a pure function over a model's resource manifest (core/interfaces/resource_manifest.h) and a placement
// of its objects.  It goes through the steps in execution order and says, for each one, what is live on the card (by
// object and owner), what crosses PCIe before and after it, which pieces to pull for the next step, which to release,
// and which to write back; then the peak step and the peak bytes.  Peak = the largest step, not the sum of what
// exists.  It knows no model, backend or kernel.
//
// A piece is (object, slice): what one use touches.  Placements:
//   resident   on the card for the whole walk, the object's bytes once.
//   streamed   in host memory; a run of consecutive steps that use the piece pulls in only the part of its read
//              union that was host-valid before the run (written back by an earlier run, or read before the run's
//              first write) and allocates the rest on the device at the run's first step with no H2D — growing
//              KV and ShortConv state are produced during the run, so no host copy of them can exist at its start.
//              The run releases every interval it mapped; a run that wrote the piece writes it back first (D2H).
//   lent       on the card from its first use to its last, no PCIe: lent from the pool between layers.
//   host_read  never on the card; each use reads its bytes in place over PCIe.
// A streamed piece used again later is released and pulled again (`hold_between_uses` 0) or held (1): the walk
// lists both costs in `gaps` so the planner can choose.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "flyx/backend_abi.h"

namespace flyx::plan {

struct PoolLayout;
struct StreamArenaPlan;
class WalkIndex;

enum class Keep : uint8_t { resident, streamed, lent, host_read };

// Single-copy vs streaming ownership policy per object (M3 unified 3-tier pools):
//   single_copy             object lives in exactly ONE physical tier (VRAM xor Pinned xor Pageable); a Keep::resident
//                           object releases its host backing after H2D (0 bytes in Pinned/Pageable) and D2H-saves on
//                           phase-boundary eviction via execute_seesaw_transition.
//   keep_host_for_streaming object retains its host copy while GPU holds transient streaming copies (prefill's 2-layer
//                           streaming window: read-only H2D, 0 weight D2H inside the inner pass loop).
enum class OwnershipPolicy : uint8_t { single_copy = 0, keep_host_for_streaming = 1 };

struct WalkPlan {
  std::vector<Keep> keep;                      // per object id
  std::vector<uint8_t> hold_between_uses;      // per object id (empty: release between runs)
  int pull_ahead = 1;                          // how many steps ahead to issue H2D pulls (>= 1)
  std::vector<uint8_t> host_pageable;          // per object id (empty: all pinned): host copy lives in pageable RAM,
                                               // staged into the pinned ring before its pull (one CPU copy thread)
  std::vector<uint8_t> host_file_backed;       // per object id (empty: private RAM): host copy maps file bytes verbatim,
                                               // allocating zero private pageable RAM (still counts in pageable_bytes)
  int stage_ahead = 0;                         // steps before the pull issue to stage pageable pieces (0 = pull_ahead)
  std::vector<uint8_t> moves_off_device_in_other_phase;  // per object id (empty: single-phase): 1 if another plan in
                                                         // the session (e.g. decode layout) moves this object off GPU
  std::vector<uint8_t> compute_target;         // per object id (empty: derive from keep): flyx_res_compute_target
  std::vector<OwnershipPolicy> ownership;      // per object id (empty: legacy keep_host behavior)
  std::vector<int8_t> host_tier;               // per object id (empty: derive from keep/ownership/host_pageable): flyx_res_host_tier
  std::vector<flyx_cold_split> cold_splits;  // physical layer, independent of manifest object numbering
  bool disable_own_graphs = false;           // planner lent graph_room.own to weights instead of capturing own graphs
};

// The plan left this object's host tier to the session (host_tier says nothing of it).
inline bool host_tier_open(const WalkPlan& wp, size_t id) {
  return id >= wp.host_tier.size() || wp.host_tier[id] == int8_t(FLYX_RES_HOST_UNSPECIFIED);
}
// Whether this object's host copy lies in pageable RAM: where host_tier says, else where host_pageable does.
inline bool host_copy_pageable(const WalkPlan& wp, size_t id) {
  if (!host_tier_open(wp, id)) return wp.host_tier[id] == int8_t(FLYX_RES_HOST_PAGEABLE);
  return id < wp.host_pageable.size() && wp.host_pageable[id] != 0;
}

// Floor placement: every host-backed object streamed (pull before use, release after; write-back only changed);
// device-only kinds (`graph` -> resident, `staging` -> lent) stay on device without host pulls.
WalkPlan floor_plan(const interfaces::ResourceManifest& m);

struct Piece {
  int object = 0;
  int slice = 0;
  uint64_t bytes = 0;
  uint64_t offset = 0;
  bool operator==(const Piece&) const = default;
};

struct LiveItem {
  int object = -1;  // -1: the step's workspace
  int slice = 0;
  interfaces::ObjectKind kind = interfaces::ObjectKind::dense_weights;
  interfaces::ObjectOwner owner;
  Keep how = Keep::resident;
  bool prefetch = false;  // on the card for the next step, not this one
  uint64_t bytes = 0;
};

struct StepWalk {
  uint64_t live_bytes = 0;        // logical bytes live during the step (resident + lent + streamed + prefetch + ws)
  uint64_t arena_live_bytes = 0;  // physical VRAM need with the transient arena mapped once (resident + lent + arena [+ ws if outside])
  uint64_t held_bytes = 0;        // exact granule-rounded VRAM held by PagePool at this step (matches PagedRuntime::load_plan sim)
  uint64_t resident_bytes = 0, lent_bytes = 0, streamed_bytes = 0, prefetch_bytes = 0, workspace_bytes = 0;
  uint64_t streamed_padding_bytes = 0;  // part of streamed_bytes kept for linear addressing, never transferred
  uint64_t h2d_before = 0;       // pulled before the step (copied during the step before)
  uint64_t d2h_after = 0;        // written back after it
  uint64_t host_read_bytes = 0;  // read in place over PCIe during it
  uint64_t host_read_expert_bytes = 0;  // of those, expert groups' (PrefillStepSpeeds::pass_expert_read_bytes_per_ms)
  std::vector<Piece> pull_for_next;  // pieces the next step reads from host (H2D)
  std::vector<Piece> allocate;       // write-only or lent pieces mapped at this step with no H2D
  std::vector<Piece> release;        // pieces that leave the card after this step
  std::vector<Piece> write_back;     // pieces of host-resident objects this step changed (D2H before release)
  std::vector<Piece> release_host;   // whole objects whose host backing is freed after this step (non-persistent, last use)
  std::vector<Piece> stage;          // pageable pieces to copy into the pinned staging ring at this step (CPU thread)
  double stage_ms = 0.0;             // priced stage time at this step (WalkOptions::stage_bw_bytes_per_ms)
  std::vector<LiveItem> live;        // when WalkOptions::detail
  // VMM mapping counts and priced time under uniform 1-granule pool handles (populated when WalkOptions::vmm is set).
  uint32_t vmm_map_calls = 0;
  uint32_t vmm_unmap_calls = 0;
  uint32_t vmm_access_calls = 0;
  uint32_t vmm_mapped_granules = 0;
  uint32_t vmm_unmapped_granules = 0;
  uint32_t vmm_access_granules = 0;
  double vmm_overhead_ms = 0.0;
};

// A streamed piece used at steps `from` and `to` with none between: hold it (live_steps steps of its bytes held)
// or release it and pull it again (h2d bytes, and d2h if it was written).
struct ReuseGap {
  Piece piece;
  int from = 0, to = 0;
  uint64_t hold_byte_steps = 0;
  uint64_t repull_h2d = 0, repull_d2h = 0;
};

// Backend-supplied measured per-granule VMM costs (uniform 1-granule PagePool handles; on WDDM cuMemUnmap and
// cuMemSetAccess scale linearly with granule count rather than call count). All fields must be > 0 when supplied.
struct VmmCostModel {
  uint64_t granule_bytes = 0;
  double map_ms_per_granule = 0.0;
  double unmap_ms_per_granule = 0.0;
  double access_ms_per_granule = 0.0;

  bool valid() const {
    return granule_bytes > 0 && map_ms_per_granule > 0.0 && unmap_ms_per_granule > 0.0 &&
           access_ms_per_granule > 0.0;
  }
};

struct WalkOptions {
  bool detail = false;  // fill StepWalk::live
  std::optional<VmmCostModel> vmm;  // nullopt: VMM overhead unpriced; when set, must be valid()
  // Bitmask of interfaces::ObjectKind included in the streaming arena (bit k = 1u << uint32_t(kind)).
  // Bit 12 (kWorkspaceClassBit) gates per-step workspace. Defaults to ~0u (all kinds); pass the backend's
  // active_classes_mask so walk() sizes the exact arena the backend maps.
  uint32_t stream_arena_kind_mask = ~0u;
  // Pack per-step workspace [s, s] into the same pre-mapped transient arena (false for decode plans).
  bool include_workspace_in_arena = true;
  // Pack prefill Keep::lent lifetimes (e.g. run c's non-evicting row_result slices) into the same pre-mapped
  // transient arena so allocate/release issue zero per-step cuMemMap/cuMemUnmap calls (false for decode plans).
  bool include_lent_in_arena = false;
  // Granule size for computing granule-rounded held_peak_bytes when `vmm` is nullopt (default 2 MiB CUDA VMM granule).
  uint64_t held_granule_bytes = 2ull << 20;
  // A decode plan: the rows and taps lives_in_decode_seq_allocation() names sit in the sequence's unpaged allocation
  // (already deducted via seq_size.unpaged_device; fixed addresses for CUDA graphs, never mapped through ObjectTable),
  // so held_peak_bytes leaves them out whatever their Keep (resident spans and lent pieces alike), as
  // PagedRuntime::load_plan does.  The state the session holds (held_by_session) is no piece of any plan, in any phase.
  bool exclude_decode_lent_rows = false;
  // Pack Keep::resident weight objects 256B-aligned inside the shared phase pool alongside stream_arena_bytes (rounded
  // once to held_granule_bytes, matching PagedRuntime::build_decode_pool_layout) instead of charging one 2 MiB VMM
  // granule per small per-expert object.
  bool pack_resident_weights_in_pool = false;
  // Measured pageable->pinned staging bandwidth in bytes/ms (one CPU copy thread saturates DRAM bandwidth:
  // 27,700,000 B/ms = 27.7 GB/s measured on the home DDR5-6000 box). 0 = stage time unpriced; < 0 refused.
  // Callers pass a load-time measurement or per-machine table entry, never a hard-coded constant in core.
  double stage_bw_bytes_per_ms = 0.0;
  // Carried prefill row buffers packed at [0, align_up(carried_prefill_bytes, 256)) inside the pre-mapped streaming
  // arena (0 for decode plans or backends that keep carried prefill outside DevicePool).
  uint64_t carried_prefill_bytes = 0;
  // The pinned stage ring the passes before this one used (0: none).  The walk sizes its ring with
  // kept_stage_ring_bytes, so a pass whose need that ring holds keeps it instead of page-locking a new one.
  uint64_t stage_ring_floor_bytes = 0;
};

// The pinned stage ring a pass takes, given its own need and the ring the passes before it used (`held`, 0: none).
// Page-locking a ring of gigabytes takes seconds, and each prompt's need moves by a few percent, so a held ring that
// covers the need is kept while it is at most twice the need.  A new ring next to a held one gets an eighth of the
// need as slack, so the next prompt's slightly larger need fits too.  The walk counts the returned size in the pinned
// peak, so the planner prices the slack and places the pinned weights around it.
uint64_t kept_stage_ring_bytes(uint64_t need, uint64_t held);

struct WalkResult {
  std::vector<StepWalk> steps;
  std::vector<Piece> pull_before_first;  // the first step's pieces: nothing runs before them
  std::vector<Piece> stage_before_first;  // pageable pieces to stage before the first pull (same timing as pull_before_first)
  // Sparse active byte spans for Keep::resident and Keep::host_read persistent state objects (kv_exact, kv_draft,
  // recurrent_state) whose step uses cover a strict subset of [0, o.bytes). Empty for whole-object pins.
  std::vector<Piece> resident_spans;
  double stage_ms_total = 0.0;
  uint64_t stage_ring_bytes = 0;  // pinned staging ring capacity covering peak live staged pieces and wrap; in pinned peak
  uint64_t stage_ring_floor_bytes = 0;  // WalkOptions::stage_ring_floor_bytes the ring was sized with
  uint64_t pageable_bytes = 0;          // whole-object bytes whose host copies live in pageable RAM (total logical bytes)
  uint64_t private_pageable_bytes = 0;  // pageable host bytes backed by private allocations (not file mapping; checked vs RAM)
  uint64_t host_pageable_peak_bytes = 0; // simultaneous peak live pageable-host bytes across all steps (3-tier accounting)
  std::vector<ReuseGap> gaps;
  int peak_step = -1;
  uint64_t peak_bytes = 0;
  uint64_t stream_arena_bytes = 0;         // pre-mapped transient arena size (carried + streamed + workspace when packed)
  uint64_t carried_prefill_bytes = 0;      // reserved [0, carried_prefill_bytes) prefix in stream_arena_bytes
  uint64_t peak_streamed_bytes = 0;        // streamed-only lower bound: max_s (streamed_bytes + prefetch_bytes)
  uint64_t peak_transient_bytes = 0;       // combined transient lower bound: max_s (streamed + prefetch + workspace_in_arena)
  uint64_t arena_packing_waste_bytes = 0;  // stream_arena_bytes - peak_transient_bytes
  uint64_t arena_peak_bytes = 0;           // unrounded peak VRAM need with the transient arena mapped once
  int arena_peak_step = -1;
  uint64_t held_peak_bytes = 0;            // granule-rounded held VRAM peak matching PagedRuntime::load_plan Phase 4a
  int held_peak_step = -1;
  // A decode plan's pageable expert stage, beside the pool above: never computed by walk() (0), set by the planner
  // that placed the plan (core/plan/pageable_stage.h decode_pageable_stage_bytes); admitted with walk_device_need.
  uint64_t pageable_stage_bytes = 0;
  uint64_t host_bytes_ever_needed = 0;  // sum over objects that ever need host backing (NOT the live peak: see below)
  uint64_t other_phase_host_bytes = 0;  // resident objects forced to keep a host copy because another phase moves them off GPU
  uint64_t host_peak_bytes = 0;         // peak live host-backed bytes at any step (the pinned-pool sizing number)
  int host_peak_step = -1;
  std::array<uint64_t, 12> host_peak_by_kind{};  // host_peak_bytes at host_peak_step, indexed by ObjectKind
  uint64_t resident_bytes = 0;  // objects resident for the whole walk
  uint64_t h2d_total = 0, d2h_total = 0, host_read_total = 0;
  uint64_t vmm_map_calls_total = 0;
  uint64_t vmm_unmap_calls_total = 0;
  uint64_t vmm_access_calls_total = 0;
  uint64_t vmm_mapped_granules_total = 0;
  uint64_t vmm_unmapped_granules_total = 0;
  uint64_t vmm_access_granules_total = 0;
  double vmm_overhead_total_ms = 0.0;
  bool valid = true;
  const char* error = nullptr;
};

// The device pool a walk holds at its peak: the granule-rounded held peak, else the arena peak (a walk without held
// accounting), else the logical peak.  walk_device_need (core/plan/pageable_stage.h) adds the decode stage beside it.
inline uint64_t walk_pool_need(const WalkResult& w) {
  return w.held_peak_bytes > 0 ? w.held_peak_bytes : (w.arena_peak_bytes > 0 ? w.arena_peak_bytes : w.peak_bytes);
}

// The pinned stage ring a walk page-locks: none when it keeps the ring the passes before it used.
inline uint64_t walk_stage_ring_alloc_bytes(const WalkResult& w) {
  return w.stage_ring_bytes == w.stage_ring_floor_bytes ? 0 : w.stage_ring_bytes;
}

// The VRAM a walk holds: its held peak, else its arena peak.
inline uint64_t walk_held_vram(const WalkResult& w) {
  return w.held_peak_bytes > 0 ? w.held_peak_bytes : w.arena_peak_bytes;
}

// Walks one placement of the indexed manifest.  The manifest overload indexes it for this walk only: a caller with
// several placements of one manifest builds the index itself.
WalkResult walk(const WalkIndex& index, const WalkPlan& plan, const WalkOptions& options = {});
WalkResult walk(const interfaces::ResourceManifest& manifest, const WalkPlan& plan, const WalkOptions& options = {});

// True for state the session keeps in its own memory in every phase, never a plane of the paged slots: kv_exact or
// recurrent_state owned neither by a target visit nor by a drafter's paged planes (OwnerKind::drafter) -- a drafter
// cache the session holds itself (OwnerKind::model), its other state.  walk() gives it no piece and no resident bytes
// whatever its Keep, and flatten_resource_plan lends it with nothing to lend.  The backend states the same rule
// (backends/cuda/runtime/paged/object_table.h held_by_sequence).
bool held_by_session(interfaces::ObjectKind kind, interfaces::OwnerKind owner);

// True for a drafter cache's paged planes (kv_exact owned by OwnerKind::drafter): every drafted round reads and writes
// them at the addresses its graphs hold, and the slots commit only the rows in use, so every plan the planner makes
// keeps them on the card (floor_plan, every decode layout, a prompt's).
bool always_resident(interfaces::ObjectKind kind, interfaces::OwnerKind owner);

// True for an object a decode plan keeps in the sequence's unpaged allocation rather than the paged device pool:
// row_result, feature_tap, and the state the session holds (held_by_session).  The one rule walk()
// (WalkOptions::exclude_decode_lent_rows), the backend's publish simulation and its plan translation share.
bool lives_in_decode_seq_allocation(interfaces::ObjectKind kind, interfaces::OwnerKind owner);

// C strings kept one after another in one buffer: a plan names every object of its manifest, ~10^4 on a model with many
// experts.  emplace_back moves them; get pointers once the list is complete.
class NameList {
 public:
  void reserve(size_t names, size_t bytes) {
    begin_.reserve(names);
    text_.reserve(bytes);
  }
  void emplace_back(std::string_view name) {
    begin_.push_back(uint32_t(text_.size()));
    text_.insert(text_.end(), name.begin(), name.end());
    text_.push_back('\0');
  }
  size_t size() const { return begin_.size(); }
  const char* operator[](size_t i) const { return text_.data() + begin_[i]; }

 private:
  std::vector<uint32_t> begin_;
  std::vector<char> text_;
};

// Owning flat C-ABI representation of a manifest + walk result for ABI 124 explicit resource operations
// (reserve_resources, place_weights, enter_prefill, enter_decode).
struct FlatResourcePlan {
  NameList names;
  std::vector<flyx_res_object> objects;
  std::vector<flyx_res_step> steps;
  std::vector<flyx_res_piece> pull_before_first;
  std::vector<flyx_res_piece> pieces;
  std::vector<flyx_res_piece> stage_before_first;
  std::vector<flyx_res_slot> resident_slots;
  std::vector<int32_t> clobbers;
  std::vector<flyx_res_piece> resident_spans;
  std::vector<flyx_cold_split> cold_splits;
  bool is_decode = false;
  flyx_res_pass_plan header{};

  FlatResourcePlan() = default;
  FlatResourcePlan(const FlatResourcePlan& o)
      : names(o.names),
        objects(o.objects),
        steps(o.steps),
        pull_before_first(o.pull_before_first),
        pieces(o.pieces),
        stage_before_first(o.stage_before_first),
        resident_slots(o.resident_slots),
        clobbers(o.clobbers),
        resident_spans(o.resident_spans),
        cold_splits(o.cold_splits),
        is_decode(o.is_decode),
        header(o.header) {
    rebind_pointers();
  }
  FlatResourcePlan(FlatResourcePlan&& o) noexcept
      : names(std::move(o.names)),
        objects(std::move(o.objects)),
        steps(std::move(o.steps)),
        pull_before_first(std::move(o.pull_before_first)),
        pieces(std::move(o.pieces)),
        stage_before_first(std::move(o.stage_before_first)),
        resident_slots(std::move(o.resident_slots)),
        clobbers(std::move(o.clobbers)),
        resident_spans(std::move(o.resident_spans)),
        cold_splits(std::move(o.cold_splits)),
        is_decode(o.is_decode),
        header(o.header) {
    rebind_pointers();
  }
  FlatResourcePlan& operator=(const FlatResourcePlan& o) {
    if (this == &o) return *this;
    names = o.names;
    objects = o.objects;
    steps = o.steps;
    pull_before_first = o.pull_before_first;
    pieces = o.pieces;
    stage_before_first = o.stage_before_first;
    resident_slots = o.resident_slots;
    clobbers = o.clobbers;
    resident_spans = o.resident_spans;
    cold_splits = o.cold_splits;
    is_decode = o.is_decode;
    header = o.header;
    rebind_pointers();
    return *this;
  }
  FlatResourcePlan& operator=(FlatResourcePlan&& o) noexcept {
    if (this == &o) return *this;
    names = std::move(o.names);
    objects = std::move(o.objects);
    steps = std::move(o.steps);
    pull_before_first = std::move(o.pull_before_first);
    pieces = std::move(o.pieces);
    stage_before_first = std::move(o.stage_before_first);
    resident_slots = std::move(o.resident_slots);
    clobbers = std::move(o.clobbers);
    resident_spans = std::move(o.resident_spans);
    cold_splits = std::move(o.cold_splits);
    is_decode = o.is_decode;
    header = o.header;
    rebind_pointers();
    return *this;
  }

  void rebind_pointers() {
    for (size_t i = 0; i < objects.size() && i < names.size(); ++i) objects[i].name = names[i];
    header.objects = objects.empty() ? nullptr : objects.data();
    header.n_objects = uint32_t(objects.size());
    header.steps = steps.empty() ? nullptr : steps.data();
    header.n_steps = uint32_t(steps.size());
    header.pull_before_first = pull_before_first.empty() ? nullptr : pull_before_first.data();
    header.n_pull_before_first = uint32_t(pull_before_first.size());
    header.pieces = pieces.empty() ? nullptr : pieces.data();
    header.n_pieces = uint32_t(pieces.size());
    header.stage_before_first = stage_before_first.empty() ? nullptr : stage_before_first.data();
    header.n_stage_before_first = uint32_t(stage_before_first.size());
    header.resident = resident_slots.empty() ? nullptr : resident_slots.data();
    header.n_resident = uint32_t(resident_slots.size());
    header.clobbers = clobbers.empty() ? nullptr : clobbers.data();
    header.n_clobbers = uint32_t(clobbers.size());
    header.resident_spans = resident_spans.empty() ? nullptr : resident_spans.data();
    header.n_resident_spans = uint32_t(resident_spans.size());
    header.cold_splits = cold_splits.empty() ? nullptr : cold_splits.data();
    header.n_cold_splits = uint32_t(cold_splits.size());
  }

  const flyx_res_pass_plan* c_pass() const { return &header; }
  flyx_res_pass_plan* mutable_c_pass() { return &header; }

  // Build a flyx_res_layout view pointing into this plan's owned arrays (for reserve_resources / place_weights).
  flyx_res_layout make_layout(uint64_t device_pool_va_bytes = 0) const {
    flyx_res_layout lay{};
    lay.struct_size = uint32_t(sizeof(flyx_res_layout));
    lay.n_objects = uint32_t(objects.size());
    lay.session_id = header.session_id;
    lay.objects = objects.empty() ? nullptr : objects.data();
    lay.resident = resident_slots.empty() ? nullptr : resident_slots.data();
    lay.n_resident = uint32_t(resident_slots.size());
    lay.resident_spans = resident_spans.empty() ? nullptr : resident_spans.data();
    lay.n_resident_spans = uint32_t(resident_spans.size());
    lay.cold_splits = cold_splits.empty() ? nullptr : cold_splits.data();
    lay.n_cold_splits = uint32_t(cold_splits.size());
    lay.device_pool_va_bytes = std::max(device_pool_va_bytes, header.stream_arena_bytes);
    lay.max_workspace_bytes = header.max_workspace_bytes;
    lay.held_peak_bytes = header.held_peak_bytes;
    lay.pinned_peak_bytes = header.pinned_peak_bytes;
    lay.pageable_peak_bytes = header.pageable_peak_bytes;
    lay.device_budget_bytes = header.device_budget_bytes;
    return lay;
  }
};

// Whether the rounds of several sessions in a decode layout share one launch, the weights read once for all of them:
// none of its rounds streams a weight through the decode dense ring, computes on the CPU (a dense MLP, cold experts)
// or stages experts from pageable memory, each of which runs a session's round on its own, one after another (the
// CUDA backend's launch_batch).
bool rounds_share_launch(const WalkPlan& wp, const WalkResult& wr);
// The round graphs (FLYX_ROUND_GRAPHS_*) a decode layout's rounds may capture: their own unless a round stages cold
// experts from pageable memory (wr.pageable_stage_bytes > 0) or the planner chose to lend graph_room.own to weights
// (wp.disable_own_graphs); streamed dense layers and CPU dense MLPs otherwise capture segmented CUDA graphs, and a
// batch's too where rounds share a launch (rounds_share_launch).
uint32_t round_graph_bits(const interfaces::ResourceManifest& manifest, const WalkPlan& wp, const WalkResult& wr);

// When walk_plan is given, its placements ride along: Keep::resident becomes flyx_res_object::resident (the backend
// pins those ranges at load), Keep becomes flyx_res_object::keep, and pull_ahead becomes the plan header's (the
// executor sizes its event ring from it). When arena_plan is null, flatten_resource_plan computes it from the walk so
// every Keep::streamed piece carries its streaming-arena offset and coalesced copy group.
FlatResourcePlan flatten_resource_plan(const interfaces::ResourceManifest& manifest, const WalkResult& walk_result,
                                       const interfaces::ManifestRequest& req, uint64_t max_workspace_bytes = 0,
                                       const std::unordered_map<uint64_t, uint64_t>* max_object_bytes = nullptr,
                                       const WalkPlan* walk_plan = nullptr,
                                       const StreamArenaPlan* arena_plan = nullptr,
                                       const PoolLayout* active_layout = nullptr,
                                       const PoolLayout* decode_layout = nullptr,
                                       bool emit_promotions = false);

}  // namespace flyx::plan
