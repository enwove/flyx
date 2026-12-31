// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// PlanAllocator: compiles a UnifiedPlan into a backend-ready FlatResourcePlan (walk + StreamArena static packing,
// zero in-pass VMM), caches compiled plans across rounds/requests, and applies incremental resident delta updates
// through flyx_backend_api::set_resource_plan (leveraging PagedRuntime's shared pre-mapped phase pool).
//
// Bound-state facts (active_weights, active phase/layout) describe only what one successful set_resource_plan of this
// allocator bound: a seed (phase 4) or a plan's intent never counts, and any backend call that failed or threw, an
// external publish (invalidate()) and clear() make them unknown. A prepare() refused before the backend was called
// leaves them as they were.
//
// The bound walk plan is plan::project_pass_walk_plan's (core/plan/walk_projection.h) over the pass's own manifest:
// the plan's decisions by stable key (never by position or count), completed with the session's host-tier facts, and
// walked under plan::pass_walk_options. Every prefill bind (a fresh publish, a cache hit, a reused planner walk, a
// projection, a re-tier, and the fast path of a prefill pass) is checked against the live budgets of its actual shape
// before the backend is touched; the planner's own verdict never excuses a walk over them. A decode round is checked
// only when its walk is not the planner's own, and never on the steady fast path (no per-token query).
//
// Every manifest request carries the bound session's K/V geometry (SessionBinding::kv_geometry, whether or not the
// binding has a model tree), and the compile key, the cache and the bound state are keyed by it (plan/kv_geometry_key.h):
// a session of another geometry (another kv_cap, the paged slots' owner against FLYX_PAGED_KV_OFF) never binds an entry
// compiled for one, nor rides the fast path on another's binding, whatever their session_id.  A known geometry pointer
// costs a pointer compare per prepare (no hash, no walk over its caches).  A manifest the model refused (non-empty
// ResourceManifest::refusal) is a refused bind with its reason, never "nothing to bind".
//
// A prompt's passes of one width share binds, as a decode bucket's rounds do: such a pass of a prompt longer than it
// ([AllocateRequest::prompt_begin, prompt_end), which the execution loop sets on the passes of its split's width) is
// first bound on a manifest of its width ending at the prompt's end. Its K/V spans hold every position the passes
// read, through a narrower final pass (ManifestRequest::prompt_begin includes a sliding window's earlier rows too).
// That bind is refused, and the pass binds its own manifest, where a K/V or state object
// a plan places (not what the session holds in its own memory) stays off the device, or where it is over the live
// budgets; sizes alone decide, and the prompt's later passes of that width do not try it again (the last refusal stands
// until the session's next prompt).  The pass that tried says why (PreparedExecution::shared_bind_refusal).  Otherwise
// the prompt's passes of that width hit the fast path: the first maps the K/V of them all, and the others compile,
// publish and map nothing. A narrower pass binds its own steps and workspace. Where the live budget holds it,
// placing its resident weights above the same arena capacity keeps their addresses across the change of width.
//
// A prefill pass's compile can run while the pass before it is on the device (compile_ahead): on a thread of its own,
// from the request and this allocator as they stand, calling no backend.  The pass's prepare takes what was compiled
// ahead only where it compiles that very bind (the same CompileKey, device limit and epoch) and compiles its own
// otherwise, so a bind never depends on whether, or when, it was compiled ahead.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "core/interfaces/model_tree.h"
#include "core/plan/key_set.h"
#include "core/plan/kv_geometry_key.h"
#include "core/plan/pool_layout.h"
#include "core/plan/resource_walk.h"
#include "core/plan/stream_arena.h"
#include "core/plan/unified_planner.h"
#include "core/plan/walk_projection.h"
#include "flyx/backend_abi.h"

namespace flyx::exec {

// The backend's expert cache layers (flyx_backend_api::expert_cache_layers: asked how many, then for them); none where
// it has no such callback or the call fails.
std::vector<flyx_expert_cache_layer> expert_cache_layers(const flyx_backend_api& api, flyx_bmodel* m);

struct AllocateRequest {
  const flyx_backend_api* api = nullptr;
  flyx_bmodel* bmodel = nullptr;
  const interfaces::BoundModelTree* bound_model = nullptr;
  const plan::UnifiedPlan* plan = nullptr;
  plan::WorkBatch work;
  uint32_t active_classes_mask = ~0u;
  std::optional<plan::VmmCostModel> vmm_cost;
  uint64_t held_granule_bytes = 2ull << 20;
  bool include_lent_in_arena = true;
  // The MLPs the CPU can run (PlanRequest::dense_cpu_fits; null: none): a decode plan's dense ring is sized by them.
  const std::vector<plan::DenseCpuFit>* dense_cpu_fits = nullptr;
  plan::BuildManifestForRequestFn build_manifest;
  // build_manifest's manifest where it needs no backend call, which compile_ahead's thread never makes; nullopt where
  // it would.  Unset: nothing is compiled ahead.
  std::function<std::optional<interfaces::ResourceManifest>(const interfaces::ManifestRequest&)> build_manifest_ahead;
  // Live budgets of a pass shape (device / pinned / RAM, each counting what the bound plan holds as reclaimable, so a
  // walk's whole peak is compared once: compute_prefill_budgets). Every prefill bind and every decode bind whose walk
  // is not the planner's own is checked against them before the backend is touched. A callback that returns nullopt
  // is an error (the budgets are unknown): the bind is refused. Unset: the caller has no live budgets (a mock or a
  // backend without memory facts): unchecked, and PreparedExecution::budget_checked says so.
  plan::BudgetForShapeQueryFn budget_for_shape;
  // Optional extra ceiling on the published plan's device_budget_bytes (0 = unset; e.g. steady decode device budget
  // at load time so speculative high-zone retention never overshoots committed session VRAM).
  uint64_t device_budget_ceiling_bytes = 0;
  // A decode bind's steady budgets (its pinned and RAM bytes; unset: unchecked), which bound the pinned bytes it keeps
  // past its own peak (plan::kept_pinned_bytes).  A prefill bind's own come from budget_for_shape.
  std::optional<plan::PrefillBudgets> decode_budgets;
  // Only the bound shape changes between passes. All decisions belong to the original immutable solve.
  std::optional<plan::HandPlanShape> pass_shape;
  // The backend may give a decode plan an expert cache (RuntimeStateSnapshot::expert_cache): after such a plan's
  // publish the allocator asks whether it did (expert_cache_live).
  bool expert_cache = false;
  // A prefill pass of the prompt [prompt_begin, prompt_end) whose passes of its width share binds (file comment);
  // prompt_end 0: the pass binds its own manifest.
  int64_t prompt_begin = 0;
  int64_t prompt_end = 0;
  const plan::HandPlanShape& shape() const { return pass_shape ? *pass_shape : plan->shape; }
};

// How a prepare() that did not succeed left the backend.
enum class PrepareFailure : uint8_t {
  none = 0,
  rejected,          // refused before enter_prefill/enter_decode: residency and allocator state unchanged (a caller may recompute)
  backend_oom,       // enter_prefill/enter_decode returned FLYX_ERR_OOM: device memory exhausted; residency unknown
  backend_host_oom,  // enter_prefill/enter_decode returned FLYX_ERR_HOST_OOM: pinned/host memory exhausted; residency unknown
  backend_unknown,   // enter_prefill/enter_decode returned another error or threw: residency unknown; never retried automatically
};

inline bool is_backend_oom(PrepareFailure f) noexcept {
  return f == PrepareFailure::backend_oom || f == PrepareFailure::backend_host_oom;
}

struct PreparedExecution {
  bool ok = false;
  PrepareFailure failure = PrepareFailure::none;
  int backend_rc = 0;           // raw return code from enter_prefill/enter_decode (0 when succeeded or not called)
  bool cache_hit = false;       // the compiled plan came from the compile cache
  bool already_active = false;  // nothing published: the bound state already is this compiled plan (0 compile/moves)
  bool projected = false;       // bound on another pass's manifest (shape or objects) than the plan was solved on
  bool retiered = false;        // the session's host-tier facts changed the plan's tiers, stage depth or moves_off
  bool budget_checked = false;  // the bound walk's peaks were checked against live budgets in this call
  plan::ProjectionSource projection = plan::ProjectionSource::own;  // where the bound walk plan's decisions came from
  int missing_objects = 0;      // objects of the bound manifest no plan decision named (placed by their kind's rule)
  int phase = 0;                // 0 = streamed/wide pass, 1 = steady/decode
  uint64_t layout_hash = 0;     // the bound layout: the plan's own hash, or plan::pass_layout_hash of the bound walk
  plan::HandPlanShape shape;    // the plan's shape (a projected pass: the shape the caller asked for)
  std::vector<uint64_t> host_read_keys;
  uint32_t out_active_classes_mask = 0;
  // Pinned bytes the published plan keeps mapped past its own peak (plan::kept_pinned_bytes), in its pinned peak.
  uint64_t kept_pinned_bytes = 0;
  // Why this call did not bind the manifest its prompt's passes share (file comment); empty where it did, or where it
  // tried none (the prompt's later passes do not try a refused one again).
  std::string shared_bind_refusal;
  std::string error;
};

class PlanAllocator {
 public:
  PlanAllocator() = default;
  ~PlanAllocator() { join_ahead(); }
  PlanAllocator(const PlanAllocator&) = delete;
  PlanAllocator& operator=(const PlanAllocator&) = delete;

  // Prepare the backend for `req.plan`:
  //   - Fast path: the bound state already is this request's compiled plan -> returns immediately (0 compile/moves);
  //     a prefill pass's peaks are re-checked against the live budgets first (a decode round's never are).
  //   - Otherwise: compile (or reuse) manifest -> project_pass_walk_plan -> walk() -> StreamArena ->
  //     FlatResourcePlan, check its peaks (every prefill pass; a decode round not the planner's own), then publish
  //     through api->set_resource_plan. Any refusal before that call is PrepareFailure::rejected.
  //   - A prefill pass of a prompt longer than it tries the prompt's shared manifest first (file comment).
  PreparedExecution prepare(const AllocateRequest& req);
  // A new prompt of the session tries its shared bind against the budgets and pool it meets: the refusal remembered
  // from the session's last prompt is dropped.
  void forget_refused_share(uint64_t session_id) {
    if (refused_share_ && refused_share_->session_id == session_id) refused_share_.reset();
  }

  // compile_ahead's thread, joined as this goes, however its scope is left (a throw too), so the thread never outlives
  // what it reads: the request's plan and what that points at, and this allocator while the caller keeps prepares
  // serialized.  An empty one started none.  The allocator outlives it.
  class [[nodiscard]] CompilingAhead {
   public:
    CompilingAhead() = default;
    CompilingAhead(CompilingAhead&& o) noexcept : allocator_(o.allocator_) { o.allocator_ = nullptr; }
    CompilingAhead(const CompilingAhead&) = delete;
    CompilingAhead& operator=(const CompilingAhead&) = delete;
    ~CompilingAhead() {
      if (allocator_) allocator_->join_ahead();
    }

   private:
    friend class PlanAllocator;
    explicit CompilingAhead(PlanAllocator* allocator) : allocator_(allocator) {}
    PlanAllocator* allocator_ = nullptr;
  };
  // Starts compiling, on a thread of its own, the binds prepare(req) would compile now (a prefill pass's, while the
  // pass before it runs: file comment), and returns that thread's CompilingAhead.  While it lives the caller changes
  // nothing that thread reads: it calls nothing else here, and keeps what serializes prepares.  Nothing is compiled
  // for a request that is not a prefill pass with a resource plan and build_manifest_ahead, or that the fast path or
  // the cache serves, nor where no thread starts: the pass's prepare compiles its bind then.
  CompilingAhead compile_ahead(const AllocateRequest& req);
  // No compile_ahead thread is left to join: none was started, or its CompilingAhead, a prepare or clear joined it.
  bool ahead_joined() const noexcept { return !ahead_thread_.joinable(); }

  // Zero-publish, allocation-free check for an already-active phase=1 decode plan (active_bind). Returns true and
  // fills *out (ok=true, already_active=true) when the bound state already matches `req`; returns false with no side
  // effects when a compile or publish is required.
  bool try_active_decode(const AllocateRequest& req, PreparedExecution* out);

  // Reset all cached compiled plans, seeded keys and bound state (model reload / close).
  void clear();

  // The backend's residency is no longer what this allocator bound: Engine's own publish_* paths call this BEFORE
  // their set_resource_plan, so a failed or throwing external call leaves the state unknown too.
  void invalidate() noexcept;

  // Decode rounds let experts of the bound layout change places with cold ones or with each other
  // (flyx_backend_api::expert_cache_moves): the facts about the bound state name what the device holds now, so the
  // next layout is priced and packed from it.  The bound plans of the sessions stay active: their residency is the
  // backend's to keep.  After invalidate() the decode residents the next solve keeps are renamed (the backend still
  // holds what it bound); under a prompt pass's plan nothing is.  Returns whether any fact changed.
  bool exchange_residents(const flyx_expert_move* moves, size_t n);
  // The layers of the last decode plan published whose rounds replace their experts (flyx_expert_cache_layer::live,
  // asked after the publish where AllocateRequest::expert_cache), physical: their rounds may move experts, which the
  // core learns before it plans again.  A prompt pass's plan has none; invalidate() leaves them, as the backend does.
  const std::vector<int>& expert_cache_live_layers() const noexcept { return expert_cache_live_layers_; }
  bool expert_cache_live() const noexcept { return !expert_cache_live_layers_.empty(); }
  // The last decode plan published carries a decode dense ring (plan::UnifiedPlan::decode_ring_bytes): its rounds
  // issue each object the ring carries once the ring has landed it, so a round's launch keeps pace with the device's
  // progress through the round ahead.  invalidate() and a prompt pass's publish leave it, as the backend keeps its ring.
  // A generation's round choice reads it without the resource plan's lock, which another generation's publish holds.
  bool decode_ring() const noexcept { return decode_ring_.load(std::memory_order_relaxed); }
  // The pinned stage ring of the last prompt pass published (0: none): the backend keeps it through the decode rounds,
  // and the next prompt's walks size their ring with it (RuntimeStateSnapshot::stage_ring_floor_bytes).  invalidate()
  // leaves it, as the backend does.
  uint64_t stage_ring_bytes() const noexcept { return stage_ring_bytes_; }
  // The largest pinned peak of a plan published since clear() (each plan's own, what it keeps aside): every publish
  // keeps the pinned room it needs past its own peak mapped while its budgets hold it (plan::kept_pinned_bytes).
  uint64_t session_pinned_peak_bytes() const noexcept { return session_pinned_peak_bytes_; }

  // The room a decode pool may take past what its plan packs (plan::decode_pool_fragment_bytes), which the caller's
  // steady decode budget leaves out: prepare() adds it to a decode pass's device budget, both for the layout's hard
  // ceiling and for the padded-need check that repacks a layout whose holes no longer fit. 0: none (a decode layout's
  // holes come out of its budget's spare alone).
  void set_decode_pool_fragment_bytes(uint64_t bytes) { decode_pool_fragment_bytes_ = bytes; }
  uint64_t decode_pool_fragment_bytes() const { return decode_pool_fragment_bytes_; }

  // Told of every decode plan bound, once its enter_decode returned: the round graphs its rounds may capture
  // (plan::round_graph_bits, which the pass plan publishes) and the sessions' graph room its weights took
  // (UnifiedPlan::lent_graph_bytes, which its device limit adds).  Kept across clear().
  using DecodeBoundFn = std::function<void(uint32_t round_graphs, uint64_t lent_graph_bytes)>;
  void set_on_decode_bound(DecodeBoundFn fn) { on_decode_bound_ = std::move(fn); }

  // Seed session-wide pinned and off-GPU weight keys (from load-time decode layout) so prefill passes never
  // re-tier host_read decode weights to pageable or drop host copies needed when transitioning back to decode.
  void seed_session_keys(const plan::KeySet& pinned_keys,
                         const plan::KeySet& other_phase_off_gpu_keys);
  // Replace the off-GPU weight keys of the other phase (e.g. before/after a load-time decode re-solve so keys
  // that changed residency between pass 1 and pass 2 do not linger).
  void set_other_phase_off_gpu_keys(const plan::KeySet& other_phase_off_gpu_keys);

  // Record the exact set of weight keys whose HostSlabs were allocated as pageable at load (phase=2).
  // Any later phase=0/phase=1 plan honors these exact tiers (updating automatically when host_read triggers B2 re-tier).
  void seed_host_pageable_keys(const plan::KeySet& pageable_keys,
                               bool single_copy_experts = false);

  // Record the shared weights physically bound resident on device by a successful phase-2 unified materialize
  // publish so subsequent solves (such as load default prefill) price true kMoveInDeviceOnly / D2H costs instead of
  // treating already-packed single-copy experts as kMoveInUnknown.
  void seed_bound_weights(const interfaces::ResourceManifest& manifest, const plan::FlatResourcePlan& flat,
                          uint32_t active_classes_mask, const std::vector<uint64_t>* actual_obj_bytes = nullptr);
  void seed_decode_pool_layout(const interfaces::ResourceManifest& manifest, const plan::PoolLayout& layout,
                               const std::vector<uint64_t>* actual_obj_bytes = nullptr);
  void seed_last_decode_keys(const plan::KeySet& resident_keys);

  // The single producer of every allocator-owned RuntimeStateSnapshot field (active phase/layout/layers, host tiers,
  // previous decode keys, active_weights). active_weights is shared, never copied.  include_prefill_facts: also copy
  // the session's pinned and other-phase off-GPU keys (the HostTierFacts prepare projects a pass with) by value, for a
  // prompt's solve; otherwise they are left empty, never copied (a decode round).
  void fill_snapshot(plan::RuntimeStateSnapshot* st, bool include_prefill_facts = false) const;

  void fill_decode_identity(plan::RuntimeStateSnapshot* st) const;
  void fill_decode_identity(plan::RuntimeStateSnapshot* st, uint64_t session_id) const;
  bool has_active_decode_session(uint64_t session_id) const noexcept;
  uint64_t active_decode_layout_hash(uint64_t session_id) const noexcept;
  // The layouts of every session the published decode layout serves (none outside phase 1), into *out.
  void active_decode_layout_hashes(std::vector<uint64_t>* out) const;
  uint64_t active_decode_resident_hash(uint64_t session_id) const noexcept;
  uint64_t last_decode_resident_hash() const { return last_decode_resident_keys_.hash(); }

  int active_phase() const { return active_phase_; }
  bool active_kv_indexed() const { return active_kv_indexed_; }
  uint64_t active_layout_hash() const { return active_.layout_hash; }
  const std::vector<plan::LayerResidency2D>& active_layers() const { return active_layers_; }
  // The active decode layout holds every routed expert of every layer on the device: no expert heat moves one.
  bool keeps_every_expert() const noexcept;
  // Shared weights the last successful publish bound resident (nullptr: unknown).
  const std::shared_ptr<const plan::ActiveWeightLayout>& active_weights() const { return active_weights_; }
  const plan::KeySet& last_decode_resident_keys() const { return last_decode_resident_keys_; }
  const plan::KeySet& session_pinned_keys() const { return session_pinned_keys_; }
  const plan::KeySet& other_phase_off_gpu_keys() const { return other_phase_off_gpu_keys_; }
  bool host_tiers_fixed() const { return has_fixed_host_tiers_; }
  const plan::KeySet& host_pageable_keys() const { return host_pageable_keys_; }

  // Changes whenever the bound backend state may have changed (a publish, invalidate(), clear()); unchanged by the
  // fast path and by refused prepares. A plan solved at another epoch was priced against a state that no longer holds.
  uint64_t epoch() const { return epoch_; }
  // Changes whenever an allocator-owned compile input (seeded pinned/pageable/off-GPU keys) changes.
  uint64_t inputs_version() const { return inputs_version_; }

  uint64_t compile_cache_hits() const { return compile_hits_; }
  uint64_t compile_cache_misses() const { return compile_misses_; }
  uint64_t fast_path_skips() const { return fast_path_skips_; }
  // Compiles a prepare took from compile_ahead (each also counted a cache miss).
  uint64_t ahead_hits() const { return ahead_hits_; }
  // Geometry pointers resolved by content (one per new pointer, never one a round).
  uint64_t kv_geometry_resolutions() const { return kv_geometries_.resolutions(); }

 private:
  // Everything a compiled entry is a function of: the plan's identity, the exact manifest request, the walk/arena
  // options and the allocator's own compile inputs (inputs_version).
  struct CompileKey {
    const flyx_bmodel* bm = nullptr;
    uint64_t layout_hash = 0;
    // The plan's source for projection: its walk plan's size, whether it is a manual plan, and its manifest's request
    // shape and object count; for a plan without a manifest, the shape the pass is asked under instead.
    uint64_t source_sig = 0;
    interfaces::ManifestPhase phase = interfaces::ManifestPhase::prefill;
    interfaces::ManifestOrder order = interfaces::ManifestOrder::pass_by_pass;
    int rows = 0;
    int pass_rows = 0;
    int sub_rows = 0;
    int64_t context = 0;
    int64_t pos_begin = 0;  // kAnyPos: the entry is position-invariant
    // A bind the passes of the prompt beginning here share (ManifestRequest::prompt_begin); -1: one pass's own.
    int64_t prompt_begin = -1;
    uint64_t session_id = 0;
    // The request's K/V geometry (canonical, held: no ABA): it sizes the manifest, which layout_hash does not see.
    plan::KvGeometryKey kv_geometry;
    int round_rows = 0;
    bool speculation = false;
    bool kv_draft = false;
    bool kv_indexed = false;
    kv_storage::KvFormat kv_format = kv_storage::KvFormat::fp8;
    int expert_group = 8;
    uint32_t active_classes_mask = 0;
    bool include_lent = false;
    uint64_t granule_bytes = 0;
    bool has_vmm = false;
    uint64_t vmm_map_bits = 0;
    uint64_t vmm_unmap_bits = 0;
    uint64_t vmm_access_bits = 0;
    uint64_t carried_prefill_bytes = 0;
    uint64_t prefill_arena_floor = 0;
    uint64_t stage_ring_floor_bytes = 0;
    uint64_t inputs_version = 0;
    uint64_t decode_pool_hash = 0;
    bool promote_to_decode = false;
    bool operator==(const CompileKey&) const = default;
    // Whether the binds of two sessions can share the decode weights' layout: all but what is a session's own.
    bool same_decode_base(const CompileKey& o) const noexcept;
  };
  struct CompileKeyHash {
    size_t operator()(const CompileKey& k) const noexcept;
  };

  // The shared weights' slots of a decode pool, by offset (ties by key).
  using DecodePool = plan::BoundPool;

  struct CompiledEntry {
    plan::FlatResourcePlan flat;
    std::vector<uint64_t> host_read_keys;
    std::vector<uint64_t> pageable_host_keys;
    // Keep::resident shared weights of the bound flat plan; known_classes_mask = the weight classes it declares.
    std::shared_ptr<const plan::ActiveWeightLayout> weights;
    std::shared_ptr<const DecodePool> decode_pool;  // a decode plan's
    uint64_t padded_need = 0;  // device bytes with retained holes, zero for a compact layout
    uint64_t layout_hash = 0;  // bound layout (projected or re-tiered: the bound walk's own hash)
    bool projected = false;
    bool retiered = false;
    plan::ProjectionSource source = plan::ProjectionSource::own;
    int missing = 0;
    bool pos_invariant = false;
    bool recheck_peaks = false;      // checked against live budgets before every bind (every prefill pass)
    plan::WalkResult peaks;          // scalar peak fields only (no steps)
    uint64_t last_used = 0;          // LRU recency stamp (PlanAllocator::lru_clock_)
  };

  static constexpr int64_t kAnyPos = std::numeric_limits<int64_t>::min();
  // The key a position-invariant entry is stored and bound under: every position's, a prompt's shared bind's too.
  static CompileKey any_position(CompileKey k) {
    k.pos_begin = kAnyPos;
    k.prompt_begin = -1;
    return k;
  }
  static constexpr size_t kCompileCacheCap = 64;

  CompileKey make_key(const AllocateRequest& req, const plan::UnifiedPlan& p,
                      const interfaces::ManifestRequest& mr, uint64_t carried_prefill_bytes = 0) const;
  // One bind asked for: the manifest it is made on, its cache key, and the device memory it may take.
  struct BindAsk {
    interfaces::ManifestRequest mr;
    CompileKey key;
    bool shared = false;         // the bind its prompt's passes share, not the pass's own
    uint64_t carried_bytes = 0;  // PrefillBudgets::carried_prefill_bytes
    // What a decode pool may take past its budget: decode_pool_fragment_bytes_, which the steady decode budget leaves
    // out (Engine::prefill_budgets), so an expert swap that places incoming experts in it, rather than moving the slots
    // that stay, is still a layout that fits, and is neither refused nor repacked; and the sessions' graph room the
    // planner lent a layout whose rounds capture no graphs of it.  0 for a prefill pass.
    uint64_t room = 0;
    uint64_t limit = 0;  // what the layout's pool may take in all, `room` in it; 0: no budget supplied
  };
  // `budgets`: a prefill pass's live ones, where it has them.
  BindAsk ask_for(const AllocateRequest& req, const plan::PrefillBudgets* budgets, bool shared) const;
  // The lower of the live device budget and the request's ceiling (0: not known), plus `room`; 0 where neither is.
  static uint64_t device_limit(const AllocateRequest& req, uint64_t live, uint64_t room);
  // What a request says of its execution before a bind.  False: there is nothing to bind (an invalid plan, or a
  // backend without resource plans, for which a prepare is a logical no-op: nothing becomes known).
  static bool begin(const AllocateRequest& req, PreparedExecution& out);
  // prepare() of one bind.  `prefetched`: a prefill pass's live budgets, queried once by prepare().
  void bind(const AllocateRequest& req, const BindAsk& ask, const std::optional<plan::PrefillBudgets>* prefetched,
            PreparedExecution& out);
  // What a compile of a bind the cache does not hold made of it.
  enum class Compile : uint8_t {
    entry,            // `compiled`
    refused,          // rejected before the backend: out.failure and out.error
    nothing_to_bind,  // an empty manifest: out.ok and out.already_active
    needs_backend,    // ahead: the manifest needs a backend call (build_manifest_ahead gave none)
  };
  // Compiles `ask`; `ahead`: on compile_ahead's thread, building the manifest with build_manifest_ahead.  Reads this
  // allocator, changes nothing.
  class Compiler;
  Compile compile(const AllocateRequest& req, const BindAsk& ask, bool ahead, CompiledEntry& compiled,
                  PreparedExecution& out) const;
  // The compiled bind of `ask`: the cached one, else compiled here (or taken from compile_ahead) and cached.  Null:
  // nothing to publish, and `out` says why.
  const CompiledEntry* compiled(const AllocateRequest& req, const BindAsk& ask, PreparedExecution& out);
  // Hands a compiled bind to the backend and records the bound state.  `live_device`: the device budget its peaks were
  // checked against (0: not checked); `budgets`: a prefill pass's live ones.
  class Publish;
  void publish(const AllocateRequest& req, const BindAsk& ask, const CompiledEntry& entry, uint64_t live_device,
               const plan::PrefillBudgets* budgets, PreparedExecution& out);
  // The slots of `layout` as the bound pool names them.  `actual_bytes`: what each object takes, where that is known;
  // a slot of another size is left out.
  static std::shared_ptr<const DecodePool> pool_of(const interfaces::ResourceManifest& manifest,
                                                   const plan::PoolLayout& layout, uint64_t end_bytes,
                                                   const std::vector<uint64_t>* actual_bytes = nullptr);
  bool is_active_cache_key(const CompileKey& k) const noexcept;
  void evict_lru_if_full();
  void mark_inputs_changed() { ++inputs_version_; }
  // Check the cached peaks against the current request's budget before binding the pass.
  static bool check_live_budget(const AllocateRequest& req, const plan::WalkResult& peaks, PreparedExecution* out,
                                uint64_t* out_device_budget = nullptr,
                                const std::optional<plan::PrefillBudgets>* prefetched = nullptr);

  std::unordered_map<CompileKey, CompiledEntry, CompileKeyHash> cache_;
  // The compiled bind of `key`: its position-invariant entry, else its own; cache_.end() where there is none.
  decltype(cache_)::iterator find_compiled(const CompileKey& key) {
    const auto it = cache_.find(any_position(key));
    return it != cache_.end() ? it : cache_.find(key);
  }
  // The cached bind of `ask`, or null.  A compact walk can still fit after another session takes the room used by
  // stationary slots: an entry whose padding is over the limit is none, and is repacked.  Only on that boundary: keying
  // by free memory would defeat reuse on every small fluctuation.
  CompiledEntry* cached(const BindAsk& ask) {
    const auto it = find_compiled(ask.key);
    return it == cache_.end() || (ask.limit && it->second.padded_need > ask.limit) ? nullptr : &it->second;
  }
  // make_key's geometry identities (make_key is const; the interner only memoizes).
  mutable plan::KvGeometryInterner kv_geometries_;
  // The last shared bind refused (K/V or state off the device, or over the live budgets), by the manifest it was: its
  // prompt's later passes of its rows bind their own manifests without compiling it again, until another is refused or
  // the session's next prompt (forget_refused_share).
  struct SharedBind {
    uint64_t session_id = 0;
    int64_t prompt_begin = -1;
    int64_t pos_begin = 0;
    int rows = 0;
    bool operator==(const SharedBind&) const = default;
  };
  std::optional<SharedBind> refused_share_;
  static SharedBind shared_bind_of(const interfaces::ManifestRequest& mr) {
    return {mr.session_id, mr.prompt_begin, mr.pos_begin, mr.rows};
  }
  // The prompt's shared bind prepare(req) tries first: none where the pass shares no bind (shares_prompt_bind) or where
  // that bind is the one last refused.
  std::optional<BindAsk> shared_ask(const AllocateRequest& req, const plan::PrefillBudgets* budgets) const;

  // compile_ahead: what its thread compiles (the request, with the binds asked for on the caller's thread), and what it
  // compiled, for the compile of the same key under the same device limit at the same epoch.
  struct AheadWork {
    AllocateRequest req;
    uint64_t epoch = 0;
    std::vector<BindAsk> asks;  // the prompt's shared bind then the pass's own, or one of them
  };
  struct CompiledAhead {
    CompileKey key;
    uint64_t limit = 0;
    uint64_t epoch = 0;
    bool refused = false;
    CompiledEntry entry;
    PrepareFailure failure = PrepareFailure::none;
    std::string error;
  };
  void run_ahead(const AheadWork& work);
  // Waits for compile_ahead's thread: CompilingAhead's end, prepare, clear, the next compile_ahead and the destructor
  // do.  What it compiled serves only the next prepare.
  void join_ahead();
  // The compile compile_ahead made for this one (taken once); nullopt: none.
  std::optional<Compile> take_ahead(const BindAsk& ask, CompiledEntry& compiled, PreparedExecution& out);
  std::thread ahead_thread_;
  std::vector<CompiledAhead> ahead_;  // written by ahead_thread_ until joined
  uint64_t ahead_hits_ = 0;

  // Bound state (valid only while active_valid_).
  bool active_valid_ = false;
  struct ActiveEntry {
    CompileKey key{};
    uint64_t layout_hash = 0;
    uint64_t padded_need = 0;
    uint64_t resident_hash = 0;
  };
  ActiveEntry active_{};
  // Concurrent sessions bound onto the same active phase=1 decode weights layout (their KV ranges stay mapped while
  // the shared decode weights layout is unchanged; cleared on invalidate(), phase=0, or any decode weight/tier change).
  std::vector<ActiveEntry> active_decode_keys_;
  // The bound entry that already is `ask`'s bind, under its limit; null: none.
  const ActiveEntry* active_bind(const BindAsk& ask) const;
  void already_bound(const ActiveEntry& bound, PreparedExecution& out);
  // The bound entry of a session the published decode layout serves; null: none, or no decode layout is bound.
  const ActiveEntry* decode_session(uint64_t session_id) const noexcept;
  int active_phase_ = -1;
  std::vector<int> expert_cache_live_layers_;  // expert_cache_live_layers()
  uint64_t stage_ring_bytes_ = 0;              // stage_ring_bytes()
  std::atomic<bool> decode_ring_{false};       // decode_ring()
  uint64_t session_pinned_peak_bytes_ = 0;     // session_pinned_peak_bytes()
  bool active_kv_indexed_ = false;
  bool active_recheck_ = false;       // a prefill pass: its fast path re-checks active_peaks_ (budgets drift)
  plan::WalkResult active_peaks_;     // the bound walk's scalar peaks
  std::vector<plan::LayerResidency2D> active_layers_;
  std::shared_ptr<const plan::ActiveWeightLayout> active_weights_;
  plan::KeySet last_decode_resident_keys_;

  // Compile inputs owned by the allocator.
  plan::KeySet session_pinned_keys_;
  plan::KeySet other_phase_off_gpu_keys_;
  bool has_fixed_host_tiers_ = false;
  bool single_copy_experts_ = false;
  plan::KeySet host_pageable_keys_;
  std::shared_ptr<const DecodePool> decode_pool_;  // the decode pool's slots as last bound or seeded (null: none)
  plan::KeySet fixed_va_weight_keys_;
  uint64_t decode_pool_fragment_bytes_ = 0;  // set_decode_pool_fragment_bytes
  uint64_t decode_pool_hash() const { return decode_pool_ ? decode_pool_->hash : 0; }
  DecodeBoundFn on_decode_bound_;

  uint64_t epoch_ = 0;
  uint64_t inputs_version_ = 0;
  uint64_t lru_clock_ = 0;
  uint64_t compile_hits_ = 0;
  uint64_t compile_misses_ = 0;
  uint64_t fast_path_skips_ = 0;
};

}  // namespace flyx::exec
