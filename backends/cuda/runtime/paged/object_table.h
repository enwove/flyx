// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Fixed-VA object table built from a model's resource manifest.
//
// Each object gets one virtual address range reserved once at load (cuMemAddressReserve), so kernels and CUDA graphs
// keep fixed pointers across map/unmap cycles. Backing pages come from shared VRAM and pinned-host PagePools (uniform
// 1-granule handles) so arbitrary byte intervals can be mapped, shrunk, or released independently without discarding
// retained bytes.
//
// Preconditions:
// - Both PagePools must outlive ObjectTable.
// - cuMemUnmap does NOT synchronize GPU streams; callers must drain every CUDA stream reading or writing a range
//   before calling release_device_range, map_device (shrink), unmap_device, release_all_device, or destroying the table.
#pragma once

#include "flyx/backend_abi.h"
#include "backends/cuda/runtime/paged/host_span_pool.h"
#include "backends/cuda/runtime/paged/page_pool.h"
#include "backends/cuda/runtime/paged/pageable_pool.h"
#include "backends/cuda/runtime/paged/pinned_opener.h"
#include "backends/cuda/runtime/working_set.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace flyx::cuda::paged {

enum class HostTier : uint8_t {
  none = 0,
  pinned = 1,
  pageable = 2,
};

// An object's host copy as flyx_res_pass_plan::out_object_host_tier codes it (PagedRuntime::fill_live_host_tier).
inline constexpr uint8_t kLiveHostPinned = 0, kLiveHostPageable = 1, kLiveHostNone = 2;

enum class ObjectClass : uint8_t {
  dense_weights = 0,
  expert_group = 1,
  embed_weights = 2,
  head_weights = 3,
  drafter_weights = 4,
  kv_exact = 5,
  kv_draft = 6,
  recurrent_state = 7,
  row_result = 8,
  feature_tap = 9,
  staging = 10,
  graph = 11,
  workspace = 12,
};

constexpr int kMaxObjectClass = int(ObjectClass::workspace);

inline bool is_weight_object_class(ObjectClass k) {
  return k == ObjectClass::dense_weights || k == ObjectClass::expert_group || k == ObjectClass::embed_weights ||
         k == ObjectClass::head_weights || k == ObjectClass::drafter_weights;
}

// A state object the sequence keeps in its own memory, never a plane of the paged slots: K/V or recurrent state owned
// neither by a target visit (FLYX_RES_OWNER_VISIT) nor by a drafter's planes (FLYX_RES_OWNER_DRAFTER).  No binding maps
// its pieces, and no pass pulls, writes back or rebinds them.
inline bool held_by_sequence(ObjectClass kind, int owner_kind) {
  return (kind == ObjectClass::kv_exact || kind == ObjectClass::recurrent_state) &&
         owner_kind != FLYX_RES_OWNER_VISIT && owner_kind != FLYX_RES_OWNER_DRAFTER;
}

// What a decode plan leaves in the sequence's own allocation (fixed addresses its round graphs hold, paid by seq_size's
// unpaged_device): its rows, its taps and the state it holds.  The core's walk states the same rule
// (core/plan/resource_walk.h lives_in_decode_seq_allocation).
inline bool lives_in_decode_seq_allocation(ObjectClass kind, int owner_kind) {
  return kind == ObjectClass::row_result || kind == ObjectClass::feature_tap || held_by_sequence(kind, owner_kind);
}

const char* object_class_scope(ObjectClass kind);

struct ObjectDesc {
  int id = -1;            // manifest object id (-1: assign next sequential id)
  std::string name;
  ObjectClass kind = ObjectClass::dense_weights;
  int owner_kind = 0;     // flyx_res_owner_kind: 0=model, 1=layer, 2=visit, 3=region, 4=mover, 5=drafter
  int owner_index = 0;
  int part = 0;
  uint32_t expert_first = 0;  // expert_group: first routed expert id declared by manifest
  uint32_t expert_count = 0;  // expert_group: routed expert count declared by manifest
  uint64_t key = 0;       // model-assigned stable cross-shape identity
  size_t va_bytes = 0;    // max VA span to reserve once (rounded up to granule)
  size_t bytes = 0;       // logical size for the current request
  int slices = 1;
  bool persistent = false;
  bool release_host_on_move = false;            // single_copy policy: release host backing after moving object into VRAM
  HostTier planned_host_tier = HostTier::none;  // tier stated by latest plan (or preferred default): none/pinned/pageable
  int8_t compute_target = 0;                    // flyx_res_compute_target (0=gpu, 1=gpu_host_read, 2=cpu)
};

// How an object's device pages are mapped: either as one whole prefix (map_device, e.g. the step workspace) or as
// refcounted byte intervals (acquire/release_device_range, e.g. pieces). The two modes must never be mixed on one
// object: map_device computes its prefix length from the mapped granule count, which is meaningless for intervals.
enum class DeviceMapMode : uint8_t { none = 0, whole_prefix = 1, interval = 2 };

// One active streaming-arena placement for logical range [piece_offset, piece_offset + bytes) of a Keep::streamed
// object. Multiple lifetimes of an object in a pass (e.g. looped layers) may receive different arena offsets.
struct ArenaBinding {
  size_t piece_offset = 0;
  size_t bytes = 0;
  size_t arena_offset = 0;
};

struct ObjectRecord {
  bool active = false;
  int id = 0;
  std::string name;
  ObjectClass kind = ObjectClass::dense_weights;
  int owner_kind = 0;
  int owner_index = 0;
  int part = 0;
  uint32_t expert_first = 0;
  uint32_t expert_count = 0;
  uint64_t key = 0;
  int slices = 1;
  bool persistent = false;
  HostTier host_tier = HostTier::none;          // active host backing tier: none, pinned (host_pool_), or pageable (pageable_pool_)
  HostTier planned_host_tier = HostTier::none;  // tier stated by latest plan (or preferred default before allocation)
  bool release_host_on_move = false;            // single_copy policy: release host backing once object is moved resident on GPU
  int8_t compute_target = 0;                    // flyx_res_compute_target (0=gpu, 1=gpu_host_read, 2=cpu)

  size_t va_bytes = 0;
  size_t logical_bytes = 0;
  size_t granule = 0;

  uintptr_t device_va = 0;
  size_t mapped_bytes = 0;
  DeviceMapMode map_mode = DeviceMapMode::none;  // whole_prefix, interval, or none (nothing mapped)
  // Indexed by granule slot [0, va_bytes / granule): 0 = unmapped, non-zero = lent 1-granule handle.
  std::vector<uint64_t> device_granules;
  std::vector<uint32_t> device_refs;
  // By granule slot, the handle the slot's granule went back to the pool at rest with (rest_device); 0 = none, and
  // empty until the object first rests.  The pool says whether it still is there (PagePool::take_at_rest).
  std::vector<uint64_t> device_rest;
  std::vector<ArenaBinding> arena_bindings;  // active placements inside ObjectTable's streaming arena
  // Active placement inside ObjectTable's shared pre-mapped phase pool (stream_arena_va_) for phase-switching
  // resident objects (zero VMM on prefill <-> decode transitions; kNoPoolOffset when not pool-resident).
  static constexpr size_t kNoPoolOffset = ~size_t(0);
  size_t resident_pool_offset = kNoPoolOffset;
  size_t resident_pool_bytes = 0;

  uintptr_t host_va = 0;
  size_t host_mapped_bytes = 0;
  std::vector<uint64_t> host_granules;
  // Dedicated per-object reserved pageable VA (backed by PageablePool in 2 MiB granules, zero fragmentation on free).
  uint8_t* pageable_va = nullptr;
  size_t pageable_va_bytes = 0;
  size_t pageable_committed_bytes = 0;
  std::vector<uint8_t> pageable_granules;
  std::vector<uint8_t> pageable_ws_locked;
  // Unified HostSpanPool slice (256B-aligned persistent weight span from bottom, or transient scratch span from top)
  // in ObjectTable's single pinned or pageable host VA reservation. Sparse KV/state objects stay on fixed host_va /
  // pageable_va so ABI 115 resident_spans can map/trim individual 2 MiB granules without changing host_ptr().
  HostSpan host_span{};
  uint8_t* host_span_ptr = nullptr;
  const uint8_t* host_span_base = nullptr;
  size_t host_scratch_hint_bytes = 0;

  // Sorted, disjoint, merged [begin, end) byte intervals valid in host memory / dirty on device.
  std::vector<std::pair<size_t, size_t>> host_valid;
  std::vector<std::pair<size_t, size_t>> dirty_ranges;

  uint8_t* fixed_device_ptr() const { return reinterpret_cast<uint8_t*>(device_va); }
  uint8_t* device_ptr() const { return reinterpret_cast<uint8_t*>(device_va); }
  uint8_t* host_ptr() const {
    if (host_span_ptr) return host_span_ptr;
    if (host_tier == HostTier::pageable) return pageable_va;
    return reinterpret_cast<uint8_t*>(host_va);
  }
  const uint8_t* host_alloc_base() const {
    if (host_span_base) return host_span_base;
    if (host_tier == HostTier::pageable) return pageable_va;
    return reinterpret_cast<const uint8_t*>(host_va);
  }
  bool is_host_span_backed() const { return host_span_ptr != nullptr; }
  bool is_transient_host_span() const {
    return host_span_ptr != nullptr && host_span.lifetime == HostSpanLifetime::transient;
  }
  bool has_host_backing() const {
    return host_span_ptr != nullptr || host_mapped_bytes > 0 || pageable_committed_bytes > 0;
  }
  HostTier effective_host_tier() const noexcept {
    if (host_tier != HostTier::none) return host_tier;
    return planned_host_tier == HostTier::pageable ? HostTier::pageable : HostTier::pinned;
  }
  bool is_host_pageable() const noexcept { return effective_host_tier() == HostTier::pageable; }
  bool is_host_gpu_accessible() const {
    return has_host_backing() && host_tier == HostTier::pinned;
  }
  bool is_arena_bound() const { return !arena_bindings.empty(); }
  bool is_pool_resident() const { return resident_pool_offset != kNoPoolOffset && resident_pool_bytes > 0; }
  bool has_host_copy() const { return !host_valid.empty() && host_ptr() != nullptr; }
  bool is_dirty() const { return !dirty_ranges.empty(); }

  bool host_range_backed(size_t offset, size_t bytes) const;
  bool host_range_valid(size_t offset, size_t bytes) const;
  bool device_range_mapped(size_t offset, size_t bytes) const;
  bool has_dirty_in(size_t offset, size_t bytes) const;
};

class ObjectTable {
 public:
  ObjectTable(PagePool& device_pool, PagePool& host_pool, bool register_audit = true,
              PageablePool* pageable_pool = nullptr);
  ObjectTable(const ObjectTable&) = delete;
  ObjectTable& operator=(const ObjectTable&) = delete;
  ~ObjectTable();

  // Reserve a fixed VA range for one object. Returns its object id.
  int add_object(const ObjectDesc& desc);

  // Update logical byte size (must fit within reserved va_bytes).
  void set_logical_bytes(int id, size_t bytes);
  void set_release_host_on_move(int id, bool release_host_on_move);
  void set_planned_host_tier(int id, HostTier tier);
  void set_compute_target(int id, int8_t compute_target);
  void set_key(int id, uint64_t key);

  // Two objects of one class and size that swap what they are: names, owners and keys go from one id to the other, while
  // each id keeps its device addresses, pool binding, host place and plan flags.  For experts whose bytes were
  // exchanged (expert_cache.h): what is held or marked by id stays true.  Refused (std::logic_error, nothing changed)
  // where one has device writes its host copy lacks or an arena binding.
  void exchange_names(int a, int b);
  // Two such objects that swap their places in the host pool (one may have none), with what is valid there.
  void exchange_host_places(int a, int b);

  // O(1) lookup by stable key or (kind, owner_kind, owner_index, part) tuple (returns lowest matching tid, or -1).
  int find_by_key(uint64_t key) const noexcept;
  int find_by_owner(ObjectClass kind, int owner_kind, int owner_index, int part) const noexcept;
  // O(1) check whether any active object with the given (kind, owner_kind) has a non-empty VA reservation.
  bool has_backed_va_object(ObjectClass kind, int owner_kind) const noexcept;
  // O(log N) reverse lookup from a device pointer (shared phase-pool slot or per-object fixed VA) to object id + offset.
  int find_device_address(const void* ptr, size_t* out_offset = nullptr, bool* out_in_pool = nullptr) const noexcept;

  // Grow the reserved device VA span (re-reserves at a new base). Only valid with nothing mapped on the object
  // (between passes): load-time reservation publishes may arrive smallest-first, so the span grows to the grid max.
  void grow_device_va(int id, size_t new_va_bytes);

  // Ensure host backing covers [offset, offset + bytes) in the requested tier (host_pool_ for pinned or
  // pageable_pool_ for pageable). The 4-arg overload selects rec.effective_host_tier().
  void ensure_host_backing_range(int id, size_t offset, size_t bytes, HostTier tier, VmmStats* stats = nullptr);
  void ensure_host_backing_range(int id, size_t offset, size_t bytes, VmmStats* stats = nullptr);
  void ensure_host_backing(int id, size_t bytes, HostTier tier, VmmStats* stats = nullptr) {
    ensure_host_backing_range(id, 0, bytes, tier, stats);
  }
  void ensure_host_backing(int id, size_t bytes, VmmStats* stats = nullptr) {
    ensure_host_backing_range(id, 0, bytes, stats);
  }
  // Batch-allocate host spans in PinnedPool or PageablePool (all weights & transient scratch share one VA per tier,
  // collapsing per-object cuMemSetAccess / VirtualAlloc calls into one per contiguous run).
  // When `out_deferred_access` is non-null (pinned tier only), skips vmm::access() and appends newly mapped granule
  // runs so the caller can run apply_pinned_arena_access() concurrently with disk I/O before writing.
  void ensure_host_backing_batch(const std::vector<std::pair<int, size_t>>& items, HostTier tier,
                                 VmmStats* stats = nullptr,
                                 std::vector<GranuleRange>* out_deferred_access = nullptr);
  void apply_pinned_arena_access(const GranuleRange& range, VmmStats* stats = nullptr);

  // Re-tier an object's host backing (with its currently valid ranges) cleanly between HostTier::pinned and
  // HostTier::pageable. Allocates destination backing before releasing the old backing so OOM leaves state untouched.
  // Optional `copy_fn` overrides the host memcpy (e.g. HostTransferEngine::parallel_memcpy for multi-GB transitions).
  void retier_host_backing(int id, HostTier dst_tier, VmmStats* stats = nullptr,
                           const std::function<void(uint8_t*, const uint8_t*, size_t)>& copy_fn = {});

  struct HostCopySpan {
    uint8_t* dst = nullptr;
    const uint8_t* src = nullptr;
    size_t bytes = 0;
  };
  // Batch re-tier multiple objects in bounded-RAM waves (default 256 MiB) using a single work-stealing parallel
  // copy callback per wave, saturating host DDR bandwidth even for small expert_group objects.
  void retier_host_backing_batch(const std::vector<int>& ids, HostTier dst_tier, VmmStats* stats = nullptr,
                                 const std::function<void(const HostCopySpan*, size_t)>& batch_copy = {},
                                 size_t max_batch_bytes = size_t(256) << 20);

  // Release pool-backed host pages (pinned or pageable) for `id` back to their pool.
  // Span-backed objects return their span to HostSpanPool (chunks stay warm until trim_host_span_pool);
  // sparse fixed-VA KV/state objects unmap/decommit their granules directly. Clears host_valid.
  void release_host_backing(int id, VmmStats* stats = nullptr);

  // Explicit budget/reclaim controls on the two unified HostSpanPools (pinned & pageable):
  // - trim_host_span_pool: unmaps empty top chunks via HostSpanPool::trim_to(), then reclaims whole interior free
  //   granules, the highest first, only if backed bytes still exceed `target_backed_bytes`. Returns bytes reclaimed.
  // - reclaim_host_span_pool: reclaims up to `need_bytes` of idle backed granules (used by the pinned PagePool's
  //   reclaim callback too).
  size_t trim_host_span_pool(HostTier tier, size_t target_backed_bytes, VmmStats* stats = nullptr) noexcept;
  size_t reclaim_host_span_pool(HostTier tier, size_t need_bytes, VmmStats* stats = nullptr) noexcept;
  void free_transient_host_spans() noexcept;

  size_t pinned_span_mapped_bytes() const noexcept { return pinned_span_.backed_bytes; }
  size_t pinned_span_live_bytes() const noexcept { return pinned_span_.live_bytes(); }
  size_t pinned_span_free_bytes() const noexcept;
  size_t pinned_span_idle_bytes() const noexcept;
  size_t pageable_span_live_bytes() const noexcept { return pageable_span_.live_bytes(); }
  size_t pageable_span_idle_bytes() const noexcept;

  // Release a granule-aligned sub-range [offset, offset + bytes) of a sparse fixed-VA host backing (KV/state),
  // subtracting it from host_valid.
  void release_host_granule_range(int id, size_t offset, size_t bytes, VmmStats* stats = nullptr);

  // Lock committed pageable backing ranges into the OS working set up to `lock_budget` bytes (Windows balance-set
  // protection; unlocked automatically when ranges decommit or on teardown). Returns locked bytes.
  size_t lock_pageable_working_set(size_t lock_budget, WorkingSetFloorResult* out_floor = nullptr);

  // Enumerate contiguous readable host memory runs backing active expert_group objects (for HybridPool registration).
  void for_each_readable_expert_host_run(const std::function<void(const uint8_t* base, size_t bytes)>& fn) const;

  // Accounting helpers for unified 3-tier pools (weight objects vs total).
  size_t weight_pinned_host_bytes() const;
  size_t weight_pageable_host_bytes() const;

  // Pre-warm transient pinned scratch space at the top of the pinned HostSpanPool so per-step row_result write-backs
  // allocate/free spans in O(log N) CPU time with zero WDDM map/access/unmap calls during the pass.
  void prewarm_transient_pinned_scratch(size_t target_bytes, VmmStats* stats = nullptr);
  void set_host_scratch_hint(int id, size_t bytes);

  // Interval-granular device mapping with per-granule refcounts (for pieces / slices). Puts the object in interval
  // mode: map_device on the same object throws while it is in that mode. Fully releasing every range returns the
  // object to mode none, where either mode may start again.
  // Precondition: no GPU stream is accessing granules being unmapped.
  void acquire_device_range(int id, size_t offset, size_t bytes, VmmStats* stats = nullptr);
  void release_device_range(int id, size_t offset, size_t bytes, VmmStats* stats = nullptr);

  // Delta-map prefix [0, round_up(target_bytes)) for prefix-only objects (e.g. step workspace). Puts the object in
  // whole-prefix mode: interval acquires on the same object throw while it is in that mode.
  // No-op (0 driver calls) when round_up(target_bytes) == mapped_bytes.
  // Shrink unmaps strictly [target, old) and NEVER discards retained [0, target).
  // Precondition: no GPU stream is accessing the tail being unmapped on shrink.
  void map_device(int id, size_t target_bytes, VmmStats* stats = nullptr);

  // Force-unmap every mapped device granule for `id` (either mode) and return them to device_pool_, clearing all
  // refcounts. This is the teardown path; per-piece releases stay with release_device_range. Never touches host_pool_.
  // Precondition: no GPU stream is accessing `id`.
  void unmap_device(int id, VmmStats* stats = nullptr);

  // As unmap_device, with no driver call: the granules go back to device_pool_ at rest (page_pool.h), mapped where
  // they are, and the next acquire_device_range or map_device of `id` takes back those the pool has not used since.
  // For an object whose next use wants the same ranges: a session's objects when the session ends.
  // Precondition: no GPU stream is accessing `id`.
  void rest_device(int id);

  void add_host_valid_range(int id, size_t offset, size_t bytes);
  void clear_host_valid_range(int id, size_t offset, size_t bytes);
  void clear_host_valid(int id);
  void mark_dirty_range(int id, size_t offset, size_t bytes);
  void clear_dirty_range(int id, size_t offset, size_t bytes);
  void mark_dirty(int id, bool dirty = true);

  // --- Streaming arena (DESIGN_paged-inkling.md §12.2) ---
  // One pre-mapped device range holding all Keep::streamed lifetimes across a pass so streamed pulls and releases
  // perform zero VMM map/unmap/set-access calls. Reserved at load, mapped/grown only at plan publish, never unmapped
  // during a pass.
  void reserve_stream_arena_va(size_t va_bytes);
  // Mapped bytes (stream_arena_mapped_bytes) up to `target_bytes`: the held granules first, none of them a mapping
  // call, then new ones.
  void ensure_stream_arena(size_t target_bytes, VmmStats* stats = nullptr);
  // The plans use no more than `keep_mapped_bytes` of the arena: the granules past them leave the mapped bytes and are
  // held for the device pool (PagePool::hold), still mapped, until the pool asks for them back or a publish's
  // ensure_stream_arena takes them again (a prompt's arena between two decode layouts: no mapping calls either way).
  void shrink_stream_arena(size_t keep_mapped_bytes) noexcept;

  uint8_t* stream_arena_ptr() const { return reinterpret_cast<uint8_t*>(stream_arena_va_); }
  size_t stream_arena_va_bytes() const { return stream_arena_va_bytes_; }
  size_t stream_arena_mapped_bytes() const { return stream_arena_mapped_bytes_; }
  // The granules held past the mapped bytes, [mapped, mapped + held).
  size_t stream_arena_held_bytes() const;
  size_t stream_arena_live_bytes() const { return stream_arena_live_bytes_; }

  // Bind/unbind a streamed object's logical range [piece_offset, piece_offset + bytes) at arena_offset inside the
  // pre-mapped streaming arena. Pure metadata updates: zero VMM calls.
  void bind_arena_range(int id, size_t piece_offset, size_t bytes, size_t arena_offset);
  void unbind_arena_range(int id, size_t piece_offset, size_t bytes, size_t arena_offset);
  void clear_all_arena_bindings() noexcept;

  // Bind/unbind a phase-switching resident object at [pool_offset, pool_offset + bytes) inside the shared pre-mapped
  // phase pool (stream_arena_va_). Pure metadata updates: zero VMM calls, mutually disjoint from all other active
  // resident pool bindings and per-step arena_bindings.
  void bind_resident_pool_range(int id, size_t pool_offset, size_t bytes);
  void unbind_resident_pool_range(int id) noexcept;
  void clear_all_resident_pool_bindings() noexcept;

  // Canonical current device address lookup for step callers: returns the live streaming-arena address when `id` has
  // an active arena binding covering [offset, offset + bytes), or the object's fixed VA + offset otherwise.
  uint8_t* current_device_ptr(int id, size_t offset = 0, size_t bytes = 0) const;
  // Logical base pointer (address of logical offset 0) for kernels that index `base + pos * row`: returns
  // `stream_arena_ptr() + arena_offset - piece_offset` when arena-bound, or `fixed_device_ptr()` otherwise.
  uint8_t* current_device_base_ptr(int id) const;
  bool device_range_resident_or_bound(int id, size_t offset, size_t bytes) const;

  // Unmap all objects' device pages and the streaming arena, returning every handle to device_pool_.
  // Precondition: all GPU streams accessing any object have been drained.
  void release_all_device(VmmStats* stats = nullptr);

  const ObjectRecord& get(int id) const;
  size_t size() const { return objects_.size(); }
  // The streaming arena's mapped bytes and every object's own mapped pages.
  size_t total_mapped_device_bytes() const { return stream_arena_mapped_bytes_ + object_mapped_bytes_; }
  // Counts every change to a weight object's record: what was read of the weights at one value holds while it stays.
  uint64_t weight_changes() const noexcept { return weight_changes_; }
  // The other objects (K/V, state, workspace, row results, taps) in id order: a few hundred where a model with many
  // experts holds tens of thousands of weight objects.
  const std::vector<int>& non_weight_objects() const noexcept { return non_weight_ids_; }
  size_t granule() const { return device_pool_.granule(); }

  PagePool& device_pool() { return device_pool_; }
  PagePool& host_pool() { return host_pool_; }
  PageablePool& pageable_pool() { return *pageable_pool_; }

 private:
  struct HostSpanArena {
    HostTier tier = HostTier::none;
    uintptr_t va_base = 0;
    size_t va_bytes = 0;
    size_t granule = 0;
    size_t backed_bytes = 0;  // physical granules currently mapped (pinned) or committed (pageable)
    std::vector<uint64_t> pinned_handles;
    std::vector<uint8_t> pageable_committed;
    std::vector<uint8_t> pageable_ws_locked;
    std::unique_ptr<HostSpanPool> pool;
    bool in_op = false;
    VmmStats* active_stats = nullptr;
    std::vector<size_t> pending_access_granules;

    size_t live_bytes() const noexcept { return pool ? pool->stats().live_bytes : 0; }
    size_t persistent_live_bytes() const noexcept { return pool ? pool->stats().persistent_live_bytes : 0; }
  };

  static bool uses_host_span_pool(const ObjectRecord& rec) noexcept;
  static HostSpanLifetime host_span_lifetime_for(const ObjectRecord& rec) noexcept;
  HostSpanArena& span_arena_for(HostTier tier) noexcept {
    return tier == HostTier::pinned ? pinned_span_ : pageable_span_;
  }
  const HostSpanArena& span_arena_for(HostTier tier) const noexcept {
    return tier == HostTier::pinned ? pinned_span_ : pageable_span_;
  }
  void ensure_span_arena_initialized(HostTier tier, size_t min_bytes);
  void ensure_span_granules_backed(HostSpanArena& arena, const std::vector<HostSpan>& spans, VmmStats* stats);
  void flush_pending_pinned_access(VmmStats* stats, std::vector<GranuleRange>* out_deferred);
  size_t reclaim_interior_free_granules(HostSpanArena& arena, size_t need_bytes, VmmStats* stats) noexcept;
  HostSpan alloc_host_span_one(size_t want_bytes, HostTier tier, HostSpanLifetime lifetime, uint32_t tag,
                               VmmStats* stats, std::vector<GranuleRange>* out_deferred = nullptr);
  std::vector<HostSpan> alloc_host_span_batch(const std::vector<HostSpanRequest>& reqs, HostTier tier,
                                              VmmStats* stats,
                                              std::vector<GranuleRange>* out_deferred = nullptr);
  void free_host_span(HostTier tier, const HostSpan& span) noexcept;
  void release_all_host_span_arenas() noexcept;

  // Coarse cuMemAddressReserve slabs sub-allocated into granule-aligned per-object VAs. Collapses thousands of
  // individual cuMemAddressReserve/Free driver calls (which degrade to ~100 ms each on WDDM once thousands of VMM
  // ranges exist) into O(1) slabs reserved in <0.1 ms with zero physical backing until mapped.
  struct VaSlab {
    uintptr_t base = 0;
    size_t bytes = 0;
    std::map<size_t, size_t> free_ranges;  // disjoint coalesced [offset -> length] spans
  };
  uintptr_t alloc_object_va(size_t bytes);
  void free_object_va(uintptr_t ptr, size_t bytes) noexcept;
  void release_all_object_va_slabs() noexcept;

  void map_host_granule_slots(ObjectRecord& rec, const std::vector<size_t>& slots, VmmStats* stats);
  void unmap_all_host_granules(ObjectRecord& rec, VmmStats* stats);
  void ensure_pageable_backing_range(ObjectRecord& rec, size_t offset, size_t bytes);
  void release_pageable_backing(ObjectRecord& rec) noexcept;

  // The record of `id` for a change: one to a weight object counts in weight_changes(), as the walks that clear every
  // object's bindings do.
  ObjectRecord& change(int id);
  // Keeps object_mapped_bytes_ equal to the records' mapped_bytes over a call that maps or unmaps `rec`'s pages,
  // whichever way it leaves.
  struct MappedBytesScope {
    ObjectTable& table;
    const ObjectRecord& rec;
    const size_t before;
    MappedBytesScope(ObjectTable& t, const ObjectRecord& r) : table(t), rec(r), before(r.mapped_bytes) {}
    MappedBytesScope(const MappedBytesScope&) = delete;
    MappedBytesScope& operator=(const MappedBytesScope&) = delete;
    ~MappedBytesScope() { table.object_mapped_bytes_ = table.object_mapped_bytes_ - before + rec.mapped_bytes; }
  };

  void register_audit_for(int id);
  void ensure_stream_arena_audit();
  // The device pool's ask (PagePool::GiveBackHeld): unmaps the last held granules, at least `need_bytes` of them (all
  // there are, if fewer), and gives them back.
  void give_back_stream_arena_held(size_t need_bytes, VmmStats* stats) noexcept;
  // Unmap mapped runs within granule range [first_g, end_g), returning each run's pool handles right after its unmap
  // (so a throwing unmap cannot strand handles), and zeroing their slots/refcounts. Updates mapped_bytes per run.
  void force_unmap_granule_range(ObjectRecord& rec, size_t first_g, size_t end_g, VmmStats* stats);

  PagePool& device_pool_;
  PagePool& host_pool_;
  std::unique_ptr<PageablePool> owned_pageable_pool_;
  PageablePool* pageable_pool_ = nullptr;
  bool register_audit_ = true;
  std::vector<ObjectRecord> objects_;
  std::vector<int> non_weight_ids_;  // sorted
  uint64_t weight_changes_ = 0;
  size_t object_mapped_bytes_ = 0;
  // Stable audit identity tokens (pointer addresses remain valid across vector growth).
  std::vector<std::unique_ptr<int>> audit_tokens_;

  uintptr_t stream_arena_va_ = 0;
  size_t stream_arena_va_bytes_ = 0;
  size_t stream_arena_mapped_bytes_ = 0;
  size_t stream_arena_live_bytes_ = 0;
  std::vector<uint64_t> stream_arena_granules_;
  // The held granules: a publish's (residency_mu exclusive) against an acquire's on a round's thread (shared).
  mutable std::mutex stream_arena_held_mu_;
  size_t stream_arena_held_bytes_ = 0;
  std::unique_ptr<int> stream_arena_audit_token_;
  struct PoolSpanEntry {
    size_t end = 0;
    int id = -1;
    bool is_resident = false;
  };
  // Disjoint active [lo, end) spans in stream_arena_va_ (both streaming arena bindings and resident pool bindings)
  // for O(log N) overlap guards instead of O(N) scans over every ObjectRecord.
  std::map<size_t, PoolSpanEntry> pool_spans_;
  size_t pool_arena_span_count_ = 0;
  size_t pool_resident_span_count_ = 0;

  struct OwnerKey {
    ObjectClass kind = ObjectClass::dense_weights;
    int owner_kind = 0;
    int owner_index = 0;
    int part = 0;
    bool operator==(const OwnerKey& o) const noexcept {
      return kind == o.kind && owner_kind == o.owner_kind && owner_index == o.owner_index && part == o.part;
    }
  };
  struct OwnerKeyHash {
    size_t operator()(const OwnerKey& k) const noexcept {
      uint64_t h = (uint64_t(uint8_t(k.kind)) << 56) ^ (uint64_t(uint32_t(k.owner_kind)) << 40) ^
                   (uint64_t(uint32_t(k.owner_index)) << 16) ^ uint64_t(uint32_t(k.part));
      h ^= h >> 33;
      h *= 0xff51afd7ed558ccdULL;
      h ^= h >> 33;
      return size_t(h);
    }
  };
  struct KindOwnerKey {
    ObjectClass kind = ObjectClass::dense_weights;
    int owner_kind = 0;
    bool operator==(const KindOwnerKey& o) const noexcept { return kind == o.kind && owner_kind == o.owner_kind; }
  };
  struct KindOwnerKeyHash {
    size_t operator()(const KindOwnerKey& k) const noexcept {
      return size_t((uint64_t(uint8_t(k.kind)) << 32) ^ uint64_t(uint32_t(k.owner_kind)));
    }
  };

  HostSpanArena pinned_span_;
  HostSpanArena pageable_span_;
  std::vector<VaSlab> object_va_slabs_;
  std::unordered_map<uint64_t, int> key_index_;
  std::unordered_map<OwnerKey, int, OwnerKeyHash> owner_index_;
  std::unordered_map<KindOwnerKey, size_t, KindOwnerKeyHash> backed_va_counts_;
  std::map<uintptr_t, int> device_va_index_;
};

}  // namespace flyx::cuda::paged
