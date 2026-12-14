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

#include "backends/cuda/runtime/paged/page_pool.h"
#include "backends/cuda/runtime/paged/pageable_pool.h"
#include "backends/cuda/runtime/working_set.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace flyx::cuda::paged {

enum class HostTier : uint8_t {
  none = 0,
  pinned = 1,
  pageable = 2,
};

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

const char* object_class_scope(ObjectClass kind);

struct ObjectDesc {
  int id = -1;            // manifest object id (-1: assign next sequential id)
  std::string name;
  ObjectClass kind = ObjectClass::dense_weights;
  int owner_kind = 0;     // 0=model, 1=layer, 2=visit, 3=region, 4=mover
  int owner_index = 0;
  int part = 0;
  uint32_t expert_first = 0;  // expert_group: first routed expert id declared by manifest
  uint32_t expert_count = 0;  // expert_group: routed expert count declared by manifest
  uint64_t key = 0;       // model-assigned stable cross-shape identity
  size_t va_bytes = 0;    // max VA span to reserve once (rounded up to granule)
  size_t bytes = 0;       // logical size for the current request
  int slices = 1;
  bool persistent = false;
  bool host_pageable = false;        // actual backing tier: true = pageable host copy (staged before pull); false = pinned
  bool release_host_on_move = false; // single_copy policy: release host backing after moving object into VRAM
  int8_t planned_host_pageable = -1; // tier stated by latest plan: -1 = unspecified, 0 = pinned, 1 = pageable
  int8_t compute_target = 0;         // flyx_res_compute_target (0=gpu, 1=gpu_host_read, 2=cpu)
  uint8_t* external_host = nullptr;
  size_t external_host_bytes = 0;  // required when external_host is set: the bound buffer's exact length
  bool has_host_copy = false;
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
  bool host_pageable = false;        // actual host backing tier (or preferred default before allocation)
  HostTier host_tier = HostTier::none;  // active host backing tier: none, pinned (host_pool_), or pageable (pageable_pool_)
  bool release_host_on_move = false; // single_copy policy: release host backing once object is moved resident on GPU
  int8_t planned_host_pageable = -1; // tier stated by latest plan: -1 = unspecified, 0 = pinned, 1 = pageable
  int8_t compute_target = 0;         // flyx_res_compute_target (0=gpu, 1=gpu_host_read, 2=cpu)

  size_t va_bytes = 0;
  size_t logical_bytes = 0;
  size_t granule = 0;

  uintptr_t device_va = 0;
  size_t mapped_bytes = 0;
  DeviceMapMode map_mode = DeviceMapMode::none;  // whole_prefix, interval, or none (nothing mapped)
  // Indexed by granule slot [0, va_bytes / granule): 0 = unmapped, non-zero = lent 1-granule handle.
  std::vector<uint64_t> device_granules;
  std::vector<uint32_t> device_refs;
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
  uint8_t* external_host = nullptr;
  size_t external_host_bytes = 0;  // length of the bound external buffer (0 when none bound); ranges past it are refused
  // Identity of the underlying host allocation backing external_host (defaults to external_host itself; callers that
  // sub-slice one contiguous allocation, such as a packed expert layer slab, pass the slab base). CUDA's
  // cudaMemcpyAsync rejects a single transfer spanning two separate cudaHostAlloc allocations even when WDDM places
  // them at adjacent virtual addresses, so StepExecutor::issue_pull only coalesces pieces sharing host_alloc_base().
  const uint8_t* external_host_alloc_base = nullptr;
  // Pre-mapped pinned host scratch arena slice for non-persistent write-back objects (e.g. row_result): avoids
  // per-step WDDM cuMemMap/cuMemSetAccess/cuMemUnmap during a pass.
  uint8_t* host_arena_ptr = nullptr;
  size_t host_arena_off = 0;
  size_t host_arena_bytes = 0;
  size_t host_scratch_hint_bytes = 0;
  // Packed 256B-aligned persistent host arena slice (for non-granule-aligned weight objects such as G=1 expert_group)
  // backed by host_pool_ (pinned) or pageable_pool_ (pageable) in refcounted 2 MiB granules: eliminates 2 MiB rounding
  // waste while preserving strict contiguity for StepExecutor coalescing and returning granules when refcount hits 0.
  int tier_arena_seg = -1;
  uint8_t* tier_arena_ptr = nullptr;
  const uint8_t* tier_arena_base = nullptr;
  size_t tier_arena_off = 0;
  size_t tier_arena_bytes = 0;

  // Sorted, disjoint, merged [begin, end) byte intervals valid in host memory / dirty on device.
  std::vector<std::pair<size_t, size_t>> host_valid;
  std::vector<std::pair<size_t, size_t>> dirty_ranges;

  uint8_t* fixed_device_ptr() const { return reinterpret_cast<uint8_t*>(device_va); }
  uint8_t* device_ptr() const { return reinterpret_cast<uint8_t*>(device_va); }
  uint8_t* host_ptr() const {
    if (external_host) return external_host;
    if (host_arena_ptr) return host_arena_ptr;
    if (tier_arena_ptr) return tier_arena_ptr;
    if (host_tier == HostTier::pageable) return pageable_va;
    return reinterpret_cast<uint8_t*>(host_va);
  }
  const uint8_t* host_alloc_base() const {
    if (external_host) return external_host_alloc_base ? external_host_alloc_base : external_host;
    if (host_arena_ptr) return host_arena_ptr;
    if (tier_arena_ptr) return tier_arena_base ? tier_arena_base : tier_arena_ptr;
    if (host_tier == HostTier::pageable) return pageable_va;
    return reinterpret_cast<const uint8_t*>(host_va);
  }
  bool is_host_arena_backed() const { return host_arena_ptr != nullptr; }
  bool is_tier_arena_backed() const { return tier_arena_ptr != nullptr; }
  bool has_host_backing() const {
    return external_host != nullptr || host_arena_ptr != nullptr || tier_arena_ptr != nullptr ||
           host_mapped_bytes > 0 || pageable_committed_bytes > 0;
  }
  bool is_host_gpu_accessible() const {
    return has_host_backing() && host_tier == HostTier::pinned && !host_pageable;
  }
  bool is_mapped() const { return mapped_bytes > 0; }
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

  // Attach an external pinned host buffer (e.g. WeightPages::host_data()). valid_bytes is the buffer's exact
  // length and is required whenever host_ptr is non-null: host ranges past it are refused (they would write past
  // the caller's pinned allocation), so there is no "assume it spans the VA" default. Passing a null host_ptr
  // (with has_copy=false) unbinds. Throws if has_copy is true and host_ptr is null.
  void bind_external_host(int id, uint8_t* host_ptr, bool has_copy, size_t valid_bytes = 0,
                          const uint8_t* alloc_base = nullptr);

  // Update logical byte size (must fit within reserved va_bytes).
  void set_logical_bytes(int id, size_t bytes);
  void set_host_pageable(int id, bool host_pageable);
  void set_release_host_on_move(int id, bool release_host_on_move);
  void set_planned_host_pageable(int id, int8_t planned_host_pageable);
  void set_compute_target(int id, int8_t compute_target);

  // Grow the reserved device VA span (re-reserves at a new base). Only valid with nothing mapped on the object
  // (between passes): load-time reservation publishes may arrive smallest-first, so the span grows to the grid max.
  void grow_device_va(int id, size_t new_va_bytes);

  // Ensure host backing covers [offset, offset + bytes) in the requested tier (uses external_host if bound, else
  // host_pool_ for pinned or pageable_pool_ for pageable). The 4-arg overload selects rec.host_tier if already backed
  // or rec.host_pageable otherwise.
  void ensure_host_backing_range(int id, size_t offset, size_t bytes, HostTier tier, VmmStats* stats = nullptr);
  void ensure_host_backing_range(int id, size_t offset, size_t bytes, VmmStats* stats = nullptr);
  void ensure_host_backing(int id, size_t bytes, HostTier tier, VmmStats* stats = nullptr) {
    ensure_host_backing_range(id, 0, bytes, tier, stats);
  }
  void ensure_host_backing(int id, size_t bytes, VmmStats* stats = nullptr) {
    ensure_host_backing_range(id, 0, bytes, stats);
  }
  struct PinnedAccessRange {
    int seg = -1;
    size_t first_g = 0;
    size_t end_g = 0;
  };
  // Batch-allocate host backing for multiple unbacked expert_group objects into one contiguous tier-arena span,
  // collapsing thousands of per-object cuMemSetAccess / VirtualAlloc calls into one per contiguous run.
  // When `out_deferred_access` is non-null (pinned tier only), skips vmm::access() and appends the newly mapped
  // granule runs so the caller can run apply_pinned_arena_access() concurrently with disk I/O before writing.
  void ensure_host_backing_batch(const std::vector<std::pair<int, size_t>>& items, HostTier tier,
                                 VmmStats* stats = nullptr,
                                 std::vector<PinnedAccessRange>* out_deferred_access = nullptr);
  void apply_pinned_arena_access(const PinnedAccessRange& range, VmmStats* stats = nullptr);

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
  // Clears host_valid unless external_host is bound.
  void release_host_backing(int id, VmmStats* stats = nullptr);

  // Defer cuMemUnmap of freed pinned tier_arena granules across a batched swap transition so newly retiring
  // objects immediately reuse already-mapped host spans with zero WDDM map/access/unmap churn.
  void begin_host_arena_reuse() noexcept { host_arena_defer_unmap_ = true; }
  void end_host_arena_reuse(VmmStats* stats = nullptr) noexcept;

  // Lazy-unmap / lazy-decommit caches for pinned_arena_ and pageable_arena_ granules: when enabled, freed
  // expert_group granules remain mapped/committed as warm free spans and are reclaimed on demand whenever the
  // pool approaches its cap or trims, eliminating ~500 ms WDDM cuMemUnmap + Windows VirtualUnlock/MEM_DECOMMIT
  // churn across prefill <-> decode transitions.
  void set_lazy_pinned_arena_unmap(bool on) noexcept { lazy_pinned_arena_unmap_ = on; }
  size_t pinned_arena_idle_bytes() const noexcept { return pinned_arena_idle_bytes_; }
  // Free-span bytes in pinned_arena_ already backed by live mapped granules (granule_refs > 0); reusable by
  // ensure_host_backing_batch without allocating new host_pool_ granules.
  size_t pinned_arena_free_backed_bytes() const noexcept;
  size_t reclaim_idle_pinned_arena(size_t need_bytes, VmmStats* stats = nullptr) noexcept;

  void set_lazy_pageable_arena_decommit(bool on) noexcept { lazy_pageable_arena_decommit_ = on; }
  size_t pageable_arena_idle_bytes() const noexcept { return pageable_arena_idle_bytes_; }
  size_t reclaim_idle_pageable_arena(size_t need_bytes) noexcept;

  // Release a granule-aligned sub-range [offset, offset + bytes) of a per-object host backing (pinned or pageable),
  // subtracting it from host_valid. Used by chunked bounce deadlock-breaking on giant objects larger than the bounce
  // buffer when both VRAM and RAM pools are 100% full.
  void release_host_granule_range(int id, size_t offset, size_t bytes, VmmStats* stats = nullptr);

  // Lock committed pageable backing ranges into the OS working set up to `lock_budget` bytes (Windows balance-set
  // protection; unlocked automatically when ranges decommit or on teardown). Returns locked bytes.
  size_t lock_pageable_working_set(size_t lock_budget, WorkingSetFloorResult* out_floor = nullptr);

  // Enumerate contiguous readable host memory runs backing active expert_group objects (for HybridPool registration).
  void for_each_readable_expert_host_run(const std::function<void(const uint8_t* base, size_t bytes)>& fn) const;

  // Accounting helpers for unified 3-tier pools (weight objects vs total).
  size_t weight_pinned_host_bytes() const;
  size_t weight_pageable_host_bytes() const;
  size_t total_pageable_host_bytes() const;

  // Pre-mapped pinned host scratch arena for non-persistent write-back objects (e.g. row_result banks): mapped
  // once at plan publish and reused across steps via first-fit slicing so per-step write_back / release_host
  // perform zero WDDM cuMemMap/cuMemSetAccess/cuMemUnmap calls.
  void ensure_host_scratch_arena(size_t target_bytes, VmmStats* stats = nullptr);
  void release_host_scratch_arena(VmmStats* stats = nullptr) noexcept;
  void set_host_scratch_hint(int id, size_t bytes);
  size_t host_scratch_arena_mapped_bytes() const { return host_scratch_mapped_bytes_; }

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
  void ensure_stream_arena(size_t target_bytes, VmmStats* stats = nullptr);
  // Rollback helper used only if a later pin fails inside the same load_plan call (M-7 atomicity) or at decode publish.
  void unmap_stream_arena_tail(size_t keep_mapped_bytes, VmmStats* stats = nullptr) noexcept;

  uint8_t* stream_arena_ptr() const { return reinterpret_cast<uint8_t*>(stream_arena_va_); }
  size_t stream_arena_va_bytes() const { return stream_arena_va_bytes_; }
  size_t stream_arena_mapped_bytes() const { return stream_arena_mapped_bytes_; }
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
  ObjectRecord& get(int id);
  size_t size() const { return objects_.size(); }
  size_t total_mapped_device_bytes() const;
  size_t granule() const { return device_pool_.granule(); }

  PagePool& device_pool() { return device_pool_; }
  PagePool& host_pool() { return host_pool_; }
  PageablePool& pageable_pool() { return *pageable_pool_; }

 private:
  struct HostArenaSegment {
    HostTier tier = HostTier::none;
    uintptr_t va_base = 0;
    size_t va_bytes = 0;
    size_t granule = 0;
    size_t backed_bytes = 0;  // mapped pinned or committed pageable granule bytes in this segment
    std::vector<uint32_t> granule_refs;
    std::vector<uint64_t> pinned_handles;
    std::vector<uint8_t> pageable_committed;
    std::vector<uint8_t> pageable_ws_locked;
    std::vector<std::pair<size_t, size_t>> free_spans;  // sorted disjoint 256B-aligned [lo, hi)
  };

  void alloc_tier_arena_slice(ObjectRecord& rec, size_t want_bytes, HostTier tier, VmmStats* stats);
  void free_tier_arena_slice(ObjectRecord& rec, VmmStats* stats) noexcept;
  void release_all_tier_arenas() noexcept;
  void acquire_host_granules_reclaiming(size_t need_g, std::vector<uint64_t>* out, VmmStats* stats);
  void map_host_granule_slots(ObjectRecord& rec, const std::vector<size_t>& slots, VmmStats* stats);
  void unmap_all_host_granules(ObjectRecord& rec, VmmStats* stats);
  void commit_pageable_range_reclaiming(uint8_t* base, size_t offset, size_t bytes);
  void ensure_pageable_backing_range(ObjectRecord& rec, size_t offset, size_t bytes);
  void release_pageable_backing(ObjectRecord& rec) noexcept;

  void register_audit_for(int id);
  void ensure_stream_arena_audit();
  // Unmap mapped runs within granule range [first_g, end_g), returning each run's pool handles right after its unmap
  // (so a throwing unmap cannot strand handles), and zeroing their slots/refcounts. Updates mapped_bytes per run.
  void force_unmap_granule_range(ObjectRecord& rec, size_t first_g, size_t end_g, VmmStats* stats);

  PagePool& device_pool_;
  PagePool& host_pool_;
  std::unique_ptr<PageablePool> owned_pageable_pool_;
  PageablePool* pageable_pool_ = nullptr;
  bool register_audit_ = true;
  std::vector<ObjectRecord> objects_;
  // Stable audit identity tokens (pointer addresses remain valid across vector growth).
  std::vector<std::unique_ptr<int>> audit_tokens_;

  uintptr_t stream_arena_va_ = 0;
  size_t stream_arena_va_bytes_ = 0;
  size_t stream_arena_mapped_bytes_ = 0;
  size_t stream_arena_live_bytes_ = 0;
  std::vector<uint64_t> stream_arena_granules_;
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

  uintptr_t host_scratch_va_ = 0;
  size_t host_scratch_va_bytes_ = 0;
  size_t host_scratch_mapped_bytes_ = 0;
  std::vector<uint64_t> host_scratch_granules_;
  std::vector<std::pair<size_t, size_t>> host_scratch_used_;  // sorted disjoint [off, end) slices in use

  std::vector<HostArenaSegment> pinned_arena_;
  std::vector<HostArenaSegment> pageable_arena_;
  bool host_arena_defer_unmap_ = false;
  bool lazy_pinned_arena_unmap_ = false;
  size_t pinned_arena_idle_bytes_ = 0;
  bool lazy_pageable_arena_decommit_ = false;
  size_t pageable_arena_idle_bytes_ = 0;
};

}  // namespace flyx::cuda::paged
