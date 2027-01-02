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
#include "backends/cuda/runtime/paged/backed_range.h"
#include "backends/cuda/runtime/paged/host_arena.h"
#include "backends/cuda/runtime/paged/host_transfer_engine.h"
#include "backends/cuda/runtime/paged/intervals.h"
#include "backends/cuda/runtime/paged/stream_arena.h"
#include "backends/cuda/runtime/paged/va_slabs.h"
#include "backends/cuda/runtime/working_set.h"
#include "core/interfaces/object_kind.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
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

using ObjectClass = interfaces::ObjectKind;

constexpr int kMaxObjectClass = int(ObjectClass::workspace);

// An object's names.  Two groups of experts that exchange their bytes exchange these (ObjectTable::exchange_names).
struct ObjectName {
  std::string name;
  ObjectClass kind = ObjectClass::dense_weights;
  int owner_kind = 0;     // flyx_res_owner_kind: 0=model, 1=layer, 2=visit, 3=region, 4=mover, 5=drafter
  int owner_index = 0;
  int part = 0;
  uint32_t expert_first = 0;  // expert_group: first routed expert id declared by manifest
  uint32_t expert_count = 0;  // expert_group: routed expert count declared by manifest
  uint64_t key = 0;       // model-assigned stable cross-shape identity
};

struct ObjectDesc : ObjectName {
  int id = -1;            // manifest object id (-1: assign next sequential id)
  size_t va_bytes = 0;    // max VA span to reserve once (rounded up to granule)
  size_t logical_bytes = 0;  // for the current request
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

struct ObjectRecord : ObjectDesc {
  bool active = false;
  size_t granule = 0;

  // On the device: granules at addresses of its own, or a place in the streaming arena, as streamed pieces or as a
  // phase's resident.
  BackedRange device;
  DeviceMapMode map_mode = DeviceMapMode::none;
  std::vector<uint32_t> device_uses;         // by granule: the acquired ranges that hold it
  std::vector<ArenaBinding> arena_bindings;
  static constexpr size_t kNoPoolOffset = ~size_t(0);
  size_t resident_pool_offset = kNoPoolOffset;
  size_t resident_pool_bytes = 0;

  // In host memory, in one tier at a time: a span of the tier's arena (host_base: the arena's), or for K/V and
  // recurrent state, which keep no more than the granules they need, a range of the object's own in each tier.  Its
  // addresses stay, so sessions come and go without moving them.
  HostTier host_tier = HostTier::none;
  HostSpan host_span{};
  uint8_t* host_base = nullptr;
  BackedRange pinned, pageable;
  size_t host_scratch_hint_bytes = 0;  // the least a transient span takes

  // Sorted, disjoint, merged [begin, end) byte intervals valid in host memory / dirty on device.
  Intervals host_valid;
  Intervals dirty_ranges;

  uint8_t* fixed_device_ptr() const { return device.ptr(); }
  size_t mapped_bytes() const { return device.backed_bytes(); }

  const BackedRange& own_host() const { return host_tier == HostTier::pageable ? pageable : pinned; }
  uint8_t* host_ptr() const { return host_base ? host_base + host_span.offset : own_host().ptr(); }
  const uint8_t* host_alloc_base() const { return host_base ? host_base : own_host().ptr(); }
  size_t host_backed_bytes() const {
    return host_base ? host_span.bytes : pinned.backed_bytes() + pageable.backed_bytes();
  }
  bool has_host_backing() const { return host_base != nullptr || host_backed_bytes() > 0; }
  bool is_host_span_backed() const { return host_base != nullptr; }
  bool is_transient_host_span() const { return host_base && host_span.lifetime == HostSpanLifetime::transient; }
  HostTier effective_host_tier() const noexcept {
    if (host_tier != HostTier::none) return host_tier;
    return planned_host_tier == HostTier::pageable ? HostTier::pageable : HostTier::pinned;
  }
  bool is_host_pageable() const noexcept { return effective_host_tier() == HostTier::pageable; }
  bool is_host_gpu_accessible() const { return has_host_backing() && host_tier == HostTier::pinned; }
  bool is_arena_bound() const { return !arena_bindings.empty(); }
  bool is_pool_resident() const { return resident_pool_offset != kNoPoolOffset && resident_pool_bytes > 0; }
  bool has_host_copy() const { return !host_valid.empty() && host_ptr() != nullptr; }
  bool is_dirty() const { return !dirty_ranges.empty(); }

  bool host_range_backed(size_t offset, size_t bytes) const;
  bool host_range_valid(size_t offset, size_t bytes) const;
  bool device_range_mapped(size_t offset, size_t bytes) const;
  bool has_dirty_in(size_t offset, size_t bytes) const;
  // Throws std::out_of_range, naming `op`, where the range leaves the object's addresses.
  void check_range(size_t offset, size_t bytes, const char* op) const;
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

  // The object of a stable key, or the lowest id with this kind, owner and part; -1 where none is.
  int find_by_key(uint64_t key) const noexcept;
  int find_by_owner(ObjectClass kind, int owner_kind, int owner_index, int part) const noexcept;
  // Whether any active object with the given (kind, owner_kind) has a non-empty VA reservation.
  bool has_backed_va_object(ObjectClass kind, int owner_kind) const noexcept;
  // O(log N) reverse lookup from a device pointer (shared phase-pool slot or per-object fixed VA) to object id + offset.
  int find_device_address(const void* ptr, size_t* out_offset = nullptr, bool* out_in_pool = nullptr) const noexcept;

  // Grow the reserved device VA span (re-reserves at a new base). Only valid with nothing mapped on the object
  // (between passes): load-time reservation publishes may arrive smallest-first, so the span grows to the grid max.
  void grow_device_va(int id, size_t new_va_bytes);

  // --- Host copies (object_host.cpp) ---
  // Ensure host backing covers [offset, offset + bytes) in the requested tier. The 4-arg overload selects
  // rec.effective_host_tier().
  void ensure_host_backing_range(int id, size_t offset, size_t bytes, HostTier tier, VmmStats* stats = nullptr);
  void ensure_host_backing_range(int id, size_t offset, size_t bytes, VmmStats* stats = nullptr) {
    ensure_host_backing_range(id, offset, bytes, get(id).effective_host_tier(), stats);
  }
  void ensure_host_backing(int id, size_t bytes, HostTier tier, VmmStats* stats = nullptr) {
    ensure_host_backing_range(id, 0, bytes, tier, stats);
  }
  void ensure_host_backing(int id, size_t bytes, VmmStats* stats = nullptr) {
    ensure_host_backing_range(id, 0, bytes, stats);
  }
  // The same for many objects (each with its bytes), the spans of all in one call: one driver call a contiguous run.
  // `unopened`: HostArena::alloc's.
  void ensure_host_backing_batch(const std::vector<std::pair<int, size_t>>& items, HostTier tier,
                                 VmmStats* stats = nullptr, std::vector<GranuleRange>* unopened = nullptr);

  // Moves host copies, with what is valid in them, to another tier (none: releases them).  The new place is taken
  // before the old one is given up, so where memory is short nothing has changed.  The batch goes in waves of
  // max_batch_bytes, the copies of a wave in one call of `copy` (none: memcpy).
  using CopyHost = std::function<void(const HostCopySpan*, size_t)>;
  void retier_host_backing(int id, HostTier dst_tier, VmmStats* stats = nullptr, const CopyHost& copy = {});
  void retier_host_backing_batch(const std::vector<int>& ids, HostTier dst_tier, VmmStats* stats = nullptr,
                                 const CopyHost& copy = {}, size_t max_batch_bytes = size_t(256) << 20);

  // Gives up `id`'s host copy.  A span's memory stays with its arena (HostArena::trim); a range of its own goes back to
  // the pool.
  void release_host_backing(int id, VmmStats* stats = nullptr);
  // Release a granule-aligned sub-range [offset, offset + bytes) of a sparse fixed-VA host backing (KV/state),
  // subtracting it from host_valid.
  void release_host_granule_range(int id, size_t offset, size_t bytes, VmmStats* stats = nullptr);
  void free_transient_host_spans() noexcept;

  // Lock committed pageable backing ranges into the OS working set up to `lock_budget` bytes (Windows balance-set
  // protection; unlocked automatically when ranges decommit or on teardown). Returns locked bytes.
  size_t lock_pageable_working_set(size_t lock_budget, WorkingSetFloorResult* out_floor = nullptr);

  // Pre-warm transient pinned scratch space at the top of the pinned HostSpanPool so per-step row_result write-backs
  // allocate/free spans in O(log N) CPU time with zero WDDM map/access/unmap calls during the pass.
  void prewarm_transient_pinned_scratch(size_t target_bytes, VmmStats* stats = nullptr);
  void set_host_scratch_hint(int id, size_t bytes);

  void add_host_valid_range(int id, size_t offset, size_t bytes);
  void clear_host_valid_range(int id, size_t offset, size_t bytes);
  void clear_host_valid(int id);
  void mark_dirty_range(int id, size_t offset, size_t bytes);
  void clear_dirty_range(int id, size_t offset, size_t bytes);
  void mark_dirty(int id, bool dirty = true);

  // The arena the weights and the steps' rows lie in, in a tier of host memory.
  HostArena& host_arena(HostTier tier) noexcept { return tier == HostTier::pinned ? pinned_arena_ : pageable_arena_; }
  const HostArena& host_arena(HostTier tier) const noexcept {
    return tier == HostTier::pinned ? pinned_arena_ : pageable_arena_;
  }
  size_t weight_host_bytes(HostTier tier) const noexcept { return host_arena(tier).persistent_live_bytes(); }

  // --- Device memory at an object's own addresses (object_table.cpp) ---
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

  // Unmap all objects' device pages and the streaming arena, returning every handle to device_pool_.
  // Precondition: all GPU streams accessing any object have been drained.
  void release_all_device(VmmStats* stats = nullptr);

  // --- Places in the streaming arena (object_arena.cpp), none of which overlaps another ---
  StreamArena& arena() noexcept { return arena_; }
  const StreamArena& arena() const noexcept { return arena_; }

  // Bind/unbind a streamed object's logical range [piece_offset, piece_offset + bytes) at arena_offset inside the
  // pre-mapped streaming arena. Pure metadata updates: zero VMM calls.
  void bind_arena_range(int id, size_t piece_offset, size_t bytes, size_t arena_offset);
  void unbind_arena_range(int id, size_t piece_offset, size_t bytes, size_t arena_offset);
  void clear_all_arena_bindings() noexcept;

  // Bind/unbind a phase-switching resident object at [pool_offset, pool_offset + bytes) of the arena.
  void bind_resident_pool_range(int id, size_t pool_offset, size_t bytes);
  void unbind_resident_pool_range(int id) noexcept;
  void clear_all_resident_pool_bindings() noexcept;

  // Canonical current device address lookup for step callers: returns the live streaming-arena address when `id` has
  // an active arena binding covering [offset, offset + bytes), or the object's fixed VA + offset otherwise.
  uint8_t* current_device_ptr(int id, size_t offset = 0, size_t bytes = 0) const;
  // Logical base pointer (address of logical offset 0) for kernels that index `base + pos * row`: the arena's address
  // for it when arena-bound, or `fixed_device_ptr()` otherwise.
  uint8_t* current_device_base_ptr(int id) const;
  bool device_range_resident_or_bound(int id, size_t offset, size_t bytes) const;

  const ObjectRecord& get(int id) const;
  size_t size() const { return objects_.size(); }
  // The streaming arena's mapped bytes and every object's own mapped pages.
  size_t total_mapped_device_bytes() const { return arena_.mapped_bytes() + object_mapped_bytes_; }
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
  // The record of `id` for a change: one to a weight object counts in weight_changes(), as the walks that clear every
  // object's bindings do.
  ObjectRecord& change(int id);
  // Gives `rec` addresses on the device; takes back those it has anywhere.
  void reserve_addresses(ObjectRecord& rec, size_t va_bytes);
  void free_addresses(ObjectRecord& rec) noexcept;
  void register_audit_for(int id);

  // Maps the granules of `range` that are not, and counts one more use of each; unmaps those of `range` that are, and
  // forgets their uses.
  void map_granules(ObjectRecord& rec, const GranuleRange& range, VmmStats* stats);
  void unmap_granules(ObjectRecord& rec, const GranuleRange& range, VmmStats* stats);
  // Keeps object_mapped_bytes_ equal to the records' mapped_bytes() over a call that maps or unmaps `rec`'s pages,
  // whichever way it leaves.
  struct MappedBytesScope {
    ObjectTable& table;
    const ObjectRecord& rec;
    const size_t before;
    MappedBytesScope(ObjectTable& t, const ObjectRecord& r) : table(t), rec(r), before(r.mapped_bytes()) {}
    MappedBytesScope(const MappedBytesScope&) = delete;
    MappedBytesScope& operator=(const MappedBytesScope&) = delete;
    ~MappedBytesScope() { table.object_mapped_bytes_ = table.object_mapped_bytes_ - before + rec.mapped_bytes(); }
  };

  // The arena of `tier`, its addresses reserved, for spans of `bytes` in all.
  HostArena& ready_host_arena(HostTier tier, size_t bytes);
  void place_host(ObjectRecord& rec, HostTier tier, const HostSpan& span);
  void forget_host(ObjectRecord& rec) noexcept;
  // The host copies in spans, each of `bytes`, to new spans of `tier`.
  struct SpanMove {
    int id = -1;
    size_t bytes = 0;
  };
  void move_host_spans(const std::vector<SpanMove>& moves, HostTier tier, VmmStats* stats, const CopyHost& copy);
  // Memory of `tier` for the granules under `ranges` of an object with host ranges of its own.
  void back_own_host(ObjectRecord& rec, HostTier tier, const Intervals& ranges, VmmStats* stats);

  // Throws where [offset, offset + bytes) of the arena is not mapped or another binding than `own`'s holds some of it.
  // `op`, `rec`: whose binding, for the message.
  void check_arena_range(const char* op, const ObjectRecord& rec, int own, size_t offset, size_t bytes) const;

  PagePool& device_pool_;
  PagePool& host_pool_;
  std::unique_ptr<PageablePool> owned_pageable_pool_;
  PageablePool* pageable_pool_ = nullptr;
  bool register_audit_ = true;
  VaSlabs addresses_;
  StreamArena arena_;
  HostArena pinned_arena_;
  HostArena pageable_arena_;
  std::vector<ObjectRecord> objects_;
  std::vector<int> non_weight_ids_;  // sorted
  uint64_t weight_changes_ = 0;
  size_t object_mapped_bytes_ = 0;
  // Stable audit identity tokens (pointer addresses remain valid across vector growth).
  std::vector<std::unique_ptr<int>> audit_tokens_;

  std::unordered_map<uint64_t, int> key_index_;
  using OwnerKey = std::array<int, 4>;  // kind, owner_kind, owner_index, part
  static OwnerKey owner_key(const ObjectName& name) {
    return {int(name.kind), name.owner_kind, name.owner_index, name.part};
  }
  std::map<OwnerKey, int> owner_index_;                                 // the lowest id of each
  std::map<std::pair<ObjectClass, int>, size_t> backed_va_counts_;      // by kind and owner_kind
  std::map<uintptr_t, int> device_va_index_;
};

}  // namespace flyx::cuda::paged
