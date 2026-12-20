// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once
#include <bit>

#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <map>
#include <span>
#include <limits>
#include <optional>
#include <string>
#include <vector>
#include <unordered_map>
#include <utility>
#include "core/interfaces/resource_manifest.h"
#include "core/interfaces/pageable_stage.h"
#include "flyx/backend_abi.h"

namespace flyx::plan {

struct PoolLayout;
struct StreamArenaPlan;
class UseTimeline;

enum class Keep : uint8_t { resident, streamed, lent, host_read };

enum class OwnershipPolicy : uint8_t { single_copy = 0, keep_host_for_streaming = 1 };

struct WalkPlan {
  std::vector<Keep> keep;
  std::vector<uint8_t> hold_between_uses;
  int pull_ahead = 1;
  std::vector<uint8_t> host_pageable;

  std::vector<uint8_t> host_file_backed;

  int stage_ahead = 0;
  std::vector<uint8_t> moves_off_device_in_other_phase;

  std::vector<uint8_t> compute_target;
  std::vector<OwnershipPolicy> ownership;
  std::vector<int8_t> host_tier;
  std::vector<flyx_cold_split> cold_splits;
};

WalkPlan keep_everything(const interfaces::ResourceManifest& m, Keep how = Keep::resident);

WalkPlan floor_plan(const interfaces::ResourceManifest& m);

struct Piece {
  int object = 0;
  int slice = 0;
  uint64_t bytes = 0;
  uint64_t offset = 0;
  bool operator==(const Piece&) const = default;
};

struct LiveItem {
  int object = -1;
  int slice = 0;
  interfaces::ObjectKind kind = interfaces::ObjectKind::dense_weights;
  interfaces::ObjectOwner owner;
  Keep how = Keep::resident;
  bool prefetch = false;
  uint64_t bytes = 0;
};

struct StepWalk {
  uint64_t live_bytes = 0;
  uint64_t arena_live_bytes = 0;
  uint64_t held_bytes = 0;
  uint64_t resident_bytes = 0, lent_bytes = 0, streamed_bytes = 0, prefetch_bytes = 0, workspace_bytes = 0;
  uint64_t streamed_padding_bytes = 0;
  uint64_t h2d_before = 0;
  uint64_t d2h_after = 0;
  uint64_t host_read_bytes = 0;
  std::vector<Piece> pull_for_next;
  std::vector<Piece> allocate;
  std::vector<Piece> release;
  std::vector<Piece> write_back;
  std::vector<Piece> release_host;
  std::vector<Piece> stage;
  double stage_ms = 0.0;
  std::vector<LiveItem> live;

  uint32_t vmm_map_calls = 0;
  uint32_t vmm_unmap_calls = 0;
  uint32_t vmm_access_calls = 0;
  uint32_t vmm_mapped_granules = 0;
  uint32_t vmm_unmapped_granules = 0;
  uint32_t vmm_access_granules = 0;
  double vmm_overhead_ms = 0.0;
};

struct ReuseGap {
  Piece piece;
  int from = 0, to = 0;
  uint64_t hold_byte_steps = 0;
  uint64_t repull_h2d = 0, repull_d2h = 0;
};

struct VmmCostModel {
  uint64_t granule_bytes = 0;
  double map_ms_per_granule = 0.0;
  double unmap_ms_per_granule = 0.0;
  double access_ms_per_granule = 0.0;

  bool valid() const {
    return granule_bytes > 0 && map_ms_per_granule > 0.0 && unmap_ms_per_granule > 0.0 && access_ms_per_granule > 0.0;
  }
};

struct WalkOptions {
  bool detail = false;
  std::optional<VmmCostModel> vmm;

  uint32_t stream_arena_kind_mask = ~0u;

  bool include_workspace_in_arena = true;

  bool include_lent_in_arena = false;

  uint64_t held_granule_bytes = 2ull << 20;

  bool exclude_decode_lent_rows = false;

  bool pack_resident_weights_in_pool = false;

  double stage_bw_bytes_per_ms = 0.0;

  uint64_t carried_prefill_bytes = 0;
};

struct WalkResult {
  std::vector<StepWalk> steps;
  std::vector<Piece> pull_before_first;
  std::vector<Piece> stage_before_first;

  std::vector<Piece> resident_spans;
  double stage_ms_total = 0.0;
  uint64_t stage_ring_bytes = 0;
  uint64_t pageable_bytes = 0;
  uint64_t private_pageable_bytes = 0;
  uint64_t host_pageable_peak_bytes = 0;
  std::vector<ReuseGap> gaps;
  int peak_step = -1;
  uint64_t peak_bytes = 0;
  uint64_t stream_arena_bytes = 0;
  uint64_t carried_prefill_bytes = 0;
  uint64_t peak_streamed_bytes = 0;
  uint64_t peak_transient_bytes = 0;
  uint64_t arena_packing_waste_bytes = 0;
  uint64_t arena_peak_bytes = 0;
  int arena_peak_step = -1;
  uint64_t held_peak_bytes = 0;
  int held_peak_step = -1;

  uint64_t pageable_stage_bytes = 0;
  uint64_t host_bytes_ever_needed = 0;
  uint64_t other_phase_host_bytes = 0;
  uint64_t host_peak_bytes = 0;
  int host_peak_step = -1;
  std::array<uint64_t, 12> host_peak_by_kind{};
  uint64_t resident_bytes = 0;
  uint64_t h2d_total = 0, d2h_total = 0, host_read_total = 0;
  uint64_t vmm_map_calls_total = 0;
  uint64_t vmm_unmap_calls_total = 0;
  uint64_t vmm_access_calls_total = 0;
  uint64_t vmm_mapped_granules_total = 0;
  uint64_t vmm_unmapped_granules_total = 0;
  uint64_t vmm_access_granules_total = 0;
  double vmm_overhead_total_ms = 0.0;
  // Initial publication can share a VMM granule across packed weights.
  std::optional<uint64_t> published_granules;
  bool valid = true;
  const char* error = nullptr;
};

uint64_t walk_pool_need(const WalkResult& w);

uint64_t walk_held_vram(const WalkResult& w);

WalkResult walk(const interfaces::ResourceManifest& manifest, const WalkPlan& plan, const WalkOptions& options = {},
                const UseTimeline* timeline = nullptr);

bool lives_in_decode_seq_allocation(interfaces::ObjectKind kind, interfaces::OwnerKind owner);

int8_t resolved_host_tier(const WalkPlan& plan, int object_id);

struct TransitionHostDeltas {
  uint64_t releasing_weight_pinned = 0;
  uint64_t releasing_weight_pageable = 0;
  uint64_t demoting_weight_pinned = 0;
  uint64_t retiring_weight_pinned = 0;
  uint64_t retiring_weight_pageable = 0;

  uint64_t weight_pinned_after(uint64_t pinned_before) const;
  uint64_t weight_pageable_after(uint64_t pageable_before) const;
};

TransitionHostDeltas transition_host_deltas(const interfaces::ResourceManifest& manifest, const WalkPlan& outgoing,
                                            const WalkPlan& incoming);

std::vector<std::pair<uint64_t, uint64_t>> active_state_intervals(const interfaces::ResourceManifest& manifest,
                                                                  int obj_id);

uint64_t active_state_committed_bytes(const interfaces::ResourceManifest& manifest, int obj_id, uint64_t granule_bytes);

std::vector<uint64_t> active_state_committed_bytes_all(const interfaces::ResourceManifest& manifest,
                                                       uint64_t granule_bytes);

struct WireStorage {
  std::vector<std::string> names;
  std::vector<flyx_res_object> objects;
  std::vector<flyx_res_step> steps;
  std::vector<flyx_res_piece> pull_before_first;
  std::vector<flyx_res_piece> pieces;
  std::vector<flyx_res_piece> stage_before_first;
  std::vector<flyx_res_slot> resident_slots;
  std::vector<flyx_res_clobber> clobbers;
  std::vector<flyx_res_piece> resident_spans;
  std::vector<flyx_cold_split> cold_splits;
  bool is_decode = false;
  flyx_res_pass_plan header{};
};
struct FlatResourcePlan : WireStorage {
  FlatResourcePlan() = default;
  FlatResourcePlan(const FlatResourcePlan& source) : WireStorage(source) { rebind_pointers(); }
  FlatResourcePlan(FlatResourcePlan&& source) noexcept : WireStorage(std::move(source)) { rebind_pointers(); }
  FlatResourcePlan& operator=(FlatResourcePlan other) noexcept {
    WireStorage::operator=(std::move(other));
    rebind_pointers();
    return *this;
  }
  void rebind_pointers();
  const flyx_res_pass_plan* c_pass() const { return &header; }
  flyx_res_pass_plan* mutable_c_pass() { return &header; }
  flyx_res_layout make_layout(uint64_t device_pool_va_bytes = 0) const;
};
FlatResourcePlan flatten_resource_plan(const interfaces::ResourceManifest& manifest, const WalkResult& walk_result,
                                       const interfaces::ManifestRequest& req, uint64_t max_workspace_bytes = 0,
                                       const std::unordered_map<uint64_t, uint64_t>* max_object_bytes = nullptr,
                                       const WalkPlan* walk_plan = nullptr, const StreamArenaPlan* arena_plan = nullptr,
                                       const PoolLayout* active_layout = nullptr,
                                       const PoolLayout* decode_layout = nullptr, bool emit_promotions = false);

uint64_t simulate_flat_plan_held_peak(const flyx_res_pass_plan& plan, bool is_decode, uint32_t active_classes_mask,
                                      uint64_t granule_bytes, uint64_t existing_arena_mapped_bytes = 0,
                                      int* peak_step_out = nullptr);
inline constexpr uint64_t kPoolSlotAlignment = 256;

struct PoolSlotLayout {
  int object_id = -1;
  uint64_t offset = 0;
  uint64_t bytes = 0;
  bool dual_copy = false;
};

struct PoolLayoutRequest {
  std::vector<int> objects;
  std::vector<double> heat;
  std::vector<uint8_t> fixed_va;
  uint64_t alignment = kPoolSlotAlignment;
};

struct PoolLayout {
  bool valid = true;
  std::string error;
  std::vector<PoolSlotLayout> slots;
  std::vector<int> fixed_objects;
  uint64_t end_bytes = 0;
  uint64_t dual_copy_boundary = 0;
  uint64_t dual_copy_bytes = 0;

  const PoolSlotLayout* find(int object_id) const;
};

std::vector<const PoolSlotLayout*> slots_by_object(const PoolLayout& layout, size_t object_count);

bool pool_layout_fixed_kind(interfaces::ObjectKind kind);

PoolLayout build_pool_layout(const interfaces::ResourceManifest& manifest, const PoolLayoutRequest& request);

uint64_t decode_pool_fragment_bytes(const std::vector<uint64_t>& largest_expert_bytes);

PoolLayout update_pool_layout(const interfaces::ResourceManifest& manifest, const PoolLayoutRequest& request,
                              const PoolLayout* prev, uint64_t ceiling_bytes = 0, uint64_t hard_ceiling_bytes = 0);

PoolLayout build_prefill_resident_slots(const interfaces::ResourceManifest& manifest, const PoolLayoutRequest& request,
                                        uint64_t arena_bytes, const PoolLayout* decode_layout = nullptr,
                                        uint64_t ceiling_bytes = 0, uint64_t hard_ceiling_bytes = 0);

std::string validate_pool_layout(const interfaces::ResourceManifest& manifest, const PoolLayout& layout,
                                 uint64_t alignment = kPoolSlotAlignment);

struct DualCopyBudget {
  uint64_t safe_free_pinned_bytes = 0;
  uint64_t max_prefill_arena_bytes = 0;
  uint64_t device_room_bytes = 0;
  uint64_t fixed_bytes = 0;

  uint64_t dual_copy_watermark() const;

  uint64_t device_resident_span() const;
};

void tag_dual_copy(PoolLayout& layout, uint64_t boundary);
inline void tag_dual_copy(PoolLayout& layout, const DualCopyBudget& budget) {
  tag_dual_copy(layout, budget.dual_copy_watermark());
}

struct StepArenaWrite {
  int step = 0;
  uint64_t lo = 0, hi = 0;
  int object_id = -1;
};

enum class ClobberAction : uint8_t {
  drop,
  evict,
};

struct ClobberEntry {
  int object_id = -1;
  int first_write_step = 0;
  ClobberAction action = ClobberAction::drop;
};

std::vector<ClobberEntry> clobber_list(const PoolLayout& decode_layout, const std::vector<StepArenaWrite>& writes);

struct StreamedPull {
  int object_id = -1;
  int step = 0;
  uint64_t arena_offset = 0;
  uint64_t piece_offset = 0;
  uint64_t bytes = 0;
  bool promote_in_place = false;
};

void compute_in_place_promotions(const PoolLayout& decode_layout, const std::vector<StepArenaWrite>& writes,
                                 std::vector<StreamedPull>& pulls);
inline constexpr uint64_t kStreamArenaAlignBytes = 256;

inline constexpr uint64_t kLegacyVmmGranuleBytes = 2ull << 20;

inline constexpr uint32_t kWorkspaceClassBit = 1u << 12;

enum class StreamArenaStrategy : uint8_t {

  step_order_first_fit = 0,

  largest_first = 1,
};

struct StreamArenaOptions {
  uint64_t alignment_bytes = kStreamArenaAlignBytes;
  bool coalesce_adjacent_experts = true;
  uint64_t legacy_vmm_granule_bytes = kLegacyVmmGranuleBytes;
  StreamArenaStrategy strategy = StreamArenaStrategy::largest_first;

  uint32_t object_kind_mask = ~0u;

  bool include_workspace = true;

  bool include_lent = false;

  bool optimize_wb_overlap = true;
  bool compute_legacy_vmm = true;

  uint64_t carried_prefill_bytes = 0;

  const PoolLayout* decode_layout = nullptr;
};

struct StreamLifetime {
  int id = 0;
  int object = -1;
  int slice = 0;
  uint64_t piece_offset = 0;
  uint64_t bytes = 0;
  int acquire_step = -1;
  int first_live_step = 0;
  int release_step = 0;
  bool from_pull = true;
  uint64_t arena_offset = 0;
  int coalesced_block_id = -1;
};

struct CoalescedCopy {
  int acquire_step = -1;
  int release_step = 0;
  uint64_t arena_offset = 0;
  uint64_t bytes = 0;
  int first_object = -1;
  int object_count = 0;
  std::vector<int> lifetime_ids;
};

struct StreamArenaPlan {
  uint64_t arena_bytes = 0;
  uint64_t carried_prefill_bytes = 0;
  uint64_t peak_streamed_bytes = 0;
  int peak_streamed_step = -1;
  uint64_t peak_transient_bytes = 0;
  int peak_transient_step = -1;
  uint64_t alignment_bytes = kStreamArenaAlignBytes;
  StreamArenaStrategy strategy = StreamArenaStrategy::largest_first;
  uint32_t object_kind_mask = ~0u;
  bool include_workspace = false;
  bool include_lent = false;

  std::vector<StreamLifetime> lifetimes;
  std::vector<uint64_t> step_workspace_offsets;
  std::vector<CoalescedCopy> pull_before_first_copies;
  std::vector<std::vector<CoalescedCopy>> step_pull_copies;

  uint64_t raw_pull_pieces = 0;
  uint64_t coalesced_pull_copies = 0;
  uint64_t legacy_vmm_mapped_granules = 0;
  uint64_t legacy_vmm_unmapped_granules = 0;

  bool valid = true;
  std::string error;
};

struct StreamArenaSize {
  bool valid;
  uint64_t arena_bytes, peak_streamed_bytes, peak_transient_bytes;
};
StreamArenaSize measure_stream_arena(const interfaces::ResourceManifest& manifest, const WalkPlan& walk_plan,
                                     const WalkResult& walk, const StreamArenaOptions& options);

StreamArenaPlan plan_stream_arena(const interfaces::ResourceManifest& manifest, const WalkPlan& walk_plan,
                                  const WalkResult& walk, const StreamArenaOptions& options = {});

bool validate_stream_arena(const interfaces::ResourceManifest& manifest, const WalkPlan& walk_plan,
                           const WalkResult& walk, const StreamArenaPlan& plan, std::string* err = nullptr);
struct PageableStageRounds {
  int round_rows = 0;
  std::map<int, int> top_k_by_layer;
  bool operator==(const PageableStageRounds&) const = default;
};

bool pageable_host_read(const WalkPlan&, size_t);
uint64_t decode_pageable_stage_bytes(const interfaces::ResourceManifest&, const WalkPlan&, const PageableStageRounds&);
uint64_t walk_device_need(const WalkResult&);

uint64_t object_key_of(const interfaces::ResourceObject&);
uint64_t unscoped_object_key_of(const interfaces::ResourceObject&);
bool is_weight_object_kind(interfaces::ObjectKind);
uint64_t ceil_granules(uint64_t bytes, uint64_t granule);

class ManifestKeys {
 public:
  explicit ManifestKeys(size_t objects) : table_(std::bit_ceil(2 * objects + 1)) {}

  bool insert(uint64_t key) {
    if (!key) {
      if (zero_) return false;
      zero_ = true;
      return true;
    }
    const size_t mask = table_.size() - 1;
    size_t i = size_t(((key ^ (key >> 32)) * 0x9e3779b97f4a7c15ull) >> 16) & mask;
    while (table_[i]) {
      if (table_[i] == key) return false;
      i = (i + 1) & mask;
    }
    table_[i] = key;
    return true;
  }

 private:
  std::vector<uint64_t> table_;
  bool zero_ = false;
};

// ManifestKeys that also maps each key to a non-negative value (an object id): the first insert of a key wins.
class ManifestKeyIndex {
 public:
  explicit ManifestKeyIndex(size_t objects) : keys_(std::bit_ceil(2 * objects + 1)), values_(keys_.size(), -1) {}

  bool insert(uint64_t key, int value) {
    if (!key) {
      if (zero_value_ >= 0) return false;
      zero_value_ = value;
      return true;
    }
    const size_t i = slot(key);
    if (keys_[i]) return false;
    keys_[i] = key;
    values_[i] = value;
    return true;
  }

  // The value inserted with `key`, or -1.
  int find(uint64_t key) const {
    if (!key) return zero_value_;
    const size_t i = slot(key);
    return keys_[i] ? values_[i] : -1;
  }

 private:
  // The slot holding `key`, or the empty slot where it would go.
  size_t slot(uint64_t key) const {
    const size_t mask = keys_.size() - 1;
    size_t i = size_t(((key ^ (key >> 32)) * 0x9e3779b97f4a7c15ull) >> 16) & mask;
    while (keys_[i] && keys_[i] != key) i = (i + 1) & mask;
    return i;
  }

  std::vector<uint64_t> keys_;
  std::vector<int> values_;
  int zero_value_ = -1;
};


class PieceFifo {
 public:
  explicit PieceFifo(const interfaces::ResourceManifest& manifest) : object_count_(manifest.objects.size()) {}

  bool empty() const { return pending_ == 0; }

  // IDs are nonnegative indices in the caller's list of jobs or lifetimes.
  void push(const Piece& p, int id) {
    if (by_object_.empty() && size_t(p.object) < object_count_) by_object_.resize(object_count_);
    Queue& q = size_t(p.object) < object_count_ ? by_object_[size_t(p.object)] : synthetic_[p.object];
    int i = free_;
    if (i < 0) {
      i = int(slots_.size());
      slots_.push_back({p, id});
    } else {
      free_ = slots_[size_t(i)].next;
      slots_[size_t(i)] = {p, id};
    }
    if (q.last < 0) q.first = i;
    else slots_[size_t(q.last)].next = i;
    q.last = i;
    ++pending_;
  }

  int pop(const Piece& p) {
    if (empty()) return -1;
    if (size_t(p.object) < by_object_.size()) return pop(by_object_[size_t(p.object)], p);
    auto it = synthetic_.find(p.object);
    return it == synthetic_.end() ? -1 : pop(it->second, p);
  }

 private:
  struct Queue {
    int first = -1, last = -1;
  };
  struct Entry {
    Piece piece;
    int id;
    int next = -1;
  };

  int pop(Queue& q, const Piece& p) {
    int prev = -1;
    for (int i = q.first; i >= 0; i = slots_[size_t(i)].next) {
      Entry& e = slots_[size_t(i)];
      if (e.piece == p) {
        if (prev < 0) q.first = e.next;
        else slots_[size_t(prev)].next = e.next;
        if (q.last == i) q.last = prev;
        e.next = free_;
        free_ = i;
        --pending_;
        return e.id;
      }
      prev = i;
    }
    return -1;
  }

  const size_t object_count_;
  size_t pending_ = 0;
  std::vector<Queue> by_object_;
  std::unordered_map<int, Queue> synthetic_;  // synthetic keys outside the manifest
  std::vector<Entry> slots_;
  int free_ = -1;
};

class UseTimeline {
 public:
  static constexpr int kNever = INT_MAX;
  struct History {
    std::vector<int> visits, pulls;
    bool written = false, whole_reads = true;
    int first_use() const { return visits.empty() ? -1 : visits.front(); }
  };
  explicit UseTimeline(const interfaces::ResourceManifest&);
  bool indexes(const interfaces::ResourceManifest& m) const { return source == &m; }
  bool valid_references() const { return valid; }
  int objects() const { return static_cast<int>(timeline.size()); }
  const History& operator[](size_t object) const { return timeline.at(object); }
  std::span<const int> uses(int id) const;
  int next_use(int id, int step) const;
  int cyclic_distance(int id, int step) const;
  bool live(int id, int step, int ahead, bool held) const;

 private:
  const interfaces::ResourceManifest* source;
  std::vector<History> timeline;
  bool valid = true;
};

}  // namespace flyx::plan
