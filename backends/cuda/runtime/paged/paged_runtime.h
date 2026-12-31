// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Per-model paged runtime: owns the VRAM and pinned-host PagePools, fixed-VA ObjectTable, active walk StepLists, and
// StepExecutor. Receives flat ABI 100 resource plans from core and makes zero placement decisions of its own.
#pragma once

#include "backends/cuda/runtime/device_budget.h"
#include "backends/cuda/runtime/paged/cuda_transfer_backend.h"
#include "backends/cuda/runtime/paged/evict_schedule.h"
#include "backends/cuda/runtime/paged/host_transfer_engine.h"
#include "backends/cuda/runtime/paged/object_table.h"
#include "backends/cuda/runtime/paged/page_pool.h"
#include "backends/cuda/runtime/paged/pageable_pool.h"
#include "backends/cuda/runtime/paged/settled_weights.h"
#include "backends/cuda/runtime/paged/step_executor.h"
#include "flyx/backend_abi.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

struct flyx_seq;

namespace flyx::cuda::paged {

struct PlanInput;
struct TranslatedPlan;
class PhaseSwitch;

constexpr uint32_t object_class_bit(ObjectClass c) { return 1u << uint32_t(c); }
constexpr uint32_t kAllObjectClasses = (1u << (kMaxObjectClass + 1)) - 1u;

class PagedRuntime {
 public:
  explicit PagedRuntime(int device = -1, uint32_t active_classes_mask = kAllObjectClasses,
                        PagePool::BytesCallback on_dev_bytes = {}, PagePool::BytesCallback on_host_bytes = {},
                        bool register_audit = true, PageablePool::BytesCallback on_pageable_bytes = {});
  PagedRuntime(const PagedRuntime&) = delete;
  PagedRuntime& operator=(const PagedRuntime&) = delete;
  ~PagedRuntime();

  // Explicit ABI 124 operations (replaces phase-multiplexed load_plan):
  //   reserve:       early load VA reservation + VMM cost probe (no weight copies, no pool prewarm)
  //   place:         load-time weight placement + DevicePool VA reservation
  //   enter_prefill: publish a prefill pass plan (transient arena + optional carried prefill prefix)
  //   enter_decode:  publish a steady decode plan (graph-fixed slots)
  //   clear:         drop active plan, pins, and pool scratch
  void reserve(const flyx_res_layout& layout);
  void place(const flyx_res_layout& layout, size_t live_pinned_ceiling = std::numeric_limits<size_t>::max());
  void enter_prefill(const flyx_res_pass_plan& plan, bool preserve_resident_kv = false,
                     size_t phase0_pool_ceiling = std::numeric_limits<size_t>::max(),
                     size_t live_pinned_ceiling = std::numeric_limits<size_t>::max());
  void enter_decode(const flyx_res_pass_plan& plan, bool preserve_resident_kv = false,
                    size_t live_pinned_ceiling = std::numeric_limits<size_t>::max());
  void clear();

  // Populate out_tier[0..n_objects) (0 = pinned, 1 = pageable, 2 = no host backing) from live ObjectTable state.
  void fill_live_host_tier(const flyx_res_object* objects, uint32_t n_objects, uint8_t* out_tier) const;

  // A model whose weights all fit (settled_weights.h).  settle_weights, after a decode publish of `plan` whose weights
  // are bound: remembers where they are when every weight object of the table holds its pool slot with its bytes there
  // and nothing of it is still to move, else forgets.  weights_settled: that still holds, any change to a weight
  // object, its contents or its hold since then ends it.  weights_stayed: the last publish also left them alone.
  void settle_weights(const flyx_res_pass_plan& plan);
  bool weights_settled() const noexcept;
  bool weights_stayed() const noexcept { return last_load_diag_.weights_stayed && weights_settled(); }
  // Whether publishing `plan` would leave every weight where it is, bindings included.
  bool plan_keeps_weights(const flyx_res_pass_plan& plan, uint32_t phase) const;

  // Resident contents are the class wiring's to load (this runtime only maps/pins). After a successful load_plan
  // these expose where a pin lives and how large it is.
  bool is_resident_object(int tid) const;
  bool is_host_read_object(int tid) const { return host_read_tids_.count(tid) != 0; }
  // A decode plan's streamed dense weights (dense_weights kept streamed in phase 1): the decode rounds copy each into
  // the dense decode ring ahead of its reads (bind_weights.h decode_dense_*), outside the step lists.
  bool is_decode_streamed_object(int tid) const { return decode_streamed_tids_.count(tid) != 0; }
  uint64_t kv_draft_epoch(int tid) const {
    const auto it = kv_draft_epoch_.find(tid);
    return it != kv_draft_epoch_.end() ? it->second : 0;
  }
  size_t resident_bytes_for_object(int tid) const;  // pinned bytes for tid (0 when not resident)
  const uint8_t* resident_device_ptr(int tid) const;  // fixed VA or shared-pool ptr (nullptr when not resident)
  // Where a copy enqueued inside a lane's work writes `bytes` from `host_src` for `tid`, checked against the pin
  // (nullptr for no bytes).
  uint8_t* resident_load_target(int tid, const uint8_t* host_src, size_t bytes) const;
  // Objects marked resident in the phase-2 load plan stay resident across every plan in the session (no host copy).
  bool is_session_resident_object(int tid) const;
  void pin_resident_object(int tid, size_t bytes);
  void unpin_resident_object(int tid);
  // Demand-paging helpers for fixed-VA persistent objects (kv_exact, kv_draft, recurrent_state):
  // - grow_resident_span: maps any unmapped granules covering [offset, offset + bytes) into an already-resident
  //   fixed-VA object (no-op fast path when already mapped; returns true if any granules were mapped).
  // - trim_resident_object_spans: after the caller has drained all GPU streams touching `tid`, releases every
  //   mapped granule of `tid` outside `keep_spans` (returns true if any granules were unmapped).
  bool grow_resident_span(int tid, size_t offset, size_t bytes);
  bool trim_resident_object_spans(int tid, const std::vector<std::pair<size_t, size_t>>& keep_spans);

  // First pack into the shared phase pool. A phase-2 plan's resident weights (drafter, head, dense, embed, or
  // expert_group — both dual-copy and single-copy) that have no fixed-VA pages yet are first-pack candidates:
  // place_first_pack_in_pool lays them out in one monotonic pass inside the shared phase pool (low offsets: dual-copy
  // drafter -> head -> tail layers; high offsets: single-copy early layers). Any candidate still open when an
  // executable or phase-4 plan publishes without weight binding is adopted as session-resident.
  bool is_first_pack_candidate(int tid) const { return first_pack_candidates_.count(tid) != 0; }
  void adopt_first_pack_candidates();
  void place_first_pack_in_pool(const std::vector<std::pair<int, size_t>>& items);
  bool is_first_pack_pool_object(int tid) const { return first_pack_pool_tids_.count(tid) != 0; }
  // Weights loaded with a dedicated dual-copy pinned host mirror in the low prefix [0 .. D_dual) of the shared pool:
  // retain their host mirror across phase-1 decode publishes while pinned memory permits, so prefill evictions cost
  // 0 D2H.
  void mark_dual_copy_host(int tid) {
    if (tid >= 0) dual_copy_host_tids_.insert(tid);
    unsettle();
  }
  bool is_dual_copy_host(int tid) const { return dual_copy_host_tids_.count(tid) != 0; }

  // Async reverse-layer eviction fences (Cut 3b/3c): owned by PagedRuntime so they span across
  // enter_prefill -> bind_paged_weights -> tail_preload -> StepExecutor steps -> finish/abort/enter_decode.
  bool has_pending_evictions() const noexcept { return evict_tracker_.pending_count() > 0; }
  bool has_pending_eviction_for_object(int tid) const noexcept { return evict_pending_tids_.count(tid) != 0; }
  void poll_evictions();
  void wait_evict_fences_for_range(cudaStream_t stream, size_t lo, size_t hi);
  void wait_evict_for_object(int tid, cudaStream_t stream, bool host_cpu_read);
  bool poll_evict_object_ready(int tid);
  std::vector<cudaEvent_t> collect_evict_events_for_range(size_t lo, size_t hi);
  std::vector<cudaEvent_t> collect_evict_events_for_object(int tid);
  void drain_evictions();
  void record_promoted_slots(const std::vector<PromotedArenaSlot>& slots);

  // Shared pre-mapped phase pool (prefill <-> decode zero-VMM transitions): phase-switching resident objects live
  // inside ObjectTable::stream_arena_va_ sized to max(prefill_pool_end, decode_pool_end). Decode-resident weights
  // outside the prefill's arena survive it untouched and need zero re-copy on warm requests.
  struct PoolSlot {
    int tid = -1;
    size_t offset = 0;
    size_t bytes = 0;
  };
  bool has_shared_phase_pool() const { return shared_phase_pool_enabled_; }
  bool is_pool_contents_valid(int tid, size_t bytes) const;
  bool is_high_zone_vram_valid(int tid, size_t bytes) const;
  void mark_pool_contents_valid(int tid, size_t offset, size_t bytes);
  bool is_runtime_populated(int tid, size_t bytes) const;
  void mark_runtime_populated(int tid, size_t bytes);
  // Takes both marks back: the device does not hold the object's bytes after all.
  void forget_contents(int tid) noexcept;
  std::vector<PoolSlot> high_zone_decode_pool_weights() const;
  std::vector<PoolSlot> decode_pool_weights() const;
  uint8_t* decode_pool_ptr(int tid) const;
  size_t shared_pool_prefill_end_bytes() const { return prefill_pool_end_bytes_; }
  size_t shared_pool_prefill_reach_bytes() const { return prefill_pool_reach_bytes_; }
  size_t shared_pool_prefill_arena_bytes() const { return prefill_arena_end_ - prefill_arena_begin_; }
  size_t shared_pool_decode_end_bytes() const { return decode_pool_end_bytes_; }
  // The bound decode plan's stream arena: the decode dense ring's two slots (decode_dense_ring.cpp), a span of the
  // shared phase pool beside its decode slots (null, 0: the plan has none).
  struct PoolSpan {
    uint8_t* ptr = nullptr;
    size_t bytes = 0;
  };
  PoolSpan decode_ring_span() const {
    if (decode_ring_end_ <= decode_ring_begin_) return {};
    return {table_.stream_arena_ptr() + decode_ring_begin_, decode_ring_end_ - decode_ring_begin_};
  }

  // Reserve (or verify) the single fixed-VA step workspace object of at least `va_bytes`.
  int ensure_workspace_va(size_t va_bytes);

  // Lookup an object's table id by its stable model key (-1 if absent).
  int find_object_by_key(uint64_t key) const;
  // Manifest ids of the last publication, in the object table's numbering.
  const std::vector<int>& manifest_to_table() const { return manifest_to_table_; }

  const flyx_res_vmm_cost& vmm_cost() const { return vmm_cost_; }
  uint32_t active_classes_mask() const { return active_classes_mask_; }
  void set_active_classes_mask(uint32_t mask) {
    active_classes_mask_ = mask;
    unsettle();
  }

  bool has_plan() const { return has_plan_; }
  uint32_t plan_phase() const { return plan_phase_; }
  // Advances whenever a range kernels may address can lose its backing or change its home (a plan published or cleared,
  // a resident pin dropped, a move between tiers, direct holds given back): a check of a sequence's planes made at one
  // value holds while it stays (bind_kv.h paged_round_backed).  Never 0.
  uint64_t backing_epoch() const { return backing_epoch_.load(std::memory_order_acquire); }
  int plan_pull_ahead() const { return pull_ahead_; }
  // Every range pinned as resident at load_plan (the executor never releases one): the objects' own fixed-VA ranges,
  // and the shared pool's slots, whole objects (object, 0, bytes).
  const std::vector<StepPiece>& fixed_resident_pieces() const { return fixed_resident_holds_; }
  const std::vector<StepPiece>& pool_resident_pieces() const { return pool_resident_holds_; }
  // Weight objects pinned as resident in the last committed decode (phase 1) plan; used to preload
  // decode-resident weights asynchronously during the tail of subsequent prefill passes within VRAM headroom.
  const std::vector<StepPiece>& last_decode_resident_holds() const { return last_decode_resident_holds_; }
  int workspace_object() const { return workspace_id_; }
  size_t stream_arena_mapped_bytes() const { return table_.stream_arena_mapped_bytes(); }
  size_t stream_arena_live_bytes() const { return table_.stream_arena_live_bytes(); }
  struct LoadDiag {
    DeviceBudget device;
    double layout_ms = 0.0;
    double retire_d2h_ms = 0.0;
    double reloc_d2h_ms = 0.0;
    double stepc_h2d_ms = 0.0;
    double retier_ms = 0.0;
    double scratch_wb_ms = 0.0;
    double stage_ring_ms = 0.0;  // stage ring release + preallocate (pinned host alloc/free) in the switch
    size_t retire_count = 0;
    size_t reloc_count = 0;
    size_t stepc_count = 0;
    size_t high_zone_surviving_count = 0;
    size_t async_evict_count = 0;
    size_t async_evict_pinned_count = 0;
    size_t async_evict_pageable_count = 0;
    size_t async_evict_segments = 0;
    size_t promoted_in_place_count = 0;
    uint64_t reloc_bytes = 0;
    uint64_t stepc_bytes = 0;
    uint64_t high_zone_surviving_bytes = 0;
    uint64_t async_evict_bytes = 0;
    uint64_t async_evict_pinned_bytes = 0;
    uint64_t async_evict_pageable_bytes = 0;
    uint64_t promoted_in_place_bytes = 0;
    double async_evict_arm_ms = 0.0;
    bool weights_stayed = false;  // the publish took the plan without its weights (settled_weights.h)
  };
  const LoadDiag& last_load_diag() const { return last_load_diag_; }
  const VmmStats& load_vmm_stats() const { return load_vmm_stats_; }
  void reset_load_vmm_stats() { load_vmm_stats_ = {}; }
  // The device pool's trim, counted in the publish's VMM calls (it may give back the stream arena's held granules).
  void trim_device_pool(size_t target_free_bytes) { dev_pool_.trim(target_free_bytes, &load_vmm_stats_); }
  // A decode publish's trim of the idle device pages its plan does not hold, run once the buffers its bind takes from
  // the pool next (the dense ring and the pageable expert stage: take_pageable_stage) took theirs: they reuse the
  // pages the trim would give the driver, instead of making them anew.  Nothing pending: no call.
  void trim_device_pool_after_decode_bind() {
    const size_t keep = decode_device_keep_;
    decode_device_keep_ = kNoDecodeDeviceTrim;
    if (keep != kNoDecodeDeviceTrim && dev_pool_.free_bytes() > keep) dev_pool_.trim(keep, &load_vmm_stats_);
  }
  size_t simulated_peak_dev_bytes() const { return simulated_peak_dev_bytes_; }
  // The bound plan's pinned peak: what it holds pinned, the room it keeps past its own peak included (the core's
  // plan::kept_pinned_bytes); a publish keeps its host pool mapped up to it.
  size_t plan_pinned_peak_bytes() const { return plan_pinned_peak_bytes_; }
  // The pinned bytes (the host pool and the pinned buffers outside it) a publish keeps warm under a plan whose pinned
  // peak is plan_pinned_peak (0: the plan gives none and nothing caps them): that peak, or what the prefill pass in
  // flight holds at its peak where that is more (pass_pinned_need_).
  size_t warm_pinned_cap(uint64_t plan_pinned_peak) const noexcept {
    if (plan_pinned_peak == 0) return std::numeric_limits<size_t>::max();
    return std::max(size_t(plan_pinned_peak), pass_pinned_need_);
  }
  int plan_rows() const { return plan_rows_; }
  int plan_sub_rows() const { return plan_sub_rows_; }
  int plan_order() const { return plan_order_; }
  bool workspace_in_arena() const { return workspace_in_arena_; }
  size_t carried_prefill_bytes() const { return carried_prefill_bytes_; }
  size_t carried_prefill_offset() const { return prefill_arena_begin_; }  // where they begin in the pool
  bool owns_prefill_workspace_in_arena(int rows, int sub_rows) const {
    if (!has_plan_ || plan_phase_ != 0u || !workspace_in_arena_ || rows != plan_rows_) return false;
    const int eff_sub = (sub_rows > 0 && sub_rows < rows) ? sub_rows : rows;
    const int plan_eff_sub = (plan_sub_rows_ > 0 && plan_sub_rows_ < plan_rows_) ? plan_sub_rows_ : plan_rows_;
    return eff_sub == plan_eff_sub;
  }
  bool owns_carried_prefill_in_arena(int rows, int sub_rows) const {
    if (!has_plan_ || plan_phase_ != 0u || carried_prefill_bytes_ == 0 || rows != plan_rows_) return false;
    const int eff_sub = (sub_rows > 0 && sub_rows < rows) ? sub_rows : rows;
    const int plan_eff_sub = (plan_sub_rows_ > 0 && plan_sub_rows_ < plan_rows_) ? plan_sub_rows_ : plan_rows_;
    return eff_sub == plan_eff_sub;
  }

  PagePool& device_pool() { return dev_pool_; }
  const PagePool& device_pool() const { return dev_pool_; }
  PagePool& host_pool() { return host_pool_; }
  const PagePool& host_pool() const { return host_pool_; }
  PageablePool& pageable_pool() { return pageable_pool_; }
  const PageablePool& pageable_pool() const { return pageable_pool_; }
  // Each live session owns one set of fixed VAs. Retired sets can be reused only after stream drain.
  void attach_session(uint64_t id);
  void detach_session(uint64_t id);
  int session_object(uint64_t id, int template_tid) const;
  uint64_t active_session() const { return active_session_; }
  void other_session_bytes(uint64_t id, uint64_t& device, uint64_t& pinned, uint64_t& pageable) const;

  ObjectTable& objects() { return table_; }
  const ObjectTable& objects() const { return table_; }
  HostTransferEngine& transfer_engine() { return transfer_engine_; }
  const HostTransferEngine& transfer_engine() const { return transfer_engine_; }
  // The runtime's one transfer stack (cuda_transfer_backend.h): StepExecutor's critical lane, the phase switch's
  // online batches (critical and d2h lanes), the tail preload's background lane.
  TransferLanes& lanes() { return lanes_; }
  TransferEngine& transfers() { return lanes_.engine; }
  StepExecutor& executor() { return executor_; }
  const StepExecutor& executor() const { return executor_; }
  const StepLists& lists() const { return lists_; }

  // Direct-mapped K/V ranges (bind_kv.h): whole-cache ranges a sequence without a matching published
  // plan (load calibration) runs on. Held until the next load_plan, which releases them before any
  // other plan mutation. ensure grows an object's held range to `bytes` (zeroing it on first acquire
  // when `zero`); returns the held end.
  size_t ensure_direct_range(int tid, size_t bytes, cudaStream_t stream, bool zero);
  size_t ensure_direct_span(int tid, size_t offset, size_t bytes, cudaStream_t stream, bool zero);
  void release_direct_kv_holds();
  size_t active_host_lent_bytes() const noexcept;
  size_t active_pageable_lent_bytes() const noexcept;
  void trim_host_pool_reclaiming(size_t keep_idle_bytes, VmmStats* stats = nullptr) noexcept;
  // Best-effort release of all recreatable pinned transfer buffers (stage ring, bounces, WC/D2H rings, WB bounce)
  // and idle pinned/pageable host pool granules after an OOM or failed phase transition.
  void reclaim_transient_pinned_memory(bool release_stage_ring = true) noexcept;
  // Emergency pinned headroom relief after a failed publish or WDDM OOM: reclaims transient pinned memory and, if
  // fewer than `target_free_bytes` of physical pinned memory were freed, demotes address-contiguous pinned weights
  // to PageablePool until `target_free_bytes` are returned to the OS so WDDM command buffers/events never starve.
  void reclaim_emergency_pinned_memory(size_t target_free_bytes, bool release_stage_ring = true) noexcept;
  // Live OS-observed pinned ceiling (updated only when the OS/driver refuses a pinned allocation;
  // SIZE_MAX when no OS refusal has been observed). Prevents optional promotions from pushing back into a WDDM cliff.
  size_t observed_pinned_ceiling() const noexcept { return observed_pinned_ceiling_; }
  void note_pinned_oom(size_t reserve_margin = (size_t(256) << 20)) noexcept;
  // The live pinned ceiling the host pool and the transfer buffers share (the backend's compute_live_pinned_ceiling):
  // a publish takes it again when it budgets the transfers after its copies.  Unset: the ceiling the publish was given
  // holds throughout.
  void set_pinned_ceiling(std::function<size_t()> ceiling) { pinned_ceiling_ = std::move(ceiling); }
  // Tests only: runs in a publish once its copies inside the pool have settled and the arena has shrunk, before its
  // new fixed holds map.  A throw from it stands for a mapping the driver refuses there.
  void set_late_hold_fault_for_test(std::function<void()> fault) { late_hold_fault_ = std::move(fault); }
  size_t other_session_device_bytes(uint64_t id) const;
  bool has_direct_kv_holds() const { return !direct_holds_.empty(); }
  const flyx_seq* direct_seq() const { return direct_seq_; }
  void set_direct_seq(const flyx_seq* s) { direct_seq_ = s; }

 private:
  friend class PlanTranslator;
  friend class PhaseSwitch;
  bool reclaim_pinned_weights(size_t target, const TranslatedPlan* incoming, const std::vector<int>& protect,
                              bool allow_expert_gather);
  friend void preserve_and_release_direct_holds(PagedRuntime&, bool);
  friend void clear_active_plan(PagedRuntime&);

  void apply_plan(const PlanInput* plan, bool preserve_resident_kv, size_t phase0_pool_ceiling,
                  size_t live_pinned_ceiling);
  // The publish of a plan that leaves the settled weights alone.  False where it does not (nothing changed), or where
  // its budget cuts the pool below their end (its translation has recorded the other objects' intents, which the whole
  // publish that follows records again).  The weights keep the intents the last whole publish recorded for them (the
  // planned host tier, releasing a host copy on a move, a drafter's resident flag where a prefill leaves it out): no
  // byte, binding or budget reads them before the next whole publish records its own, only diagnostics do.
  bool apply_plan_around_weights(const PlanInput& plan, bool preserve_resident_kv, size_t phase0_pool_ceiling,
                                 size_t live_pinned_ceiling);
  void unsettle() noexcept { settled_ = false; }
  // A record's host copy as fill_live_host_tier codes it.
  static uint8_t live_host_tier(const ObjectRecord& rec) noexcept;
  void arm_async_evictions(std::vector<EvictSegment> segments);
  void probe_vmm_cost();
  void note_backing_change() noexcept { backing_epoch_.fetch_add(1, std::memory_order_acq_rel); }
  void drain_transition_copies() noexcept;
  void release_transition_resources() noexcept;
  // Release every held resident range, newest first (best effort, never throws).
  void retire_resident_holds() noexcept;
  // Pool contents past `mapped_bytes` were unmapped: no entry there is valid any more.
  void drop_pool_validity_past(size_t mapped_bytes) noexcept;

  PagePool dev_pool_;
  PagePool host_pool_;
  PageablePool pageable_pool_;
  ObjectTable table_;
  // Declared before executor_ so ~StepExecutor drains and releases stage/wb buffers before ~HostTransferEngine.
  HostTransferEngine transfer_engine_;
  // Between transfer_engine_ (the background lane's pageable restores use it) and executor_ (whose copies use its
  // streams): ~PagedRuntime cancels the background lane first.
  TransferLanes lanes_;
  struct EvictBridgeImpl final : EvictFenceBridge {
    PagedRuntime* owner = nullptr;
    bool has_pending_eviction_for_object(int object) const noexcept override {
      return owner->has_pending_eviction_for_object(object);
    }
    void wait_evict_fences_for_range(cudaStream_t stream, size_t lo, size_t hi) override {
      owner->wait_evict_fences_for_range(stream, lo, hi);
    }
    void wait_evict_for_object(int object, cudaStream_t stream, bool host_cpu_read) override {
      owner->wait_evict_for_object(object, stream, host_cpu_read);
    }
    bool poll_evict_object_ready(int object) override { return owner->poll_evict_object_ready(object); }
    void poll_evictions() override { owner->poll_evictions(); }
    void drain_evictions() override { owner->drain_evictions(); }
    void record_promoted_slots(const std::vector<PromotedArenaSlot>& slots) override {
      owner->record_promoted_slots(slots);
    }
  };
  EvictBridgeImpl evict_bridge_;
  StepExecutor executor_;
  StepLists lists_;
  // lanes_'s kD2H and kH2DCritical streams (evictions; a phase switch's promotions, relocations, restores).
  cudaStream_t d2h_stream_ = nullptr;
  cudaStream_t h2d_stream_ = nullptr;

  struct ActiveEvictSegment {
    uint64_t epoch = 0;
    size_t seg_idx = 0;
    EvictSegment spec;
    cudaEvent_t d2h_event = nullptr;
    bool d2h_recorded = false;
    bool d2h_done = false;
    bool host_done = false;
    std::unordered_set<int> host_valid_applied;
    ~ActiveEvictSegment() {
      if (d2h_event) (void)cudaEventDestroy(d2h_event);
    }
  };
  ActiveEvictSegment* find_active_evict_seg(EvictSegmentRef ref) const noexcept;
  void wait_segment_d2h_recorded(ActiveEvictSegment* seg);
  mutable std::mutex evict_mu_;
  std::condition_variable evict_cv_;
  std::exception_ptr evict_ring_err_;
  std::vector<std::pair<uint64_t, int>> evict_pageable_done_items_;
  EvictFenceTracker evict_tracker_;
  std::vector<std::unique_ptr<ActiveEvictSegment>> active_evict_segs_;
  std::unordered_set<int> evict_pending_tids_;

  uint32_t active_classes_mask_ = kAllObjectClasses;
  flyx_res_vmm_cost vmm_cost_{};

  using SessionObjects = std::unordered_map<int, int>;  // template tid -> private tid
  std::unordered_map<uint64_t, SessionObjects> sessions_;
  std::vector<SessionObjects> idle_sessions_;
  std::unordered_map<int, uint64_t> session_of_;
  uint64_t active_session_ = 0;
  std::vector<int> manifest_to_table_;
  int workspace_id_ = -1;
  size_t workspace_va_bytes_ = 0;
  bool has_plan_ = false;
  // Read by launches under residency_mu shared while seq_free's drain gives direct holds back without it: atomic.
  std::atomic<uint64_t> backing_epoch_{1};
  bool workspace_in_arena_ = false;
  uint32_t plan_phase_ = 2u;
  int pull_ahead_ = 1;
  // What the plan holds resident: ranges backed by per-object fixed VAs, and shared-pool slots (or objects of classes
  // outside the plan's, carried).  An object is in one of the two.
  std::vector<StepPiece> fixed_resident_holds_;
  std::vector<StepPiece> pool_resident_holds_;
  std::vector<size_t> resident_bytes_by_tid_;               // O(1) mirror of both, indexed by table object id
  void set_resident_bytes_index(int tid, size_t bytes);
  void add_resident_bytes_index(const std::vector<StepPiece>& holds);
  // The holds become these two, and the index theirs.
  void set_resident_holds(std::vector<StepPiece> fixed, std::vector<StepPiece> pool);
  void set_fixed_resident_holds(std::vector<StepPiece> fixed);
  // Object `tid`'s fixed-VA holds become `pieces`.
  void replace_fixed_holds(int tid, const std::vector<StepPiece>& pieces);
  std::vector<StepPiece> last_decode_resident_holds_;
  SettledWeights settled_weights_;
  bool settled_ = false;
  uint64_t settled_changes_ = 0;                            // table_.weight_changes() when they settled
  std::unordered_set<int> host_read_tids_;                // active-class objects placed in Keep::host_read (GPU-accessible pinned host)
  std::unordered_set<int> decode_streamed_tids_;          // phase 1: dense-class weights the decode rounds stream
  std::unordered_map<int, uint64_t> kv_draft_epoch_;      // bumped whenever a kv_draft object's backing changes or is clobbered
  uint64_t next_kv_draft_epoch_ = 1;
  std::unordered_set<int> session_resident_tids_;         // objects kept resident in every session phase (no host copy)
  std::unordered_set<int> first_pack_candidates_;         // phase-2 resident weights not yet placed in shared pool
  std::unordered_map<int, PoolSlot> first_pack_planned_slots_;  // core-assigned offsets from place_weights
  std::unordered_set<int> first_pack_pool_tids_;          // weights place_first_pack_in_pool put in the shared pool
  std::unordered_set<int> dual_copy_host_tids_;           // low-prefix pool weights keeping a pinned host mirror
  size_t load_arena_bytes_ = 0;                           // the last phase-2 plan's stream_arena_bytes
  bool shared_phase_pool_enabled_ = false;
  std::unordered_map<int, PoolSlot> decode_pool_layout_;    // deterministic offsets inside stream_arena_va_ for decode
  size_t decode_pool_end_bytes_ = 0;
  size_t prefill_pool_end_bytes_ = 0;                       // end of what the last prefill touched
  // The farthest end any prefill since the plan was cleared touched: a decode publish keeps the arena mapped that far
  // (no farther than it is), so that the next prompt as long maps nothing again.
  size_t prefill_pool_reach_bytes_ = 0;
  size_t prefill_arena_begin_ = 0;                          // the last prefill's arena, the pool range it overwrote
  size_t prefill_arena_end_ = 0;
  size_t decode_ring_begin_ = 0;                            // the bound decode plan's arena: its dense ring's slots
  size_t decode_ring_end_ = 0;
  size_t carried_prefill_bytes_ = 0;                        // the arena's first bytes, for the carried prefill bufs
  uintptr_t pool_valid_va_base_ = 0;
  std::unordered_map<int, PoolSlot> pool_valid_contents_;   // pool-resident objects whose GPU bytes are currently valid
  std::map<size_t, PoolSlot> pool_valid_spans_;             // pairwise-disjoint offset index for pool_valid_contents_
  std::unordered_set<int> last_promoted_tids_;              // objects promoted in-place by the last clean final prefill pass
  void clear_pool_valid_contents() noexcept;
  void erase_pool_valid_tid(int tid) noexcept;
  std::unordered_map<int, PoolSlot>::iterator erase_pool_valid_it(
      std::unordered_map<int, PoolSlot>::iterator it) noexcept;
  std::unordered_map<int, size_t> runtime_populated_;       // fixed-VA objects populated in VRAM by load_plan / single-copy move
  std::vector<StepPiece> direct_holds_;                 // ranges acquired by ensure_direct_range, in order
  std::unordered_map<int, size_t> direct_held_end_;     // object id -> mapped end held directly at offset 0
  std::map<std::pair<int, size_t>, size_t> direct_span_held_end_;  // (object id, base offset) -> mapped end held directly
  const flyx_seq* direct_seq_ = nullptr;                // sequence the direct holds were mapped for
  size_t simulated_peak_dev_bytes_ = 0;
  size_t plan_pinned_peak_bytes_ = 0;
  // A prefill pass's plan counts what the pass places on the host, not the pinned copies the weights keep or the
  // persistent write-back of earlier passes; the pass holds those, its own write-back, its scratch and its stage ring.
  // 0 outside prefill.
  size_t pass_pinned_need_ = 0;
  static constexpr size_t kNoDecodeDeviceTrim = std::numeric_limits<size_t>::max();
  size_t decode_device_keep_ = kNoDecodeDeviceTrim;  // the idle device bytes the bound decode plan keeps once its bind
                                                     // took its buffers (trim_device_pool_after_decode_bind)
  size_t observed_pinned_ceiling_ = std::numeric_limits<size_t>::max();
  std::function<size_t()> pinned_ceiling_;  // set_pinned_ceiling
  std::function<void()> late_hold_fault_;   // set_late_hold_fault_for_test
  int plan_rows_ = 0;
  int plan_sub_rows_ = 0;
  int plan_order_ = 0;
  VmmStats load_vmm_stats_{};
  LoadDiag last_load_diag_{};
};

}  // namespace flyx::cuda::paged
