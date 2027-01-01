// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Phase transition executor for PagedRuntime: handles direct-hold preservation, fixed-VA/pool allocation with
// atomic M-7 rollback, retiring D2H / D2D relocation / in-place pool swaps (online batches of the runtime's
// TransferEngine, ordered per conflicting batch rather than by draining both streams per wave), metadata commit, and
// post-commit H2D/host setup.
#pragma once

#include "backends/cuda/runtime/paged/host_tier_spill.h"
#include "backends/cuda/runtime/paged/plan_translate.h"

#include <cstddef>
#include <cstdint>
#include <unordered_set>
#include <utility>
#include <vector>

namespace flyx::cuda::paged {

// Preserve persistent KV/ShortConv direct holds when requested, then release all direct holds.
void preserve_and_release_direct_holds(PagedRuntime& rt, bool preserve_resident_kv);

// Drop all active plan state, resident pins, transient host spans, and stage ring (PagedRuntime::clear).
void clear_active_plan(PagedRuntime& rt);

// Target idle bytes to keep in DevicePool when keep_warm_in_prefill would otherwise skip trimming on phase 0:
// returns free_bytes (no trim) while live_free_vram >= wddm_floor, otherwise trims enough excess idle granules
// above total_dev_target (rounded up to gran) to restore live_free_vram up to wddm_floor without going below
// total_dev_target.
size_t prefill_warm_trim_target(size_t created_bytes, size_t lent_bytes, size_t free_bytes, size_t total_dev_target,
                                size_t gran, size_t live_free_vram, size_t wddm_floor) noexcept;

class PhaseSwitch {
 public:
  PhaseSwitch(PagedRuntime& rt, const PlanInput& plan, TranslatedPlan& tp, bool preserve_resident_kv,
              size_t live_pinned_ceiling);

  void execute();

 private:
  // phase_switch_parts.h, phase_retire.cpp, phase_swaps.cpp.
  struct ReservePlan;
  class Retirement;
  class PoolSwaps;

  bool is_active(int tid) const;
  size_t host_pool_live_cap() const noexcept;
  // Whether `bytes` more of pinned host memory put what the host pool lends past `cap`.
  bool over_pinned_cap(size_t bytes, size_t cap) const;
  // A copy of this switch writes these bytes of the pool.
  void wrote(size_t offset, size_t bytes) { pool_written_.push_back({offset, offset + bytes}); }
  bool reclaim_pinned_for_prefill(size_t need_bytes, bool post_commit, const std::vector<int>& extra_keep_tids = {},
                                  bool record_oom = true);
  // The retry reclaims of host_tier_spill.h: a prefill phase's reclaim keeping one object (false outside prefill: a
  // refusal there stands), and one keeping a batch's objects for its bytes.
  bool reclaim_pinned_in_prefill(size_t need_bytes, int keep_tid);
  bool reclaim_pinned_for_batch(const std::vector<std::pair<int, size_t>>& batch);
  // Pinned backing that spills to pageable memory, counted in the load's statistics and recorded (note_pinned_oom).
  PinnedSpill load_spill() const { return {rt_.table_, &rt_.load_vmm_stats_, &rt_.load_vmm_stats_, &rt_}; }
  void release_stage_ring_timed();
  bool has_valid_pool_slot(int tid, size_t offset, size_t bytes) const noexcept;
  template <class Pred>
  void erase_pool_valid_if(Pred&& pred);

  void budget_transfers();
  void reserve_and_evict();
  void prepare_reserve_plan(ReservePlan& rp);
  // Saves what leaves the device (Retirement); a weight that leaves the pool under the in-place swaps is left to them.
  void retire(ReservePlan& rp);
  // The residents whose pool slot changes: moved on the device by the in-place swaps, or saved to host memory before
  // the pool is bound anew and brought back after.
  void plan_relocations(ReservePlan& rp);
  void save_relocated(const ReservePlan& rp);
  void restore_relocated(const ReservePlan& rp);
  // The promotions, evictions and moves within the mapped pool (PoolSwaps), then its shrink.
  void swap_in_place(ReservePlan& rp);
  bool rollback_failed_reserve(bool swaps_begun, const std::vector<StepPiece>& retired_before,
                               const std::vector<StepPiece>& rollback_acquired);
  // The rollback's fixed-VA `ranges`, mapped again with whichever pages the pool hands out.  Every host_valid byte of
  // their K/V and state objects (what this switch saved) goes back onto those pages and leaves host_valid, so the
  // previous plan reads its state on the device as before the switch; a range left unmapped keeps its host copy; a
  // draft copy gets a new epoch, and its sequences rebuild it.
  void restore_remapped_state(const std::vector<StepPiece>& ranges);
  // The rollback's account of the pool: what the previous plan held past `intact_end` (below it the pool kept its
  // pages through the switch) or under a range the switch's copies wrote (pool_written_) is there no longer.  Such
  // contents stop being valid, so a weight with a host copy is read from it again at its next bind.  False where a
  // weight has no copy left: one held only in the pool, or one the switch promoted whose host copy it had already
  // released.
  bool settle_overwritten_pool(size_t intact_end);
  void commit_bindings();
  void issue_post_commit_copies();
  void adjust_device_pool();
  void upload_resident_and_retier_weights();
  size_t size_stage_ring_and_host_pool(size_t live_weight_pinned);
  void prepare_host_read_kv();
  void prepare_prefill_scratch_and_writebacks(size_t live_weight_pinned, size_t tight_pool_cap);

  PagedRuntime& rt_;
  const PlanInput& plan_;
  TranslatedPlan& tp_;
  bool preserve_resident_kv_ = false;
  size_t live_pinned_ceiling_ = 0;

  std::vector<StepPiece> planned_fixed_holds_;
  std::vector<StepPiece> planned_pool_holds_;
  std::vector<PagedRuntime::PoolSlot> inplace_valid_pool_slots_;
  std::vector<int> dropped_d2d_tids_;
  std::vector<std::pair<size_t, size_t>> inplace_scratch_ranges_;
  // Every pool range a copy of this switch writes, noted as the copy is issued, and the weights its promotions read
  // from host memory: what a rollback cannot take as the previous plan's (settle_overwritten_pool).
  std::vector<std::pair<size_t, size_t>> pool_written_;
  std::vector<int> promoted_tids_;
  std::unordered_set<int> retired_fixed_tids_;
  std::vector<EvictSegment> pending_async_evict_segments_;
};

}  // namespace flyx::cuda::paged
