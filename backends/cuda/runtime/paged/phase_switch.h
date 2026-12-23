// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Phase transition executor for PagedRuntime: handles direct-hold preservation, fixed-VA/pool allocation with
// atomic M-7 rollback, retiring D2H / D2D relocation / in-place pool swaps (online batches of the runtime's
// TransferEngine, ordered per conflicting batch rather than by draining both streams per wave), metadata commit, and
// post-commit H2D/host setup.
#pragma once

#include "backends/cuda/runtime/paged/host_tier_spill.h"
#include "backends/cuda/runtime/paged/plan_translate.h"

#include <cstddef>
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

// The idle pinned bytes a publish keeps when host RAM is short: what this plan's own pinned need leaves idle and, past
// it, what the largest host footprint (pinned + pageable peak) of a plan published since the load leaves over this
// plan's, so a prompt's copies into pinned memory land on granules the decode before it kept backed.  RAM then never
// holds more than a published plan's footprint did.  A plan of unknown peaks keeps its own need only.
size_t ram_short_idle_pinned_keep(size_t need_idle, uint64_t plan_host_peak_bytes,
                                  uint64_t published_host_peak_bytes) noexcept;

class PhaseSwitch {
 public:
  PhaseSwitch(PagedRuntime& rt, const PlanInput& plan, TranslatedPlan& tp, bool preserve_resident_kv,
              size_t live_pinned_ceiling);

  void execute();

 private:
  bool is_active(int tid) const;
  size_t host_pool_live_cap() const noexcept;
  bool reclaim_pinned_for_prefill(size_t need_bytes, bool post_commit, const std::vector<int>& extra_keep_tids = {},
                                  bool record_oom = true);
  // The retry reclaims of host_tier_spill.h: a prefill phase's reclaim keeping one object (false outside prefill: a
  // refusal there stands), and one keeping a batch's objects for its bytes.
  bool reclaim_pinned_in_prefill(size_t need_bytes, int keep_tid);
  bool reclaim_pinned_for_batch(const std::vector<std::pair<int, size_t>>& batch);
  // Pinned backing that spills to pageable memory, counted in the load's statistics and recorded (note_pinned_oom).
  PinnedSpill load_spill() const { return {rt_.table_, &rt_.load_vmm_stats_, &rt_.load_vmm_stats_, &rt_}; }
  void budget_transfers();
  void reserve_and_evict();
  // The rollback's fixed-VA `ranges`, mapped again with whichever pages the pool hands out.  Every host_valid byte of
  // their K/V and state objects (what this switch saved) goes back onto those pages and leaves host_valid, so the
  // previous plan reads its state on the device as before the switch; a range left unmapped keeps its host copy; a
  // draft copy gets a new epoch, and its sequences rebuild it.
  void restore_remapped_state(const std::vector<StepPiece>& ranges);
  void commit_bindings();
  void issue_post_commit_copies();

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
  std::unordered_set<int> retired_fixed_tids_;
  std::vector<EvictSegment> pending_async_evict_segments_;
};

}  // namespace flyx::cuda::paged
