// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Regions/model-adapter layer for Class 5 AttnRes / cross-pass loop paged row banks (S3).
//
// Keeps all model-specific bank roles (res_objs, prelude_objs, loop_objs, loop_bank_out), the Mode A hidden-object
// part convention (part == chunk * 2), and B1 per-step direct live-root acquire/release out of the generic paged
// runtime (backends/cuda/runtime/paged/).
#pragma once

#include "backends/cuda/kernels/inkling2_paged.h"
#include "backends/cuda/runtime/paged/pass_hooks.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

struct flyx_bmodel;
struct flyx_plan;
struct flyx_seq;

namespace flyx::cuda {

struct Pass;
struct ResState;
struct RowBufs;
class PagedRowPassScope;

// Per-sub-batch row-result bank state for Block Attention Residuals and cross-pass loop control.
// Logical ObjectTable IDs (*_obj / *_objs) survive across steps even when a streamed row_result is written back
// to host memory, released from the streaming arena, and re-pulled at a different arena offset on a later step.
// Live device pointers (res_ptrs, loop_ptrs, loop_bank_out, visit_out, and ResState::x_cur) are rebound at every
// step boundary by rebind_step_row_pointers() via ObjectTable::current_device_ptr(), so streamed objects resolve
// to their active streaming-arena address and resident/direct-mapped objects keep their fixed VA.
struct PagedRowState {
  int x_cur_obj = -1;
  int prelude_cur_obj = -1;
  int loop_bank_out_obj = -1;
  int visit_out_obj = -1;
  int res_objs[kPagedBankMaxStates];
  int prelude_objs[kPagedBankMaxStates];
  int loop_objs[kPagedBankMaxStates];

  PagedBankPtrs res_ptrs{};
  PagedBankPtrs loop_ptrs{};
  float* loop_bank_out = nullptr;
  float* visit_out = nullptr;

  // Paged feature_tap buffers for prefill FLYX_NODE_TAP / drafter_context steps.  The taps hold the pass's rows from
  // PagedTapWindow::start on: this slice's rows [tap_skip_rows, tap_skip_rows + tap_rows) sit in them at
  // tap_offset_bytes (tap_rows 0: none of its rows, its taps write nothing and it runs no context); tap_ptrs point there.
  std::vector<int> tap_obj_ids;
  std::vector<const float*> tap_ptrs;
  const std::unordered_map<int, std::vector<int>>* block_tap_slots = nullptr;
  PagedRowPassScope* scope = nullptr;
  int slice_index = 0;
  size_t slice_offset_bytes = 0;
  size_t slice_bytes = 0;
  int tap_skip_rows = 0;
  int tap_rows = 0;
  size_t tap_offset_bytes = 0;
  size_t tap_bytes = 0;
  bool taps_consumed = false;

  std::vector<const float*> taps_for_block(int block_idx) const;

  PagedRowState() {
    for (int i = 0; i < kPagedBankMaxStates; ++i) {
      res_objs[i] = -1;
      prelude_objs[i] = -1;
      loop_objs[i] = -1;
    }
  }
};

// Resolves manifest hidden[0..V] ObjectTable IDs for `chunk` (part == chunk * 2 in Mode A).
// hidden_ids[0] = embedding output (OwnerKind::model, index 0), hidden_ids[v + 1] = output of visit v.
// Returns true if hidden[0] and at least one visit output were found.
bool resolve_attn_res_hidden_objects(const flyx_bmodel* m, int chunk, std::vector<int>* hidden_ids);

// Rebinds ResState::x_cur, RowBufs::x, and every active PagedRowState device pointer for one step after
// StepExecutor::begin_step(). Throws if any required object range is neither arena-bound nor device-mapped.
void rebind_step_row_pointers(const flyx_bmodel* m, int step_kind, int visit, std::span<const int> hidden_ids,
                              size_t slice_offset_bytes, size_t slice_bytes, bool need_loop, ResState* res,
                              RowBufs* bufs);

// Restores every populated pointer in `res` / `res->paged_rows` (and `bufs->x` if given) back to each object's
// fixed_device_ptr() + slice_offset_bytes on pass exit so zero streaming-arena pointers survive the pass.
void restore_fixed_row_pointers(const flyx_bmodel* m, ResState* res, size_t slice_offset_bytes = 0,
                                RowBufs* bufs = nullptr);

// The feature taps a prefill pass writes and its drafter's context reads, when they are paged (ObjectTable
// feature_tap objects): the chunk's objects (manifest part chunk * taps + t, in the program's tap order) and the pass's
// rows they hold, [start, pass_rows).  A drafter whose context keeps only a ring of a pass's last rows (a
// sliding-window DFlash2: models/common/model_tree_builder.cpp sizes its taps by that ring) has taps of that many rows,
// so the rows before `start` are never tapped and their sub-passes run no context: the ring would hold none of them.
// Under a published plan (plan_chunk >= 0) the taps hold what the plan's manifest declared for them (logical bytes);
// without one, as many of the pass's last rows as their reserved VA holds.  Refuses (std::logic_error) taps holding
// fewer rows than the pass where any reader but a DFlash2 block's context would read them, or where its context cache
// keeps more rows than they hold (a flat cache, dflash_ring=0, keeps every row).
struct PagedTapWindow {
  std::vector<int> ids;  // empty: no paged taps
  int chunk = 0;
  int start = 0;         // the pass's first row the taps hold
  int rows = 0;          // the rows they hold: pass_rows - start
  bool active() const { return !ids.empty(); }
  bool trimmed() const { return active() && start > 0; }
};
PagedTapWindow paged_tap_window(const flyx_bmodel* m, const flyx_seq* s, const flyx_plan* p, int pass_rows,
                                int plan_chunk);

// A slice's part of the rows the taps hold (relative to the slice: rows [skip, skip + rows) of it), and where that
// part sits in a tap.  rows 0: the slice ends before the taps' first row.
struct TapSliceRows {
  int skip = 0;
  int rows = 0;
  size_t offset_bytes = 0;
  size_t bytes = 0;
};
TapSliceRows tap_slice_rows(const PagedTapWindow& w, int slice_first, int slice_rows, size_t row_bytes);

// Where FLYX_NODE_TAP writes for `(block, slot)` in an active prefill pass: `paged` false when paged feature taps are
// not active (the node writes RowBufs::feats); else the slice's rows [skip_rows, skip_rows + rows) go to `dst`
// ([rows, H]; rows 0: the node writes nothing, the taps hold none of the slice's rows).
struct PagedTapWrite {
  bool paged = false;
  float* dst = nullptr;
  int skip_rows = 0;
  int rows = 0;
};
PagedTapWrite resolve_paged_tap_write(const flyx_bmodel* m, const Pass& ps, int block, int slot);

// RAII pass scope for AttnRes / loop paged row-result banks, paired with paged::PagedPassScope (declared right
// after PagedPassScope so destruction restores fixed pointers and releases direct slices before ~PagedPassScope).
//
// On plan-active passes: resolves hidden objects for the published plan's chunk (S4) and rebinds pointers per step
// from ObjectTable's active streaming-arena or resident bindings.
// On non-plan direct passes (B1: direct api->prefill, calibration scratch, or unaligned follow-up turns): acquires
// ONLY the slices needed by the current step and releases every slice dropped from the slice's live root set at
// on_step_end(), so mapped row bytes stay strictly bounded by the live-slice need (never whole-segment 49*288 MiB).
class PagedRowPassScope {
 public:
  PagedRowPassScope(flyx_bmodel* m, paged::PagedPassScope* pass);
  PagedRowPassScope(const PagedRowPassScope&) = delete;
  PagedRowPassScope& operator=(const PagedRowPassScope&) = delete;
  ~PagedRowPassScope();

  void set_tap_program(const flyx_plan* p);

  // Attach per-sub-batch ResState entries. Throws loudly if m->need.max_bank > 0 and paged row-result objects
  // are missing or fail to resolve for the pass's chunk (S1, S4).  `taps`: paged_tap_window for this pass (its chunk
  // the pass's: checked).
  void attach(ResState* states, const int* slice_first_rows, const int* slice_rows, int count,
              const PagedTapWindow& taps);

  // Rebind row-result pointers for one step (and on !plan_active_, lazily acquire only the slices this step touches).
  void bind_step(int kind, int visit, int slice, bool need_loop, Pass* p);

  // Called right after PagedPassScope::end_step() for `slice`. On !plan_active_, releases any direct-mapped slice
  // range no longer referenced by `slice`'s live root set. No-op on plan-active passes.
  void on_step_end(int slice);

  bool rows_active() const { return !hidden_ids_.empty() && !row_states_.empty(); }
  bool taps_active() const { return !tap_ids_.empty() && !row_states_.empty(); }
  bool plan_active() const;
  int resolved_chunk() const { return resolved_chunk_; }
  size_t direct_live_bytes() const { return direct_live_bytes_; }
  size_t direct_peak_bytes() const { return direct_peak_bytes_; }

  void ensure_direct_slice(int slice, int tid);
  // A feature tap's range of `slice` (PagedRowState::tap_offset_bytes / tap_bytes) on its fixed VA (direct passes).
  void ensure_direct_tap(int slice, int tid);

 private:
  void release_all_direct_slices() noexcept;
  void restore_and_release() noexcept;

  flyx_bmodel* m_ = nullptr;
  paged::PagedPassScope* pass_ = nullptr;
  int resolved_chunk_ = 0;
  bool active_step_is_drafter_ctx_ = false;
  std::vector<int> hidden_ids_;
  std::vector<int> tap_ids_;
  std::unordered_map<int, std::vector<int>> block_tap_slots_;
  int total_manifest_taps_ = 0;
  std::vector<PagedRowState> row_states_;
  std::vector<ResState*> attached_states_;
  std::vector<size_t> slice_offsets_;
  std::vector<size_t> slice_bytes_;
  // Per-slice list of ObjectTable IDs currently acquired directly on their fixed VA for [slice_offsets_[j], +bytes).
  std::vector<std::vector<int>> direct_mapped_tids_;
  // Per-slice feature taps acquired directly for the slice's tap range (row_states_[j].tap_offset_bytes, tap_bytes).
  std::vector<std::vector<int>> direct_tap_tids_;
  size_t direct_live_bytes_ = 0;
  size_t direct_peak_bytes_ = 0;
};

// Temporary RAII guard for non-round startup probes (isolated block timings without a manifest pass).
// Precondition (S5): probes run strictly between passes (!m->paged->executor().in_pass()); init() asserts this
// so 0x3d fills on fixed VAs never alias a live streaming-arena pass, and releases any acquired ranges before an
// early return on failure. The temp_dev_ allocation path is probe-only, existing solely because startup_probe runs
// during model load before Engine::publish_load_resource_manifest populates ObjectTable.
class ProbeRowGuard {
 public:
  ProbeRowGuard() = default;
  ProbeRowGuard(const ProbeRowGuard&) = delete;
  ProbeRowGuard& operator=(const ProbeRowGuard&) = delete;
  ~ProbeRowGuard();

  bool init(flyx_bmodel* m, int rows, int res_depth, int loop_depth, PagedRowState* row_state, float** x_cur_out,
            cudaStream_t st);

 private:
  void release_acquired() noexcept;

  flyx_bmodel* m_ = nullptr;
  cudaStream_t st_ = nullptr;
  std::vector<int> mapped_ids_;
  size_t mapped_bytes_ = 0;
  void* temp_dev_ = nullptr;  // probe-only: used when startup_measure_clocked_stages runs before phase-2 publish
};

}  // namespace flyx::cuda
