// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Runner-to-StepExecutor bridge for manifest-driven prefill passes (template for Classes 1-5).
//
// PagedPassScope lives at the top of forward_layer_major and forward_nodes (prefill). When the loaded model has a
// matching ABI 100 resource plan, PagedPassScope builds a filtered StepLists view containing only pieces whose
// ObjectClass is enabled in PagedRuntime::active_classes_mask() and drives StepExecutor::start_pass / begin_step /
// end_step / finish_pass in exact 1-to-1 visit/sub-batch order. Adding a new class therefore requires only:
//   1. Binding the class's objects (device VA / host source) in PagedRuntime::objects().
//   2. Deleting the class's old allocation.
//   3. Enabling its ObjectClass bit in kActivePagedClasses (class_bindings.h).
//
// For models without a resource manifest (e.g. tiny unit-test models), PagedPassScope still maps the fixed-VA paged
// workspace per op so there is one workspace path with no fallback allocation.
#pragma once

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/paged/step_preflight.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace flyx::cuda {
struct Pass;
}

namespace flyx::cuda::paged {

class PagedPassScope;

// A prefill pass's admission (PagedPassScope::admit): whether a published plan matches the pass and, when one does, the
// plan's steps as the pass's sequence sees them (the owner filter) with the traversal's steps checked against them.
// Made from host reads alone and holding nothing to undo, so a pass refused there has started nothing; only a scope it is
// moved into starts the pass.
class PassAdmission {
 public:
  PassAdmission(PassAdmission&&) = default;
  PassAdmission& operator=(PassAdmission&&) = default;
  bool plan_active() const { return plan_; }
  const StepPreflight& preflight() const { return preflight_; }

 private:
  friend class PagedPassScope;
  PassAdmission() = default;

  flyx_bmodel* m_ = nullptr;
  flyx_seq* seq_ = nullptr;
  int pass_rows_ = 0;
  bool active_ = false;
  bool layer_major_ = false;
  bool plan_ = false;
  StepLists lists_;
  StepPreflight preflight_;
};

class PagedPassScope {
 public:
  // A pass's admission, before any of its work (stagings, QSA flushes, sub-pass parameters, expert holds, the tail
  // preload, the first pulls, a K/V pointer or mapping): whether a published plan matches the pass (its rows, sub-rows,
  // order and phase, aligned slices, no pass in flight) and, when one does, `needs` -- every step the traversal will
  // open, in order, with its ops' workspace (step_preflight.h) -- against the plan's steps.  Refuses a step whose
  // workspace does not fit the plan's arena bytes, its declaration or the workspace's reserved VA (std::out_of_range),
  // or, where begin_step binds by the plan's step (paged weights, or row results the row scope binds), a step the plan
  // lists elsewhere or a plan step the traversal never opens (std::logic_error).  A refusal changes nothing.  Without
  // a matching plan, an active pass reads its weights where the last publish bound them (no step rebinds them): it is
  // refused (std::logic_error) where a step it opens reads a weight the live plan streams whose fixed VA has no device
  // pages -- the plan's own steps alone map that weight -- and admitted otherwise; inactive: admitted, nothing checked.
  // `opens[i]`: whether the traversal opens needs[i] (a span it skips whole reads nothing); empty: every need.
  static PassAdmission admit(flyx_bmodel* m, int pass_rows, int sub_rows, bool layer_major, bool active,
                             flyx_seq* seq, bool aligned_slices, const std::vector<StepNeed>& needs,
                             const std::vector<char>& opens = {});
  // The chunk of the published plan a pass of this shape runs under (admit()'s decision, from host reads alone: the
  // plan's first step's chunk), or -1 where no published plan matches it.  For what a pass's steps depend on before
  // its admission (the rows its feature taps hold, regions/paged_row_banks.h paged_tap_window).
  static int matching_plan_chunk(const flyx_bmodel* m, int pass_rows, int sub_rows, bool layer_major, bool active,
                                 bool aligned_slices);
  // Starts the pass `admission` admitted: with a plan, the tail preload and the first pulls (undone when either throws:
  // a constructor that throws runs no destructor); without one, the sequence's K/V on their direct mappings, and the
  // pass's workspace in the sequence's own room where it holds it (own_ws_), else mapped from the pool.
  // `return_to_decode` (Pass::return_to_decode): the plan returns to the decode layout after this pass, which alone
  // starts the tail-of-pass decode preload; any other pass only drops a stale one before it uses the arena.
  PagedPassScope(PassAdmission admission, cudaStream_t st, bool release_on_exit, bool return_to_decode = false);
  // The same plan decision, unchecked: for a caller that opens its steps by hand (tests); begin_step still refuses a
  // step the plan lists elsewhere where it binds by the plan's step.
  PagedPassScope(flyx_bmodel* m, cudaStream_t st, int pass_rows, int sub_rows, bool layer_major, bool active,
                 bool release_on_exit, flyx_seq* seq = nullptr, bool aligned_slices = true,
                 bool return_to_decode = false);
  PagedPassScope(const PagedPassScope&) = delete;
  PagedPassScope& operator=(const PagedPassScope&) = delete;
  ~PagedPassScope();

  // Begin one manifest step matching (kind, visit, slice). Drives StepExecutor::begin_step when a matching plan is
  // active, and returns the step's workspace base (arena address when packed in the transient arena, or fixed VA).
  uint8_t* begin_step(int kind, int visit, int slice, size_t min_ws_bytes);

  // Issue the deferred pull_for_next for the active step after its compute kernels have been enqueued.
  void issue_next_pull();

  // End the current manifest step. Drives StepExecutor::end_step when a matching plan is active.
  void end_step();

  // Ensure workspace covers `bytes` for a standalone non-step node or intra-step op (e.g. head after res_mix).
  uint8_t* map_workspace_only(size_t bytes);

  // Carve op-specific views into the active workspace and zero GEMM tile counters when workspace grew or moved.
  void bind_op(const flyx_bmodel* m, int R, int enclosing_rows, WorkspaceOpKind kind, bool is_global, bool has_loop,
               int moe_experts, Pass* p);

  bool active() const { return active_; }
  bool plan_active() const { return plan_active_; }
  int plan_chunk() const {
    return (plan_active_ && !active_lists_.steps.empty()) ? active_lists_.steps[0].chunk : 0;
  }
  int active_step_chunk() const {
    return (plan_active_ && active_step_ >= 0 && size_t(active_step_) < active_lists_.steps.size())
               ? active_lists_.steps[size_t(active_step_)].chunk
               : 0;
  }
  cudaStream_t stream() const { return st_; }
  int pass_rows() const { return pass_rows_; }
  VmmStats* direct_vmm_stats() { return &direct_vmm_; }
  void set_strict_steps(bool strict) { strict_steps_ = strict; }

 private:
  // Whether the published plan matches a pass of this shape (decide()'s test).
  static bool plan_matches(const flyx_bmodel* m, int pass_rows, int sub_rows, bool layer_major, bool active,
                           bool aligned_slices);
  // admit()'s decision without its check.
  static PassAdmission decide(flyx_bmodel* m, int pass_rows, int sub_rows, bool layer_major, bool active,
                              flyx_seq* seq, bool aligned_slices);
  // The published plan's steps as `seq`'s pass sees them: the active classes' pieces, the owner's alone.
  static StepLists active_lists(flyx_bmodel* m, flyx_seq* seq);
  void refresh_ws_base(size_t prev_mapped);
  // own_ws_'s workspace for `bytes`: the sequence's own.bound_ws (std::out_of_range past it).
  uint8_t* own_workspace(size_t bytes);

  flyx_bmodel* m_ = nullptr;
  flyx_seq* seq_ = nullptr;
  cudaStream_t st_ = nullptr;
  int pass_rows_ = 0;
  bool active_ = false;
  bool release_on_exit_ = false;
  bool return_to_decode_ = false;
  bool plan_active_ = false;
  bool strict_steps_ = false;
  bool direct_kv_ = false;  // bound caches mapped whole (no matching plan); held by the runtime
  // No matching plan, one pass of no more rows than its sequence's own.bound_pass_rows (no sub-rows): the pass's
  // workspace is the sequence's own.bound_ws, nothing mapped for it.
  bool own_ws_ = false;
  size_t cursor_ = 0;
  int active_step_ = -1;
  int pending_tail_step_ = -1;
  uint8_t* base_ = nullptr;
  size_t active_ws_bytes_ = 0;
  const void* last_zeroed_sc_ = nullptr;
  StepLists active_lists_;
  StepPreflight preflight_;
  VmmStats start_exec_vmm_{};
  VmmStats direct_vmm_{};
  size_t pass_peak_ws_bytes_ = 0;
  size_t pass_peak_lent_bytes_ = 0;
  uint64_t direct_grows_ = 0;
};

}  // namespace flyx::cuda::paged
