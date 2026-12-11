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

#include <cstddef>
#include <cstdint>

namespace flyx::cuda {
struct Pass;
}

namespace flyx::cuda::paged {

class PagedPassScope {
 public:
  PagedPassScope(flyx_bmodel* m, cudaStream_t st, int pass_rows, int sub_rows, bool layer_major, bool active,
                 bool release_on_exit, flyx_seq* seq = nullptr, bool aligned_slices = true);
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
  int active_step_index() const { return active_step_; }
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
  void refresh_ws_base(size_t prev_mapped);
  void build_active_lists();

  flyx_bmodel* m_ = nullptr;
  flyx_seq* seq_ = nullptr;
  cudaStream_t st_ = nullptr;
  int pass_rows_ = 0;
  bool active_ = false;
  bool release_on_exit_ = false;
  bool plan_active_ = false;
  bool strict_steps_ = false;
  bool direct_kv_ = false;  // bound caches mapped whole (no matching plan); held by the runtime
  size_t cursor_ = 0;
  int active_step_ = -1;
  int pending_tail_step_ = -1;
  uint8_t* base_ = nullptr;
  const void* last_zeroed_sc_ = nullptr;
  StepLists active_lists_;
  VmmStats start_exec_vmm_{};
  VmmStats direct_vmm_{};
  size_t pass_peak_ws_bytes_ = 0;
  size_t pass_peak_lent_bytes_ = 0;
  uint64_t direct_grows_ = 0;
};

}  // namespace flyx::cuda::paged
