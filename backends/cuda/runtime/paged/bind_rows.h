// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Class 5 (row results): streaming-arena and fixed-VA binding, per-step pointer-table rebinding, and pass-exit
// restore for Inkling-2 prefill (mirroring bind_kv.h and bind_weights.h).
#pragma once

#include "backends/cuda/kernels/inkling2_paged.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

struct flyx_bmodel;

namespace flyx::cuda {
struct ResState;
struct RowBufs;
}  // namespace flyx::cuda

namespace flyx::cuda::paged {

// Per-sub-batch row-result bank state for Block Attention Residuals and cross-pass loop control.
// Logical ObjectTable IDs (*_obj / *_objs) survive across steps even when a streamed row_result is written back
// to host memory, released from the streaming arena, and re-pulled at a different arena offset on a later step.
// Live device pointers (res_ptrs, loop_ptrs, loop_bank_out, visit_out, and ResState::x_cur) are rebound at every
// step boundary by rebind_step_row_pointers() via ObjectTable::current_device_ptr(), so streamed objects resolve
// to their active streaming-arena address and resident objects keep their fixed VA.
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

  PagedRowState() {
    for (int i = 0; i < kPagedBankMaxStates; ++i) {
      res_objs[i] = -1;
      prelude_objs[i] = -1;
      loop_objs[i] = -1;
    }
  }
};

// Returns true when ObjectClass::row_result is enabled in active_classes_mask() and the loaded ObjectTable holds
// active row_result objects (e.g. Inkling-2). Non-manifest models return false.
bool has_paged_row_results(const flyx_bmodel* m);

// Resolves manifest hidden[0..V] ObjectTable IDs for `chunk` (part == chunk * 2 in Mode A).
// hidden_ids[0] = embedding output (OwnerKind::model, index 0), hidden_ids[v + 1] = output of visit v.
// Returns true if hidden[0] and at least one visit output were found.
bool resolve_paged_hidden_objects(const flyx_bmodel* m, int chunk, std::vector<int>* hidden_ids);

// Called by bind_active_class_objects() after PagedRuntime::load_plan(plan).
void bind_paged_rows(flyx_bmodel* m);

// Rebinds ResState::x_cur, RowBufs::x, and every active PagedRowState device pointer for one step after
// StepExecutor::begin_step(): streamed objects resolve to their live streaming-arena offset, resident (and
// direct-mapped) objects resolve to their fixed VA + slice_offset_bytes. Throws if any required object range is
// neither arena-bound nor device-mapped.
void rebind_step_row_pointers(const flyx_bmodel* m, int step_kind, int visit, std::span<const int> hidden_ids,
                              size_t slice_offset_bytes, size_t slice_bytes, bool need_loop, ResState* res,
                              RowBufs* bufs);

// Restores every populated pointer in `res` / `res->paged_rows` (and `bufs->x` if given) back to each object's
// fixed_device_ptr() + slice_offset_bytes on pass exit so zero streaming-arena pointers survive ~PagedPassScope.
void restore_fixed_row_pointers(const flyx_bmodel* m, ResState* res, size_t slice_offset_bytes = 0,
                                RowBufs* bufs = nullptr);

// Temporary RAII guard for non-round startup probes (isolated block timings without a manifest pass):
// maps `2 + max(res_depth, loop_depth + 1)` row_result slices of `rows * H * 4` bytes directly in ObjectTable
// (or temporary probe device memory when startup measurement runs before load-time manifest publication) and
// populates `row_state` + `*x_cur_out`, releasing everything on destruction.
class ProbeRowGuard {
 public:
  ProbeRowGuard() = default;
  ProbeRowGuard(const ProbeRowGuard&) = delete;
  ProbeRowGuard& operator=(const ProbeRowGuard&) = delete;
  ~ProbeRowGuard();

  bool init(flyx_bmodel* m, int rows, int res_depth, int loop_depth, PagedRowState* row_state, float** x_cur_out,
            cudaStream_t st);

 private:
  flyx_bmodel* m_ = nullptr;
  cudaStream_t st_ = nullptr;
  std::vector<int> mapped_ids_;
  size_t mapped_bytes_ = 0;
  void* temp_dev_ = nullptr;  // used only when startup_measure_clocked_stages runs before phase-2 manifest publish
};

}  // namespace flyx::cuda::paged
