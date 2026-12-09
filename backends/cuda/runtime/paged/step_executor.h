// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Manifest-driven step executor: obeys the resource walk's pull, write-back, and release lists with zero policy
// decisions of its own.
#pragma once

#include "backends/cuda/runtime/offload/staging_ring.h"
#include "backends/cuda/runtime/paged/object_table.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace flyx::cuda::paged {

struct StepPiece {
  int object = -1;
  int slice = 0;
  size_t bytes = 0;
  size_t offset = 0;
};

struct StepEntry {
  int kind = 0;  // matches core/interfaces/resource_manifest.h StepKind
  int visit = -1;
  int physical_layer = -1;
  int chunk = 0;
  int slice = 0;
  int rows = 0;
  size_t workspace_bytes = 0;
  std::vector<StepPiece> pull_for_next;
  std::vector<StepPiece> write_back;
  std::vector<StepPiece> release;
};

struct StepLists {
  int workspace_object = -1;  // ObjectTable id for the shared fixed-VA step workspace (-1 if none)
  std::vector<StepPiece> pull_before_first;
  std::vector<StepEntry> steps;
};

struct StepExecStats {
  VmmStats vmm;
  uint64_t h2d_bytes = 0;
  uint64_t d2h_bytes = 0;
  uint64_t pull_ops = 0;
  uint64_t write_back_ops = 0;
  uint64_t release_ops = 0;
  double h2d_ms = 0.0;
  double d2h_ms = 0.0;
  double compute_ms = 0.0;
  size_t steps_executed = 0;

  void reset() { *this = {}; }
};

class StepExecutor {
 public:
  explicit StepExecutor(ObjectTable& table);
  StepExecutor(const StepExecutor&) = delete;
  StepExecutor& operator=(const StepExecutor&) = delete;
  ~StepExecutor();

  // Start executing `lists` on `compute_stream`. Issues pull_before_first on the copy stream.
  void start_pass(const StepLists& lists, cudaStream_t compute_stream, bool time_events = false);

  // Prepare step `i`: delta-resize workspace, make compute_stream wait for step `i`'s prefetch, and launch
  // pull_for_next(i) on the copy stream so it overlaps with step `i` compute.
  void begin_step(size_t step_index);

  // Finish step `i`: issue write_back(i) on the copy stream, synchronize released objects, unmap release(i) and return
  // their pages to PagePool.
  void end_step(size_t step_index);

  // Complete the pass and unmap the workspace object (returning its pages to PagePool).
  void finish_pass();

  // Direct single-object helpers for incremental migration and tests.
  void issue_pull(const std::vector<StepPiece>& pieces, cudaEvent_t done_event);

  const StepExecStats& stats() const { return stats_; }
  void reset_stats() { stats_.reset(); }
  cudaStream_t copy_stream() const { return copy_stream_; }

 private:
  void ensure_streams();
  void resize_workspace_for(size_t target_bytes);

  ObjectTable& table_;
  CudaStream copy_stream_;
  CudaEvent pull_done_[2];
  CudaEvent compute_done_[2];
  CudaEvent wb_done_[2];
  CudaEvent h2d_start_[2];
  CudaEvent h2d_end_[2];
  CudaEvent d2h_start_[2];
  CudaEvent d2h_end_[2];
  CudaEvent comp_start_[2];
  CudaEvent comp_end_[2];
  bool streams_ready_ = false;

  const StepLists* lists_ = nullptr;
  cudaStream_t compute_stream_ = nullptr;
  bool time_events_ = false;
  bool pull_pending_[2] = {false, false};
  bool h2d_timed_[2] = {false, false};
  StepExecStats stats_;
};

}  // namespace flyx::cuda::paged
