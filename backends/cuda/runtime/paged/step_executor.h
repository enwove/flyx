// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Manifest-driven step executor: obeys the resource walk's pull, allocate, write-back, and release lists with zero
// policy decisions of its own.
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
  std::vector<StepPiece> allocate;
  std::vector<StepPiece> write_back;
  std::vector<StepPiece> release;
};

struct StepLists {
  int workspace_object = -1;  // ObjectTable id for the shared fixed-VA step workspace (-1 if none)
  int pull_ahead = 1;         // steps ahead to issue pull_for_next pieces (>= 1); step i's pull targets step i+pull_ahead
  std::vector<StepPiece> pull_before_first;
  std::vector<StepEntry> steps;
};
// Resident objects are not executor lists: PagedRuntime pins them at load_plan time (see paged_runtime.h) and the
// executor never acquires or releases them.

struct StepExecStats {
  VmmStats vmm;       // device VMM operations (matches walk()'s VMM pricing 1-to-1)
  VmmStats host_vmm;  // pinned host pool VMM operations (ensure_host_backing)
  uint64_t h2d_bytes = 0;
  uint64_t d2h_bytes = 0;
  uint64_t pull_ops = 0;
  uint64_t alloc_ops = 0;
  uint64_t write_back_ops = 0;
  uint64_t release_ops = 0;
  double h2d_ms = 0.0;
  double d2h_ms = 0.0;
  double compute_ms = 0.0;
  size_t steps_executed = 0;

  void reset() { *this = {}; }
};

enum class PassState : uint8_t { Idle = 0, BetweenSteps = 1, InStep = 2, Aborted = 3 };

class StepExecutor {
 public:
  explicit StepExecutor(ObjectTable& table);
  StepExecutor(const StepExecutor&) = delete;
  StepExecutor& operator=(const StepExecutor&) = delete;
  ~StepExecutor();

  // Start executing `lists` on `compute_stream`. Issues pull_before_first on the copy stream.
  // Throws std::logic_error if a pass is already active.
  void start_pass(const StepLists& lists, cudaStream_t compute_stream, bool time_events = false);

  // Prepare step `i`: delta-resize workspace, allocate write-only/lent pieces, make compute_stream wait for step `i`'s
  // prefetch, and launch pull_for_next(i) on the copy stream so it overlaps with step `i` compute.
  void begin_step(size_t step_index);

  // Finish step `i`: issue write_back(i) on the copy stream, drain streams before cuMemUnmap, verify persistent
  // cleanliness, and release per-piece intervals back to PagePool.
  void end_step(size_t step_index);

  // Complete the pass, drain streams, finalize deferred timings and pending write-backs, and unmap workspace.
  void finish_pass();

  // Deterministically abort a pass from any state without throwing (drains streams and unmaps workspace).
  void abort_pass() noexcept;

  // Non-throwing stream drain for teardown ordering (~PagedRuntime calls this before release_all_device).
  void drain() noexcept;

  // Two-phase pull helper: validates every piece (including valid host range), acquires all device pages atomically,
  // enqueues H2D copies on copy_stream_, and records done_event. Throws if any bytes > 0 piece lacks valid host copy.
  // A failure while enqueuing (phase 3) drains the copy stream and rolls back every acquired range before rethrowing.
  // Ranges acquired during a pass are tracked and released by abort_pass()/finish_pass(); a pull issued outside a
  // pass stays the caller's to release.
  void issue_pull(const std::vector<StepPiece>& pieces, cudaEvent_t done_event);

  PassState state() const { return state_; }
  bool in_pass() const { return state_ != PassState::Idle; }
  int pull_ahead() const { return pull_ahead_; }

  const StepExecStats& stats() const { return stats_; }
  void reset_stats() { stats_.reset(); }
  cudaStream_t copy_stream() const { return copy_stream_; }

 private:
  struct PendingWriteBack {
    int object = -1;
    size_t offset = 0;
    size_t bytes = 0;
  };

  struct TimedSpan {
    CudaEvent start;
    CudaEvent end;
    bool recorded = false;
  };

  void ensure_streams();
  // (Re)create the pull/compute/write-back event ring with pull_ahead + 1 slots. Slot index is the issuing step mod
  // ring size; pull_before_first counts as issued by step -1. Called at start_pass while idle.
  void ensure_ring(int pull_ahead);
  size_t slot_for_issuer(int64_t issuer) const;
  void resize_workspace_for(size_t target_bytes);
  void issue_allocate(const std::vector<StepPiece>& pieces);
  void commit_pending_wb(size_t slot);
  void sync_and_commit_wb_for(const std::vector<StepPiece>& pieces);
  // Release every range acquired during this pass, newest first (best effort, never throws). Resident holds are
  // PagedRuntime-owned and deliberately not in this list.
  void release_pass_acquisitions() noexcept;
  void forget_acquisition(const StepPiece& piece);  // drop one tracked acquire matching `piece`, if present
  void check_no_release_pull_overlap(const std::vector<StepPiece>& release,
                                     const std::vector<StepPiece>& pull_for_next) const;

  ObjectTable& table_;
  CudaStream copy_stream_;
  // Event ring, pull_ahead + 1 slots each, indexed by issuing step (see slot_for_issuer).
  std::vector<CudaEvent> pull_done_;
  std::vector<CudaEvent> compute_done_;
  std::vector<CudaEvent> wb_done_;
  bool streams_ready_ = false;

  PassState state_ = PassState::Idle;
  size_t next_step_ = 0;
  size_t current_step_ = 0;
  const StepLists* lists_ = nullptr;
  cudaStream_t compute_stream_ = nullptr;
  bool time_events_ = false;
  int pull_ahead_ = 1;
  std::vector<uint8_t> pull_pending_;
  std::vector<uint8_t> wb_pending_;
  std::vector<std::vector<PendingWriteBack>> pending_wb_;
  // Every device range this pass acquired via issue_pull/issue_allocate, in acquisition order. end_step's release
  // pieces remove matching entries; abort_pass()/finish_pass() release whatever remains, newest first.
  std::vector<StepPiece> pass_acquisitions_;

  // Per-pass deferred timing spans: recorded asynchronously during the pass and read once in finish_pass() so
  // time_events=true never injects host synchronization observer effects between steps.
  std::vector<TimedSpan> timed_h2d_;
  std::vector<TimedSpan> timed_d2h_;
  std::vector<TimedSpan> timed_comp_;

  StepExecStats stats_;
};

}  // namespace flyx::cuda::paged
