// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Runs a pass as the resource walk planned it: each step's pull, allocate, write-back and release lists, with no
// decision of its own.  Its parts: the copies in flight (step_copies.h), the ring pageable pieces go through
// (stage_ring.h), the device ranges held (pass_ranges.h) and the times (step_trace.h).
// Resident objects are in no list: PagedRuntime holds them from load_plan on (paged_runtime.h).
#pragma once

#include "backends/cuda/runtime/paged/cuda_handles.h"
#include "backends/cuda/runtime/paged/cuda_transfer_backend.h"
#include "backends/cuda/runtime/paged/evictions.h"
#include "backends/cuda/runtime/paged/host_transfer_engine.h"
#include "backends/cuda/runtime/paged/object_table.h"
#include "backends/cuda/runtime/paged/pass_ranges.h"
#include "backends/cuda/runtime/paged/pool_contents.h"
#include "backends/cuda/runtime/paged/stage_ring.h"
#include "backends/cuda/runtime/paged/step_copies.h"
#include "backends/cuda/runtime/paged/step_fences.h"
#include "backends/cuda/runtime/paged/step_lists.h"
#include "backends/cuda/runtime/paged/step_stats.h"
#include "backends/cuda/runtime/paged/step_trace.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace flyx::cuda::paged {

enum class PassState : uint8_t { Idle = 0, BetweenSteps = 1, InStep = 2, Aborted = 3 };

// The executor's copies go on the critical lane of a TransferLanes (shared with the phase switch and the background
// lane when PagedRuntime passes its own; made on first use otherwise), its events recorded on and waited for through
// the lanes' backend, and each pull holds the engine's CriticalHold while it is issued.
class StepExecutor {
 public:
  explicit StepExecutor(ObjectTable& table, HostTransferEngine* transfer_engine = nullptr,
                        TransferLanes* lanes = nullptr);
  StepExecutor(const StepExecutor&) = delete;
  StepExecutor& operator=(const StepExecutor&) = delete;
  ~StepExecutor();

  // Starts a pass whose compute runs on `compute_stream`, and issues its pull_before_first.  Throws std::logic_error
  // where a pass is active; after any failure none is.
  void start_pass(const StepLists& lists, cudaStream_t compute_stream, bool time_events = false);

  // Prepares step `i`: binds its workspace and allocations, makes the compute stream wait for its pull, and issues
  // pull_for_next(i), unless `defer_pull_for_next`: the caller then queues the step's kernels first and calls
  // issue_next_pull(), so that no wait for a staged piece delays them.
  void begin_step(size_t step_index, bool defer_pull_for_next = false);
  // Nothing where begin_step issued it, or the step has none.
  void issue_next_pull();

  // Finishes step `i`: issues its write-backs, lets go of what it releases, and frees release_host(i)'s host memory
  // once the copies of it are over.
  void end_step(size_t step_index);

  // Finishes the pass: waits for its streams, and settles its copies and times.  With `return_to_decode`, what may
  // stay where the pass put it is kept for the decode plan (take_promoted, take_return_sources).  Throws
  // std::logic_error, the pass over, where its lists forgot to release a range or to pull a staged piece.
  void finish_pass(bool return_to_decode = false);

  // Ends the pass from any state.
  void abort_pass() noexcept;

  // Waits for the streams (~PagedRuntime, before it releases the device memory).
  void drain() noexcept;

  // The staging ring the lists plan, made at publish: a pass then does not stop to page-lock it, and Windows does not
  // trim the working set right before its first step.
  void preallocate_stage_ring(const StepLists& lists);
  void release_stage_ring();
  size_t stage_ring_bytes() const { return stage_.bytes(); }
  bool stage_busy() const { return stage_.busy(); }

  // Objects pulled whole into the arena that are still intact after the last step: the next switch may move them from
  // there.  A tail preload may overwrite one after that step, even if it is cancelled before it publishes.
  std::vector<PoolSlot> take_return_sources() { return std::exchange(return_sources_, {}); }
  void tail_writes(size_t offset, size_t bytes);
  // Objects the pass pulled whole into their slots of the decode pool (FLYX_RES_PIECE_PROMOTE).
  std::vector<PoolSlot> take_promoted() { return std::exchange(promoted_, {}); }

  // Objects whose only copy lies in device memory above the pass's arena: pulls copy them from there.
  struct HighZoneSource {
    size_t offset = 0;
    size_t bytes = 0;
  };
  void set_high_zone_sources(std::unordered_map<int, HighZoneSource> sources) {
    high_zone_sources_ = std::move(sources);
  }
  void clear_high_zone_sources() noexcept { high_zone_sources_.clear(); }
  const HighZoneSource* find_high_zone_source(int object) const noexcept {
    const auto it = high_zone_sources_.find(object);
    return it != high_zone_sources_.end() ? &it->second : nullptr;
  }

  // A pull between passes: all of the pieces or none, over when it returns.
  void issue_pull(const std::vector<StepPiece>& pieces, cudaEvent_t done_event);

  PassState state() const { return state_; }
  bool in_pass() const { return state_ != PassState::Idle; }
  int pull_ahead() const { return copies_.pull_ahead(); }
  StepTrace& trace() { return trace_; }

  const StepExecStats& stats() const { return stats_; }
  const StepExecStats& last_pass_stats() const { return last_pass_stats_; }
  const FencePlanStats& fence_plan_stats() const { return fence_plan_; }
  void reset_stats() { stats_ = last_pass_stats_ = {}; }
  // Tests only: edits every pass's planned fences before the pass runs (step_executor_poison_test drops them to show
  // a missing fence corrupts bytes).
  void set_fence_fault_for_test(std::function<void(std::vector<StepFences>&)> fault) {
    fence_fault_ = std::move(fault);
  }
  cudaStream_t copy_stream() const { return copy_stream_; }

  // What may still leave the pool, or be on its way to host memory, beside the passes; none by itself.
  void set_evictions(Evictions* evictions) {
    evictions_ = evictions;
    stage_.set_evictions(evictions);
  }

 private:
  class Pull;     // step_pull.cpp
  class StepEnd;  // step_end.cpp

  void ensure_streams();
  // The pass's fences from its fence program (fence_plan_ counts it); throws std::logic_error when it is refused.
  void plan_fences(const StepLists& lists);
  // Throws where a list names a range outside its object, or a place outside the arena.
  void check_range(const StepPiece& piece, const char* list) const;
  void check_arena(size_t offset, size_t bytes, const std::string& name) const;

  void acquire(const StepEntry& entry);
  void wait_for_pull();
  void issue_step_pull(int step, const std::vector<StepPiece>& pieces);
  // `slot`: the step's in copies_; none: between passes, and over when it returns, `done_event` recorded behind it.
  void pull(const std::vector<StepPiece>& pieces, std::optional<size_t> slot, cudaEvent_t done_event = nullptr);
  // The device's work on `s` from one end of a span to the other; null: not timed.
  void mark_start(FenceStream s, StepTrace::Span* span) const;
  void mark_end(FenceStream s, StepTrace::Span* span) const;
  bool last_step() const { return size_t(step_) + 1 == lists_->steps.size(); }
  void reset_pass() noexcept;

  ObjectTable& table_;
  std::unique_ptr<HostTransferEngine> owned_transfer_engine_;
  HostTransferEngine& transfer_engine_;
  std::unique_ptr<TransferLanes> owned_lanes_;
  TransferLanes* lanes_ = nullptr;
  Evictions* evictions_ = nullptr;
  cudaStream_t copy_stream_ = nullptr;  // lanes_'s critical stream

  StepExecStats stats_;
  StepExecStats pass_start_stats_;
  StepExecStats last_pass_stats_;
  FencePlanStats fence_plan_;
  StepTrace trace_;
  StepCopies copies_;
  StageRing stage_;
  PassRanges held_;

  PassState state_ = PassState::Idle;
  const StepLists* lists_ = nullptr;
  cudaStream_t compute_stream_ = nullptr;
  int step_ = -1;  // the step that runs, or ran last (-1: none yet)
  bool pull_deferred_ = false;
  std::vector<StepFences> fences_;
  std::vector<CudaEvent> compute_done_;  // by step, where its fences record it
  std::function<void(std::vector<StepFences>&)> fence_fault_;
  std::vector<PoolSlot> promoted_;
  std::vector<PoolSlot> return_sources_;  // never treated as resident, or as an object's only copy
  std::unordered_map<int, HighZoneSource> high_zone_sources_;
};

}  // namespace flyx::cuda::paged
