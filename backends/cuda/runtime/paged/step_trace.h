// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a pass took, step by step: the GPU's time in its compute and copies (read once the pass is over, so that timing
// it adds no wait), and, for a trace (--backend-opt paged_step_trace=FILE), the host's and the worker threads' too.
#pragma once

#include "backends/cuda/runtime/paged/cuda_handles.h"
#include "backends/cuda/runtime/paged/step_lists.h"
#include "backends/cuda/runtime/paged/step_stats.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace flyx::cuda::paged {

class StepTrace {
 public:
  using Clock = std::chrono::steady_clock;

  struct Span {
    Span();
    CudaEvent start, end;
    bool recorded = false;
  };
  struct Spans {
    Span pull, write_back, compute;
    Span wait;  // the compute stream's wait for the step's pull (traced passes)
  };
  // A step's numbers; those of step -1 are of what comes before the first step.
  struct Row {
    double begin_wall_ms = 0.0;
    double wb_sync_ms = 0.0;
    double ws_alloc_ms = 0.0;
    double pull_clear_sync_ms = 0.0;
    double stage_issue_ms = 0.0;
    double stage_wait_ms = 0.0;
    double pull_enqueue_ms = 0.0;
    double rebind_ms = 0.0;
    double end_wall_ms = 0.0;
    double end_host_alloc_ms = 0.0;
    double end_vmm_rel_ms = 0.0;
    double end_hrel_ms = 0.0;
    uint64_t h2d_bytes = 0, h2d_ops = 0, h2d_pieces = 0;
    uint64_t d2h_bytes = 0, d2h_ops = 0;
    // The worker threads' copies into the staging ring.
    uint64_t stage_bytes = 0, stage_jobs = 0;
    double stage_cpu_ms = 0.0;
    double stage_t0_ms = -1.0, stage_t1_ms = -1.0;
  };
  struct Pass {
    double start_ms = 0.0;
    double ring_ms = 0.0;
    double drain_ms = 0.0;
  };
  // Adds the time until its end to a number; null: none is kept.
  class Timer {
   public:
    explicit Timer(double* ms) : ms_(ms), start_(ms ? Clock::now() : Clock::time_point{}) {}
    Timer(const Timer&) = delete;
    Timer& operator=(const Timer&) = delete;
    ~Timer() {
      if (ms_) *ms_ += std::chrono::duration<double, std::milli>(Clock::now() - start_).count();
    }

   private:
    double* const ms_;
    const Clock::time_point start_;
  };

  // Where the next passes' traces go: the last one's to `path`, and each to <stem>.pass<k><ext>.  Empty: none.
  void set_path(const std::string& path) {
    if (path_ != path) path_ = path, passes_ = 0;
  }

  void start(const StepLists& lists, bool timed);
  // The pass's GPU times into `stats`.  Every stream is done.
  void add_times(StepExecStats* stats) const;
  // The trace's files, where one is kept.
  void write(const StepLists& lists, size_t stage_threads, size_t stage_ring_bytes);
  void stop() { timed_ = traced_ = false; }

  bool timed() const { return timed_; }
  // Null where the pass is not timed, or not traced.
  Span* span(int step, Span Spans::*which) { return timed_ ? &(spans_[size_t(step + 1)].*which) : nullptr; }
  Span* wait_span(int step) { return traced_ ? &spans_[size_t(step + 1)].wait : nullptr; }
  Span* pass_span() { return traced_ ? &pass_span_[0] : nullptr; }
  Row* row(int step) { return traced_ && size_t(step + 1) < rows_.size() ? &rows_[size_t(step + 1)] : nullptr; }
  double* ms(int step, double Row::*number) {
    Row* const r = row(step);
    return r ? &(r->*number) : nullptr;
  }
  double* ms(double Pass::*number) { return traced_ ? &(pass_.*number) : nullptr; }

  // A worker thread's copy for `step`, its times since `started()`.
  Clock::time_point started() const { return started_; }
  void staged(int step, size_t bytes, int64_t start_ns, int64_t end_ns, uint64_t busy_ns);

 private:
  std::string text(const StepLists& lists, size_t stage_threads, size_t stage_ring_bytes, double wall_ms) const;
  std::string step_text(const StepLists& lists, int step) const;
  double since_start(const CudaEvent& event) const;

  std::string path_;
  size_t passes_ = 0;
  bool timed_ = false;
  bool traced_ = false;
  Clock::time_point started_{};
  size_t steps_ = 0;
  std::vector<Spans> spans_;      // by step + 1; their events are kept for the next pass
  std::vector<Span> pass_span_;   // the whole pass, once one is traced
  std::vector<Row> rows_;         // by step + 1
  Pass pass_;
  uint64_t working_set_before_ = 0, page_faults_before_ = 0;
  std::mutex staged_mu_;  // the rows' stage_* numbers
};

}  // namespace flyx::cuda::paged
