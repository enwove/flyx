// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/step_executor.h"

#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace flyx::cuda::paged {

StepExecutor::StepExecutor(ObjectTable& table) : table_(table) {}

StepExecutor::~StepExecutor() { drain(); }

void StepExecutor::drain() noexcept {
  if (streams_ready_) (void)cudaStreamSynchronize(copy_stream_);
  if (compute_stream_) (void)cudaStreamSynchronize(compute_stream_);
}

void StepExecutor::ensure_streams() {
  if (streams_ready_) return;
  copy_stream_.create();
  for (int i = 0; i < 2; ++i) {
    pull_done_[i].create(cudaEventDisableTiming);
    compute_done_[i].create(cudaEventDisableTiming);
    wb_done_[i].create(cudaEventDisableTiming);
  }
  streams_ready_ = true;
}

void StepExecutor::commit_pending_wb(size_t slot) {
  if (!wb_pending_[slot]) return;
  CK(cudaEventSynchronize(wb_done_[slot]));
  for (const auto& wb : pending_wb_[slot]) {
    table_.add_host_valid_range(wb.object, wb.offset, wb.bytes);
    table_.clear_dirty_range(wb.object, wb.offset, wb.bytes);
  }
  pending_wb_[slot].clear();
  wb_pending_[slot] = false;
}

void StepExecutor::sync_and_commit_wb_for(const std::vector<StepPiece>& pieces) {
  for (size_t slot = 0; slot < 2; ++slot) {
    if (!wb_pending_[slot]) continue;
    bool overlaps = false;
    for (const auto& p : pieces) {
      if (p.bytes == 0) continue;
      for (const auto& wb : pending_wb_[slot]) {
        if (wb.object == p.object) {
          overlaps = true;
          break;
        }
      }
      if (overlaps) break;
    }
    if (overlaps) commit_pending_wb(slot);
  }
}

void StepExecutor::check_no_release_pull_overlap(const std::vector<StepPiece>& release,
                                                 const std::vector<StepPiece>& pull_for_next) const {
  if (release.empty() || pull_for_next.empty()) return;
  const size_t gran = table_.granule();
  for (const auto& r : release) {
    if (r.bytes == 0) continue;
    const size_t r_g0 = r.offset / gran;
    const size_t r_g1 = (r.offset + r.bytes + gran - 1) / gran;
    for (const auto& p : pull_for_next) {
      if (p.bytes == 0 || p.object != r.object) continue;
      const size_t p_g0 = p.offset / gran;
      const size_t p_g1 = (p.offset + p.bytes + gran - 1) / gran;
      if (r_g0 < p_g1 && p_g0 < r_g1) {
        throw std::logic_error("paged StepExecutor: release overlaps in-flight pull_for_next on object " +
                               std::to_string(r.object));
      }
    }
  }
}

void StepExecutor::issue_pull(const std::vector<StepPiece>& pieces, cudaEvent_t done_event) {
  ensure_streams();
  sync_and_commit_wb_for(pieces);

  // Phase 1: validate EVERY piece before acquiring pages or enqueuing any H2D copy.
  for (const auto& p : pieces) {
    if (p.object < 0) throw std::invalid_argument("paged StepExecutor::issue_pull: negative object id");
    const auto& rec = table_.get(p.object);
    if (p.offset > rec.va_bytes || p.bytes > rec.va_bytes - p.offset) {
      throw std::out_of_range("paged StepExecutor::issue_pull: range exceeds VA for " + rec.name);
    }
    if (p.bytes > 0 && !rec.host_range_valid(p.offset, p.bytes)) {
      throw std::logic_error("paged StepExecutor::issue_pull: no valid host copy for " + rec.name + " [" +
                             std::to_string(p.offset) + ", " + std::to_string(p.offset + p.bytes) + ")");
    }
  }

  // Phase 2: acquire device ranges for all pieces atomically (roll back on any failure).
  std::vector<StepPiece> acquired;
  acquired.reserve(pieces.size());
  try {
    for (const auto& p : pieces) {
      if (p.bytes == 0) continue;
      table_.acquire_device_range(p.object, p.offset, p.bytes, &stats_.vmm);
      acquired.push_back(p);
    }
  } catch (...) {
    for (auto it = acquired.rbegin(); it != acquired.rend(); ++it) {
      table_.release_device_range(it->object, it->offset, it->bytes, nullptr);
    }
    throw;
  }

  // Phase 3: enqueue H2D copies and count only issued copies.
  for (const auto& p : pieces) {
    if (p.bytes == 0) continue;
    const auto& rec = table_.get(p.object);
    CK(cudaMemcpyAsync(rec.device_ptr() + p.offset, rec.host_ptr() + p.offset, p.bytes, cudaMemcpyHostToDevice,
                       copy_stream_));
    stats_.h2d_bytes += p.bytes;
    ++stats_.pull_ops;
  }
  if (done_event) CK(cudaEventRecord(done_event, copy_stream_));
}

void StepExecutor::issue_allocate(const std::vector<StepPiece>& pieces) {
  if (pieces.empty()) return;
  // Phase 1: validate all pieces.
  for (const auto& p : pieces) {
    if (p.object < 0) throw std::invalid_argument("paged StepExecutor::allocate: negative object id");
    const auto& rec = table_.get(p.object);
    if (p.offset > rec.va_bytes || p.bytes > rec.va_bytes - p.offset) {
      throw std::out_of_range("paged StepExecutor::allocate: range exceeds VA for " + rec.name);
    }
  }
  // Phase 2: acquire all device ranges atomically.
  std::vector<StepPiece> acquired;
  acquired.reserve(pieces.size());
  try {
    for (const auto& p : pieces) {
      if (p.bytes == 0) continue;
      table_.acquire_device_range(p.object, p.offset, p.bytes, &stats_.vmm);
      acquired.push_back(p);
      ++stats_.alloc_ops;
    }
  } catch (...) {
    for (auto it = acquired.rbegin(); it != acquired.rend(); ++it) {
      table_.release_device_range(it->object, it->offset, it->bytes, nullptr);
    }
    throw;
  }
}

void StepExecutor::resize_workspace_for(size_t target_bytes) {
  if (!lists_ || lists_->workspace_object < 0) return;
  const int ws_id = lists_->workspace_object;
  const auto& rec = table_.get(ws_id);
  const size_t target_rounded = vmm::round_up(target_bytes, table_.granule());
  if (target_rounded == rec.mapped_bytes) return;  // zero calls, zero sync
  if (target_rounded < rec.mapped_bytes && compute_stream_) {
    // cuMemUnmap is synchronous on the host; wait until prior compute finishes reading the tail being unmapped.
    CK(cudaStreamSynchronize(compute_stream_));
  }
  table_.map_device(ws_id, target_rounded, &stats_.vmm);
}

void StepExecutor::start_pass(const StepLists& lists, cudaStream_t compute_stream, bool time_events) {
  if (state_ != PassState::Idle) {
    throw std::logic_error("paged StepExecutor::start_pass: pass already active");
  }
  ensure_streams();
  if (lists.workspace_object >= 0) (void)table_.get(lists.workspace_object);
  for (const auto& step : lists.steps) {
    check_no_release_pull_overlap(step.release, step.pull_for_next);
  }

  timed_h2d_.clear();
  timed_d2h_.clear();
  timed_comp_.clear();
  if (time_events) {
    // Slot 0 = pull_before_first; slots 1..steps.size() = per-step pull_for_next.
    timed_h2d_.resize(lists.steps.size() + 1);
    timed_d2h_.resize(lists.steps.size());
    timed_comp_.resize(lists.steps.size());
    for (auto& span : timed_h2d_) {
      span.start.create(cudaEventDefault);
      span.end.create(cudaEventDefault);
    }
    for (auto& span : timed_d2h_) {
      span.start.create(cudaEventDefault);
      span.end.create(cudaEventDefault);
    }
    for (auto& span : timed_comp_) {
      span.start.create(cudaEventDefault);
      span.end.create(cudaEventDefault);
    }
  }

  lists_ = &lists;
  compute_stream_ = compute_stream;
  time_events_ = time_events;
  pull_pending_[0] = pull_pending_[1] = false;
  wb_pending_[0] = wb_pending_[1] = false;
  pending_wb_[0].clear();
  pending_wb_[1].clear();

  try {
    if (!lists.pull_before_first.empty()) {
      if (time_events_) CK(cudaEventRecord(timed_h2d_[0].start, copy_stream_));
      issue_pull(lists.pull_before_first, pull_done_[0]);
      if (time_events_) {
        CK(cudaEventRecord(timed_h2d_[0].end, copy_stream_));
        timed_h2d_[0].recorded = true;
      }
      pull_pending_[0] = true;
    }
  } catch (...) {
    lists_ = nullptr;
    compute_stream_ = nullptr;
    time_events_ = false;
    pull_pending_[0] = pull_pending_[1] = false;
    throw;
  }

  state_ = PassState::BetweenSteps;
  next_step_ = 0;
  current_step_ = 0;
}

void StepExecutor::begin_step(size_t step_index) {
  if (state_ != PassState::BetweenSteps) {
    throw std::logic_error("paged StepExecutor::begin_step: invalid state (expected BetweenSteps)");
  }
  if (!lists_ || step_index >= lists_->steps.size()) {
    throw std::out_of_range("paged StepExecutor::begin_step: step index out of range");
  }
  if (step_index != next_step_) {
    throw std::logic_error("paged StepExecutor::begin_step: out-of-order step " + std::to_string(step_index) +
                           " (expected " + std::to_string(next_step_) + ")");
  }

  const auto& step = lists_->steps[step_index];
  const size_t cur = step_index & 1u;
  const size_t nxt = (step_index + 1u) & 1u;

  try {
    // Finalize any older write-back occupying slot `cur` before reusing wb_done_[cur].
    if (wb_pending_[cur]) commit_pending_wb(cur);

    // 1. Delta-resize workspace for this step.
    resize_workspace_for(step.workspace_bytes);

    // 2. Map write-only / lent pieces for this step (zero H2D).
    issue_allocate(step.allocate);

    // 3. Ensure this step's prefetched objects have arrived before compute reads them.
    if (pull_pending_[cur]) {
      CK(cudaStreamWaitEvent(compute_stream_, pull_done_[cur], 0));
      pull_pending_[cur] = false;
    }

    // 4. Issue next step's pulls on copy_stream_ so H2D overlaps with this step's compute.
    if (!step.pull_for_next.empty()) {
      if (time_events_) CK(cudaEventRecord(timed_h2d_[step_index + 1].start, copy_stream_));
      issue_pull(step.pull_for_next, pull_done_[nxt]);
      if (time_events_) {
        CK(cudaEventRecord(timed_h2d_[step_index + 1].end, copy_stream_));
        timed_h2d_[step_index + 1].recorded = true;
      }
      pull_pending_[nxt] = true;
    }

    if (time_events_) CK(cudaEventRecord(timed_comp_[step_index].start, compute_stream_));
  } catch (...) {
    state_ = PassState::Aborted;
    throw;
  }

  current_step_ = step_index;
  state_ = PassState::InStep;
}

void StepExecutor::end_step(size_t step_index) {
  if (state_ != PassState::InStep) {
    throw std::logic_error("paged StepExecutor::end_step: invalid state (expected InStep)");
  }
  if (!lists_ || step_index >= lists_->steps.size() || step_index != current_step_) {
    throw std::logic_error("paged StepExecutor::end_step: step index does not match active step");
  }

  const auto& step = lists_->steps[step_index];
  const size_t cur = step_index & 1u;
  const size_t nxt = (step_index + 1u) & 1u;

  try {
    if (time_events_) {
      CK(cudaEventRecord(timed_comp_[step_index].end, compute_stream_));
      timed_comp_[step_index].recorded = true;
    }

    const bool has_wb = !step.write_back.empty();
    const bool has_rel = !step.release.empty();

    // Two-phase validation for write_back and release BEFORE enqueuing any D2H or unmapping any VA.
    if (has_wb) {
      for (const auto& p : step.write_back) {
        if (p.object < 0) throw std::invalid_argument("paged StepExecutor::end_step: negative write_back object id");
        const auto& rec = table_.get(p.object);
        if (p.offset > rec.va_bytes || p.bytes > rec.va_bytes - p.offset) {
          throw std::out_of_range("paged StepExecutor::end_step: write_back range exceeds VA for " + rec.name);
        }
        if (p.bytes > 0 && !rec.device_range_mapped(p.offset, p.bytes)) {
          throw std::logic_error("paged StepExecutor::end_step: write_back device range is not mapped for " + rec.name);
        }
      }
    }
    if (has_rel) {
      check_no_release_pull_overlap(step.release, step.pull_for_next);
      for (const auto& p : step.release) {
        if (p.object < 0) throw std::invalid_argument("paged StepExecutor::end_step: negative release object id");
        const auto& rec = table_.get(p.object);
        if (p.offset > rec.va_bytes || p.bytes > rec.va_bytes - p.offset) {
          throw std::out_of_range("paged StepExecutor::end_step: release range exceeds VA for " + rec.name);
        }
      }
    }

    // Acquire all host backing for write_back pieces BEFORE enqueuing any D2H copy.
    if (has_wb) {
      for (const auto& p : step.write_back) {
        if (p.bytes == 0) continue;
        table_.ensure_host_backing_range(p.object, p.offset, p.bytes, &stats_.host_vmm);
      }
    }

    if (has_wb || has_rel) {
      CK(cudaEventRecord(compute_done_[cur], compute_stream_));
    }

    if (has_wb) {
      CK(cudaStreamWaitEvent(copy_stream_, compute_done_[cur], 0));
      if (time_events_) CK(cudaEventRecord(timed_d2h_[step_index].start, copy_stream_));
      pending_wb_[cur].clear();
      for (const auto& p : step.write_back) {
        if (p.bytes == 0) continue;
        const auto& rec = table_.get(p.object);
        CK(cudaMemcpyAsync(rec.host_ptr() + p.offset, rec.device_ptr() + p.offset, p.bytes, cudaMemcpyDeviceToHost,
                           copy_stream_));
        pending_wb_[cur].push_back({p.object, p.offset, p.bytes});
        stats_.d2h_bytes += p.bytes;
        ++stats_.write_back_ops;
      }
      if (time_events_) {
        CK(cudaEventRecord(timed_d2h_[step_index].end, copy_stream_));
        timed_d2h_[step_index].recorded = true;
      }
      CK(cudaEventRecord(wb_done_[cur], copy_stream_));
      wb_pending_[cur] = true;
    }

    if (has_rel) {
      // cuMemUnmap does not synchronize GPU streams: wait until compute AND any in-flight copy-stream work
      // (write-back or prefetched H2D for step+1) have completed before unmapping.
      if (has_wb) {
        // wb_done_[cur] sits on copy_stream_ after both pull_done_[nxt] and compute_done_[cur].
        commit_pending_wb(cur);
      } else {
        CK(cudaEventSynchronize(compute_done_[cur]));
        if (pull_pending_[nxt]) {
          CK(cudaEventSynchronize(pull_done_[nxt]));
        }
      }

      // Two-phase persistent-dirty verification across ALL release pieces BEFORE unmapping piece 0.
      for (const auto& p : step.release) {
        if (p.bytes == 0) continue;
        const auto& rec = table_.get(p.object);
        if (rec.persistent && rec.has_dirty_in(p.offset, p.bytes)) {
          throw std::logic_error("paged StepExecutor: releasing dirty persistent range without write-back: " +
                                 rec.name);
        }
      }

      // Unmap released per-piece intervals (retaining any other live slices of the same object).
      for (const auto& p : step.release) {
        if (p.bytes == 0) continue;
        table_.release_device_range(p.object, p.offset, p.bytes, &stats_.vmm);
        ++stats_.release_ops;
      }
    }
  } catch (...) {
    state_ = PassState::Aborted;
    throw;
  }

  ++stats_.steps_executed;
  next_step_ = step_index + 1;
  state_ = PassState::BetweenSteps;
}

void StepExecutor::finish_pass() {
  if (state_ == PassState::Idle) return;
  if (state_ == PassState::InStep) {
    throw std::logic_error("paged StepExecutor::finish_pass: cannot finish inside a step (call end_step or abort_pass)");
  }
  if (state_ == PassState::Aborted) {
    abort_pass();
    return;
  }

  if (streams_ready_) CK(cudaStreamSynchronize(copy_stream_));
  if (compute_stream_) CK(cudaStreamSynchronize(compute_stream_));

  // Commit any trailing async write-backs now that copy_stream_ has drained.
  commit_pending_wb(0);
  commit_pending_wb(1);

  if (time_events_) {
    auto sum_spans = [](const std::vector<TimedSpan>& spans) -> double {
      double total = 0.0;
      for (const auto& sp : spans) {
        if (!sp.recorded) continue;
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, sp.start, sp.end));
        total += double(ms);
      }
      return total;
    };
    stats_.h2d_ms += sum_spans(timed_h2d_);
    stats_.d2h_ms += sum_spans(timed_d2h_);
    stats_.compute_ms += sum_spans(timed_comp_);
  }

  if (lists_ && lists_->workspace_object >= 0) {
    table_.unmap_device(lists_->workspace_object, &stats_.vmm);
  }

  pull_pending_[0] = pull_pending_[1] = false;
  wb_pending_[0] = wb_pending_[1] = false;
  pending_wb_[0].clear();
  pending_wb_[1].clear();
  timed_h2d_.clear();
  timed_d2h_.clear();
  timed_comp_.clear();
  lists_ = nullptr;
  compute_stream_ = nullptr;
  time_events_ = false;
  next_step_ = 0;
  current_step_ = 0;
  state_ = PassState::Idle;
}

void StepExecutor::abort_pass() noexcept {
  if (state_ == PassState::Idle) return;
  drain();
  if (lists_ && lists_->workspace_object >= 0) {
    try {
      table_.unmap_device(lists_->workspace_object, nullptr);
    } catch (...) {
    }
  }
  pull_pending_[0] = pull_pending_[1] = false;
  wb_pending_[0] = wb_pending_[1] = false;
  pending_wb_[0].clear();
  pending_wb_[1].clear();
  timed_h2d_.clear();
  timed_d2h_.clear();
  timed_comp_.clear();
  lists_ = nullptr;
  compute_stream_ = nullptr;
  time_events_ = false;
  next_step_ = 0;
  current_step_ = 0;
  state_ = PassState::Idle;
}

}  // namespace flyx::cuda::paged
