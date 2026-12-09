// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/step_executor.h"

#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <stdexcept>

namespace flyx::cuda::paged {

StepExecutor::StepExecutor(ObjectTable& table) : table_(table) {}

StepExecutor::~StepExecutor() {
  if (streams_ready_) {
    cudaStreamSynchronize(copy_stream_);
  }
}

void StepExecutor::ensure_streams() {
  if (streams_ready_) return;
  copy_stream_.create();
  for (int i = 0; i < 2; ++i) {
    pull_done_[i].create(cudaEventDisableTiming);
    compute_done_[i].create(cudaEventDisableTiming);
    wb_done_[i].create(cudaEventDisableTiming);
    h2d_start_[i].create(cudaEventDefault);
    h2d_end_[i].create(cudaEventDefault);
    d2h_start_[i].create(cudaEventDefault);
    d2h_end_[i].create(cudaEventDefault);
    comp_start_[i].create(cudaEventDefault);
    comp_end_[i].create(cudaEventDefault);
  }
  streams_ready_ = true;
}

void StepExecutor::issue_pull(const std::vector<StepPiece>& pieces, cudaEvent_t done_event) {
  ensure_streams();
  for (const auto& p : pieces) {
    if (p.object < 0) continue;
    auto& rec = table_.get(p.object);
    const size_t need = std::max(rec.mapped_bytes, p.offset + p.bytes);
    if (need > rec.mapped_bytes) table_.map_device(p.object, need, &stats_.vmm);
    if (rec.has_host_copy && rec.host_ptr() && p.bytes > 0) {
      CK(cudaMemcpyAsync(rec.device_ptr() + p.offset, rec.host_ptr() + p.offset, p.bytes, cudaMemcpyHostToDevice,
                         copy_stream_));
      stats_.h2d_bytes += p.bytes;
    }
    ++stats_.pull_ops;
  }
  if (done_event) CK(cudaEventRecord(done_event, copy_stream_));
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
  ensure_streams();
  lists_ = &lists;
  compute_stream_ = compute_stream;
  time_events_ = time_events;
  pull_pending_[0] = pull_pending_[1] = false;
  h2d_timed_[0] = h2d_timed_[1] = false;

  if (!lists.pull_before_first.empty()) {
    if (time_events_) CK(cudaEventRecord(h2d_start_[0], copy_stream_));
    issue_pull(lists.pull_before_first, pull_done_[0]);
    if (time_events_) {
      CK(cudaEventRecord(h2d_end_[0], copy_stream_));
      h2d_timed_[0] = true;
    }
    pull_pending_[0] = true;
  }
}

void StepExecutor::begin_step(size_t step_index) {
  if (!lists_ || step_index >= lists_->steps.size())
    throw std::out_of_range("paged StepExecutor::begin_step: step index out of range");

  const auto& step = lists_->steps[step_index];
  const size_t cur = step_index & 1u;
  const size_t nxt = (step_index + 1u) & 1u;

  // 1. Delta-resize workspace for this step.
  resize_workspace_for(step.workspace_bytes);

  // 2. Ensure this step's prefetched objects have arrived before compute reads them.
  if (pull_pending_[cur]) {
    CK(cudaStreamWaitEvent(compute_stream_, pull_done_[cur], 0));
    if (h2d_timed_[cur]) {
      CK(cudaEventSynchronize(h2d_end_[cur]));
      float ms = 0.0f;
      CK(cudaEventElapsedTime(&ms, h2d_start_[cur], h2d_end_[cur]));
      stats_.h2d_ms += double(ms);
      h2d_timed_[cur] = false;
    }
    pull_pending_[cur] = false;
  }

  // 3. Issue next step's pulls on copy_stream_ so H2D overlaps with this step's compute.
  if (!step.pull_for_next.empty()) {
    if (time_events_) CK(cudaEventRecord(h2d_start_[nxt], copy_stream_));
    issue_pull(step.pull_for_next, pull_done_[nxt]);
    if (time_events_) {
      CK(cudaEventRecord(h2d_end_[nxt], copy_stream_));
      h2d_timed_[nxt] = true;
    }
    pull_pending_[nxt] = true;
  }

  if (time_events_) CK(cudaEventRecord(comp_start_[cur], compute_stream_));
}

void StepExecutor::end_step(size_t step_index) {
  if (!lists_ || step_index >= lists_->steps.size())
    throw std::out_of_range("paged StepExecutor::end_step: step index out of range");

  const auto& step = lists_->steps[step_index];
  const size_t cur = step_index & 1u;

  if (time_events_) CK(cudaEventRecord(comp_end_[cur], compute_stream_));

  const bool has_wb = !step.write_back.empty();
  const bool has_rel = !step.release.empty();
  if (has_wb || has_rel) {
    CK(cudaEventRecord(compute_done_[cur], compute_stream_));
  }

  if (has_wb) {
    CK(cudaStreamWaitEvent(copy_stream_, compute_done_[cur], 0));
    if (time_events_) CK(cudaEventRecord(d2h_start_[cur], copy_stream_));
    for (const auto& p : step.write_back) {
      if (p.object < 0 || p.bytes == 0) continue;
      auto& rec = table_.get(p.object);
      table_.ensure_host_backing(p.object, p.offset + p.bytes, &stats_.vmm);
      CK(cudaMemcpyAsync(rec.host_ptr() + p.offset, rec.device_ptr() + p.offset, p.bytes, cudaMemcpyDeviceToHost,
                         copy_stream_));
      rec.has_host_copy = true;
      rec.dirty = false;
      stats_.d2h_bytes += p.bytes;
      ++stats_.write_back_ops;
    }
    if (time_events_) CK(cudaEventRecord(d2h_end_[cur], copy_stream_));
    CK(cudaEventRecord(wb_done_[cur], copy_stream_));
  }

  if (has_rel) {
    // Wait until compute (and any write-back) finishes accessing released objects before cuMemUnmap.
    if (has_wb) {
      CK(cudaEventSynchronize(wb_done_[cur]));
      if (time_events_) {
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, d2h_start_[cur], d2h_end_[cur]));
        stats_.d2h_ms += double(ms);
      }
    } else {
      CK(cudaEventSynchronize(compute_done_[cur]));
    }
    for (const auto& p : step.release) {
      if (p.object < 0) continue;
      auto& rec = table_.get(p.object);
      if (rec.persistent && rec.dirty && !rec.has_host_copy) {
        throw std::logic_error("paged StepExecutor: releasing dirty persistent object without host copy: " + rec.name);
      }
      // When has_host_copy is true (or non-persistent), unmap costs zero bus traffic and zero pinned host bytes.
      table_.unmap_device(p.object, &stats_.vmm);
      ++stats_.release_ops;
    }
  } else if (has_wb && time_events_) {
    CK(cudaEventSynchronize(d2h_end_[cur]));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, d2h_start_[cur], d2h_end_[cur]));
    stats_.d2h_ms += double(ms);
  }

  if (time_events_) {
    CK(cudaEventSynchronize(comp_end_[cur]));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, comp_start_[cur], comp_end_[cur]));
    stats_.compute_ms += double(ms);
  }
  ++stats_.steps_executed;
}

void StepExecutor::finish_pass() {
  if (!lists_) return;
  if (streams_ready_) CK(cudaStreamSynchronize(copy_stream_));
  if (compute_stream_) CK(cudaStreamSynchronize(compute_stream_));
  if (lists_->workspace_object >= 0) {
    table_.unmap_device(lists_->workspace_object, &stats_.vmm);
  }
  pull_pending_[0] = pull_pending_[1] = false;
  h2d_timed_[0] = h2d_timed_[1] = false;
  lists_ = nullptr;
  compute_stream_ = nullptr;
}

}  // namespace flyx::cuda::paged
