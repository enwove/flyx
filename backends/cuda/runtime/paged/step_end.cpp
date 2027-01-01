// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The end of a step: what its compute wrote goes back to host memory, and what no later step reads is released.
#include "backends/cuda/runtime/paged/host_copy.h"
#include "backends/cuda/runtime/paged/step_executor.h"
#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>

namespace flyx::cuda::paged {

namespace {

// A piece bound in the streaming arena is let go without touching a mapping; any other is unmapped.
bool is_unmapped(const StepPiece& p) { return p.bytes > 0 && p.arena_offset == kNoArenaOffset; }

size_t bounce_bytes(const StepPiece& p) { return (p.bytes + 255) & ~size_t(255); }

}  // namespace

class StepExecutor::StepEnd {
 public:
  StepEnd(StepExecutor& executor, size_t step)
      : ex_(executor),
        table_(executor.table_),
        entry_(executor.lists_->steps[step]),
        step_(step),
        slot_(executor.slot_for_issuer(int64_t(step))) {}

  void run() {
    // Nothing is copied, unbound or unmapped before every piece is known to be good.
    check_ranges(entry_.write_back, "write_back");
    check_ranges(entry_.release, "release");
    check_ranges(entry_.release_host, "release_host");
    for (const StepPiece& p : entry_.write_back)
      if (p.bytes && !table_.device_range_resident_or_bound(p.object, p.offset, p.bytes))
        throw std::logic_error("paged StepExecutor::end_step: write_back device range is not mapped/bound for " +
                               table_.get(p.object).name);
    back_write_backs();
    if (ex_.fences_[step_].record_compute)
      ex_.lanes_->backend.record_on(FenceStream::kCompute, ex_.compute_done_step_[step_]);
    if (!entry_.write_back.empty()) write_back();
    release_device();
    if (!entry_.release_host.empty()) release_host();
  }

 private:
  void check_ranges(const std::vector<StepPiece>& pieces, const char* list) const {
    const auto at = [&] { return std::string("paged StepExecutor::end_step: "); };
    for (const StepPiece& p : pieces) {
      if (p.object < 0) throw std::invalid_argument(at() + "negative " + list + " object id");
      const ObjectRecord& rec = table_.get(p.object);
      if (p.offset > rec.va_bytes || p.bytes > rec.va_bytes - p.offset)
        throw std::out_of_range(at() + list + " range exceeds VA for " + rec.name);
    }
  }

  // Host memory for everything written back.
  void back_write_backs() {
    const TraceTime timed(ex_.traced(step_, &StepTraceRow::end_host_alloc_ms));
    for (const StepPiece& p : entry_.write_back) {
      if (!p.bytes) continue;
      try {
        table_.ensure_host_backing_range(p.object, p.offset, p.bytes, &ex_.stats_.host_vmm);
      } catch (const OutOfHostMemory&) {
        // A transient object (row_result, feature_tap) goes to pageable memory where the OS has no more to pin;
        // persistent ones and a pool capped at zero must still fail.
        const ObjectRecord& rec = table_.get(p.object);
        if (rec.persistent || rec.has_host_backing() || rec.is_host_pageable()) throw;
        (void)cudaGetLastError();
        table_.ensure_host_backing_range(p.object, p.offset, p.bytes, HostTier::pageable, &ex_.stats_.host_vmm);
      }
    }
  }

  void write_back() {
    auto& streams = ex_.lanes_->backend;
    const bool timed = ex_.time_events_ || ex_.trace_enabled_;
    TimedSpan* const span = timed ? &ex_.timed_d2h_[step_] : nullptr;
    streams.wait_on(FenceStream::kH2DCritical, ex_.compute_done_step_[step_]);
    if (span) streams.record_on(FenceStream::kH2DCritical, span->start);
    // begin_step retired this slot's previous write-back; never drop one still in its bounce.
    if (ex_.wb_pending_[slot_]) ex_.commit_pending_wb(slot_);
    std::vector<PendingWriteBack>& pending = ex_.pending_wb_[slot_];
    pending.clear();
    take_bounce();
    for (const StepPiece& p : entry_.write_back)
      if (p.bytes) copy_back(p, &pending);
    if (span) {
      streams.record_on(FenceStream::kH2DCritical, span->end);
      span->recorded = true;
    }
    if (pending.empty()) return;
    for (const PendingWriteBack& wb : pending) ex_.wb_inflight_bytes_ += wb.bytes;
    streams.record_on(FenceStream::kH2DCritical, ex_.wb_done_[slot_]);
    ex_.wb_pending_[slot_] = 1;
  }

  // Pinned memory the pieces of pageable objects go through, so that the step does not wait for their copies.  None
  // where they are larger than the slot holds or there is no pinned memory left: each is then copied here and now.
  static constexpr size_t kBounceSlotBytes = size_t(64) << 20;
  bool bounces(const StepPiece& p) const {
    return p.bytes && p.bytes <= kBounceSlotBytes && table_.get(p.object).host_tier == HostTier::pageable;
  }
  void take_bounce() {
    size_t need = 0;
    for (const StepPiece& p : entry_.write_back)
      if (bounces(p)) need += bounce_bytes(p);
    if (!need || need > kBounceSlotBytes) return;
    try {
      bounce_ = ex_.transfer_engine_->ensure_wb_bounce_slot(slot_, need);
    } catch (const OutOfHostMemory&) {
      (void)cudaGetLastError();
    }
  }

  void copy_back(const StepPiece& p, std::vector<PendingWriteBack>* pending) {
    const ObjectRecord& rec = table_.get(p.object);
    const uint8_t* const from = table_.current_device_ptr(p.object, p.offset, p.bytes);
    uint8_t* const to = rec.host_ptr() + p.offset;
    if (rec.host_tier != HostTier::pageable) {
      CK(cudaMemcpyAsync(to, from, p.bytes, cudaMemcpyDeviceToHost, ex_.copy_stream_));
      pending->push_back({p.object, p.offset, p.bytes, nullptr});
    } else if (bounce_ && bounces(p)) {
      CK(cudaMemcpyAsync(bounce_, from, p.bytes, cudaMemcpyDeviceToHost, ex_.copy_stream_));
      pending->push_back({p.object, p.offset, p.bytes, bounce_});
      bounce_ += bounce_bytes(p);
    } else {
      copy_d2h_host_aware(*ex_.transfer_engine_, to, HostTier::pageable, from, p.bytes, ex_.copy_stream_);
      table_.add_host_valid_range(p.object, p.offset, p.bytes);
      table_.clear_dirty_range(p.object, p.offset, p.bytes);
    }
    ex_.stats_.d2h_bytes += p.bytes;
    if (ex_.trace_enabled_) {
      ex_.trace_steps_[step_].d2h_bytes += p.bytes;
      ++ex_.trace_steps_[step_].d2h_ops;
    }
  }

  void release_device() {
    const bool workspace = ex_.lists_->workspace_object >= 0 && entry_.has_workspace();
    if (entry_.release.empty() && !workspace) return;
    const TraceTime timed(ex_.traced(step_, &StepTraceRow::end_vmm_rel_ms));
    if (std::any_of(entry_.release.begin(), entry_.release.end(), is_unmapped)) wait_to_unmap();
    for (const StepPiece& p : entry_.release)
      if (p.bytes && table_.get(p.object).persistent && table_.get(p.object).has_dirty_in(p.offset, p.bytes) &&
          !ex_.dirty_covered_by_pending(p.object, p.offset, p.bytes))
        throw std::logic_error("paged StepExecutor: releasing dirty persistent range without write-back: " +
                               table_.get(p.object).name);
    // The pass owns a released range no longer: abort_pass and finish_pass must not release it again.
    for (const StepPiece& p : entry_.release) {
      if (!p.bytes) continue;
      if (is_unmapped(p)) table_.release_device_range(p.object, p.offset, p.bytes, &ex_.stats_.vmm);
      else table_.unbind_arena_range(p.object, p.offset, p.bytes, p.arena_offset);
      ++ex_.stats_.release_ops;
      ex_.forget_acquisition(p);
    }
    if (workspace) {
      const StepPiece p{ex_.lists_->workspace_object, 0, entry_.workspace_bytes, 0, entry_.workspace_arena_offset, -1};
      table_.unbind_arena_range(p.object, p.offset, p.bytes, p.arena_offset);
      ex_.forget_acquisition(p);
    }
  }

  // An unmap does not wait for the GPU's streams: the compute, and the copies in flight that touch the same granules,
  // must be over first.
  void wait_to_unmap() {
    if (!entry_.write_back.empty()) {
      ex_.commit_pending_wb(slot_);
      ex_.commit_all_pull_clears();
      return;
    }
    CK(cudaEventSynchronize(ex_.compute_done_step_[step_]));
    for (size_t slot = 0; slot < ex_.pull_pending_.size(); ++slot) {
      const std::vector<StepPiece>& pulled = ex_.pending_pull_clears_[slot];
      if (std::any_of(pulled.begin(), pulled.end(), [&](const StepPiece& p) { return unmaps_under(p); }))
        ex_.commit_pending_pull_clears(slot);
    }
  }
  bool unmaps_under(const StepPiece& pulled) const {
    if (!is_unmapped(pulled)) return false;
    const size_t granule = table_.granule();
    const auto first = [&](const StepPiece& p) { return p.offset / granule; };
    const auto end = [&](const StepPiece& p) { return (p.offset + p.bytes + granule - 1) / granule; };
    return std::any_of(entry_.release.begin(), entry_.release.end(), [&](const StepPiece& r) {
      return is_unmapped(r) && r.object == pulled.object && first(r) < end(pulled) && first(pulled) < end(r);
    });
  }

  void release_host() {
    const TraceTime timed(ex_.traced(step_, &StepTraceRow::end_hrel_ms));
    // Slices of the pinned host arena stay mapped for the whole pass, and the copy stream's order keeps their earlier
    // copies ahead of their next use: only what is unmapped waits for its copies.
    std::vector<StepPiece> unmapped;
    for (const StepPiece& p : entry_.release_host) {
      const ObjectRecord& rec = table_.get(p.object);
      if (p.bytes && !(rec.is_transient_host_span() && rec.host_tier == HostTier::pinned)) unmapped.push_back(p);
    }
    if (!unmapped.empty()) {
      ex_.sync_and_commit_wb_for(unmapped);
      ex_.sync_and_commit_pulls_for(unmapped);
    }
    std::vector<int> freed;
    for (const StepPiece& p : entry_.release_host) {
      if (!p.bytes || std::find(freed.begin(), freed.end(), p.object) != freed.end()) continue;
      freed.push_back(p.object);
      table_.release_host_backing(p.object, &ex_.stats_.host_vmm);
    }
  }

  StepExecutor& ex_;
  ObjectTable& table_;
  const StepEntry& entry_;
  const size_t step_;
  const size_t slot_;  // the step's place in the event ring
  uint8_t* bounce_ = nullptr;
};

void StepExecutor::end_step(size_t step_index) {
  if (state_ != PassState::InStep)
    throw std::logic_error("paged StepExecutor::end_step: invalid state (expected InStep)");
  if (!lists_ || step_index >= lists_->steps.size() || step_index != current_step_)
    throw std::logic_error("paged StepExecutor::end_step: step index does not match active step");

  // Ensure any deferred pull_for_next is flushed before step exit (e.g. a step that had no compute launch hook).
  if (next_pull_pending_) issue_next_pull();
  try {
    const TraceTime timed(traced(step_index, &StepTraceRow::end_wall_ms));
    if (time_events_ || trace_enabled_) {
      lanes_->backend.record_on(FenceStream::kCompute, timed_comp_[step_index].end);
      timed_comp_[step_index].recorded = true;
    }
    StepEnd(*this, step_index).run();
    // Reclaim any newly completed pulls and evictions, and refill the staging ring ahead of the GPU.
    if (evict_bridge_) evict_bridge_->poll_evictions();
    pump_stage_queue(int(step_index));
  } catch (...) {
    state_ = PassState::Aborted;
    throw;
  }
  if (trace_enabled_) {
    StepTraceRow& row = trace_steps_[step_index];
    row.end_other_ms = std::max(0.0, row.end_wall_ms - row.end_host_alloc_ms - row.end_vmm_rel_ms - row.end_hrel_ms);
  }

  ++stats_.steps_executed;
  next_step_ = step_index + 1;
  state_ = PassState::BetweenSteps;
}

}  // namespace flyx::cuda::paged
