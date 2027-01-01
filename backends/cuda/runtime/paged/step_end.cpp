// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The end of a step: what its compute wrote goes back to host memory, and what no later step reads is released.
#include "backends/cuda/runtime/paged/host_copy.h"
#include "backends/cuda/runtime/paged/step_executor.h"

#include <algorithm>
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
  explicit StepEnd(StepExecutor& executor)
      : ex_(executor),
        table_(executor.table_),
        entry_(executor.lists_->steps[size_t(executor.step_)]),
        slot_(executor.copies_.slot_of(executor.step_)),
        row_(executor.trace_.row(executor.step_)) {}

  void run() {
    // Nothing is copied, unbound or unmapped before every piece is known to be good.
    for (const StepPiece& p : entry_.write_back) ex_.check_range(p, "write_back");
    for (const StepPiece& p : entry_.release) ex_.check_range(p, "release");
    for (const StepPiece& p : entry_.release_host) ex_.check_range(p, "release_host");
    for (const StepPiece& p : entry_.write_back)
      if (p.bytes && !table_.device_range_resident_or_bound(p.object, p.offset, p.bytes))
        throw std::logic_error("paged StepExecutor::end_step: write_back device range is not mapped/bound for " +
                               table_.get(p.object).name);
    back_write_backs();
    if (ex_.fences_[size_t(ex_.step_)].record_compute)
      ex_.lanes_->backend.record_on(FenceStream::kCompute, compute_done());
    if (!entry_.write_back.empty()) write_back();
    release_device();
    release_host();
  }

 private:
  using Row = StepTrace::Row;
  cudaEvent_t compute_done() const { return ex_.compute_done_[size_t(ex_.step_)]; }

  // Host memory for everything written back.
  void back_write_backs() {
    const StepTrace::Timer timed(ex_.trace_.ms(ex_.step_, &Row::end_host_alloc_ms));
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
    StepTrace::Span* const span = ex_.trace_.span(ex_.step_, &StepTrace::Spans::write_back);
    ex_.lanes_->backend.wait_on(FenceStream::kH2DCritical, compute_done());
    ex_.mark_start(FenceStream::kH2DCritical, span);
    take_bounce();
    std::vector<StepCopies::WriteBack> writes;
    for (const StepPiece& p : entry_.write_back)
      if (p.bytes) copy_back(p, &writes);
    ex_.mark_end(FenceStream::kH2DCritical, span);
    if (writes.empty()) return;
    // begin_step settled the slot's write-backs before these.
    ex_.lanes_->backend.record_on(FenceStream::kH2DCritical, ex_.copies_[slot_].written);
    ex_.copies_[slot_].writes = std::move(writes);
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
      bounce_ = ex_.transfer_engine_.ensure_wb_bounce_slot(slot_, need);
    } catch (const OutOfHostMemory&) {
      (void)cudaGetLastError();
    }
  }

  void copy_back(const StepPiece& p, std::vector<StepCopies::WriteBack>* writes) {
    const ObjectRecord& rec = table_.get(p.object);
    const uint8_t* const from = table_.current_device_ptr(p.object, p.offset, p.bytes);
    uint8_t* const to = rec.host_ptr() + p.offset;
    if (rec.host_tier != HostTier::pageable) {
      CK(cudaMemcpyAsync(to, from, p.bytes, cudaMemcpyDeviceToHost, ex_.copy_stream_));
      writes->push_back({p.object, p.offset, p.bytes});
    } else if (bounce_ && bounces(p)) {
      CK(cudaMemcpyAsync(bounce_, from, p.bytes, cudaMemcpyDeviceToHost, ex_.copy_stream_));
      writes->push_back({p.object, p.offset, p.bytes, bounce_});
      bounce_ += bounce_bytes(p);
    } else {
      copy_d2h_host_aware(ex_.transfer_engine_, to, HostTier::pageable, from, p.bytes, ex_.copy_stream_);
      table_.add_host_valid_range(p.object, p.offset, p.bytes);
      table_.clear_dirty_range(p.object, p.offset, p.bytes);
    }
    ex_.stats_.d2h_bytes += p.bytes;
    if (!row_) return;
    row_->d2h_bytes += p.bytes;
    ++row_->d2h_ops;
  }

  void release_device() {
    const StepTrace::Timer timed(ex_.trace_.ms(ex_.step_, &Row::end_vmm_rel_ms));
    if (std::any_of(entry_.release.begin(), entry_.release.end(), is_unmapped)) {
      // An unmap does not wait for the GPU's streams: the compute, and the write-backs of what is unmapped, are over
      // first.  (Pulls write the arena alone.)
      CK(cudaEventSynchronize(compute_done()));
      for (const StepPiece& p : entry_.release)
        if (is_unmapped(p)) ex_.copies_.settle_writes_of(p.object);
    }
    for (const StepPiece& p : entry_.release)
      if (p.bytes && table_.get(p.object).persistent && is_lost(p))
        throw std::logic_error("paged StepExecutor: releasing dirty persistent range without write-back: " +
                               table_.get(p.object).name);
    // The pass owns a released range no longer: its end must not release it again.
    for (const StepPiece& p : entry_.release)
      if (p.bytes) release(p);
    if (const StepPiece workspace = ex_.lists_->workspace(entry_); workspace.bytes) release(workspace);
  }

  // Whether the host copy lacks some of the piece's bytes, which no copy on its way brings.
  bool is_lost(const StepPiece& p) const {
    Intervals dirty = table_.get(p.object).dirty_ranges;
    subtract_interval(dirty, 0, p.offset);
    subtract_interval(dirty, p.offset + p.bytes, ~size_t(0));
    ex_.copies_.subtract_writes(p.object, &dirty);
    ex_.copies_.subtract_pulls(p.object, &dirty);
    return !dirty.empty();
  }

  void release(const StepPiece& p) {
    const std::optional<PassRanges::Range> range = ex_.held_.release(p);
    // An object pulled whole for the last step is still intact behind it.
    if (range && ex_.last_step() && range->step < range->for_step && !range->piece.promote_in_place &&
        p.offset == 0 && p.bytes == table_.get(p.object).logical_bytes)
      ex_.return_sources_.push_back({p.object, p.arena_offset, p.bytes});
  }

  void release_host() {
    const StepTrace::Timer timed(ex_.trace_.ms(ex_.step_, &Row::end_hrel_ms));
    std::vector<int> freed;
    for (const StepPiece& p : entry_.release_host) {
      if (!p.bytes || std::find(freed.begin(), freed.end(), p.object) != freed.end()) continue;
      freed.push_back(p.object);
      // Slices of the pinned host arena stay mapped for the whole pass, and the copy stream's order keeps their earlier
      // copies ahead of their next use: only what is unmapped waits for its copies.
      const ObjectRecord& rec = table_.get(p.object);
      if (!(rec.is_transient_host_span() && rec.host_tier == HostTier::pinned)) {
        ex_.copies_.settle_writes_of(p.object);
        ex_.copies_.settle_pulls_of(p.object);
      }
      table_.release_host_backing(p.object, &ex_.stats_.host_vmm);
    }
  }

  StepExecutor& ex_;
  ObjectTable& table_;
  const StepEntry& entry_;
  const size_t slot_;  // the step's in the copies in flight
  StepTrace::Row* const row_;
  uint8_t* bounce_ = nullptr;
};

void StepExecutor::end_step(size_t step_index) {
  if (state_ != PassState::InStep)
    throw std::logic_error("paged StepExecutor::end_step: invalid state (expected InStep)");
  if (step_index != size_t(step_))
    throw std::logic_error("paged StepExecutor::end_step: step index does not match active step");

  issue_next_pull();  // a step without kernels did not
  try {
    const StepTrace::Timer timed(trace_.ms(step_, &StepTrace::Row::end_wall_ms));
    mark_end(FenceStream::kCompute, trace_.span(step_, &StepTrace::Spans::compute));
    StepEnd(*this).run();
    // Reclaim any newly completed pulls and evictions, and refill the staging ring ahead of the GPU.
    if (evict_bridge_) evict_bridge_->poll_evictions();
    stage_.fill(step_);
  } catch (...) {
    state_ = PassState::Aborted;
    throw;
  }
  ++stats_.steps_executed;
  state_ = PassState::BetweenSteps;
}

}  // namespace flyx::cuda::paged
