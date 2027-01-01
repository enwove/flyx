// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// One pull: a batch of pieces copied into the streaming arena, all of them or none.
#include "backends/cuda/runtime/paged/host_copy.h"
#include "backends/cuda/runtime/paged/step_executor.h"
#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <functional>
#include <stdexcept>
#include <string>

namespace flyx::cuda::paged {

namespace {

[[noreturn]] void refuse(const std::string& why) { throw std::logic_error("paged StepExecutor::pull: " + why); }

std::string range_text(size_t begin, size_t bytes) {
  return "[" + std::to_string(begin) + ", " + std::to_string(begin + bytes) + ")";
}

}  // namespace

class StepExecutor::Pull {
 public:
  Pull(StepExecutor& executor, const std::vector<StepPiece>& pieces, std::optional<size_t> slot)
      : ex_(executor), table_(executor.table_), slot_(slot), row_(executor.trace_.row(executor.step_)) {
    for (const StepPiece& p : pieces)
      if (p.bytes) pieces_.push_back(p);
  }

  void run(cudaEvent_t done_event) {
    for (const StepPiece& p : pieces_) check(p);  // before any binding changes or copy is queued
    const size_t held = ex_.held_.ranges().size();
    try {
      for (const StepPiece& p : pieces_) ex_.held_.acquire(p, ex_.step_, slot_ ? ex_.step_ + ex_.pull_ahead() : 0);
      copy();
      record(done_event);
    } catch (...) {
      // Nothing of the pull stays queued, in the ring or bound.
      (void)cudaStreamSynchronize(ex_.copy_stream_);
      ex_.stage_.free_taken();
      ex_.held_.release_since(held);
      throw;
    }
    settle();
  }

 private:
  // Where a piece is copied from.
  enum class From : uint8_t {
    pinned,    // its host copy, page-locked
    staged,    // the staging ring, where a worker copied its pageable bytes
    pageable,  // its host copy, spilled to pageable memory during the pass (pinned memory ran short)
    device,    // the pool's high zone
  };
  struct Source {
    const StepPiece* piece = nullptr;
    const uint8_t* at = nullptr;
    From from = From::pinned;
  };
  // Consecutive sources one copy takes.
  struct Run {
    size_t pieces = 1, bytes = 0;
  };

  void check(const StepPiece& p) const;
  bool host_copy_holds(const ObjectRecord& rec, const StepPiece& p) const;

  void copy();
  Source source_of(const StepPiece& p, const std::function<void()>& finish_copies);
  void queue_copies();
  void wait_evictions();
  void start_span();
  bool one_allocation(const Source& a, const Source& b) const;
  Run run_at(size_t i) const;
  void copy_run(const Source& first, const Run& run);

  void record(cudaEvent_t done_event);
  void settle();

  StepExecutor& ex_;
  ObjectTable& table_;
  const std::optional<size_t> slot_;  // the step's in the copies in flight; none: a pull between passes
  StepTrace::Row* const row_;
  std::vector<StepPiece> pieces_;
  std::vector<Source> sources_;  // found, and not queued yet
  StepTrace::Span* span_ = slot_ ? ex_.trace_.span(ex_.step_, &StepTrace::Spans::pull) : nullptr;
  bool span_started_ = false;
};

// No host sync for the write-backs still on the copy stream: its order puts them ahead of the pulls that read them.
void StepExecutor::pull(const std::vector<StepPiece>& pieces, std::optional<size_t> slot, cudaEvent_t done_event) {
  Pull(*this, pieces, slot).run(done_event);
}

void StepExecutor::issue_pull(const std::vector<StepPiece>& pieces, cudaEvent_t done_event) {
  if (lists_) throw std::logic_error("paged: direct pull during a scheduled pass");
  return_sources_.clear();  // it may reuse any released arena address
  ensure_streams();
  pull(pieces, std::nullopt, done_event);
}

void StepExecutor::Pull::check(const StepPiece& p) const {
  ex_.check_range(p, "pull");
  const ObjectRecord& rec = table_.get(p.object);
  // Every pull lands inside the arena mapped before the pass: no VMM call a pull, and no other place to go.
  if (p.arena_offset == kNoArenaOffset)
    throw std::invalid_argument("paged StepExecutor::pull: piece for '" + rec.name +
                                "' has no place in the streaming arena (plan_stream_arena gives every pull one)");
  ex_.check_arena(p.arena_offset, p.bytes, rec.name);
  const HighZoneSource* const zone = rec.has_host_backing() ? nullptr : ex_.find_high_zone_source(p.object);
  if (!zone) {
    if (!host_copy_holds(rec, p)) refuse("no valid host copy for " + rec.name + " " + range_text(p.offset, p.bytes));
    return;
  }
  if (p.offset > zone->bytes || p.bytes > zone->bytes - p.offset)
    throw std::out_of_range("paged StepExecutor::pull: range exceeds the high-zone copy of " + rec.name);
  const size_t from = zone->offset + p.offset;
  ex_.check_arena(from, p.bytes, rec.name);
  if (p.arena_offset < from + p.bytes && from < p.arena_offset + p.bytes)
    refuse("high-zone source overlaps destination arena slot for " + rec.name);
}

// Whether the host copy has the bytes, or will once what is queued ahead of this pull has run.
bool StepExecutor::Pull::host_copy_holds(const ObjectRecord& rec, const StepPiece& p) const {
  if (rec.host_range_valid(p.offset, p.bytes)) return true;
  if (!rec.host_ptr()) return false;
  if (rec.is_host_span_backed() && p.offset + p.bytes > rec.host_span.bytes) return false;
  if (ex_.evict_bridge_ && ex_.evict_bridge_->has_pending_eviction_for_object(p.object)) {
    const size_t bytes = rec.logical_bytes > 0 ? rec.logical_bytes : rec.va_bytes;
    if (p.offset <= bytes && p.bytes <= bytes - p.offset) return true;
  }
  Intervals missing{{p.offset, p.offset + p.bytes}};
  for (const auto& [begin, end] : rec.host_valid) subtract_interval(missing, begin, end);
  ex_.copies_.subtract_writes(p.object, &missing);
  return missing.empty();
}

// Finds each piece's source, waiting for the staged ones, and queues the copies.
void StepExecutor::Pull::copy() {
  // For a ring too small for the whole pull: the copies found so far run, so that the room they read is free again.
  const std::function<void()> finish_copies = [this] {
    queue_copies();
    CK(cudaStreamSynchronize(ex_.copy_stream_));
    ex_.stage_.free_taken();
  };
  sources_.reserve(pieces_.size());
  for (const StepPiece& p : pieces_) sources_.push_back(source_of(p, finish_copies));
  queue_copies();
}

StepExecutor::Pull::Source StepExecutor::Pull::source_of(const StepPiece& p,
                                                         const std::function<void()>& finish_copies) {
  const ObjectRecord& rec = table_.get(p.object);
  if (!rec.has_host_backing()) {
    if (const HighZoneSource* zone = ex_.find_high_zone_source(p.object))
      return {&p, table_.arena().ptr() + zone->offset + p.offset, From::device};
  }
  if (const uint8_t* const staged = ex_.stage_.take(p, finish_copies)) return {&p, staged, From::staged};
  if (!rec.is_host_pageable()) return {&p, rec.host_ptr() + p.offset, From::pinned};
  if (rec.planned_host_tier == HostTier::pageable) {
    refuse("pageable object '" + rec.name + "' slice " + std::to_string(p.slice) + " " +
           range_text(p.offset, p.bytes) + " has no matching staged piece (refusing direct pull from pageable memory)");
  }
  return {&p, rec.host_ptr() + p.offset, From::pageable};
}

// Queues the copies of `sources_`, neighbours as one.
void StepExecutor::Pull::queue_copies() {
  if (sources_.empty()) return;
  // A critical pull: the background lane's chunks wait until these copies are queued (restore_pacing.h).
  const auto critical = ex_.lanes_->engine.hold_critical();
  wait_evictions();
  // The span starts after the waits for staged pieces: h2d_ms is the link's time, not the host's.
  start_span();
  // From the host first, then on the device (a batch's destinations are disjoint), so that WDDM does not alternate copy
  // engines expert by expert where pinned and high-zone experts interleave.
  std::stable_partition(sources_.begin(), sources_.end(), [](const Source& s) { return s.from != From::device; });
  for (size_t i = 0; i < sources_.size();) {
    const Run run = run_at(i);
    copy_run(sources_[i], run);
    i += run.pieces;
  }
  sources_.clear();
}

// The copy stream follows the evictions that still read the arena's slots or write the host copies.
void StepExecutor::Pull::wait_evictions() {
  EvictFenceBridge* const bridge = ex_.evict_bridge_;
  if (!bridge) return;
  for (const Source& s : sources_) {
    const StepPiece& p = *s.piece;
    bridge->wait_evict_fences_for_range(ex_.copy_stream_, p.arena_offset, p.arena_offset + p.bytes);
    if (s.from == From::pinned || s.from == From::pageable)
      bridge->wait_evict_for_object(p.object, ex_.copy_stream_, /*host_cpu_read=*/false);
  }
}

void StepExecutor::Pull::start_span() {
  if (!span_started_) ex_.mark_start(FenceStream::kH2DCritical, span_);
  span_started_ = true;
}

// Whether one copy may read both (WDDM refuses one that spans two cudaHostAlloc blocks).
bool StepExecutor::Pull::one_allocation(const Source& a, const Source& b) const {
  if (a.from != From::pinned) return true;  // the ring, and the arena, are one allocation each
  const ObjectRecord& ra = table_.get(a.piece->object);
  const ObjectRecord& rb = table_.get(b.piece->object);
  // Objects in one pinned segment of the table share a reservation: a copy may span its 2 MiB handles.
  if (ra.host_tier == HostTier::pinned && rb.host_tier == HostTier::pinned && ra.host_alloc_base() != nullptr &&
      ra.host_alloc_base() == rb.host_alloc_base())
    return true;
  unsigned long long id_a = 0, id_b = 0;
  const auto& driver = vmm::driver();
  const auto buffer_id = [&](const Source& s, unsigned long long* id) {
    return driver.pointer_get_attr(id, CU_POINTER_ATTRIBUTE_BUFFER_ID, reinterpret_cast<CUdeviceptr>(s.at)) ==
           CUDA_SUCCESS;
  };
  return buffer_id(a, &id_a) && buffer_id(b, &id_b) && id_a == id_b;  // an unknown one: two copies
}

// The sources from `i` on that one copy takes: the same kind and copy group, back to back in the source and the arena.
StepExecutor::Pull::Run StepExecutor::Pull::run_at(size_t i) const {
  const Source& first = sources_[i];
  Run run{1, first.piece->bytes};
  if (first.from == From::pageable) return run;
  const bool device = first.from == From::device;
  if (first.piece->copy_group < 0 && !device) return run;
  for (size_t j = i + 1; j < sources_.size(); ++j) {
    const Source& next = sources_[j];
    if (next.from != first.from) break;
    if (!device && next.piece->copy_group != first.piece->copy_group) break;
    if (next.piece->arena_offset != first.piece->arena_offset + run.bytes || next.at != first.at + run.bytes) break;
    if (!one_allocation(sources_[j - 1], next)) break;
    run.bytes += next.piece->bytes;
    ++run.pieces;
  }
  return run;
}

void StepExecutor::Pull::copy_run(const Source& first, const Run& run) {
  uint8_t* const to = table_.arena().ptr() + first.piece->arena_offset;
  const bool device = first.from == From::device;
  if (first.from == From::pageable) {
    copy_h2d_host_aware(ex_.transfer_engine_, to, first.at, HostTier::pageable, run.bytes, ex_.copy_stream_);
  } else {
    const cudaError_t e = cudaMemcpyAsync(
        to, first.at, run.bytes, device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice, ex_.copy_stream_);
    if (e != cudaSuccess) {
      throw std::runtime_error("paged StepExecutor::pull: cudaMemcpyAsync(dst=" + std::to_string(uintptr_t(to)) +
                               ", src=" + std::to_string(uintptr_t(first.at)) + ", bytes=" +
                               std::to_string(run.bytes) + ", d2d=" + std::to_string(int(device)) + ", pieces=" +
                               std::to_string(run.pieces) + ", obj=" + table_.get(first.piece->object).name +
                               "): " + cudaGetErrorString(e));
    }
  }
  StepExecStats& stats = ex_.stats_;
  (device ? stats.d2d_bytes : stats.h2d_bytes) += run.bytes;
  stats.pull_pieces += run.pieces;
  ++stats.pull_ops;
  if (!row_) return;
  if (!device) row_->h2d_bytes += run.bytes;
  row_->h2d_pieces += run.pieces;
  ++row_->h2d_ops;
}

// Marks the pull's end on the copy stream, behind its copies.
void StepExecutor::Pull::record(cudaEvent_t done_event) {
  start_span();
  ex_.mark_end(FenceStream::kH2DCritical, span_);
  if (slot_) done_event = ex_.copies_[*slot_].pulled;
  if (done_event) ex_.lanes_->backend.record_on(FenceStream::kH2DCritical, done_event);
}

// The host copies are clean, and the ring's room is free, once the copies are over: a step's when its slot is settled.
void StepExecutor::Pull::settle() {
  for (const StepPiece& p : pieces_)
    if (p.promote_in_place && p.offset == 0) ex_.promoted_.push_back({p.object, p.arena_offset, p.bytes});
  if (slot_) {
    ex_.stage_.read_by(*slot_);
    ex_.copies_[*slot_].pulls = std::move(pieces_);
    return;
  }
  CK(cudaStreamSynchronize(ex_.copy_stream_));
  for (const StepPiece& p : pieces_) table_.clear_dirty_range(p.object, p.offset, p.bytes);
  ex_.stage_.free_taken();
}

}  // namespace flyx::cuda::paged
