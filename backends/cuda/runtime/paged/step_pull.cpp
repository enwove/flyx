// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// One pull of a pass: a batch of pieces copied into the streaming arena, all of them or none.
#include "backends/cuda/runtime/paged/host_copy.h"
#include "backends/cuda/runtime/paged/step_executor.h"
#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <chrono>
#include <deque>
#include <stdexcept>
#include <string>

namespace flyx::cuda::paged {

namespace {

using Clock = std::chrono::steady_clock;

[[noreturn]] void refuse(const std::string& why) { throw std::logic_error("paged StepExecutor::issue_pull: " + why); }

[[noreturn]] void out_of_range(const std::string& why) {
  throw std::out_of_range("paged StepExecutor::issue_pull: " + why);
}

std::string range_text(size_t begin, size_t bytes) {
  return "[" + std::to_string(begin) + ", " + std::to_string(begin + bytes) + ")";
}

bool same_piece(const StepPiece& a, const StepPiece& b) {
  return a.object == b.object && a.slice == b.slice && a.offset == b.offset && a.bytes == b.bytes;
}

}  // namespace

class StepExecutor::Pull {
 public:
  Pull(StepExecutor& executor, const std::vector<StepPiece>& pieces, TimedSpan* span)
      : ex_(executor), table_(executor.table_), pieces_(pieces), span_(span) {}

  // Refuses a piece that has no valid source or no place in the arena, before any binding changes or copy is queued.
  void check() const;
  // Binds the pieces to their arena slots (metadata only), all of them or none.
  void bind();
  // Finds each piece's source, waiting for the staged ones, and queues the copies.
  void copy();
  // Marks the pull's end on the copy stream, after its copies.
  void record(cudaEvent_t done_event);
  // After a failure: nothing of the pull stays queued, in the ring or bound.
  void undo();
  // What the pass keeps of the pull until `done_event` completes.
  void settle(cudaEvent_t done_event);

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

  void check_source(const ObjectRecord& rec, const StepPiece& p, const HighZoneSource* zone, size_t arena) const;
  void check_slot(const ObjectRecord& rec, const StepPiece& p, const HighZoneSource* zone, size_t arena) const;
  void unbind() noexcept;

  Source source_of(const StepPiece& p);
  const uint8_t* take_staged(const StepPiece& p);
  bool stage_through(const StepPiece& p);
  void stage_next_run();
  size_t ring_space(size_t at, size_t* count, size_t* bytes);
  void empty_ring();

  void queue_copies();
  void wait_evictions();
  void start_span();
  bool one_allocation(const Source& a, const Source& b) const;
  Run run_at(size_t i) const;
  void copy_run(const Source& first, const Run& run);

  StageAlloc* ring_slot(const StagePending& staged);
  void release_ring();

  StepExecutor& ex_;
  ObjectTable& table_;
  const std::vector<StepPiece>& pieces_;
  TimedSpan* const span_;
  bool span_started_ = false;
  std::vector<StepPiece> bound_;
  std::vector<Source> sources_;       // found, and not queued yet
  std::vector<StagePending> staged_;  // the ring's pieces the pull reads
  struct {
    double wait_ms = 0.0;
    uint64_t h2d_bytes = 0, ops = 0, pieces = 0;
  } trace_;
};

void StepExecutor::issue_pull(const std::vector<StepPiece>& pieces, cudaEvent_t done_event) {
  if (lists_) throw std::logic_error("paged: direct pull during a scheduled pass");
  return_sources_.clear();  // a direct pull between passes may reuse any released arena address
  issue_pull_timed(pieces, done_event, nullptr);
}

void StepExecutor::issue_pull_timed(const std::vector<StepPiece>& pieces, cudaEvent_t done_event, TimedSpan* h2d_span) {
  // No host sync for pending D2H write-backs on copy_stream_: CUDA's FIFO stream orders prior D2H writes strictly
  // ahead of subsequent H2D reads on the same copy_stream_.
  ensure_streams();
  Pull pull(*this, pieces, h2d_span);
  pull.check();
  pull.bind();
  try {
    pull.copy();
    pull.record(done_event);
  } catch (...) {
    pull.undo();
    throw;
  }
  pull.settle(done_event);
}

void StepExecutor::Pull::check() const {
  const size_t arena = table_.stream_arena_mapped_bytes();
  for (const StepPiece& p : pieces_) {
    if (p.object < 0) throw std::invalid_argument("paged StepExecutor::issue_pull: negative object id");
    const ObjectRecord& rec = table_.get(p.object);
    if (p.offset > rec.va_bytes || p.bytes > rec.va_bytes - p.offset) out_of_range("range exceeds VA for " + rec.name);
    if (p.bytes == 0) continue;
    const HighZoneSource* const zone = rec.has_host_backing() ? nullptr : ex_.find_high_zone_source(p.object);
    check_source(rec, p, zone, arena);
    check_slot(rec, p, zone, arena);
  }
}

void StepExecutor::Pull::check_source(const ObjectRecord& rec, const StepPiece& p, const HighZoneSource* zone,
                                      size_t arena) const {
  if (zone) {
    if (p.offset > zone->bytes || p.bytes > zone->bytes - p.offset || zone->offset > arena ||
        p.offset + p.bytes > arena - zone->offset)
      out_of_range("high-zone VRAM range exceeds arena for " + rec.name);
  } else if (!ex_.host_range_valid_or_pending_wb(p.object, p.offset, p.bytes)) {
    refuse("no valid host copy for " + rec.name + " " + range_text(p.offset, p.bytes));
  }
}

// Every pull lands inside the arena mapped before the pass: no VMM call a pull, and no other place to go.
void StepExecutor::Pull::check_slot(const ObjectRecord& rec, const StepPiece& p, const HighZoneSource* zone,
                                    size_t arena) const {
  if (p.arena_offset == kNoArenaOffset) {
    throw std::invalid_argument("paged StepExecutor::issue_pull: piece for '" + rec.name +
                                "' has no streaming-arena offset (per-pull VMM mapping is deleted; streamed pulls "
                                "must carry an arena_offset from plan_stream_arena)");
  }
  if (p.arena_offset > arena || p.bytes > arena - p.arena_offset) {
    out_of_range("arena range " + range_text(p.arena_offset, p.bytes) + " exceeds mapped streaming arena (" +
                 std::to_string(arena) + " B) for " + rec.name);
  }
  if (zone && p.arena_offset < zone->offset + p.offset + p.bytes &&
      zone->offset + p.offset < p.arena_offset + p.bytes)
    refuse("high-zone source overlaps destination arena slot for " + rec.name);
}

void StepExecutor::Pull::bind() {
  bound_.reserve(pieces_.size());
  try {
    for (const StepPiece& p : pieces_) {
      if (p.bytes == 0) continue;
      table_.bind_arena_range(p.object, p.offset, p.bytes, p.arena_offset);
      bound_.push_back(p);
    }
  } catch (...) {
    unbind();
    throw;
  }
}

void StepExecutor::Pull::unbind() noexcept {
  for (auto it = bound_.rbegin(); it != bound_.rend(); ++it) {
    try {
      table_.unbind_arena_range(it->object, it->offset, it->bytes, it->arena_offset);
    } catch (...) {
    }
  }
}

void StepExecutor::Pull::copy() {
  sources_.reserve(bound_.size());
  for (const StepPiece& p : bound_) sources_.push_back(source_of(p));
  queue_copies();
}

StepExecutor::Pull::Source StepExecutor::Pull::source_of(const StepPiece& p) {
  const ObjectRecord& rec = table_.get(p.object);
  if (!rec.has_host_backing()) {
    if (const HighZoneSource* zone = ex_.find_high_zone_source(p.object))
      return {&p, table_.stream_arena_ptr() + zone->offset + p.offset, From::device};
  }
  const uint8_t* staged = take_staged(p);
  if (!staged && stage_through(p)) staged = take_staged(p);
  if (staged) return {&p, staged, From::staged};
  if (!rec.is_host_pageable()) return {&p, rec.host_ptr() + p.offset, From::pinned};
  if (rec.planned_host_tier == HostTier::pageable) {
    refuse("pageable object '" + rec.name + "' slice " + std::to_string(p.slice) + " " +
           range_text(p.offset, p.bytes) + " has no matching staged piece (refusing direct pull from pageable memory)");
  }
  return {&p, rec.host_ptr() + p.offset, From::pageable};
}

// The piece in the staging ring, once its worker has copied it there; null where it was not staged.
const uint8_t* StepExecutor::Pull::take_staged(const StepPiece& p) {
  const auto pending = ex_.stage_pending_by_obj_.find(p.object);
  if (pending == ex_.stage_pending_by_obj_.end() || pending->second == 0) return nullptr;
  std::deque<StagePending>& queue = ex_.stage_pending_;
  const auto it =
      std::find_if(queue.begin(), queue.end(), [&](const StagePending& s) { return same_piece(s.piece, p); });
  if (it == queue.end()) return nullptr;
  const auto start = ex_.trace_enabled_ ? Clock::now() : Clock::time_point{};
  ex_.wait_stage(it->seq);
  if (ex_.trace_enabled_) trace_.wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  const uint8_t* const at = ex_.transfer_engine_->pass_stage_buf() + it->ring_off;
  staged_.push_back(*it);
  queue.erase(it);
  --pending->second;
  return at;
}

// Where the lookahead stopped before `p` because the ring was full, stages the schedule up to it.  False: `p` is not in
// the rest of the schedule.
bool StepExecutor::Pull::stage_through(const StepPiece& p) {
  if (ex_.stage_schedule_objs_.count(p.object) == 0) return false;
  const auto begin = ex_.stage_schedule_.begin(), end = ex_.stage_schedule_.end();
  const auto it = std::find_if(begin + ptrdiff_t(std::min(ex_.stage_schedule_pos_, ex_.stage_schedule_.size())), end,
                               [&](const StageScheduleItem& s) { return same_piece(s.piece, p); });
  if (it == end) return false;
  const size_t index = size_t(it - begin);
  ex_.ensure_stage_pool();
  ex_.reclaim_completed_pulls();
  while (ex_.stage_schedule_pos_ <= index) stage_next_run();
  return true;
}

void StepExecutor::Pull::stage_next_run() {
  const size_t at = ex_.stage_schedule_pos_;
  size_t bytes = 0;
  size_t count = ex_.coalesce_stage_run(at, ex_.stage_schedule_.size(), &bytes);
  const size_t ring_off = ring_space(at, &count, &bytes);
  const StageScheduleItem& first = ex_.stage_schedule_[at];
  if (first.min_step >= 0) ex_.sync_and_commit_wb_for({first.piece});
  if (ex_.evict_bridge_) {
    for (size_t k = 0; k < count; ++k) {
      const int object = ex_.stage_schedule_[at + k].piece.object;
      ex_.evict_bridge_->wait_evict_for_object(object, nullptr, /*host_cpu_read=*/true);
    }
  }
  ex_.enqueue_stage_run(at, count, ring_off, bytes);
  ex_.stage_schedule_pos_ += count;
}

// Room in the ring for the schedule's run at `at`: as it is, after the pulls that completed, for fewer pieces (which
// `count` and `bytes` then say), after this pull's own copies, or after waiting for older pulls.
size_t StepExecutor::Pull::ring_space(size_t at, size_t* count, size_t* bytes) {
  size_t off = 0;
  if (ex_.try_alloc_stage_space(*bytes, ex_.stage_batch_rem_[at], &off)) return off;
  ex_.reclaim_completed_pulls();
  if (ex_.try_alloc_stage_space(*bytes, 0, &off)) return off;
  while (*count > 1) {
    *count /= 2;
    *bytes = 0;
    for (size_t i = 0; i < *count; ++i) *bytes += ex_.stage_schedule_[at + i].piece.bytes;
    if (ex_.try_alloc_stage_space(*bytes, 0, &off)) return off;
  }
  if (!staged_.empty()) {
    empty_ring();
    if (ex_.try_alloc_stage_space(*bytes, 0, &off)) return off;
  }
  return ex_.alloc_stage_space(*bytes, 0);
}

// Finishes the copies found so far, so that the ring's space they read is free again.
void StepExecutor::Pull::empty_ring() {
  queue_copies();
  CK(cudaStreamSynchronize(ex_.copy_stream_));
  release_ring();
  staged_.clear();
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
  if (!span_ || span_started_) return;
  ex_.lanes_->backend.record_on(FenceStream::kH2DCritical, span_->start);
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
  uint8_t* const to = table_.stream_arena_ptr() + first.piece->arena_offset;
  const bool device = first.from == From::device;
  if (first.from == From::pageable) {
    copy_h2d_host_aware(*ex_.transfer_engine_, to, first.at, HostTier::pageable, run.bytes, ex_.copy_stream_);
  } else {
    const cudaError_t e = cudaMemcpyAsync(
        to, first.at, run.bytes, device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice, ex_.copy_stream_);
    if (e != cudaSuccess) {
      throw std::runtime_error("paged StepExecutor::issue_pull: cudaMemcpyAsync(dst=" + std::to_string(uintptr_t(to)) +
                               ", src=" + std::to_string(uintptr_t(first.at)) + ", bytes=" +
                               std::to_string(run.bytes) + ", d2d=" + std::to_string(int(device)) + ", pieces=" +
                               std::to_string(run.pieces) + ", obj=" + table_.get(first.piece->object).name +
                               "): " + cudaGetErrorString(e));
    }
  }
  if (device) {
    ex_.stats_.d2d_bytes += run.bytes;
  } else {
    ex_.stats_.h2d_bytes += run.bytes;
    trace_.h2d_bytes += run.bytes;
  }
  ex_.stats_.pull_pieces += run.pieces;
  ++ex_.stats_.pull_ops;
  trace_.pieces += run.pieces;
  ++trace_.ops;
}

void StepExecutor::Pull::record(cudaEvent_t done_event) {
  start_span();
  if (span_) {
    ex_.lanes_->backend.record_on(FenceStream::kH2DCritical, span_->end);
    span_->recorded = true;
  }
  if (done_event) ex_.lanes_->backend.record_on(FenceStream::kH2DCritical, done_event);
  if (!ex_.trace_enabled_) return;
  const int step = ex_.tracking_step_;
  if (step >= 0 && size_t(step) >= ex_.trace_steps_.size()) return;
  StepTraceRow& row = step < 0 ? ex_.trace_before_first_ : ex_.trace_steps_[size_t(step)];
  row.stage_wait_ms += trace_.wait_ms;
  row.h2d_bytes += trace_.h2d_bytes;
  row.h2d_ops += trace_.ops;
  row.h2d_pieces += trace_.pieces;
}

StepExecutor::StageAlloc* StepExecutor::Pull::ring_slot(const StagePending& staged) {
  for (StageAlloc& slot : ex_.stage_live_)
    if (slot.seq == staged.seq && slot.off == staged.ring_off) return &slot;
  return nullptr;
}

void StepExecutor::Pull::release_ring() {
  for (const StagePending& s : staged_)
    if (StageAlloc* const slot = ring_slot(s)) slot->released = true;
  ex_.pop_released_stage_front();
}

void StepExecutor::Pull::undo() {
  (void)cudaStreamSynchronize(ex_.copy_stream_);
  release_ring();
  unbind();
}

void StepExecutor::Pull::settle(cudaEvent_t done_event) {
  // The host copies are clean, and the ring's space is free, once the copies are done: when the ring slot of
  // `done_event` completes (M-5), or here where the caller has none.
  const int slot = ex_.find_pull_slot(done_event);
  if (slot >= 0) {
    for (const StagePending& s : staged_)
      if (StageAlloc* const live = ring_slot(s)) live->pull_slot = slot;
    ex_.queue_pull_clears(size_t(slot), bound_);
  } else {
    CK(cudaStreamSynchronize(ex_.copy_stream_));
    for (const StepPiece& p : bound_) table_.clear_dirty_range(p.object, p.offset, p.bytes);
    release_ring();
  }
  const int step = ex_.tracking_step_;
  for (const StepPiece& p : bound_) {
    ex_.pass_acquisitions_.push_back({p, step, step < 0 ? 0 : step + ex_.pull_ahead_});
    if (p.promote_in_place && p.offset == 0) ex_.pass_promoted_.push_back({p.object, p.arena_offset, p.bytes});
  }
}

}  // namespace flyx::cuda::paged
