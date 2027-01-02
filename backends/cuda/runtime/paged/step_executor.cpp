// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/step_executor.h"

#include "backends/cuda/runtime/paged/span_overlap.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <stdexcept>
#include <string>

namespace flyx::cuda::paged {

namespace {

using Pass = StepTrace::Pass;
using Row = StepTrace::Row;
using Spans = StepTrace::Spans;
using Timer = StepTrace::Timer;

std::atomic<uint64_t> g_fence_plan_passes{0};
std::atomic<uint64_t> g_fence_plan_refused{0};

// One step of an abort: the others go on where it fails.
template <class F>
void attempt(F&& f) noexcept {
  try {
    f();
  } catch (...) {
  }
}

}  // namespace

FencePlanTotals fence_plan_process_totals() noexcept {
  return {g_fence_plan_passes.load(std::memory_order_relaxed), g_fence_plan_refused.load(std::memory_order_relaxed)};
}

StepExecutor::StepExecutor(ObjectTable& table, HostTransferEngine* transfer_engine, TransferLanes* lanes)
    : table_(table),
      owned_transfer_engine_(transfer_engine ? nullptr : std::make_unique<HostTransferEngine>()),
      transfer_engine_(transfer_engine ? *transfer_engine : *owned_transfer_engine_),
      lanes_(lanes),
      copies_(table, [this](size_t slot) { stage_.free_read_by(slot); }),
      stage_(table, transfer_engine_, copies_, trace_, stats_),
      held_(table, stats_.vmm) {
  if (lanes_) ensure_streams();
}

StepExecutor::~StepExecutor() {
  drain();
  attempt([&] { release_stage_ring(); });
}

void StepExecutor::ensure_streams() {
  if (copy_stream_) return;
  if (!lanes_) {
    owned_lanes_ = std::make_unique<TransferLanes>();
    lanes_ = owned_lanes_.get();
  }
  copy_stream_ = lanes_->backend.stream(FenceStream::kH2DCritical);
}

void StepExecutor::drain() noexcept {
  if (copy_stream_) (void)cudaStreamSynchronize(copy_stream_);
  if (compute_stream_) (void)cudaStreamSynchronize(compute_stream_);
}

void StepExecutor::preallocate_stage_ring(const StepLists& lists) {
  if (stage_.fits(lists)) return;
  if (stage_.bytes()) release_stage_ring();
  stage_.allocate(lists);
}

void StepExecutor::release_stage_ring() {
  stage_.finish();
  // No copy may still read the ring or write a bounce, and a write-back still in its bounce lands first: that may be
  // the range's only copy.  A wait that fails (a sticky device error) leaves no copy that could still run.
  if (copy_stream_ && cudaStreamSynchronize(copy_stream_) != cudaSuccess) (void)cudaGetLastError();
  copies_.land_writes();
  transfer_engine_.release_wb_bounce();
  stage_.free_ring();
}

void StepExecutor::check_range(const StepPiece& piece, const char* list) const {
  const std::string what = std::string("paged StepExecutor: ") + list;
  if (piece.object < 0) throw std::invalid_argument(what + ": negative object id");
  const ObjectRecord& rec = table_.get(piece.object);
  if (piece.offset > rec.va_bytes || piece.bytes > rec.va_bytes - piece.offset)
    throw std::out_of_range(what + ": range exceeds VA for " + rec.name);
}

void StepExecutor::check_arena(size_t offset, size_t bytes, const std::string& name) const {
  const size_t arena = table_.arena().mapped_bytes();
  if (offset <= arena && bytes <= arena - offset) return;
  throw std::out_of_range("paged StepExecutor: arena range [" + std::to_string(offset) + ", " +
                          std::to_string(offset + bytes) + ") exceeds mapped streaming arena (" +
                          std::to_string(arena) + " B) for " + name);
}

void StepExecutor::mark_start(FenceStream s, StepTrace::Span* span) const {
  if (span) lanes_->backend.record_on(s, span->start);
}

void StepExecutor::mark_end(FenceStream s, StepTrace::Span* span) const {
  if (!span) return;
  lanes_->backend.record_on(s, span->end);
  span->recorded = true;
}

void StepExecutor::plan_fences(const StepLists& lists) {
  const auto start = StepTrace::Clock::now();
  StepFencePlan plan = plan_step_fences(lists);
  const double ms = std::chrono::duration<double, std::milli>(StepTrace::Clock::now() - start).count();
  if (!plan.ok) {
    g_fence_plan_refused.fetch_add(1, std::memory_order_relaxed);
    throw std::logic_error("paged StepExecutor::start_pass: the pass's fence program is refused (" +
                           std::to_string(lists.steps.size()) + " steps): " + plan.error);
  }
  fences_ = std::move(plan.fences);
  if (fence_fault_) fence_fault_(fences_);
  if (compute_done_.size() < fences_.size()) compute_done_.resize(fences_.size());
  for (size_t i = 0; i < fences_.size(); ++i)
    if (fences_[i].record_compute && !compute_done_[i]) compute_done_[i].create();
  if (lists.steps.empty()) return;
  FencePlanStats& s = fence_plan_;
  ++s.passes;
  s.ops += plan.ops;
  s.total_ms += ms;
  s.max_ms = std::max(s.max_ms, ms);
  s.last_steps = lists.steps.size();
  s.last_ops = plan.ops;
  s.last_waits = plan.waits;
  s.last_clamped = plan.clamped;
  s.last_ms = ms;
  g_fence_plan_passes.fetch_add(1, std::memory_order_relaxed);
}

void StepExecutor::start_pass(const StepLists& lists, cudaStream_t compute_stream, bool time_events) {
  if (state_ != PassState::Idle) throw std::logic_error("paged StepExecutor::start_pass: pass already active");
  const size_t most_ahead = std::max<size_t>(1, lists.steps.size());
  if (lists.pull_ahead < 1 || size_t(lists.pull_ahead) > most_ahead) {
    throw std::invalid_argument("paged StepExecutor::start_pass: pull_ahead " + std::to_string(lists.pull_ahead) +
                                " is outside [1, " + std::to_string(most_ahead) + "] for " +
                                std::to_string(lists.steps.size()) + " steps (no step would wait for such a pull)");
  }
  if (lists.workspace_object >= 0) (void)table_.get(lists.workspace_object);
  for (const StepEntry& step : lists.steps) {
    if (release_overlaps_pull(step.release, step.pull_for_next, table_.granule(), kNoArenaOffset,
                              [](int) { return true; }))
      throw std::logic_error("paged StepExecutor: release overlaps in-flight pull_for_next");
  }
  ensure_streams();
  copies_.resize(lists.pull_ahead);
  plan_fences(lists);
  trace_.start(lists, time_events);

  lists_ = &lists;
  compute_stream_ = compute_stream;
  lanes_->backend.set_compute_stream(compute_stream);
  pass_start_stats_ = stats_;
  held_.hand_over();
  promoted_.clear();
  return_sources_.clear();
  try {
    const Timer timed(trace_.ms(&Pass::start_ms));
    if (compute_stream_) mark_start(FenceStream::kCompute, trace_.pass_span());
    if (lists.carried_prefill_bytes > 0 && compute_stream_ && evict_bridge_) {
      evict_bridge_->wait_evict_fences_for_range(compute_stream_, lists.arena_begin,
                                                 lists.arena_begin + lists.carried_prefill_bytes);
    }
    preallocate_stage_ring(lists);
    stage_.start(lists);
    stage_.fill(step_);
    if (!lists.pull_before_first.empty()) issue_step_pull(step_, lists.pull_before_first);
  } catch (...) {
    state_ = PassState::Aborted;
    abort_pass();
    throw;
  }
  state_ = PassState::BetweenSteps;
}

void StepExecutor::issue_step_pull(int step, const std::vector<StepPiece>& pieces) {
  const size_t slot = copies_.slot_of(step);
  {
    const Timer timed(trace_.ms(step, &Row::pull_clear_sync_ms));
    copies_.settle_pull(slot);
  }
  {
    const Timer timed(trace_.ms(step, &Row::pull_enqueue_ms));
    const int reader = step < 0 ? -1 : fences_[size_t(step)].pull_after_compute;
    if (reader >= 0) lanes_->backend.wait_on(FenceStream::kH2DCritical, compute_done_[size_t(reader)]);
    pull(pieces, slot);
  }
  copies_[slot].awaited = true;
  stage_.fill(step);
}

// The compute stream waits for the pull of the step's pieces: issued pull_ahead steps earlier, or before the first.
void StepExecutor::wait_for_pull() {
  mark_start(FenceStream::kCompute, trace_.wait_span(step_));
  const int ahead = pull_ahead();
  StepCopies::Slot& slot = copies_[copies_.slot_of(std::max(step_ - ahead, -1))];
  if (slot.awaited) {
    lanes_->backend.wait_on(FenceStream::kCompute, slot.pulled);
    slot.awaited = step_ + 1 < ahead && !last_step();  // the next step reads that pull as well
  }
  mark_end(FenceStream::kCompute, trace_.wait_span(step_));
}

// Binds the step's workspace and what it allocates, which its compute writes: after the evictions that still read
// those bytes.
void StepExecutor::acquire(const StepEntry& step) {
  const StepPiece workspace = lists_->workspace(step);
  const auto hold = [&](const StepPiece& p) {
    if (p.in_arena()) check_arena(p.arena_offset, p.bytes, table_.get(p.object).name);
    if (p.in_arena() && evict_bridge_)
      evict_bridge_->wait_evict_fences_for_range(compute_stream_, p.arena_offset, p.arena_offset + p.bytes);
    held_.acquire(p, step_, step_);
  };
  for (const StepPiece& p : step.allocate) check_range(p, "allocate");
  if (workspace.bytes) {
    // A pass without lists may have left it mapped at its own address.
    if (table_.get(workspace.object).mapped_bytes() > 0) {
      if (compute_stream_) CK(cudaStreamSynchronize(compute_stream_));
      table_.unmap_device(workspace.object, &stats_.vmm);
    }
    hold(workspace);
  }
  for (const StepPiece& p : step.allocate)
    if (p.bytes) hold(p);
}

void StepExecutor::begin_step(size_t step_index, bool defer_pull_for_next) {
  if (state_ != PassState::BetweenSteps)
    throw std::logic_error("paged StepExecutor::begin_step: invalid state (expected BetweenSteps)");
  if (step_index >= lists_->steps.size())
    throw std::out_of_range("paged StepExecutor::begin_step: step index out of range");
  if (step_index != size_t(step_ + 1)) {
    throw std::logic_error("paged StepExecutor::begin_step: out-of-order step " + std::to_string(step_index) +
                           " (expected " + std::to_string(step_ + 1) + ")");
  }
  step_ = int(step_index);
  const StepEntry& step = lists_->steps[step_index];
  try {
    const Timer timed(trace_.ms(step_, &Row::begin_wall_ms));
    {
      // The step takes over the slot of the one pull_ahead + 1 steps earlier.
      const Timer timed_sync(trace_.ms(step_, &Row::wb_sync_ms));
      copies_.settle_writes(copies_.slot_of(step_));
    }
    const int writer = fences_[step_index].compute_after_writeback;
    if (writer >= 0 && step_ - writer <= pull_ahead()) {
      StepCopies::Slot& slot = copies_[copies_.slot_of(writer)];
      if (!slot.writes.empty()) lanes_->backend.wait_on(FenceStream::kCompute, slot.written);
    }
    {
      const Timer timed_bind(trace_.ms(step_, &Row::ws_alloc_ms));
      acquire(step);
    }
    // What its compute may write is dirty from here on, so that end_step refuses to release what no write-back saves.
    for (const auto* written : {&step.allocate, &step.write_back})
      for (const StepPiece& p : *written)
        if (p.bytes) table_.mark_dirty_range(p.object, p.offset, p.bytes);
    wait_for_pull();
    {
      const Timer timed_stage(trace_.ms(step_, &Row::stage_issue_ms));
      stage_.fill(step_);
    }
    state_ = PassState::InStep;
    pull_deferred_ = !step.pull_for_next.empty();
    if (!defer_pull_for_next) issue_next_pull();
    mark_start(FenceStream::kCompute, trace_.span(step_, &Spans::compute));
  } catch (...) {
    state_ = PassState::Aborted;
    throw;
  }
}

void StepExecutor::issue_next_pull() {
  if (state_ != PassState::InStep || !pull_deferred_) return;
  pull_deferred_ = false;
  try {
    issue_step_pull(step_, lists_->steps[size_t(step_)].pull_for_next);
  } catch (...) {
    state_ = PassState::Aborted;
    throw;
  }
}

void StepExecutor::tail_writes(size_t offset, size_t bytes) {
  std::erase_if(return_sources_, [&](const PromotedArenaSlot& s) {
    return s.offset < offset + bytes && offset < s.offset + s.bytes;
  });
}

void StepExecutor::finish_pass(bool return_to_decode) {
  if (state_ == PassState::Idle) return;
  if (state_ == PassState::InStep)
    throw std::logic_error("paged StepExecutor::finish_pass: cannot finish inside a step (call end_step or abort_pass)");
  if (state_ == PassState::Aborted) {
    abort_pass();
    return;
  }
  {
    const Timer timed(trace_.ms(&Pass::drain_ms));
    if (compute_stream_) mark_end(FenceStream::kCompute, trace_.pass_span());
    CK(cudaStreamSynchronize(copy_stream_));
    if (compute_stream_) CK(cudaStreamSynchronize(compute_stream_));
    if (evict_bridge_) evict_bridge_->drain_evictions();
    transfer_engine_.set_async_concurrency_limit(0);
  }
  copies_.settle_writes();
  copies_.settle_pulls();
  const std::string untaken = stage_.untaken();
  stage_.finish();  // the ring and its threads stay for the next pass
  trace_.add_times(&stats_);
  last_pass_stats_ = stats_.since(pass_start_stats_);
  trace_.write(*lists_, transfer_engine_.worker_count(), stage_.bytes());

  // The lists release every range they acquire; one they forgot is released here, and the pass refused below.
  const std::vector<PassRanges::Range> unreleased = held_.ranges();
  size_t unreleased_bytes = 0;
  for (const PassRanges::Range& r : unreleased) unreleased_bytes += r.piece.bytes;
  stats_.unreleased_pass_acquisitions += unreleased.size();
  stats_.unreleased_pass_bytes += unreleased_bytes;
  held_.release_since(0);
  if (lists_->workspace_object >= 0) table_.unmap_device(lists_->workspace_object, &stats_.vmm);
  reset_pass();

  if (!untaken.empty()) throw std::logic_error("paged StepExecutor::finish_pass: " + untaken);
  if (!unreleased.empty()) {
    const PassRanges::Range& first = unreleased.front();
    throw std::logic_error("paged StepExecutor::finish_pass: the lists never released " +
                           std::to_string(unreleased.size()) + " range(s) (" + std::to_string(unreleased_bytes) +
                           " B); first: '" + table_.get(first.piece.object).name + "' [" +
                           std::to_string(first.piece.offset) + ", " +
                           std::to_string(first.piece.offset + first.piece.bytes) + ") acquired at step " +
                           std::to_string(first.step) + " for step " + std::to_string(first.for_step));
  }
  if (!return_to_decode) return_sources_.clear();
  else if (!promoted_.empty() && evict_bridge_) evict_bridge_->record_promoted_slots(promoted_);
}

void StepExecutor::reset_pass() noexcept {
  copies_.forget();
  trace_.stop();
  lists_ = nullptr;
  compute_stream_ = nullptr;
  step_ = -1;
  pull_deferred_ = false;
  state_ = PassState::Idle;
}

void StepExecutor::abort_pass() noexcept {
  return_sources_.clear();
  if (state_ == PassState::Idle) return;
  transfer_engine_.set_async_concurrency_limit(0);
  drain();
  // An object's only copy may be on its way out, its device memory already overwritten: that copy lands.
  attempt([&] { if (evict_bridge_) evict_bridge_->drain_evictions(); });
  attempt([&] { copies_.settle_pulls(); });
  // So do the write-backs, before their bounces go with the ring.
  attempt([&] { release_stage_ring(); });
  held_.release_since(0);
  attempt([&] {
    if (lists_->workspace_object >= 0) table_.unmap_device(lists_->workspace_object, nullptr);
  });
  reset_pass();
}

}  // namespace flyx::cuda::paged
