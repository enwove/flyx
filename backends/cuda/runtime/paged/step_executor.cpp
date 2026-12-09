// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/step_executor.h"

#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace flyx::cuda::paged {

StepExecutor::StepExecutor(ObjectTable& table) : table_(table) {}

StepExecutor::~StepExecutor() {
  drain();
  try {
    stop_stage_pool();
    release_stage_ring();
  } catch (...) {
  }
}

void StepExecutor::ensure_stage_pool() {
  if (!stage_ring_.empty() || !lists_) return;
  size_t slot_bytes = 0;
  for (const auto& p : lists_->stage_before_first) slot_bytes = std::max(slot_bytes, p.bytes);
  for (const auto& st : lists_->steps)
    for (const auto& p : st.stage) slot_bytes = std::max(slot_bytes, p.bytes);
  if (slot_bytes == 0) return;
  const int slots = pull_ahead_ + 1;
  stage_ring_.reserve(size_t(slots));
  for (int i = 0; i < slots; ++i) {
    uint8_t* ptr = nullptr;
    CK(cudaHostAlloc(reinterpret_cast<void**>(&ptr), slot_bytes, cudaHostAllocDefault));
    stage_ring_.push_back(ptr);
  }
  slot_pull_event_.assign(size_t(slots), -1);
  stage_next_slot_ = 0;
  if (!stage_running_) {
    stage_stop_ = false;
    stage_thread_ = std::thread([this] {
      for (;;) {
        StageJob job;
        {
          std::unique_lock<std::mutex> lock(stage_mu_);
          stage_cv_.wait(lock, [this] { return stage_stop_ || !stage_queue_.empty(); });
          if (stage_queue_.empty()) return;
          job = stage_queue_.front();
          stage_queue_.pop();
        }
        if (job.bytes > 0) std::memcpy(job.dst, job.src, job.bytes);
        {
          std::lock_guard<std::mutex> lock(stage_mu_);
          stage_done_.insert(job.seq);
        }
        stage_done_cv_.notify_all();
      }
    });
    stage_running_ = true;
  }
}

void StepExecutor::issue_stage(const std::vector<StepPiece>& pieces) {
  if (pieces.empty()) return;
  ensure_stage_pool();
  if (stage_ring_.empty()) {
    throw std::logic_error("paged StepExecutor::issue_stage: stage pieces but no staging ring (no lists?)");
  }
  for (const auto& p : pieces) {
    if (p.bytes == 0) continue;
    if (p.object < 0) throw std::invalid_argument("paged StepExecutor::issue_stage: negative object id");
    const auto& rec = table_.get(p.object);
    if (p.offset > rec.va_bytes || p.bytes > rec.va_bytes - p.offset)
      throw std::out_of_range("paged StepExecutor::issue_stage: range exceeds VA for " + rec.name);
    if (!rec.host_ptr())
      throw std::logic_error("paged StepExecutor::issue_stage: no host copy to stage for " + rec.name);
    const int slot = stage_next_slot_++ % int(stage_ring_.size());
    if (slot_pull_event_[size_t(slot)] >= 0) {
      // The previous pull from this slot must complete before the CPU overwrites it.
      CK(cudaEventSynchronize(pull_done_[size_t(slot_pull_event_[size_t(slot)])]));
      slot_pull_event_[size_t(slot)] = -1;
    }
    StageJob job;
    job.seq = stage_next_seq_++;
    job.src = rec.host_ptr() + p.offset;
    job.dst = stage_ring_[size_t(slot)];
    job.bytes = p.bytes;
    stage_pending_.push_back({p, slot, job.seq});
    {
      std::lock_guard<std::mutex> lock(stage_mu_);
      stage_queue_.push(job);
    }
    stage_cv_.notify_one();
    ++stats_.stage_ops;
    stats_.stage_bytes += p.bytes;
  }
}

void StepExecutor::wait_stage(uint64_t seq) {
  std::unique_lock<std::mutex> lock(stage_mu_);
  stage_done_cv_.wait(lock, [this, seq] { return stage_done_.count(seq) > 0; });
}

void StepExecutor::stop_stage_pool() {
  if (!stage_running_) return;
  {
    std::lock_guard<std::mutex> lock(stage_mu_);
    stage_stop_ = true;
  }
  stage_cv_.notify_all();
  if (stage_thread_.joinable()) stage_thread_.join();
  stage_running_ = false;
  stage_stop_ = false;
}

void StepExecutor::release_stage_ring() {
  for (uint8_t* ptr : stage_ring_) {
    if (ptr) (void)cudaFreeHost(ptr);
  }
  stage_ring_.clear();
  slot_pull_event_.clear();
  stage_pending_.clear();
  stage_next_slot_ = 0;
}

void StepExecutor::drain() noexcept {
  if (streams_ready_) (void)cudaStreamSynchronize(copy_stream_);
  if (compute_stream_) (void)cudaStreamSynchronize(compute_stream_);
}

void StepExecutor::ensure_streams() {
  if (streams_ready_) return;
  copy_stream_.create();
  streams_ready_ = true;
}

size_t StepExecutor::slot_for_issuer(int64_t issuer) const {
  const int64_t n = int64_t(pull_done_.size());
  if (n <= 0) return 0;
  int64_t slot = issuer % n;
  if (slot < 0) slot += n;
  return size_t(slot);
}

void StepExecutor::ensure_ring(int pull_ahead) {
  ensure_streams();
  const size_t want = size_t(pull_ahead) + 1;
  pull_ahead_ = pull_ahead;
  if (pull_done_.size() == want) return;
  pull_done_.clear();
  compute_done_.clear();
  wb_done_.clear();
  pull_done_.resize(want);
  compute_done_.resize(want);
  wb_done_.resize(want);
  for (size_t i = 0; i < want; ++i) {
    pull_done_[i].create(cudaEventDisableTiming | cudaEventBlockingSync);
    compute_done_[i].create(cudaEventDisableTiming | cudaEventBlockingSync);
    wb_done_[i].create(cudaEventDisableTiming | cudaEventBlockingSync);
  }
  pull_pending_.assign(want, 0);
  wb_pending_.assign(want, 0);
  pending_wb_.assign(want, {});
  pending_pull_clears_.assign(want, {});
}

int StepExecutor::find_pull_slot(cudaEvent_t done_event) const {
  if (!done_event) return -1;
  for (size_t i = 0; i < pull_done_.size(); ++i) {
    if (cudaEvent_t(pull_done_[i]) == done_event) return int(i);
  }
  return -1;
}

void StepExecutor::queue_pull_clears(size_t slot, const std::vector<StepPiece>& pieces) {
  if (slot >= pending_pull_clears_.size()) return;
  for (const auto& p : pieces) {
    if (p.bytes > 0) pending_pull_clears_[slot].push_back(p);
  }
}

void StepExecutor::commit_pending_pull_clears(size_t slot) {
  if (slot >= pending_pull_clears_.size() || pending_pull_clears_[slot].empty()) return;
  // The slot's event completes only after every H2D enqueued into it, so syncing it is clearing on completion.
  CK(cudaEventSynchronize(pull_done_[slot]));
  for (const auto& p : pending_pull_clears_[slot]) {
    table_.clear_dirty_range(p.object, p.offset, p.bytes);
  }
  pending_pull_clears_[slot].clear();
}

void StepExecutor::commit_all_pull_clears() {
  for (size_t slot = 0; slot < pending_pull_clears_.size(); ++slot) commit_pending_pull_clears(slot);
}

void StepExecutor::release_pass_acquisitions() noexcept {
  for (auto it = pass_acquisitions_.rbegin(); it != pass_acquisitions_.rend(); ++it) {
    try {
      table_.release_device_range(it->piece.object, it->piece.offset, it->piece.bytes, &stats_.vmm);
      ++stats_.release_ops;
    } catch (...) {
      // Best effort: one bad entry must not strand the rest of the pass's ranges.
    }
  }
  pass_acquisitions_.clear();
}

void StepExecutor::forget_acquisition(const StepPiece& piece) {
  if (piece.bytes == 0) return;
  using Interval = std::pair<size_t, size_t>;
  auto subtract_one = [](std::vector<Interval>& list, size_t begin, size_t end) {
    std::vector<Interval> next;
    next.reserve(list.size() + 1);
    for (const auto& iv : list) {
      if (iv.second <= begin || iv.first >= end) {
        next.push_back(iv);
      } else {
        if (iv.first < begin) next.push_back({iv.first, begin});
        if (iv.second > end) next.push_back({end, iv.second});
      }
    }
    list.swap(next);
  };

  // The release cancels one layer of tracked references over its range, newest contributions first (M-2): walk
  // entries backwards, carving the still-unconsumed part of the release interval out of each entry (splitting
  // entries on partial overlaps) so what remains tracked matches granule refcounts exactly.
  std::vector<Interval> remaining{{piece.offset, piece.offset + piece.bytes}};
  std::vector<PassAcquisition> reversed;
  reversed.reserve(pass_acquisitions_.size());
  for (auto it = pass_acquisitions_.rbegin(); it != pass_acquisitions_.rend(); ++it) {
    PassAcquisition entry = *it;
    if (entry.piece.object != piece.object || entry.piece.bytes == 0 || remaining.empty()) {
      reversed.push_back(entry);
      continue;
    }
    const size_t begin = entry.piece.offset;
    const size_t end = begin + entry.piece.bytes;
    std::vector<Interval> fragments{{begin, end}};
    for (const auto& iv : remaining) subtract_one(fragments, iv.first, iv.second);
    subtract_one(remaining, begin, end);
    for (const auto& frag : fragments) {
      PassAcquisition kept = entry;
      kept.piece.offset = frag.first;
      kept.piece.bytes = frag.second - frag.first;
      reversed.push_back(kept);
    }
  }
  pass_acquisitions_.assign(reversed.rbegin(), reversed.rend());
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
  for (size_t slot = 0; slot < wb_pending_.size(); ++slot) {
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

  // Phase 3: enqueue H2D copies and count only issued copies. A failure here must not strand the phase-2 acquires:
  // drain the copy stream (copies already issued are in flight into those ranges), then roll every acquire back.
  // A piece the walk staged waits for its pinned-ring copy and H2Ds from the slot; the slot frees when this pull's
  // event completes (tracked per slot, synced before reuse).
  std::vector<StagePending> consumed_stages;
  try {
    for (const auto& p : pieces) {
      if (p.bytes == 0) continue;
      const auto& rec = table_.get(p.object);
      const uint8_t* src_ptr = rec.host_ptr() + p.offset;
      for (auto it = stage_pending_.begin(); it != stage_pending_.end(); ++it) {
        if (it->piece.object == p.object && it->piece.offset == p.offset && it->piece.bytes == p.bytes) {
          wait_stage(it->seq);
          src_ptr = stage_ring_[size_t(it->slot)];
          consumed_stages.push_back(*it);
          stage_pending_.erase(it);
          break;
        }
      }
      CK(cudaMemcpyAsync(rec.device_ptr() + p.offset, src_ptr, p.bytes, cudaMemcpyHostToDevice, copy_stream_));
      stats_.h2d_bytes += p.bytes;
      ++stats_.pull_ops;
    }
    if (done_event) CK(cudaEventRecord(done_event, copy_stream_));
  } catch (...) {
    try {
      (void)cudaStreamSynchronize(copy_stream_);
    } catch (...) {
    }
    for (const auto& c : consumed_stages) {
      if (c.slot >= 0 && size_t(c.slot) < slot_pull_event_.size()) slot_pull_event_[size_t(c.slot)] = -1;
    }
    for (auto it = acquired.rbegin(); it != acquired.rend(); ++it) {
      try {
        table_.release_device_range(it->object, it->offset, it->bytes, nullptr);
      } catch (...) {
      }
    }
    throw;
  }
  for (const auto& c : consumed_stages) {
    if (c.slot >= 0 && size_t(c.slot) < slot_pull_event_.size()) {
      slot_pull_event_[size_t(c.slot)] = find_pull_slot(done_event);
    }
  }

  // The copies land after any earlier device-resident version of these ranges: once they complete, device matches
  // host and the ranges are clean. (A step's compute writes re-dirty them when they are allocate/write-back
  // pieces.) Clear dirtiness on completion, not now at enqueue (M-5): queue the clear on the pull's ring slot,
  // or drain the copy stream first when this pull has no ring slot.
  const int slot = find_pull_slot(done_event);
  if (slot >= 0) {
    queue_pull_clears(size_t(slot), acquired);
  } else {
    CK(cudaStreamSynchronize(copy_stream_));
    for (const auto& p : acquired) table_.clear_dirty_range(p.object, p.offset, p.bytes);
  }
  for (const auto& p : acquired) {
    PassAcquisition entry;
    entry.piece = p;
    entry.step = tracking_step_;
    entry.target_step = tracking_step_ < 0 ? 0 : tracking_step_ + pull_ahead_;
    pass_acquisitions_.push_back(entry);
  }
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
  for (const auto& p : acquired) {
    PassAcquisition entry;
    entry.piece = p;
    entry.step = tracking_step_;
    entry.target_step = tracking_step_;  // allocated for the issuing step itself
    pass_acquisitions_.push_back(entry);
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
  const int64_t max_ahead = std::max<int64_t>(1, int64_t(lists.steps.size()));
  if (lists.pull_ahead < 1 || int64_t(lists.pull_ahead) > max_ahead) {
    throw std::invalid_argument("paged StepExecutor::start_pass: pull_ahead " + std::to_string(lists.pull_ahead) +
                                " is outside [1, " + std::to_string(max_ahead) + "] for " +
                                std::to_string(lists.steps.size()) +
                                " steps (a deeper ring could never be waited on; each slot is one CUDA event)");
  }
  ensure_ring(lists.pull_ahead);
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
  commit_all_pull_clears();  // settle any between-pass direct pull clears before resetting slot state
  std::fill(pull_pending_.begin(), pull_pending_.end(), uint8_t(0));
  std::fill(wb_pending_.begin(), wb_pending_.end(), uint8_t(0));
  for (auto& pending : pending_wb_) pending.clear();
  for (auto& pending : pending_pull_clears_) pending.clear();
  pass_acquisitions_.clear();  // tracking starts fresh; ranges from between passes are the caller's to release
  tracking_step_ = -1;

  const size_t pf_slot = slot_for_issuer(-1);
  try {
    issue_stage(lists.stage_before_first);
    if (!lists.pull_before_first.empty()) {
      if (time_events_) CK(cudaEventRecord(timed_h2d_[0].start, copy_stream_));
      issue_pull(lists.pull_before_first, pull_done_[pf_slot]);
      if (time_events_) {
        CK(cudaEventRecord(timed_h2d_[0].end, copy_stream_));
        timed_h2d_[0].recorded = true;
      }
      pull_pending_[pf_slot] = 1;
    }
  } catch (...) {
    // pull_before_first is itself atomic; this also covers a throwing timed-event record after it succeeded.
    try {
      (void)cudaStreamSynchronize(copy_stream_);
    } catch (...) {
    }
    try {
      commit_all_pull_clears();
    } catch (...) {
    }
    stop_stage_pool();
    release_stage_ring();
    release_pass_acquisitions();
    tracking_step_ = -1;
    lists_ = nullptr;
    compute_stream_ = nullptr;
    time_events_ = false;
    std::fill(pull_pending_.begin(), pull_pending_.end(), uint8_t(0));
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
  // Ring slot owned by this step as issuer (its pull_for_next and its write-back/compute events live here).
  const size_t cur = slot_for_issuer(int64_t(step_index));
  const size_t pf_slot = slot_for_issuer(-1);
  const size_t ahead = size_t(pull_ahead_);

  try {
    tracking_step_ = int(step_index);
    // Finalize any older write-back occupying this slot before reusing it (a write-back from ring_size_ steps ago).
    if (wb_pending_[cur]) commit_pending_wb(cur);

    // 1. Delta-resize workspace for this step.
    resize_workspace_for(step.workspace_bytes);

    // 2. Map write-only / lent pieces for this step (zero H2D).
    issue_allocate(step.allocate);

    // 2b. This step's compute may write its allocate pieces and the ranges its write-back list names: mark both
    // dirty now, before compute runs, so the persistent-release guard in end_step sees real dirtiness even when
    // the write-back piece was omitted from the plan.
    for (const auto& p : step.allocate) {
      if (p.bytes > 0) table_.mark_dirty_range(p.object, p.offset, p.bytes);
    }
    for (const auto& p : step.write_back) {
      if (p.bytes > 0) table_.mark_dirty_range(p.object, p.offset, p.bytes);
    }

    // 3. Ensure this step's prefetched objects have arrived before compute reads them. Steps before pull_ahead
    // were served by pull_before_first (issuer -1, waited on by every such step); later steps wait on the slot of
    // the step that issued their pull, pull_ahead steps earlier.
    if (step_index < ahead) {
      if (pull_pending_[pf_slot]) {
        CK(cudaStreamWaitEvent(compute_stream_, pull_done_[pf_slot], 0));
        const size_t pf_steps = std::min(ahead, lists_->steps.size());
        if (step_index + 1 >= pf_steps) pull_pending_[pf_slot] = 0;
      }
    } else {
      const size_t issuer_slot = slot_for_issuer(int64_t(step_index) - int64_t(ahead));
      if (pull_pending_[issuer_slot]) {
        CK(cudaStreamWaitEvent(compute_stream_, pull_done_[issuer_slot], 0));
        pull_pending_[issuer_slot] = 0;
      }
    }

    // 3b. Stage this step's pageable pieces into the pinned ring (CPU thread, overlapped with compute).
    issue_stage(step.stage);

    // 4. Issue this step's pull_for_next on copy_stream_ so the H2D for step step_index+pull_ahead overlaps with
    // the compute between here and there.
    if (!step.pull_for_next.empty()) {
      // This slot's previous pull (ring_size_ steps ago) must have completed before we overwrite its event.
      commit_pending_pull_clears(cur);
      if (time_events_) CK(cudaEventRecord(timed_h2d_[step_index + 1].start, copy_stream_));
      issue_pull(step.pull_for_next, pull_done_[cur]);
      if (time_events_) {
        CK(cudaEventRecord(timed_h2d_[step_index + 1].end, copy_stream_));
        timed_h2d_[step_index + 1].recorded = true;
      }
      pull_pending_[cur] = 1;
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
  const size_t cur = slot_for_issuer(int64_t(step_index));

  try {
    if (time_events_) {
      CK(cudaEventRecord(timed_comp_[step_index].end, compute_stream_));
      timed_comp_[step_index].recorded = true;
    }

    const bool has_wb = !step.write_back.empty();
    const bool has_rel = !step.release.empty();
    const bool has_hrel = !step.release_host.empty();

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
    if (has_hrel) {
      for (const auto& p : step.release_host) {
        if (p.object < 0)
          throw std::invalid_argument("paged StepExecutor::end_step: negative release_host object id");
        const auto& rec = table_.get(p.object);
        if (p.offset > rec.va_bytes || p.bytes > rec.va_bytes - p.offset) {
          throw std::out_of_range("paged StepExecutor::end_step: release_host range exceeds VA for " + rec.name);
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
      wb_pending_[cur] = 1;
    }

    if (has_rel) {
      // cuMemUnmap does not synchronize GPU streams: wait until compute AND any in-flight copy-stream work
      // (write-back or prefetched H2Ds for the coming pull_ahead steps) have completed before unmapping.
      if (has_wb) {
        // wb_done_[cur] sits on copy_stream_ after every pull issued up to now and compute_done_[cur].
        commit_pending_wb(cur);
        commit_all_pull_clears();
      } else {
        CK(cudaEventSynchronize(compute_done_[cur]));
        // Only sync an in-flight pull slot if its pending pieces overlap any piece being released here (so a
        // non-overlapping pull_for_next for the next visit is never stalled on the CPU before unmapping this visit).
        const size_t gran = table_.granule();
        for (size_t slot = 0; slot < pull_pending_.size(); ++slot) {
          if (!pull_pending_[slot] && pending_pull_clears_[slot].empty()) continue;
          bool overlaps = false;
          for (const auto& p : pending_pull_clears_[slot]) {
            if (p.bytes == 0) continue;
            const size_t p_g0 = p.offset / gran, p_g1 = (p.offset + p.bytes + gran - 1) / gran;
            for (const auto& r : step.release) {
              if (r.bytes == 0 || r.object != p.object) continue;
              const size_t r_g0 = r.offset / gran, r_g1 = (r.offset + r.bytes + gran - 1) / gran;
              if (r_g0 < p_g1 && p_g0 < r_g1) {
                overlaps = true;
                break;
              }
            }
            if (overlaps) break;
          }
          if (overlaps) commit_pending_pull_clears(slot);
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
        forget_acquisition(p);  // this pass no longer owns the range; abort/finish must not release it again
      }
    }

    if (has_hrel) {
      // Free whole-object host backing the walk retired at this step, after any write-back into it has committed
      // (sync_and_commit_wb_for is a no-op when the release block above already committed this step's write-back).
      sync_and_commit_wb_for(step.release_host);
      std::vector<int> freed;
      for (const auto& p : step.release_host) {
        if (p.bytes == 0) continue;
        bool seen = false;
        for (int id : freed) seen = seen || id == p.object;
        if (seen) continue;
        freed.push_back(p.object);
        table_.release_host_backing(p.object, &stats_.host_vmm);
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
  for (size_t slot = 0; slot < wb_pending_.size(); ++slot) commit_pending_wb(slot);
  commit_all_pull_clears();
  stop_stage_pool();
  release_stage_ring();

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

  // Whatever this pass acquired that its steps never released is a walk bug on this success path (M-2): retire the
  // ranges so nothing leaks, but refuse loudly below after the pass state has been reset. Resident holds are
  // runtime-owned and not tracked here.
  std::vector<PassAcquisition> leftover = pass_acquisitions_;
  pass_acquisitions_.clear();
  uint64_t leftover_bytes = 0;
  for (auto it = leftover.rbegin(); it != leftover.rend(); ++it) {
    leftover_bytes += it->piece.bytes;
    try {
      table_.release_device_range(it->piece.object, it->piece.offset, it->piece.bytes, &stats_.vmm);
      ++stats_.release_ops;
    } catch (...) {
    }
  }
  if (!leftover.empty()) {
    stats_.unreleased_pass_acquisitions += leftover.size();
    stats_.unreleased_pass_bytes += leftover_bytes;
  }

  if (lists_ && lists_->workspace_object >= 0) {
    table_.unmap_device(lists_->workspace_object, &stats_.vmm);
  }

  std::fill(pull_pending_.begin(), pull_pending_.end(), uint8_t(0));
  std::fill(wb_pending_.begin(), wb_pending_.end(), uint8_t(0));
  for (auto& pending : pending_wb_) pending.clear();
  for (auto& pending : pending_pull_clears_) pending.clear();
  tracking_step_ = -1;
  timed_h2d_.clear();
  timed_d2h_.clear();
  timed_comp_.clear();
  lists_ = nullptr;
  compute_stream_ = nullptr;
  time_events_ = false;
  next_step_ = 0;
  current_step_ = 0;
  state_ = PassState::Idle;

  if (!leftover.empty()) {
    const PassAcquisition& first = leftover.front();
    const auto& rec = table_.get(first.piece.object);
    throw std::logic_error("paged StepExecutor::finish_pass: " + std::to_string(leftover.size()) +
                           " pass acquisition(s) (" + std::to_string(leftover_bytes) +
                           " B) were never released by the step lists; first: '" + rec.name + "' [" +
                           std::to_string(first.piece.offset) + ", " +
                           std::to_string(first.piece.offset + first.piece.bytes) + ") acquired at step " +
                           std::to_string(first.step) + " for step " + std::to_string(first.target_step) +
                           "; the walk must release every pulled/allocated range");
  }
}

void StepExecutor::abort_pass() noexcept {
  if (state_ == PassState::Idle) return;
  drain();
  try {
    commit_all_pull_clears();
  } catch (...) {
  }
  try {
    stop_stage_pool();
    release_stage_ring();
  } catch (...) {
  }
  // Hand back every range this pass pulled or allocated and never released, newest first, so an aborted pass
  // leaks no device references. Ranges held before the pass (e.g. PagedRuntime's resident pins) are untouched.
  // Unlike finish_pass this stays silent (M-2): an abort is already an error path.
  release_pass_acquisitions();
  tracking_step_ = -1;
  if (lists_ && lists_->workspace_object >= 0) {
    try {
      table_.unmap_device(lists_->workspace_object, nullptr);
    } catch (...) {
    }
  }
  std::fill(pull_pending_.begin(), pull_pending_.end(), uint8_t(0));
  std::fill(wb_pending_.begin(), wb_pending_.end(), uint8_t(0));
  for (auto& pending : pending_wb_) pending.clear();
  for (auto& pending : pending_pull_clears_) pending.clear();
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
