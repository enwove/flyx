// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/transfer_engine.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace flyx::cuda::paged {

TransferEngine::TransferEngine(TransferBackend& backend, BackgroundDevice* background)
    : backend_(backend), background_(background) {}

FenceRef TransferEngine::next_token(FenceStream s) { return {s, ++next_seq_[size_t(s)]}; }

bool TransferEngine::done(FenceRef t) const {
  if (!t.valid()) return true;
  return t.seq <= completed_through_[size_t(t.stream)];
}

bool TransferEngine::anything_in_flight() const {
  for (const auto& q : in_flight_)
    if (!q.empty()) return true;
  return false;
}

void TransferEngine::retire(const InFlight& f) {
  uint32_t& through = completed_through_[size_t(f.token.stream)];
  through = std::max(through, f.token.seq);
  if (f.kind == InFlight::kBatch) run_deferred(f.token);
}

bool TransferEngine::poll() {
  bool changed = false;
  for (auto& q : in_flight_) {
    while (!q.empty() && backend_.done(q.front().token)) {
      const InFlight f = q.front();
      q.pop_front();
      retire(f);
      changed = true;
    }
  }
  return changed;
}

bool TransferEngine::pump() {
  bool any = false;
  while (poll()) any = true;
  return any;
}

void TransferEngine::await_tokens(FenceStream waiter, const std::vector<FenceRef>& after) {
  for (const FenceRef& a : after) {
    if (!a.valid() || done(a)) continue;
    if (a.seq > next_seq_[size_t(a.stream)])
      throw std::logic_error(std::string("transfer engine: a wait for a token not issued on ") + stream_name(a.stream));
    backend_.stream_wait(waiter, a);
    ++stats_.stream_waits;
  }
}

FenceRef TransferEngine::issue_custom(FenceStream s, const std::vector<FenceRef>& after, const CustomCopy& copy) {
  const auto critical = hold_critical();
  poll();  // retire what completed: copies issued one by one (a bind's uploads) keep few events live
  await_tokens(s, after);
  const FenceRef t{s, next_seq_[size_t(s)] + 1};
  backend_.enqueue_custom(s, copy, t);
  next_seq_[size_t(s)] = t.seq;
  in_flight_[size_t(s)].push_back({t, InFlight::kCustom});
  ++stats_.custom_ops;
  return t;
}

FenceRef TransferEngine::run_now(const std::vector<FenceRef>& after, const CustomCopy& copy) {
  return issue_custom(FenceStream::kH2DCritical, after, copy);
}

FenceRef TransferEngine::submit_d2h(const std::vector<FenceRef>& after, const CustomCopy& copy) {
  return issue_custom(FenceStream::kD2H, after, copy);
}

// ---- Online batches ------------------------------------------------------------------------------------------------

size_t TransferEngine::batch_lane(FenceStream s) {
  if (s == FenceStream::kH2DCritical) return 0;
  if (s == FenceStream::kD2H) return 1;
  throw std::invalid_argument(std::string("transfer engine: no online batches on ") + stream_name(s));
}

FenceStream TransferEngine::other_batch_stream(FenceStream s) {
  return batch_lane(s) == 0 ? FenceStream::kD2H : FenceStream::kH2DCritical;
}

void TransferEngine::order_batch(FenceStream lane, const std::vector<ArenaAccess>& accesses) {
  const size_t l = batch_lane(lane);
  const FenceStream other_stream = other_batch_stream(lane);
  const BatchLane& other = batches_[1 - l];
  int64_t need = 0;
  for (const ArenaAccess& a : accesses) {
    if (!a.bytes) continue;
    // A write waits for every earlier access of its bytes, a read only for the writes.
    need = std::max(need, a.write ? other.touched.before_write(a.lo, a.bytes) : other.written.before_write(a.lo, a.bytes));
  }
  if (need <= 0) return;
  BatchLane& self = batches_[l];
  const uint32_t seq = uint32_t(need);
  if (seq <= std::max(completed_through_[size_t(other_stream)], self.waited_on_other)) return;
  self.waited_on_other = seq;
  backend_.stream_wait(lane, {other_stream, seq});
  ++stats_.stream_waits;
  ++stats_.batch_waits;
}

FenceRef TransferEngine::close_batch(FenceStream lane, const std::vector<ArenaAccess>& accesses) {
  BatchLane& self = batches_[batch_lane(lane)];
  const FenceRef t = next_token(lane);
  backend_.enqueue_custom(lane, CustomCopy{}, t);
  in_flight_[size_t(lane)].push_back({t, InFlight::kBatch});
  self.last = t.seq;
  for (const ArenaAccess& a : accesses) {
    if (!a.bytes) continue;
    self.touched.read(a.lo, a.bytes, t.seq);
    if (a.write) self.written.read(a.lo, a.bytes, t.seq);
  }
  ++stats_.batches;
  return t;
}

void TransferEngine::defer(FenceRef batch, std::function<void()> work, bool on_recover) {
  if (!batch.valid()) throw std::logic_error("transfer engine: work deferred to no batch");
  BatchLane& self = batches_[batch_lane(batch.stream)];
  if (batch.seq > self.last || done(batch))
    throw std::logic_error("transfer engine: work deferred to a completed or unissued batch");
  const auto at = std::upper_bound(self.deferred.begin(), self.deferred.end(), batch.seq,
                                   [](uint32_t seq, const Deferred& d) { return seq < d.seq; });
  self.deferred.insert(at, Deferred{batch.seq, std::move(work), on_recover});
}

FenceRef TransferEngine::deferred_through(FenceStream lane, FenceRef mark) const {
  const BatchLane& self = batches_[batch_lane(lane)];
  uint32_t last = 0;
  for (const Deferred& d : self.deferred) {
    if (!mark.valid() || d.seq > mark.seq) break;
    last = d.seq;
  }
  return last ? FenceRef{lane, last} : FenceRef{};
}

FenceRef TransferEngine::last_batch(FenceStream lane) const {
  const BatchLane& self = batches_[batch_lane(lane)];
  return self.last ? FenceRef{lane, self.last} : FenceRef{};
}

// Batch `token` completed, and with it every earlier batch of its lane: their work, in issue order.
void TransferEngine::run_deferred(FenceRef token) {
  BatchLane& self = batches_[batch_lane(token.stream)];
  while (!self.deferred.empty() && self.deferred.front().seq <= token.seq) {
    Deferred d = std::move(self.deferred.front());
    self.deferred.pop_front();
    if (d.work) d.work();
  }
}

// Every batch completed: the ranges they touched order nothing any more.
void TransferEngine::forget_batches_if_idle() {
  for (const FenceStream s : {FenceStream::kH2DCritical, FenceStream::kD2H}) {
    const BatchLane& b = batches_[batch_lane(s)];
    if (b.last > completed_through_[size_t(s)] || !b.deferred.empty()) return;
  }
  for (BatchLane& b : batches_) {
    b.touched.clear();
    b.written.clear();
    b.waited_on_other = 0;
  }
}

void TransferEngine::wait(FenceRef token) {
  if (!token.valid()) return;
  if (token.seq > next_seq_[size_t(token.stream)])
    throw std::logic_error(std::string("transfer engine: a wait for a token not issued on ") + stream_name(token.stream));
  while (!done(token)) {
    if (pump()) continue;
    if (!anything_in_flight()) throw std::logic_error("transfer engine: stalled in wait: nothing is in flight");
    backend_.wait_progress(token);
  }
}

void TransferEngine::sync(FenceStream lane) {
  backend_.sync_stream(lane);
  wait(next_seq_[size_t(lane)] ? FenceRef{lane, next_seq_[size_t(lane)]} : FenceRef{});
  pump();
  forget_batches_if_idle();
}

void TransferEngine::settle() {
  sync(FenceStream::kH2DCritical);
  sync(FenceStream::kD2H);
}

void TransferEngine::recover() noexcept {
  for (size_t s = 0; s < kFenceStreamCount; ++s) {
    auto& q = in_flight_[s];
    bool ok = true;
    while (!q.empty()) {
      const InFlight f = q.front();
      q.pop_front();
      if (ok) {
        try {
          ok = backend_.done(f.token);
        } catch (...) {
          ok = false;
        }
      }
      if (!ok) {
        backend_.discard(f.token);
        continue;
      }
      if (f.kind != InFlight::kBatch) continue;
      // Verifiably complete: only the work that survives a failure runs.
      BatchLane& b = batches_[batch_lane(f.token.stream)];
      while (!b.deferred.empty() && b.deferred.front().seq <= f.token.seq) {
        Deferred d = std::move(b.deferred.front());
        b.deferred.pop_front();
        if (!d.on_recover || !d.work) continue;
        try {
          d.work();
        } catch (...) {
        }
      }
    }
    // What was issued is complete or forgotten: no later wait may name it.
    completed_through_[s] = next_seq_[s];
  }
  for (BatchLane& b : batches_) b = BatchLane{};
}

// ---- The background lane ---------------------------------------------------------------------------------------------

BackgroundLane::~BackgroundLane() {
  cancel();
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_ = true;
  }
  work_cv_.notify_all();
  if (thread_.joinable()) thread_.join();
}

void BackgroundLane::arm() noexcept {
  cancel_.store(false, std::memory_order_release);
  flush_.store(false, std::memory_order_release);
  stop_low_zone_.store(false, std::memory_order_release);
}

void BackgroundLane::ensure_thread() {
  if (running_) return;
  if (!device_) throw std::logic_error("transfer engine: the background lane has no device");
  stop_ = false;
  thread_ = std::thread([this] { run(); });
  running_ = true;
}

uint64_t BackgroundLane::submit(std::vector<RestoreJob> jobs) {
  if (jobs.empty()) return 0;
  ensure_thread();
  uint64_t last;
  {
    std::lock_guard<std::mutex> lock(mu_);
    for (RestoreJob& job : jobs) {
      job.id = ++last_id_;
      push_by_deadline(queue_, std::move(job));
    }
    last = last_id_;
  }
  work_cv_.notify_one();
  return last;
}

std::exception_ptr BackgroundLane::drain(bool stop_low_zone, std::vector<RestoreDone>* done) {
  if (!running_) return nullptr;
  if (stop_low_zone) stop_low_zone_.store(true, std::memory_order_release);
  flush_.store(true, std::memory_order_release);
  std::unique_lock<std::mutex> lock(mu_);
  if (stop_low_zone) {
    queue_.erase(std::remove_if(queue_.begin(), queue_.end(), [](const RestoreJob& j) { return j.low_zone; }),
                 queue_.end());
  }
  idle_cv_.wait(lock, [&] { return queue_.empty() && in_flight_ == 0; });
  if (done) done->insert(done->end(), done_.begin(), done_.end());
  done_.clear();
  return std::exchange(error_, nullptr);
}

std::exception_ptr BackgroundLane::wait_idle() {
  if (!running_) return nullptr;
  flush_.store(true, std::memory_order_release);
  std::unique_lock<std::mutex> lock(mu_);
  idle_cv_.wait(lock, [&] { return queue_.empty() && in_flight_ == 0; });
  return std::exchange(error_, nullptr);
}

std::exception_ptr BackgroundLane::wait_issued(uint64_t id) {
  if (!running_ || id == 0) return nullptr;
  flush_.store(true, std::memory_order_release);
  std::unique_lock<std::mutex> lock(mu_);
  idle_cv_.wait(lock, [&] {
    return running_id_ != id &&
           std::none_of(queue_.begin(), queue_.end(), [&](const RestoreJob& j) { return j.id == id; });
  });
  return std::exchange(error_, nullptr);
}

void BackgroundLane::cancel() noexcept {
  cancel_.store(true, std::memory_order_release);
  stop_low_zone_.store(true, std::memory_order_release);
  flush_.store(true, std::memory_order_release);
  if (!running_) return;
  std::unique_lock<std::mutex> lock(mu_);
  queue_.clear();
  idle_cv_.wait(lock, [&] { return queue_.empty() && in_flight_ == 0; });
  done_.clear();
  error_ = nullptr;
}

void BackgroundLane::order_after(FenceStream waiter) {
  if (!device_ || !running_) return;  // the lane never issued a copy
  device_->bg_order_after(waiter);
}

void BackgroundLane::cancel_and_sync() noexcept {
  cancel();
  if (!running_) return;
  try {
    device_->bg_sync();
  } catch (...) {
  }
}

bool BackgroundLane::stopped(const RestoreJob& job) const noexcept {
  return cancel_.load(std::memory_order_acquire) ||
         (job.low_zone && stop_low_zone_.load(std::memory_order_acquire));
}

void BackgroundLane::run() {
  bool device_ok = true;
  try {
    device_->bg_thread_start();
  } catch (...) {
    std::lock_guard<std::mutex> lock(mu_);
    error_ = std::current_exception();
    device_ok = false;  // every job fails: drain reports the error, nothing is published
  }
  for (;;) {
    RestoreJob job;
    {
      std::unique_lock<std::mutex> lock(mu_);
      work_cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
      if (stop_ && queue_.empty()) return;
      job = std::move(queue_.front());
      queue_.pop_front();
      ++in_flight_;
      running_id_ = job.id;
    }
    bool whole = false;
    std::exception_ptr error;
    try {
      if (device_ok) {
        run_job(job);
        if (job.issued) device_->bg_mark(job.issued);
        whole = job_whole_ && !cancel_.load(std::memory_order_acquire);
      }
    } catch (...) {
      error = std::current_exception();
    }
    std::lock_guard<std::mutex> lock(mu_);
    if (error && !error_) error_ = error;
    if (whole && !error && job.report) done_.push_back({job.tid, job.bytes, job.pool_offset});
    --in_flight_;
    running_id_ = 0;
    idle_cv_.notify_all();
    if (queue_.empty() && in_flight_ == 0) {
      // Idle: what is queued drains by itself; the next copy opens a new chunk (an open one would time the gap).
      armed_[0] = armed_[1] = false;
      open_ = 0;
      open_timed_ = true;
    }
  }
}

void BackgroundLane::run_job(const RestoreJob& job) {
  job_whole_ = false;
  if (stopped(job) || job.bytes == 0 || !job.dst || !job.src) return;
  // A pageable restore's host copy uses the CPU a pass's staging needs: it waits while staging is busy (unless the
  // lane is flushed), and between its chunks.  Pinned DMA takes no CPU and goes beside staging.
  auto may_go = [&]() -> bool {
    if (!job.pinned) {
      while (!flush_.load(std::memory_order_acquire) && !stopped(job) && device_->bg_host_busy())
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    return !stopped(job);
  };
  if (!may_go()) return;
  if (!job.after.empty()) {
    device_->bg_wait(job.after);
    if (open_ > 0) open_timed_ = false;  // the wait would be timed as the open chunk's copies
  }
  if (job.pinned) {
    // Once begun a job runs to its end, and counts as done, unless the lane is cancelled; before its first copy a
    // low-zone stop takes it back (as the one copy it was before it was cut).
    if (stopped(job)) return;
    const RestoreChunking chunking = restore_chunking(device_->bg_granule());
    min_timed_ = chunking.granule;
    const size_t chunk = chunking.granule > 1
                             ? restore_chunk_bytes(link_.bytes_per_ms(), kRestoreLatencyBudgetMs, chunking)
                             : job.bytes;
    telemetry_.chunk_bytes.store(chunk, std::memory_order_relaxed);
    for (size_t off = 0; off < job.bytes;) {
      if (cancel_.load(std::memory_order_acquire)) return;
      if (open_ >= chunk) close_chunk();  // the chunk shrank under an open one
      const size_t n = std::min(chunk - open_, job.bytes - off);
      critical_wait();
      open_copy(job.dst + off, job.src + off, n, chunk);
      off += n;
    }
    job_whole_ = true;
    return;
  }
  // Its CPU-staged copies are not the link's rate: an open chunk they fall in is not timed.  A stop between its
  // chunks cuts it: then it is not done (its object stays unrestored); a stop after its last chunk changes nothing.
  if (open_ > 0) open_timed_ = false;
  bool cut = false;
  device_->bg_copy_pageable(job.dst, job.src, job.bytes, [&] {
    critical_wait();
    const bool go = may_go();
    cut = cut || !go;
    return go;
  });
  job_whole_ = !cut;
}

void BackgroundLane::critical_wait() {
  if (!critical_held()) return;
  telemetry_.critical_waits.fetch_add(1, std::memory_order_relaxed);  // as it starts: a reader sees the lane held
  const auto t0 = std::chrono::steady_clock::now();
  while (critical_held()) std::this_thread::yield();
  const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
  telemetry_.critical_wait_ns.fetch_add(uint64_t(ns), std::memory_order_relaxed);
  if (open_ > 0) open_timed_ = false;  // the stream idled inside the open chunk
}

void BackgroundLane::open_copy(uint8_t* dst, const uint8_t* src, size_t n, size_t chunk) {
  if (open_ == 0) device_->bg_chunk_start(slot_);
  device_->bg_copy(dst, src, n);
  open_ += n;
  telemetry_.bytes.fetch_add(n, std::memory_order_relaxed);
  if (open_ >= chunk) close_chunk();
}

// Closes the open chunk, then waits for the older chunk in flight (at most two queued).
void BackgroundLane::close_chunk() {
  device_->bg_chunk_end(slot_);
  armed_[slot_] = true;
  slot_bytes_[slot_] = open_timed_ ? open_ : 0;
  telemetry_.chunks.fetch_add(1, std::memory_order_relaxed);
  open_ = 0;
  open_timed_ = true;
  slot_ ^= 1;
  finish_chunk(slot_);
}

void BackgroundLane::finish_chunk(int slot) {
  if (!armed_[slot]) return;
  const auto t0 = std::chrono::steady_clock::now();
  const bool timed = slot_bytes_[slot] > 0 && slot_bytes_[slot] >= min_timed_;
  const double ms = device_->bg_chunk_finish(slot, timed);
  const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
  telemetry_.pace_waits.fetch_add(1, std::memory_order_relaxed);
  telemetry_.pace_wait_ns.fetch_add(uint64_t(ns), std::memory_order_relaxed);
  if (timed) {
    link_.add(slot_bytes_[slot], ms);
    telemetry_.link_bytes_per_ms.store(uint64_t(link_.bytes_per_ms()), std::memory_order_relaxed);
  }
  armed_[slot] = false;
}

}  // namespace flyx::cuda::paged
