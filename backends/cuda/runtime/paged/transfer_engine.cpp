// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/transfer_engine.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace flyx::cuda::paged {

TransferEngine::TransferEngine(TransferBackend& backend, ArbiterConfig config, BackgroundDevice* background)
    : backend_(backend), config_(config), background_(background) {}

bool TransferEngine::compile_pass(const PassDescription& pass) {
  FenceCompileResult compiled = compile_fence_program(pass);
  if (!compiled.ok) {
    error_ = compiled.error;
    return false;
  }
  return reset_program(std::move(compiled.program));
}

bool TransferEngine::load_program(FenceProgram program) { return reset_program(std::move(program)); }

bool TransferEngine::program_in_flight() const {
  auto bound = [](const InFlight& f) { return f.kind != InFlight::kCustom && f.kind != InFlight::kBatch; };
  for (const InFlight& f : host_in_flight_)
    if (bound(f)) return true;
  for (const auto& q : gpu_in_flight_)
    for (const InFlight& f : q)
      if (bound(f)) return true;
  return false;
}

bool TransferEngine::reset_program(FenceProgram program) {
  poll();
  // Work outside the program (run_now, submit_d2h, bounces, online batches) names no op: it outlives the program.
  if (program_in_flight()) {
    error_ = "transfer engine: the previous pass still has transfers in flight (finish_pass first)";
    return false;
  }
  const FenceVerifyResult verified = verify_fence_program(program);
  if (!verified.ok) {
    error_ = verified.error;
    return false;
  }
  program_ = std::move(program);
  arbiter_.reset(&program_, config_);
  // The critical custom copies still in flight keep the new program's background chunks back, as they did the old's.
  int custom_critical = 0;
  for (const InFlight& f : gpu_in_flight_[size_t(FenceStream::kH2DCritical)])
    if (f.kind == InFlight::kCustom) ++custom_critical;
  arbiter_.custom_critical(custom_critical);
  tokens_.assign(program_.ops.size(), FenceRef{});
  compute_waited_.assign(size_t(program_.num_steps), 0);
  error_.clear();
  return true;
}

FenceRef TransferEngine::next_token(FenceStream s) { return {s, ++next_seq_[size_t(s)]}; }

bool TransferEngine::done(FenceRef t) {
  if (!t.valid()) return true;
  return t.seq <= completed_through_[size_t(t.stream)];
}

bool TransferEngine::done(TransferToken t) {
  if (!t.valid()) return true;
  pump();
  return done(fence_ref(t));
}

bool TransferEngine::anything_in_flight() const {
  if (!host_in_flight_.empty()) return true;
  for (const auto& q : gpu_in_flight_)
    if (!q.empty()) return true;
  return false;
}

FenceRef TransferEngine::hint() const {
  if (!host_in_flight_.empty()) return host_in_flight_.front().token;
  for (FenceStream s : {FenceStream::kH2DCritical, FenceStream::kD2H, FenceStream::kCompute,
                        FenceStream::kH2DBackground}) {
    const auto& q = gpu_in_flight_[size_t(s)];
    if (!q.empty()) return q.front().token;
  }
  return {};
}

void TransferEngine::block(FenceRef wanted, const char* where) {
  if (!anything_in_flight()) {
    throw std::logic_error(std::string("transfer engine: stalled in ") + where +
                           ": nothing is in flight and nothing may be issued (window " +
                           std::to_string(arbiter_.window()) + ")");
  }
  ++stats_.blocked_waits;
  backend_.wait_progress(wanted.valid() ? wanted : hint());
}

void TransferEngine::retire(const InFlight& f) {
  uint32_t& through = completed_through_[size_t(f.token.stream)];
  through = std::max(through, f.token.seq);
  switch (f.kind) {
    case InFlight::kOp:
    case InFlight::kCompute: arbiter_.complete(f.op); break;
    case InFlight::kChunk: arbiter_.chunk_complete(f.op, false); break;
    case InFlight::kLastChunk: arbiter_.chunk_complete(f.op, true); break;
    case InFlight::kHostPhase: arbiter_.host_phase_complete(f.op); break;
    case InFlight::kCustom:
      if (f.token.stream == FenceStream::kH2DCritical) arbiter_.custom_critical(-1);
      break;
    case InFlight::kBatch: run_deferred(f.token); break;
  }
}

bool TransferEngine::poll() {
  bool changed = false;
  for (auto& q : gpu_in_flight_) {
    while (!q.empty() && backend_.done(q.front().token)) {
      const InFlight f = q.front();
      q.pop_front();
      retire(f);
      changed = true;
    }
  }
  for (size_t i = 0; i < host_in_flight_.size();) {
    if (backend_.done(host_in_flight_[i].token)) {
      const InFlight f = host_in_flight_[i];
      host_in_flight_.erase(host_in_flight_.begin() + std::ptrdiff_t(i));
      retire(f);
      changed = true;
    } else {
      ++i;
    }
  }
  return changed;
}

bool TransferEngine::pump() {
  if (program_.ops.empty() && !anything_in_flight()) return false;
  bool any = false;
  for (;;) {
    bool changed = poll();
    while (const ArbiterAction a = arbiter_.next()) {
      perform(a);
      changed = true;
    }
    if (!changed) break;
    any = true;
  }
  return any;
}

// GPU waits for `op` on `waiter`: one per stream it depends on, skipped when that op already completed.  The arbiter
// issued `op` only once every GPU op it waits for was issued and every host op completed.
void TransferEngine::make_waits(FenceStream waiter, uint32_t op) {
  for (const FenceRef& w : program_.ops[op].waits) {
    const uint32_t target = program_.index(w);
    if (stream_on_host(w.stream) || arbiter_.completed(target)) {
      ++stats_.skipped_waits;
      continue;
    }
    const FenceRef token = tokens_[target];
    if (!token.valid()) {
      throw std::logic_error("transfer engine: " + describe_op(program_, op) + " would wait for " +
                             describe_op(program_, target) + ", which was not issued");
    }
    if (done(token)) {
      ++stats_.skipped_waits;
      continue;
    }
    backend_.stream_wait(waiter, token);
    ++stats_.stream_waits;
  }
}

void TransferEngine::perform(const ArbiterAction& a) {
  const FenceOp& op = program_.ops[a.op];
  switch (a.kind) {
    case ArbiterActionKind::kIssue: {
      make_waits(op.stream, a.op);
      const FenceRef t = next_token(op.stream);
      tokens_[a.op] = t;
      backend_.enqueue_copy(op, 0, op.bytes, t);
      gpu_in_flight_[size_t(op.stream)].push_back({t, a.op, InFlight::kOp});
      break;
    }
    case ArbiterActionKind::kIssueChunk: {
      if (a.first_chunk) make_waits(op.stream, a.op);
      const FenceRef t = next_token(op.stream);
      if (a.last_chunk) tokens_[a.op] = t;
      backend_.enqueue_copy(op, a.chunk_lo, a.chunk_bytes, t);
      gpu_in_flight_[size_t(op.stream)].push_back({t, a.op, a.last_chunk ? InFlight::kLastChunk : InFlight::kChunk});
      break;
    }
    case ArbiterActionKind::kStartHost: {
      const FenceRef t = next_token(op.stream);
      tokens_[a.op] = t;
      host_in_flight_.push_back({t, a.op, InFlight::kOp});
      backend_.start_host(op, false, t);
      break;
    }
    case ArbiterActionKind::kStartHostPhase: {
      const FenceRef t = next_token(FenceStream::kExternal);
      host_in_flight_.push_back({t, a.op, InFlight::kHostPhase});
      backend_.start_host(op, true, t);
      break;
    }
    case ArbiterActionKind::kNone: break;
  }
}

void TransferEngine::on_step_begin(int step) {
  if (step < 0 || step >= program_.num_steps) throw std::out_of_range("transfer engine: on_step_begin step");
  arbiter_.open_window(2 * step);
  pump();
}

void TransferEngine::wait_critical_for_compute(int step) {
  if (step < 0 || step >= program_.num_steps) throw std::out_of_range("transfer engine: wait_critical step");
  if (compute_waited_[size_t(step)]) return;
  arbiter_.open_window(2 * step);
  for (;;) {
    pump();
    if (arbiter_.compute_ready(step)) break;
    block({}, "wait_critical_for_compute");
  }
  make_waits(FenceStream::kCompute, program_.compute_op[size_t(step)]);
  compute_waited_[size_t(step)] = 1;
}

void TransferEngine::on_step_end(int step) {
  if (step < 0 || step >= program_.num_steps) throw std::out_of_range("transfer engine: on_step_end step");
  if (!compute_waited_[size_t(step)]) wait_critical_for_compute(step);
  const uint32_t op = program_.compute_op[size_t(step)];
  const FenceRef t = next_token(FenceStream::kCompute);
  tokens_[op] = t;
  backend_.record_compute(t);
  arbiter_.compute_issued(step);
  gpu_in_flight_[size_t(FenceStream::kCompute)].push_back({t, op, InFlight::kCompute});
  arbiter_.open_window(2 * step + 1);
  pump();
}

void TransferEngine::finish_pass() {
  arbiter_.open_window(std::numeric_limits<int>::max());
  for (;;) {
    pump();
    if ((program_.ops.empty() || arbiter_.all_complete()) && !anything_in_flight()) break;
    block({}, "finish_pass");
  }
}

void TransferEngine::register_external_offer(int offer) {
  arbiter_.register_external_offer(offer);
  pump();
}

void TransferEngine::await_tokens(FenceStream waiter, const std::vector<FenceRef>& after) {
  for (const FenceRef& a : after) {
    if (!a.valid() || done(a)) continue;
    if (a.seq > next_seq_[size_t(a.stream)])
      throw std::logic_error(std::string("transfer engine: a wait for a token not issued on ") + stream_name(a.stream));
    if (stream_on_host(a.stream)) {
      while (!done(a)) {
        if (!pump()) block(a, "a custom op's host dependency");
      }
      continue;
    }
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
  if (s == FenceStream::kH2DCritical) arbiter_.custom_critical(+1);
  gpu_in_flight_[size_t(s)].push_back({t, ~uint32_t(0), InFlight::kCustom});
  ++stats_.custom_ops;
  return t;
}

TransferToken TransferEngine::run_now(const std::vector<FenceRef>& after, const CustomCopy& copy) {
  return {TransferLane::kH2DCritical, issue_custom(FenceStream::kH2DCritical, after, copy).seq};
}

TransferToken TransferEngine::submit_d2h(const std::vector<FenceRef>& after, const CustomCopy& copy) {
  return {TransferLane::kD2H, issue_custom(FenceStream::kD2H, after, copy).seq};
}

TransferToken TransferEngine::submit_bounced_d2d(const std::vector<FenceRef>& after, const CustomCopy& d2h,
                                                 const CustomCopy& h2d) {
  const auto critical = hold_critical();
  await_tokens(FenceStream::kD2H, after);
  const FenceRef out = next_token(FenceStream::kD2H);
  backend_.enqueue_custom(FenceStream::kD2H, d2h, out);
  gpu_in_flight_[size_t(FenceStream::kD2H)].push_back({out, ~uint32_t(0), InFlight::kCustom});
  const FenceRef in = next_token(FenceStream::kH2DCritical);
  backend_.stream_wait(FenceStream::kH2DCritical, out);
  ++stats_.stream_waits;
  backend_.enqueue_custom(FenceStream::kH2DCritical, h2d, in);
  arbiter_.custom_critical(+1);
  gpu_in_flight_[size_t(FenceStream::kH2DCritical)].push_back({in, ~uint32_t(0), InFlight::kCustom});
  stats_.custom_ops += 2;
  return {TransferLane::kH2DCritical, in.seq};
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
  gpu_in_flight_[size_t(lane)].push_back({t, ~uint32_t(0), InFlight::kBatch});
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
    if (!pump()) block(token, "wait");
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

size_t TransferEngine::deferred_count() const { return batches_[0].deferred.size() + batches_[1].deferred.size(); }

void TransferEngine::recover() noexcept {
  for (size_t s = 0; s < kFenceStreamCount; ++s) {
    auto& q = gpu_in_flight_[s];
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
      if (f.kind == InFlight::kCustom && f.token.stream == FenceStream::kH2DCritical) arbiter_.custom_critical(-1);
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

void BackgroundLane::submit(std::vector<RestoreJob> jobs) {
  if (jobs.empty()) return;
  ensure_thread();
  {
    std::lock_guard<std::mutex> lock(mu_);
    for (RestoreJob& job : jobs) push_by_deadline(queue_, std::move(job));
  }
  work_cv_.notify_one();
}

bool BackgroundLane::idle() {
  std::lock_guard<std::mutex> lock(mu_);
  return queue_.empty() && in_flight_ == 0;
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
    }
    bool whole = false;
    std::exception_ptr error;
    try {
      if (device_ok) {
        run_job(job);
        whole = job_whole_ && !cancel_.load(std::memory_order_acquire);
      }
    } catch (...) {
      error = std::current_exception();
    }
    std::lock_guard<std::mutex> lock(mu_);
    if (error && !error_) error_ = error;
    if (whole && !error && job.report) done_.push_back({job.tid, job.bytes, job.pool_offset});
    --in_flight_;
    if (queue_.empty() && in_flight_ == 0) {
      // Idle: what is queued drains by itself; the next copy opens a new chunk (an open one would time the gap).
      armed_[0] = armed_[1] = false;
      open_ = 0;
      open_timed_ = true;
      idle_cv_.notify_all();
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
  const auto t0 = std::chrono::steady_clock::now();
  while (critical_held()) std::this_thread::yield();
  const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
  telemetry_.critical_waits.fetch_add(1, std::memory_order_relaxed);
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
