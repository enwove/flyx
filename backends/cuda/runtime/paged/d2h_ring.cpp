// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/d2h_ring.h"

#include "backends/cuda/runtime/paged/host_copy.h"
#include "backends/cuda/runtime/paged/host_transfer_engine.h"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace flyx::cuda::paged {

namespace {

// Slices in runs, each as long as `follows` says the next slice goes on from the one before: fn(the run's first, its
// last, its bytes).
template <class Slices, class Follows, class Fn>
void each_run(const Slices& slices, Follows&& follows, Fn&& fn) {
  for (size_t i = 0, end = 0; i < slices.size(); i = end) {
    size_t bytes = slices[i].bytes;
    for (end = i + 1; end < slices.size() && follows(slices[end - 1], slices[end]); ++end) bytes += slices[end].bytes;
    fn(slices[i], slices[end - 1], bytes);
  }
}

}  // namespace

void D2hRing::submit(int device, cudaStream_t stream, std::vector<Job> jobs,
                     std::function<void(std::exception_ptr)> on_error) {
  if (jobs.empty()) return;
  if (!stream) throw std::invalid_argument("D2hRing::submit: no stream for the ring");
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (!thread_.joinable()) {
      if (n_slots_ == 0) make_slots();
      stream_ = stream;
      device_ = device;
      thread_ = std::thread([this] { work(); });
    } else if (stream_ != stream) {
      throw std::logic_error("D2hRing::submit: the running ring is on another stream");
    }
    on_error_ = std::move(on_error);
    outstanding_ += jobs.size();
    std::move(jobs.begin(), jobs.end(), std::back_inserter(pending_));
  }
  wake_.notify_one();
}

void D2hRing::drain() {
  std::exception_ptr error;
  {
    std::unique_lock<std::mutex> lk(mu_);
    idle_.wait(lk, [this] { return outstanding_ == 0; });
    error = std::exchange(error_, nullptr);
  }
  if (error) std::rethrow_exception(error);
}

void D2hRing::release() noexcept {
  std::thread ending;
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
    ending = std::move(thread_);
  }
  wake_.notify_all();
  if (ending.joinable()) ending.join();
  std::lock_guard<std::mutex> lk(mu_);
  stop_ = false;
  pending_.clear();
  outstanding_ = 0;
  error_ = nullptr;
  on_error_ = nullptr;
  // The thread has ended and its stream is drained: no copy reads or writes a slot.
  if (stream_) (void)cudaStreamSynchronize(std::exchange(stream_, nullptr));
  for (Slot& slot : slots_) {
    if (slot.written) (void)cudaEventDestroy(slot.written);
    if (slot.buf) engine_.free_pinned(slot.buf, kSlotBytes, HostTransferEngine::PinUse::transient);
    slot = {};
  }
  n_slots_ = 0;
}

void D2hRing::make_slots() {
  for (Slot& slot : slots_) {
    if (!slot.written) CK(cudaEventCreateWithFlags(&slot.written, cudaEventDisableTiming | cudaEventBlockingSync));
    // Cached memory: the CPU reads it.
    slot.buf = engine_.alloc_pinned(kSlotBytes, /*write_combined=*/false, HostTransferEngine::PinUse::transient,
                                    &refused_);
    if (!slot.buf) break;
    ++n_slots_;
  }
}

void D2hRing::work() {
  bool on_device = false;
  while (take_jobs()) {
    try {
      if (!on_device) CK(cudaSetDevice(device_));
      on_device = true;
      for (; n_slots_ == 0 && !queue_.empty(); queue_.pop_front()) copy_unstaged(queue_.front());
      for (; in_flight_ < n_slots_ && !queue_.empty(); ++in_flight_) send(slots_[(first_ + in_flight_) % n_slots_]);
      if (in_flight_ == 0) continue;
      Slot& oldest = slots_[first_];
      const cudaError_t state = cudaEventQuery(oldest.written);
      if (state == cudaErrorNotReady) {  // and then jobs that came meanwhile go out first
        CK(cudaEventSynchronize(oldest.written));
        continue;
      }
      CK(state);
      land(oldest);
      first_ = (first_ + 1) % n_slots_;
      --in_flight_;
    } catch (...) {
      fail(std::current_exception());
    }
  }
}

// The jobs submitted since, waited for where the thread has nothing else to do.  False once the ring is to end.
bool D2hRing::take_jobs() {
  std::unique_lock<std::mutex> lk(mu_);
  if (queue_.empty() && in_flight_ == 0) {
    wake_.wait(lk, [this] { return stop_ || !pending_.empty(); });
    if (pending_.empty()) return false;
  }
  std::move(pending_.begin(), pending_.end(), std::back_inserter(queue_));
  pending_.clear();
  return true;
}

void D2hRing::copy_unstaged(const Job& job) {
  if (job.bytes > 0) {
    host_copy::copy_staged<cudaMemcpyDeviceToHost>(job.dst, job.src, job.bytes, stream_, nullptr, 0, {});
    engine_.record_unstaged(refused_, job.bytes);
  }
  mark_read(job);
  finish(job);
}

// The queue's next bytes into a slot; pieces that lie side by side on the device are one copy.
void D2hRing::send(Slot& slot) {
  for (size_t used = 0; used < kSlotBytes && !queue_.empty();) {
    Job& job = queue_.front();
    const size_t n = std::min(job.bytes - sent_, kSlotBytes - used);
    Slice& slice = slot.slices.emplace_back(Slice{job.src + sent_, job.dst + sent_, used, n, std::nullopt});
    used += n;
    sent_ += n;
    if (sent_ == job.bytes) {
      slice.ends = std::move(job);
      queue_.pop_front();
      sent_ = 0;
    }
  }
  each_run(
      slot.slices,
      [](const Slice& a, const Slice& b) { return !(a.ends && a.ends->read) && b.src == a.src + a.bytes; },
      [&](const Slice& first, const Slice& last, size_t bytes) {
        if (bytes > 0) CK(cudaMemcpyAsync(slot.buf + first.at, first.src, bytes, cudaMemcpyDeviceToHost, stream_));
        if (last.ends) mark_read(*last.ends);
      });
  CK(cudaEventRecord(slot.written, stream_));
}

// A slot the device has written, to the pages.  On this thread alone: the engine's workers stage copies to the device.
void D2hRing::land(Slot& slot) {
  each_run(
      slot.slices, [](const Slice& a, const Slice& b) { return b.dst == a.dst + a.bytes; },
      [&](const Slice& first, const Slice&, size_t bytes) {
        if (bytes > 0) std::memcpy(first.dst, slot.buf + first.at, bytes);
      });
  for (const Slice& slice : slot.slices)
    if (slice.ends) finish(*slice.ends);
  slot.slices.clear();
}

void D2hRing::mark_read(const Job& job) {
  if (!job.read) return;
  CK(cudaEventRecord(job.read, stream_));
  if (job.on_recorded) job.on_recorded();
}

void D2hRing::finish(const Job& job) {
  if (job.on_done) job.on_done();
  std::lock_guard<std::mutex> lk(mu_);
  if (--outstanding_ == 0) idle_.notify_all();
}

void D2hRing::fail(std::exception_ptr error) {
  (void)cudaStreamSynchronize(stream_);  // no copy writes a slot any more
  for (Slot& slot : slots_) slot.slices.clear();
  first_ = in_flight_ = 0;
  queue_.clear();
  sent_ = 0;
  std::function<void(std::exception_ptr)> on_error;
  size_t dropped = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    dropped = outstanding_;
    pending_.clear();
    on_error = on_error_;
  }
  // Told before drain() ends: who waits there takes the error for these jobs, not for those it submits next.
  if (on_error) on_error(error);
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (!error_) error_ = error;
    outstanding_ -= dropped;
  }
  idle_.notify_all();
}

}  // namespace flyx::cuda::paged
