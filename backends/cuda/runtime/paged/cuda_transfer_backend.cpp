// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/cuda_transfer_backend.h"

#include <chrono>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace flyx::cuda::paged {

CudaTransferBackend::CudaTransferBackend(BackgroundHooks background) : bg_hooks_(std::move(background)) {
  CK(cudaGetDevice(&device_));
  copy_.create();
  tail_.create();
  d2h_.create();
}

CudaTransferBackend::~CudaTransferBackend() {
  // No event may be destroyed while a stream can still record or wait on it.
  for (cudaStream_t s : {cudaStream_t(copy_), cudaStream_t(tail_), cudaStream_t(d2h_)})
    if (s && cudaStreamSynchronize(s) != cudaSuccess) (void)cudaGetLastError();
}

cudaStream_t CudaTransferBackend::stream(FenceStream s) const {
  switch (s) {
    case FenceStream::kH2DCritical: return copy_;
    case FenceStream::kH2DBackground: return tail_;
    case FenceStream::kD2H: return d2h_;
    case FenceStream::kCompute: return compute_;
    default: throw std::invalid_argument(std::string("CudaTransferBackend: no GPU stream for ") + stream_name(s));
  }
}

void CudaTransferBackend::record(FenceRef token, cudaStream_t on) {
  std::unique_ptr<CudaEvent> ev;
  if (!free_events_.empty()) {
    ev = std::move(free_events_.back());
    free_events_.pop_back();
  } else {
    ev = std::make_unique<CudaEvent>();
    ev->create(cudaEventDisableTiming);
  }
  CK(cudaEventRecord(*ev, on));
  live_events_[key(token)] = std::move(ev);
}

void CudaTransferBackend::stream_wait(FenceStream waiter, FenceRef token) {
  const auto it = live_events_.find(key(token));
  if (it == live_events_.end()) {
    throw std::logic_error(std::string("CudaTransferBackend: wait for an unrecorded or retired token on ") +
                           stream_name(token.stream));
  }
  CK(cudaStreamWaitEvent(stream(waiter), *it->second, 0));
}

void CudaTransferBackend::enqueue_custom(FenceStream s, const CustomCopy& work, FenceRef token) {
  const cudaStream_t st = stream(s);
  if (work) work(static_cast<void*>(st));
  record(token, st);
}

bool CudaTransferBackend::done(FenceRef token) {
  const auto it = live_events_.find(key(token));
  if (it == live_events_.end()) return true;  // already reported done (the engine asks once more at most)
  const cudaError_t e = cudaEventQuery(*it->second);
  if (e == cudaErrorNotReady) {
    (void)cudaGetLastError();
    return false;
  }
  CK(e);
  free_events_.push_back(std::move(it->second));
  live_events_.erase(it);
  return true;
}

void CudaTransferBackend::wait_progress(FenceRef hint) {
  const auto it = live_events_.find(key(hint));
  if (it != live_events_.end()) {
    CK(cudaEventSynchronize(*it->second));
    return;
  }
  std::this_thread::sleep_for(std::chrono::microseconds(100));
}

void CudaTransferBackend::sync_stream(FenceStream s) { CK(cudaStreamSynchronize(stream(s))); }

void CudaTransferBackend::discard(FenceRef token) noexcept {
  const auto it = live_events_.find(key(token));
  if (it != live_events_.end()) {
    // An event of a failed copy may report the error again: a fresh one replaces it in the pool.
    live_events_.erase(it);
  }
  (void)cudaGetLastError();
}

void CudaTransferBackend::order_after_background(cudaStream_t waiter) {
  if (!bg_after_) bg_after_.create(cudaEventDisableTiming);
  CK(cudaEventRecord(bg_after_, tail_));
  CK(cudaStreamWaitEvent(waiter, bg_after_, 0));
}

void CudaTransferBackend::bg_order_after(FenceStream waiter) { order_after_background(stream(waiter)); }

void CudaTransferBackend::wait_token(cudaStream_t waiter, FenceRef token) {
  if (!waiter || !token.valid()) return;
  const auto it = live_events_.find(key(token));
  if (it == live_events_.end()) return;  // complete: the engine retired it
  CK(cudaStreamWaitEvent(waiter, *it->second, 0));
}

void CudaTransferBackend::order_after_stream(FenceStream lane, cudaStream_t on) {
  const cudaStream_t waiter = stream(lane);
  if (!on || on == waiter) return;
  // One event per lane: a wait takes the event's latest record when it is enqueued, so re-recording it later is safe.
  CudaEvent& ev = order_[size_t(lane)];
  if (!ev) ev.create(cudaEventDisableTiming);
  CK(cudaEventRecord(ev, on));
  CK(cudaStreamWaitEvent(waiter, ev, 0));
}

cudaEvent_t CudaTransferBackend::mark(PassMark kind, size_t step, cudaStream_t on) {
  auto& marks = marks_[size_t(kind)];
  if (marks.size() <= step) marks.resize(step + 1);
  if (!marks[step]) marks[step].create(cudaEventDisableTiming);
  CK(cudaEventRecord(marks[step], on));
  return marks[step];
}

cudaEvent_t CudaTransferBackend::mark_event(PassMark kind, size_t step) const {
  const auto& marks = marks_[size_t(kind)];
  return step < marks.size() ? cudaEvent_t(marks[step]) : nullptr;
}

// ---- The background lane's device: the tail stream ----

void CudaTransferBackend::bg_thread_start() { CK(cudaSetDevice(device_)); }

void CudaTransferBackend::bg_wait(const std::vector<void*>& events) {
  for (void* ev : events)
    if (ev) CK(cudaStreamWaitEvent(tail_, static_cast<cudaEvent_t>(ev), 0));
}

void CudaTransferBackend::bg_mark(void* event) { CK(cudaEventRecord(static_cast<cudaEvent_t>(event), tail_)); }

void CudaTransferBackend::bg_chunk_start(int slot) {
  if (!bg_start_[slot]) bg_start_[slot].create(cudaEventDefault);
  CK(cudaEventRecord(bg_start_[slot], tail_));
}

void CudaTransferBackend::bg_copy(uint8_t* dst, const uint8_t* src, size_t bytes) {
  CK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, tail_));
}

void CudaTransferBackend::bg_chunk_end(int slot) {
  if (!bg_end_[slot]) bg_end_[slot].create(cudaEventBlockingSync);
  CK(cudaEventRecord(bg_end_[slot], tail_));
}

double CudaTransferBackend::bg_chunk_finish(int slot, bool timed) {
  CK(cudaEventSynchronize(bg_end_[slot]));
  if (!timed || !bg_start_[slot]) return -1.0;
  float ms = 0;
  if (cudaEventElapsedTime(&ms, bg_start_[slot], bg_end_[slot]) != cudaSuccess) {
    (void)cudaGetLastError();
    return -1.0;
  }
  return double(ms);
}

void CudaTransferBackend::bg_copy_pageable(uint8_t* dst, const uint8_t* src, size_t bytes,
                                           const std::function<bool()>& before_chunk) {
  if (!bg_hooks_.copy_pageable) throw std::logic_error("CudaTransferBackend: a pageable restore without copy_pageable");
  bg_hooks_.copy_pageable(dst, src, bytes, tail_, before_chunk);
}

size_t CudaTransferBackend::bg_granule() { return bg_hooks_.granule ? bg_hooks_.granule() : 0; }

bool CudaTransferBackend::bg_host_busy() { return bg_hooks_.host_busy && bg_hooks_.host_busy(); }

void CudaTransferBackend::bg_sync() { CK(cudaStreamSynchronize(tail_)); }

// ---- TransferLanes: bulk copies outside a pass's step lists ----

FenceRef TransferLanes::issue(FenceStream lane, const LaneWork& work, cudaStream_t on) {
  if (lane != FenceStream::kH2DCritical && lane != FenceStream::kD2H)
    throw std::invalid_argument(std::string("TransferLanes: no bulk copies on ") + stream_name(lane));
  if (on) {
    // A graph being captured on `on` keeps its copies: they replay with it, where no lane's event could follow them.
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CK(cudaStreamIsCapturing(on, &capture));
    if (capture != cudaStreamCaptureStatusNone) {
      if (work) work(on);
      return {};
    }
  }
  std::lock_guard<std::mutex> lock(mu_);
  if (on) backend.order_after_stream(lane, on);
  const CustomCopy copy = [&work](void* st) {
    if (work) work(static_cast<cudaStream_t>(st));
  };
  const FenceRef ref = lane == FenceStream::kD2H ? engine.submit_d2h({}, copy) : engine.run_now({}, copy);
  if (on) backend.wait_token(on, ref);
  return ref;
}

void TransferLanes::sync(FenceStream lane) {
  std::lock_guard<std::mutex> lock(mu_);
  engine.sync(lane);
}

void TransferLanes::order_after_background(FenceStream lane) {
  std::lock_guard<std::mutex> lock(mu_);
  engine.order_after_background(lane);
}

}  // namespace flyx::cuda::paged
