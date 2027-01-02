// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/evictions.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace flyx::cuda::paged {

void Evictions::start(std::vector<EvictSegment> segments) {
  if (segments.empty()) return;
  if (!segments_.empty()) throw std::logic_error("paged Evictions: those of the last switch are not drained");
  try {
    begin(std::move(segments));
  } catch (...) {
    (void)cudaStreamSynchronize(lanes_.stream(FenceStream::kD2H));
    forget();
    throw;
  }
}

void Evictions::begin(std::vector<EvictSegment> segments) {
  index_ = EvictFenceIndex(segments);
  std::vector<D2hRing::Job> jobs;
  for (EvictSegment& spec : segments) {
    segments_.push_back(std::make_unique<Segment>());
    Segment& segment = *segments_.back();
    segment.spec = std::move(spec);
    segment.left = segment.spec.items.size();
    segment.read.create();
    for (const EvictClobber& item : segment.spec.items) leaving_[item.object_id] = {&segment, item.slot_bytes};
    if (segment.spec.dst_tier == EvictTier::pinned) copy_to_pinned(segment);
    else queue_to_pageable(segment, &jobs);
  }
  if (jobs.empty()) return;
  // The ring's copies go on the same lane: in order with the pinned evictions and the phase switch's batches.
  engine_.d2h_ring().submit(table_.device_pool().device(), lanes_.stream(FenceStream::kD2H), std::move(jobs),
                            [this](std::exception_ptr error) {
                              std::lock_guard<std::mutex> lock(mu_);
                              if (!error_) error_ = error;
                              reported_.notify_all();
                            });
}

void Evictions::copy_to_pinned(Segment& segment) {
  (void)lanes_.d2h([&](cudaStream_t lane) {
    for (const EvictClobber& item : segment.spec.items)
      CK(cudaMemcpyAsync(table_.get(item.object_id).host_ptr(), table_.arena().ptr() + item.slot_offset,
                         item.slot_bytes, cudaMemcpyDeviceToHost, lane));
    CK(cudaEventRecord(segment.read, lane));
  });
}

void Evictions::queue_to_pageable(Segment& segment, std::vector<D2hRing::Job>* jobs) {
  for (const EvictClobber& item : segment.spec.items) {
    D2hRing::Job job;
    job.src = table_.arena().ptr() + item.slot_offset;
    job.dst = table_.get(item.object_id).host_ptr();
    job.bytes = item.slot_bytes;
    job.on_done = [this, object = item.object_id] {
      std::lock_guard<std::mutex> lock(mu_);
      landed_.push_back(object);
      reported_.notify_all();
    };
    jobs->push_back(std::move(job));
  }
  jobs->back().read = segment.read;
  jobs->back().on_recorded = [this, &segment] {
    std::lock_guard<std::mutex> lock(mu_);
    segment.read_recorded = true;
    reported_.notify_all();
  };
}

void Evictions::arrived(int object) {
  const auto it = leaving_.find(object);
  if (it == leaving_.end()) return;
  table_.add_host_valid_range(object, 0, it->second.bytes);
  --it->second.segment->left;
  leaving_.erase(it);
}

void Evictions::poll() {
  if (leaving_.empty()) return;
  std::vector<int> landed;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
    landed.swap(landed_);
  }
  for (int object : landed) arrived(object);
  for (const auto& segment : segments_) {
    if (segment->spec.dst_tier != EvictTier::pinned || segment->left == 0) continue;
    const cudaError_t over = cudaEventQuery(segment->read);
    if (over == cudaErrorNotReady) continue;
    CK(over);
    for (const EvictClobber& item : segment->spec.items) arrived(item.object_id);
  }
}

bool Evictions::still_leaving(int object) {
  if (!leaving(object)) return false;
  poll();
  return leaving(object);
}

// A segment's event counts only once it is recorded: a wait for it before then would not wait.
void Evictions::wait_until_recorded(Segment& segment) {
  if (segment.spec.dst_tier == EvictTier::pinned) return;
  std::unique_lock<std::mutex> lock(mu_);
  reported_.wait(lock, [&] { return segment.read_recorded || error_; });
  if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
}

std::vector<cudaEvent_t> Evictions::events_before_write(size_t lo, size_t hi) {
  std::vector<cudaEvent_t> events;
  poll();
  if (leaving_.empty()) return events;
  for (size_t s : index_.overlapping(lo, hi)) {
    if (segments_[s]->left == 0) continue;
    wait_until_recorded(*segments_[s]);
    events.push_back(segments_[s]->read);
  }
  return events;
}

void Evictions::before_write(cudaStream_t stream, size_t lo, size_t hi) {
  if (!stream) return;
  for (cudaEvent_t event : events_before_write(lo, hi)) CK(cudaStreamWaitEvent(stream, event, 0));
}

void Evictions::before_cpu_read(int object) {
  if (!still_leaving(object)) return;
  const Segment& segment = *leaving_.at(object).segment;
  if (segment.spec.dst_tier == EvictTier::pinned) CK(cudaEventSynchronize(segment.read));
  while (still_leaving(object)) {
    std::unique_lock<std::mutex> lock(mu_);
    reported_.wait(lock, [&] {
      return error_ || std::find(landed_.begin(), landed_.end(), object) != landed_.end();
    });
  }
}

std::vector<cudaEvent_t> Evictions::events_before_read(int object) {
  if (!still_leaving(object)) return {};
  const Segment& segment = *leaving_.at(object).segment;
  if (segment.spec.dst_tier == EvictTier::pinned) return {segment.read};
  before_cpu_read(object);
  return {};
}

void Evictions::before_read(cudaStream_t stream, int object) {
  if (!stream) return before_cpu_read(object);
  for (cudaEvent_t event : events_before_read(object)) CK(cudaStreamWaitEvent(stream, event, 0));
}

void Evictions::forget() noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  segments_.clear();
  leaving_.clear();
  landed_.clear();
  error_ = nullptr;
}

void Evictions::drain() {
  if (segments_.empty()) return;
  // Nothing of them is left after this, also where a copy failed: its object then has no host copy, and a pull of it
  // is refused.
  try {
    for (const auto& segment : segments_)
      if (segment->spec.dst_tier == EvictTier::pinned) CK(cudaEventSynchronize(segment->read));
    D2hRing& ring = engine_.d2h_ring();
    ring.drain();
    // A ring that got no slots copied by the driver; the next pass may find memory for them.
    if (!ring.bytes()) ring.release();
    poll();
  } catch (...) {
    forget();
    throw;
  }
  forget();
}

}  // namespace flyx::cuda::paged
