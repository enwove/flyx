// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/stage_lane.h"

#include "backends/cuda/backend.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace flyx::cuda {

StageLane::~StageLane() {
  for (const auto* events : {&ready_, &free_})
    for (cudaEvent_t e : *events)
      if (e) cudaEventDestroy(e);
  destroy_side(side_);
}

void StageLane::create(size_t events, bool high_priority) {
  if (high_priority) {
    int least = 0, greatest = 0;
    CK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    CK(create_stream_priority(&side_.st, cudaStreamNonBlocking, greatest));
  } else {
    CK(create_stream_flags(&side_.st, cudaStreamNonBlocking));
  }
  CK(create_event_flags(&side_.fork, cudaEventDisableTiming));
  CK(create_event_flags(&side_.join, cudaEventDisableTiming));
  add_events(events);
}

void StageLane::add_events(size_t events) {
  for (auto* pair : {&ready_, &free_}) {
    const size_t had = pair->size();
    pair->resize(std::max(had, events));
    for (size_t i = had; i < pair->size(); ++i) CK(create_event_flags(&(*pair)[i], cudaEventDisableTiming));
  }
}

void StageLane::begin(cudaStream_t pass, const std::vector<Item>& items, bool read_order, const Copy& copy) {
  fork(pass);
  walk(pass, items, read_order, copy);
}

void StageLane::fork(cudaStream_t pass) {
  walk_ = calendar::Walk();
  events_.clear();
  on_ = true;
  CK(cudaEventRecord(side_.fork, pass));
  CK(cudaStreamWaitEvent(side_.st, side_.fork, 0));
}

void StageLane::walk(cudaStream_t pass, const std::vector<Item>& items, bool read_order, const Copy& copy) {
  size_t events = 0;
  std::vector<calendar::Use> uses;
  events_.clear();
  uses.reserve(items.size());
  for (const Item& x : items) {
    events = std::max(events, x.events + 1);
    events_.push_back(x.events);
    uses.push_back(x.use);
  }
  if (events > ready_.size()) {  // more than the lane was made with: only outside a capture
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    CK(cudaStreamIsCapturing(pass, &cs));
    if (cs != cudaStreamCaptureStatusNone)
      throw std::logic_error("cuda: a captured pass's stage order past its events");
    add_events(events);
  }
  walk_ = calendar::Walk(calendar::waits(uses), read_order);
  start(copy);
}

void StageLane::start(const Copy& copy) {
  walk_.start([&](size_t item, int after) {
    if (after >= 0) CK(cudaStreamWaitEvent(side_.st, free_[events_[size_t(after)]], 0));
    copy(item);
    CK(cudaEventRecord(ready_[events_[item]], side_.st));
  });
}

void StageLane::wait(cudaStream_t reader) const {
  CK(cudaStreamWaitEvent(reader, ready_[events_.at(walk_.next())], 0));
}

void StageLane::give_back(cudaStream_t reader, const Copy& copy) {
  CK(cudaEventRecord(free_[events_.at(walk_.next())], reader));
  walk_.give_back();
  start(copy);
}

cudaError_t StageLane::end(cudaStream_t pass) noexcept {
  if (!on_) return cudaSuccess;
  on_ = false;
  const cudaError_t recorded = cudaEventRecord(side_.join, side_.st);
  return recorded != cudaSuccess ? recorded : cudaStreamWaitEvent(pass, side_.join, 0);
}

}  // namespace flyx::cuda
