// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Copies made beside a pass, on a stream of their own: K/V in host memory to the stagings the pass's attentions read it
// through, each started while the layers before its attention run; a prompt pass's experts off the device to the
// halves of its ring, each wave while the GEMMs before it run (regions/paged_pass_gather.h).
//
// A pass's round graph is captured with these copies in it (their waits and records its edges), so what orders them is
// events recorded on the two streams and nothing on the host: the paged runtime's TransferEngine
// (runtime/paged/transfer_engine.h), which polls its copies' completions, cannot issue them.
#pragma once

#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/runtime/copy_calendar.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <functional>
#include <vector>

namespace flyx::cuda {

class StageLane {
 public:
  // An item of a pass's order, which is the order its readers (the attentions, a gathered pass's GEMMs) read them in:
  // the pair of events it takes (its own, or its staging's, which the staging's next item takes once this one is given
  // back) and what it reads and writes.
  struct Item {
    size_t events = 0;
    calendar::Use use;
  };
  // Enqueues item `item`'s copies on stream().
  using Copy = std::function<void(size_t item)>;

  StageLane() = default;
  ~StageLane();
  StageLane(const StageLane&) = delete;
  StageLane& operator=(const StageLane&) = delete;

  // The lane's stream and `events` pairs of events.  high_priority: at the device's highest priority, for a lane whose
  // copies are kernels' (kv_stage): its few blocks start as soon as a block of the pass ends, and then keep the bus
  // busy while the pass's kernels take the rest of the GPU.
  void create(size_t events, bool high_priority);
  cudaStream_t stream() const { return side_.st; }

  // Forks the lane from `pass` and starts what may start at once (calendar::Walk).
  void begin(cudaStream_t pass, const std::vector<Item>& items, bool read_order, const Copy& copy);
  // begin in two steps, for a pass that learns its items after the point its copies may start from (a gathered prompt
  // pass, regions/paged_pass_gather.h: after its plan, before its count of copies comes back): fork there, walk once
  // the items are known.  The copies follow the fork, not what `pass` ran between; end joins a lane forked and never
  // walked as well.
  void fork(cudaStream_t pass);
  void walk(cudaStream_t pass, const std::vector<Item>& items, bool read_order, const Copy& copy);
  void idle() { on_ = false; }  // a pass that stages nothing
  bool on() const { return on_; }
  bool reading() const { return on_ && walk_.reading(); }  // an item is left to read: next()
  size_t next() const { return walk_.next(); }
  // What `reader` runs from here on follows the next item's copy.
  void wait(cudaStream_t reader) const;
  // The next item read, by what `reader` ran so far: the copies that waited for it start.
  void give_back(cudaStream_t reader, const Copy& copy);
  // Joins the lane back to `pass`: the first error of doing so.
  cudaError_t end(cudaStream_t pass) noexcept;

 private:
  void add_events(size_t events);
  void start(const Copy& copy);

  SideStream side_;
  std::vector<cudaEvent_t> ready_, free_;  // a pair an index: the copy done, the item given back
  std::vector<size_t> events_;             // the pass's items' pairs
  calendar::Walk walk_;
  bool on_ = false;
};

}  // namespace flyx::cuda
