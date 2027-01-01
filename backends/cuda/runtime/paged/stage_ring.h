// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The page-locked ring a pass's pageable pieces go through on their way to the GPU.  Worker threads copy them into it
// ahead of the pulls and in the pulls' order, as far as it has room; a pull waits for its pieces' copies, and their
// room is free again once the pull is over.  Which pieces, and how large the ring is, the step lists say.
// (Registering the pageable memory in place was measured and rejected: it counts against the same page-locked budget,
// and unregistering it stalls the streams.)
#pragma once

#include "backends/cuda/runtime/paged/evict_bridge.h"
#include "backends/cuda/runtime/paged/host_transfer_engine.h"
#include "backends/cuda/runtime/paged/object_table.h"
#include "backends/cuda/runtime/paged/step_copies.h"
#include "backends/cuda/runtime/paged/step_lists.h"
#include "backends/cuda/runtime/paged/step_trace.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

namespace flyx::cuda::paged {

class StageRing {
 public:
  StageRing(ObjectTable& table, HostTransferEngine& engine, StepCopies& copies, StepTrace& trace, StepExecStats& stats)
      : table_(table), engine_(engine), copies_(copies), trace_(trace), stats_(stats) {}

  void set_evict_bridge(EvictFenceBridge* bridge) { evict_bridge_ = bridge; }

  // Whether the ring there is holds what the lists' passes stage; makes one of the size they say.
  bool fits(const StepLists& lists) const;
  void allocate(const StepLists& lists);
  // After finish(), and once no copy to the GPU reads the ring.
  void free_ring() { engine_.release_pass_stage_ring(); }

  // A pass: what it stages, in the order of its pulls.
  void start(const StepLists& lists);
  // Queues copies as far as the ring has room and step `step` lets them start.
  void fill(int step);
  // Where a pull finds the piece, once its copy is over; null where it was not staged.  Stages it first where the ring
  // had no room for it yet: `finish_taken` then finishes the pull's copies so far, whose room is needed.
  const uint8_t* take(const StepPiece& piece, const std::function<void()>& finish_taken);
  // The pieces taken since the last call: the pull of `slot` reads them, or nothing does any more.
  void read_by(size_t slot);
  void free_taken();
  // That pull is over.
  void free_read_by(size_t slot);
  // The pieces no pull took: how many, and the first.  Empty: none.
  std::string untaken() const;
  // Waits for the worker threads and forgets the pass; the ring stays.
  void finish();

  size_t bytes() const { return engine_.pass_stage_bytes(); }
  // Whether a worker thread copies into the ring (asked by other threads too).
  bool busy() const { return running_.load(std::memory_order_acquire) > 0; }

 private:
  struct Item {
    StepPiece piece;
    size_t bytes = 0;       // what it takes of the ring
    int min_step = -1;      // the step it may be staged from (-1: any, its host copy does not change in the pass)
    size_t batch = 0;       // the pull that reads it
    size_t batch_left = 0;  // bytes from here to that pull's end
  };
  // Consecutive items one copy takes: their host copies are back to back.
  struct Run {
    size_t items = 1, bytes = 0;
  };
  struct Copy {
    size_t pieces = 0;  // still to be taken
    bool done = false;
  };
  struct Entry {
    enum class State : uint8_t { staged, taken, read, free };
    StepPiece piece;
    size_t at = 0, bytes = 0;
    std::shared_ptr<Copy> copy;
    State state = State::staged;
    size_t slot = 0;  // read: by the pull of this slot
  };

  Run run_at(size_t i) const;
  std::optional<size_t> room(size_t bytes, size_t batch_left) const;
  std::optional<size_t> room_for(Run* run) const;
  void stage(const Run& run, size_t at);
  void stage_through(size_t last, const std::function<void()>& finish_taken);
  void wait_for_oldest();
  Entry* staged(const StepPiece& piece);
  bool any_taken() const;
  void free_front();
  const uint8_t* host(const StepPiece& piece) const;

  void queue_copy(std::shared_ptr<Copy> copy, const uint8_t* from, uint8_t* to, size_t bytes);
  size_t copy_threads();
  void wait(Copy& copy);

  ObjectTable& table_;
  HostTransferEngine& engine_;
  StepCopies& copies_;
  StepTrace& trace_;
  StepExecStats& stats_;
  EvictFenceBridge* evict_bridge_ = nullptr;

  std::vector<Item> items_;
  std::unordered_set<int> objects_;  // the items'
  size_t next_ = 0;                  // the first item not staged
  size_t prefetched_ = 0;            // the items before it were announced to the OS
  int step_ = -1;
  std::deque<Entry> entries_;  // the ring's, in the order they were placed

  std::mutex mu_;
  std::condition_variable done_;
  size_t ready_ = 0;  // copies that are done and have pieces to be taken
  std::atomic<size_t> running_{0};
  std::atomic<uint64_t> busy_ns_{0};
};

}  // namespace flyx::cuda::paged
