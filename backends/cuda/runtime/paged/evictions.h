// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The evictions that run beside the pass after a phase switch: weights whose only copy lies where the pass writes
// leave the pool for host memory (evict_schedule.h puts them in segments).  A write into bytes one still reads waits
// for it, and so does a read of the host copy it writes.
#pragma once

#include "backends/cuda/runtime/paged/cuda_handles.h"
#include "backends/cuda/runtime/paged/cuda_transfer_backend.h"
#include "backends/cuda/runtime/paged/evict_schedule.h"
#include "backends/cuda/runtime/paged/host_transfer_engine.h"
#include "backends/cuda/runtime/paged/object_table.h"

#include <condition_variable>
#include <cstddef>
#include <exception>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace flyx::cuda::paged {

class Evictions {
 public:
  Evictions(ObjectTable& table, HostTransferEngine& engine, TransferLanes& lanes)
      : table_(table), engine_(engine), lanes_(lanes) {}

  // Starts a switch's evictions.  Those of the switch before are over (drain).  Where one cannot start, none is left
  // running, and the objects have no host copy.
  void start(std::vector<EvictSegment> segments);

  bool any() const { return !leaving_.empty(); }
  // Whether the object's host copy is still on its way.
  bool leaving(int object) const { return leaving_.count(object) != 0; }
  bool still_leaving(int object);  // polls

  // Makes the host copies valid that have arrived.
  void poll();
  void drain();

  // `stream`'s next write into bytes [lo, hi) of the pool comes after the evictions that read them.
  void before_write(cudaStream_t stream, size_t lo, size_t hi);
  std::vector<cudaEvent_t> events_before_write(size_t lo, size_t hi);
  // `stream`'s next read of the object's host copy comes after its eviction; one without a stream, or of a pageable
  // copy, waits here.
  void before_read(cudaStream_t stream, int object);
  std::vector<cudaEvent_t> events_before_read(int object);
  void before_cpu_read(int object);

 private:
  struct Segment {
    EvictSegment spec;
    CudaEvent read;              // the pool's bytes are read
    bool read_recorded = false;  // pageable segments': by the ring's thread, under mu_
    size_t left = 0;             // the items still leaving
  };
  struct Leaving {
    Segment* segment = nullptr;
    size_t bytes = 0;
  };

  void begin(std::vector<EvictSegment> segments);
  void copy_to_pinned(Segment& segment);
  void queue_to_pageable(Segment& segment, std::vector<D2hRing::Job>* jobs);
  void arrived(int object);
  void wait_until_recorded(Segment& segment);
  void forget() noexcept;

  ObjectTable& table_;
  HostTransferEngine& engine_;
  TransferLanes& lanes_;
  std::vector<std::unique_ptr<Segment>> segments_;
  EvictFenceIndex index_;  // of the segments' bytes in the pool
  std::unordered_map<int, Leaving> leaving_;

  // What the ring's thread reports.
  std::mutex mu_;
  std::condition_variable reported_;
  std::vector<int> landed_;  // objects whose bytes are in pageable memory
  std::exception_ptr error_;
};

}  // namespace flyx::cuda::paged
