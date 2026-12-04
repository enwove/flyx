// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The host side of the CPU cold-expert path's round visits, on a thread of its own (weight-offload.md).  With
// expert_cpu_handoff a visit's GPU side is all queued before the CPU computes (its routes and inputs copied to host
// memory with a ticket, the resident experts, the weighted sum that waits on the GPU for the host's word), so a decode
// round (its split graphs, or eager where a session's K/V pages in host memory) can queue every layer's GPU side at
// once and return: this thread then takes the visits in the order they were queued, waits for each one's ticket, runs
// its cold experts and writes the word.  The round's launch no longer holds the engine's thread for the round's
// length, so the engine reads round k and hands its tokens out while the CPU works on round k + 1, as on the mapped
// path (two rounds in flight); before, every round's tokens waited behind the next round's CPU work, a round's length
// added to the time to the first token.  What the CPU computes, and in which order, is what the launching thread
// computed: the output does not change.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>

struct flyx_seq;

namespace flyx::cuda {

struct MoeBlock;

class ColdDriver {
 public:
  struct Visit {
    const MoeBlock* block = nullptr;
    const flyx_seq* seq = nullptr;  // whose round: a failure is reported to it (take_error)
    cudaStream_t stream = nullptr;  // where its GPU side runs: a fault there ends the wait
    int rows = 0;
    uint32_t generation = 0;  // its ticket, and the word that releases its sum
    bool vec = false;         // the NVFP4 rounds' vector inputs (moe_nvfp4_rounds=vec)
  };
  // A visit's host side once its ticket is there (waited: the seconds the wait took): its cold experts' rows written.
  // It makes no CUDA call, nor does the driver's thread otherwise.
  using Run = std::function<void(const Visit&, double waited)>;
  // ticket: the host word the GPU writes a visit's generation to once its routes and inputs are in host memory;
  // published: the word this thread writes it to once the visit's cold rows are.  spin_us: how long a wait for a
  // ticket spins before it yields between looks (the pool's workers' window between visits, expert_cpu_spin_us).
  ColdDriver(const uint32_t* ticket, uint32_t* published, int spin_us, Run run);
  ~ColdDriver();  // drains first: every queued visit's sum is released
  ColdDriver(const ColdDriver&) = delete;
  ColdDriver& operator=(const ColdDriver&) = delete;

  void post(const Visit& v);
  // Returns once every posted visit's host side has run (never from this driver's own thread).  While it waits it
  // watches the stream the driver waits on: after a fault, which ends the GPU's work, the driver releases its visits
  // uncomputed (the sequences' next reads report the fault).
  void drain();
  // A failure in seq's visits since the last take: throws it (std::runtime_error), once.  Until then seq's later
  // visits are released without computing, so none of its rounds waits on a word that never comes.
  void take_error(const flyx_seq* seq);
  // Whether take_error(seq) would throw now; it takes nothing.
  bool has_error(const flyx_seq* seq);
  // Clears dead_ (and any latched failure for seq, or all failures if seq is null) once drained and idle.
  void reset(const flyx_seq* seq = nullptr);
  // Drops any untaken failure recorded for a closed sequence so heap address reuse cannot poison a later session.
  void forget(const flyx_seq* seq);
  bool idle();

 private:
  void loop();
  bool wait_ticket(const Visit& v);  // false: the GPU failed
  const uint32_t* const ticket_;
  uint32_t* const published_;
  const int spin_us_;
  const Run run_;
  std::mutex mu_;
  std::condition_variable work_, idle_;
  std::deque<Visit> queue_;
  bool busy_ = false, stop_ = false;
  cudaStream_t waiting_ = nullptr;  // the stream of the visit the driver waits on (under mu_)
  uint32_t waiting_gen_ = 0;        // generation of the visit wait_ticket() is waiting on (under mu_)
  std::atomic<bool> waiting_ticket_{false};
  std::mutex error_mu_;
  std::vector<std::pair<const flyx_seq*, std::string>> failures_;  // a sequence's first failure, until taken
  std::atomic<bool> dead_{false};  // the device failed: no ticket comes any more
  std::thread thread_;
};

}  // namespace flyx::cuda
