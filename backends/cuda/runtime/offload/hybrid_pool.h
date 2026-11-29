// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The CPU side of the hybrid cold experts (weight-offload.md).  Worker threads watch the sequences' mailboxes while
// rounds run: a visit's jobs split into column chunks that the workers take in turn, each computing its columns' raw
// gate|up with the GPU's bits (cpu_gate_up.h) from the experts' host pages, and the worker finishing the last chunk
// answers with the visit's generation.  The GPU rings a mailbox only once its last generation is answered, so a
// mailbox never changes under the workers, and it waits a bounded time for each answer before computing the same
// pairs itself: the workers' speed, their absence or a refusal changes no value, only how much crosses the link.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "backends/cuda/kernels/hybrid_mailbox.h"
#include "backends/cuda/runtime/offload/cpu_gate_up.h"

namespace flyx::cuda {

// The CPUs a cgroup's CPU quota gives ("quota period", as cpu.max writes it), rounded down and at least one; 0 where
// there is none ("max period", -1, or anything else).
int cgroup_cpu_max_cpus(const std::string& cpu_max);
// The workers by default: the cores but one (two hardware threads a core where the CPU runs them, so the engine's own
// thread keeps a core), within the CPUs the process may use (its affinity, a container's CPU quota), at most 16.
// Workers past a quota are throttled together, mid-visit: on a 96-thread host with a quota of 11.5 CPUs, 16 workers
// left 109 of a session's 1,233 handed visits to the GPU, 10 left 2.
int hybrid_default_threads(int logical, int usable);

class HybridPool {
 public:
  // threads: workers (0: hybrid_default_threads of this machine); isa: the widest instruction set to use.
  HybridPool(int threads, CpuIsa isa);
  ~HybridPool();
  HybridPool(const HybridPool&) = delete;
  HybridPool& operator=(const HybridPool&) = delete;

  // A plane of expert pages the CPU may read once marked readable: `pages` pages of `granule` bytes from `base`.
  // Pages change between readable and not only while quiesced.
  void add_plane(const uint8_t* base, size_t pages, size_t granule);
  void set_readable(const uint8_t* base, size_t page, bool readable);
  bool readable(const void* at, size_t bytes);
  // A sequence's mailbox.  remove returns once no worker uses it.
  void add(HybridMailbox* box);
  void remove(HybridMailbox* box);
  // A round launch: the workers watch the mailboxes until kAwakeMs past the last visit they started (or the launch).
  void wake();
  // Before expert pages change content or backing: no new visit is taken, the current one ends, and a visit rung and
  // not yet answered is refused; resume() lets the workers take visits again.
  void quiesce();
  void resume();
  int threads() const { return int(workers_.size()); }
  CpuIsa isa() const { return isa_; }
  // Seconds the workers take for one visit's jobs (as a mailbox carries them), timed `repeat` times: the calibration
  // of the share the CPU takes (mapped_experts.cpp).  The box is the caller's, in ordinary memory, not added.
  double time_visit(HybridMailbox* box, int repeat);

  static constexpr int kAwakeMs = 50;

 private:
  struct Box {
    HybridMailbox* box = nullptr;
    uint32_t seen = 0;
  };
  struct Plane {
    const uint8_t* base = nullptr;
    size_t pages = 0, granule = 0;
    std::vector<uint8_t> readable;
  };
  struct Visit {
    HybridMailbox* box = nullptr;
    uint32_t gen = 0;
    int dtype = 0, K = 0, N = 0, jobs = 0, columns = 0, per_job = 0;
    HybridJob job[kHybridMaxJobs];
    std::atomic<int> chunks{0}, done{0};
    std::atomic<bool> failed{false};
    // Set after its ticket is written: only then does the leader start another visit, so no slot is reused while a
    // worker still reads it.
    std::atomic<bool> answered{false};
  };
  bool take_chunk();
  bool lead();
  bool start(Box& box, uint32_t bell);  // under lead_mu_
  void run_chunk(Visit& v, int chunk);
  bool current_done() const;            // under lead_mu_
  void wait_current();                  // under lead_mu_

  CpuIsa isa_;
  std::vector<std::thread> workers_;
  std::mutex planes_mu_;
  std::vector<Plane> planes_;
  std::mutex lead_mu_;  // the leader's: starts a visit; add, remove and quiesce take it too
  std::mutex boxes_mu_;
  std::vector<Box> boxes_;
  size_t next_box_ = 0;
  Visit visits_[2];
  uint64_t visit_id_ = 0;              // under lead_mu_: the last visit started
  std::atomic<uint64_t> cursor_{0};    // (visit id << 32) | its next chunk
  std::atomic<bool> paused_{false}, stop_{false};
  std::atomic<int64_t> awake_until_{0};  // steady clock nanoseconds
  std::atomic<int> sleeping_{0};
  std::mutex sleep_mu_;
  std::condition_variable sleep_cv_;
};

}  // namespace flyx::cuda
