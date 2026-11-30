// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The CPU side of the hybrid cold experts (weight-offload.md).  Worker threads watch the sequences' mailboxes while
// rounds run: a visit's jobs split into column chunks that the workers take in turn, each computing its columns' raw
// gate|up with the GPU's bits (cpu_gate_up.h) from the experts' host pages, and the worker finishing the last chunk
// answers with the visit's generation.  The GPU rings a mailbox only once its last generation is answered, so a
// mailbox never changes under the workers, and it waits a bounded time for each answer before computing the same
// pairs itself: the workers' speed, their absence or a refusal changes no value, only how much crosses the link.
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

#include "backends/cuda/kernels/hybrid_mailbox.h"
#include "backends/cuda/runtime/offload/cpu_gate_up.h"

namespace flyx::cuda {

// The online take's controller (HybridPool::tune), a share a slot (a layer and row class; of 255, the part of a visit's
// candidates the CPU takes within its table's take): pure, the times given, so the tests drive it.  The best share is
// where the CPU's part of a visit ends as the GPU's does: on rented RTX 5070 Tis 50% on PCIe 5.0 x16 with 5 workers,
// 75 to 100% on 4.0 x16 with 15 and on 3.0 x4 with 4 (weight-offload.md).  So kEarlyVisits answers in a row the GPU
// waited at most kSlowNs for raise the share by kStep, an answer it waited longer for lowers it by kStep, and a late
// or refused one by a quarter (at least kStep).  A share that leaves its slot no answer to measure for a while
// (kProbeMinMs, doubling up to kProbeMaxMs while it stays late) is tried kStep higher.  Shares stay within 0 and 255.
//
// The GPU's wait does not show every cost of a larger share: beside a fast link the CPU's reads of host memory slow
// the GPU's own reads of it, and answers in time then raise a share past the best one (rented RTX 5070 Ti, PCIe 5.0
// x16: a share of 100% lost up to 8% with every answer in time; NVFP4 experts, whose CPU kernels keep up at any share,
// lost 2.5 to 5.5% against off).  So a cap, every slot's share at most, is tuned by the rounds' own length (round):
// a trial runs kTrialPairs pairs of rounds, one round at the cap and one at a candidate a step away (below the
// highest share any slot takes, or above the cap while shares press against it), in ABBA order against drift, and
// moves the cap there where the candidate's rounds were shorter by kMovePermille and its t statistic beyond kMoveT,
// the next trial following at once with twice the step (kCapStep to kCapStepMax).  Rounds shorter but not surely send
// the next trial twice as far that way (down to off: a step binding the few slots at the top shows little where the
// shares are spread); longer ones send it the other way from kCapStep, after twice the rounds (kTrialGapMin to
// kTrialGapMax).
class HybridTuner {
 public:
  struct Stats {
    uint64_t visits = 0, late = 0, slow = 0, raised = 0, lowered = 0, probes = 0, trials = 0, moves = 0;
    int low = 255, high = 0;  // the lowest and highest share any slot reached
    int cap = 255, cap_low = 255;  // the cap, and the lowest it reached
  };
  static constexpr uint32_t kSlowNs = 20000;
  static constexpr int kEarlyVisits = 8, kStep = 16, kProbeMinMs = 50, kProbeMaxMs = 2000;
  static constexpr int kCapStep = 32, kCapStepMax = 128, kTrialPairs = 16, kTrialGapMin = 32, kTrialGapMax = 2048,
                       kMovePermille = 5;
  static constexpr double kMoveT = 2.0;
  // Every slot's share before its first answer.
  explicit HybridTuner(int start = 255, int ceiling = 255, bool per_token = false, bool spin_first = false);
  // An answer's wait at `now_ns` for `slot`: true where its share changed, to *share (within the cap).
  bool measured(int slot, uint32_t waited_ns, int64_t now_ns, int* share);
  // The slots a probe raises at `now_ns`, with their new shares (before the cap).
  std::vector<std::pair<int, int>> probe(int64_t now_ns);
  // A round launched; `round_ns` is the length of the one before it (the time between their launches; 0 where not
  // known).  True where the round starting takes another cap: every share(slot) is to be published again.
  bool round(int64_t round_ns, int tokens = 1);
  // The share a slot's next visit takes, and the cap the round starting takes.
  int share(int slot) const { return slot >= 0 && slot < kHybridSlots ? std::min(tune_[slot].share, cap()) : 0; }
  bool spin_trial() const { return trial_.on && trial_.spin; }
  int cap() const { return trial_.on && candidate_round(trial_.round) ? trial_.candidate : cap_; }
  const Stats& stats() const { return stats_; }

 private:
  struct Tune {
    int share = 255, early = 0;
    bool used = false;
    int64_t last_ns = 0, probe_ms = kProbeMinMs;
  };
  struct Trial {
    bool on = false, spin = false, reversed = false;
    int candidate = 255, round = 0, pairs = 0;
    struct Pair { double ns[2]{}, tokens[2]{}; };
    Pair sample[kTrialPairs]{}, pending{};
    int64_t at_cap_ns = 0, at_candidate_ns = 0;  // the current pair's rounds (-1: not usable)
    double sum = 0, sum2 = 0;                     // the pairs' relative differences, candidate against cap
  };
  // ABBA: pair k's rounds take the cap first where k is even, the candidate first where k is odd.
  bool candidate_round(int r) const { return ((r & 1) != ((r >> 1) & 1)) != trial_.reversed; }
  void start_trial();
  void decide();
  Tune tune_[kHybridSlots];
  Stats stats_;
  Trial trial_;
  Trial::Pair spin_pairs_[kTrialPairs]{};
  int spin_pairs = 0, spin_cap = -1;
  int ceiling_ = 255, restart_share_ = kCapStep;
  bool per_token_ = false;
  int cap_ = 255, dir_ = -1, step_ = kCapStep;
  int64_t gap_ = kTrialGapMin, wait_ = kTrialGapMin, round_ewma_ns_ = 0;
};

class HybridPool {
 public:
  // threads: workers (0: pool_threads of this process's cpu_budget, at most kDefaultMaxThreads); isa: the widest
  // instruction set to use.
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
  // A round launch: the workers watch the mailboxes until twice the rounds' recent length past it (the time between
  // launches, gaps of kRoundMaxMs or more not counted; at least kAwakeMs), and kAwakeMs past the last visit started.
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
  // The online take: `share` (kHybridSlots bytes the GPU's publish reads, HybridPublish::share), every slot `start` at
  // first, tuned by a HybridTuner from each visit's wait as the next one starts (HybridMailbox::waited_ns).  Null: the
  // take stays the table's.  Before any visit (the calibration runs without it).
  void tune(volatile uint8_t* share, int start, int ceiling = 255, bool per_token = false, bool spin_first = false);
  // Tag submissions with the current arm. An older in-flight round may span a change and is discarded.
  uint64_t revision(int rows) const { return revision_[rows >= kHybridTakeWideRows].load(); }
  void completed(int rows, int tokens, int64_t elapsed_ns, uint64_t revision);

  HybridTuner::Stats tune_stats() const;

  static constexpr int kAwakeMs = 50, kRoundMaxMs = 1000;
  static constexpr int kDefaultMaxThreads = 16;

 private:
  struct Box {
    HybridMailbox* box = nullptr;
    uint32_t seen = 0;
    uint32_t gen = 0;  // the last visit started from it, and its slot: the wait the GPU records for it
    int slot = -1;
  };
  void set_share(int slot, int share);  // under lead_mu_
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
  std::atomic<int64_t> last_wake_ns_{0}, round_ns_{0};  // the last launch, and the rounds' recent length (wake)
  void awake_at_least(int64_t until_ns);
  // Each launch, for the online take's cap (HybridTuner::round): the round before it, its length (0: not known).
  std::atomic<uint64_t> launches_{0};
  std::atomic<int64_t> round_sample_ns_{0};
  uint64_t launches_seen_ = 0;  // under lead_mu_
  std::atomic<int> sleeping_{0};
  std::mutex sleep_mu_;
  std::condition_variable sleep_cv_;
  // The helpers' wait between visits: the visits started (under visit_mu_) and the helpers waiting for the next.
  uint64_t visits_started_ = 0;
  std::atomic<int> helpers_waiting_{0};
  std::mutex visit_mu_;
  std::condition_variable visit_cv_;
  // The online take (tune): the GPU's share array, the lead's state a slot, and their counts.
  volatile uint8_t* share_ = nullptr;
  HybridTuner tuner_;  // under lead_mu_
  std::unique_ptr<HybridTuner> wide_;
  struct Window { int rounds = 0, tokens = 0; int64_t ns = 0; };
  Window window_[2]{};
  // At most one pending observation per row class. The GPU polling thread must never
  // wait for the lead to finish inspecting a host-expert mailbox.
  struct Observation {
    std::atomic<int> state{0};  // empty, being written, ready
    int tokens = 0;
    int64_t ns = 0;
    uint64_t revision = 0;
  } observation_[2];
  void consume_observation(int wide);  // under lead_mu_, after pending visits
  std::atomic<uint64_t> revision_[2]{};
  HybridTuner& controller(int slot) { return wide_ && (slot & 1) ? *wide_ : tuner_; }
  mutable std::mutex stats_mu_;
  HybridTuner::Stats stats_, wide_stats_;  // snapshots for tune_stats
  int64_t next_probe_ns_ = 0;
};

}  // namespace flyx::cuda
