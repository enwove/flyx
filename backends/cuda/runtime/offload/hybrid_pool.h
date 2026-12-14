// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The CPU side of the hybrid cold experts (weight-offload.md).  Worker threads watch the sequences' mailboxes while
// rounds run: a visit's jobs split into column chunks that the workers take in turn, each computing its columns' raw
// gate|up (and, whole-expert mode, down) with the fast whole-expert CPU dots (cold_dot.cpp float dots on dequantized
// inputs, float32 sums in a fixed ascending order: Gate 4, not the GPU's bits), and the worker finishing the last
// chunk answers with the visit's generation.  The GPU rings a mailbox only once its last generation is answered, so a
// mailbox never changes under the workers, and it waits a bounded time for each answer before computing the same
// pairs itself: the workers' speed, their absence or a refusal changes no value, only how much crosses the link.
#pragma once

#include <algorithm>
#include <array>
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
#include "backends/cuda/runtime/offload/expert_store.h"

namespace flyx::cuda {

// The online take's controller (HybridPool::tune), a share a slot (a layer and row class; of 255, the part of a visit's
// candidates the CPU takes within its table's take): pure, the times given, so the tests drive it.  The best share is
// where the CPU's part of a visit ends as the GPU's does: on rented RTX 5070 Tis 50% on PCIe 5.0 x16 with 5 workers,
// 75 to 100% on 4.0 x16 with 15 and on 3.0 x4 with 4 (weight-offload.md).  So kEarlyVisits answers in a row the GPU
// waited at most kSlowNs for raise the share by kStep, an answer it waited longer for lowers it by kStep, and a late
// or refused one by a quarter (at least kStep).  A share that leaves its slot no answer to measure for a while
// (kProbeMinMs, doubling up to kProbeMaxMs on slow or late answers) is tried kStep higher. Shares stay within 0 and 255.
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
//
// Where a load can hand a visit's experts either way (set_modes: gate|up alone, or whole pairs, gate|up with the exact
// SiTU and down, A5's K5), the mode is part of the arm the same rounds' lengths tune: a mode trial runs pairs of rounds
// at the cap, one in the incumbent mode and one in the other, ABBA, and decides as a cap trial does (the same
// threshold and t statistic, inside the same exploration budget, the other mode's graph capture charged to it), but
// on the rounds' own lengths even per token: the modes give the same bits, so the same rows a round, and the cost per
// committed token would add each window's acceptance to the comparison.  A slot keeps a share for each mode, each tuned only by visits handed in that mode (a
// whole pair costs the CPU more than its gate|up does, so the two balance at other shares, and a trial alternating
// the modes must not pull one mode's share toward the other's); a mode's take not yet measured starts at the share the
// incumbent's learned, when a mode trial first hands the slot's visits in that mode.  Mode trials come every kModeGapMin-th trial at first, half as often after each one
// that keeps the mode (to every kModeGapMax-th), as often again after one that moves it, and next, after kTrialGapMin
// rounds, after one whose candidate was shorter but not surely so.  Both modes give the same
// bits, so a mode trial, like a cap trial, changes no value.  A plan's prior (seed_mode) sets the mode only until the
// first mode trial decides.
class HybridTuner {
 public:
  struct Stats {
    uint64_t visits = 0, late = 0, slow = 0, raised = 0, lowered = 0, probes = 0, trials = 0, moves = 0;
    int low = 255, high = 0;  // the lowest and highest share any slot reached
    int cap = 255, cap_low = 255;  // the cap, and the lowest it reached
    // Per token: rounds observed plain, probes of a positive share from zero, the plain rounds' time and what the
    // trials spent (kExploreBudget).
    uint64_t plain_rounds = 0, zero_probes = 0;
    int64_t plain_ns = 0, explore_ns = 0;
    // The mode (set_modes): whole pairs as the incumbent, and the mode trials and moves.
    int whole = 0;
    uint64_t mode_trials = 0, mode_moves = 0;
    // The last mode trial: its usable pairs, and the other mode's cost against the incumbent's (per token where the
    // controller is) with its t statistic (0 where it had too few pairs to judge).
    int mode_pairs = 0;
    double mode_effect = 0, mode_t = 0;
  };
  static constexpr uint32_t kSlowNs = 20000;
  static constexpr int kEarlyVisits = 8, kStep = 16, kProbeMinMs = 50, kProbeMaxMs = 2000;
  static constexpr int kCapStep = 32, kCapStepMax = 128, kTrialPairs = 16, kTrialGapMin = 32, kTrialGapMax = 2048,
                       kMovePermille = 5;
  static constexpr double kMoveT = 2.0;
  static constexpr int kModeGapMin = 2, kModeGapMax = 32;
  // Per token, the trials (a candidate's windows' time beyond the incumbent's for the same tokens, and from an
  // incumbent at zero the hybrid graph's capture) may spend at most this part of the rounds' time: a trial starts only
  // within it, and one whose candidate is not ahead ends once past it.  Trials that save earn it back.
  static constexpr double kExploreBudget = 0.0025;
  // Every slot's share before its first answer.
  explicit HybridTuner(int start = 255, int ceiling = 255, bool per_token = false, bool spin_first = false);
  // An answer's wait at `now_ns` for `slot`'s visit handed in `mode` (0 gate|up, 1 whole pairs; -1: the arm's): true
  // where that mode's share changed, to *share (within the cap).
  bool measured(int slot, uint32_t waited_ns, int64_t now_ns, int* share, int mode = -1);
  // The slots a probe raises at `now_ns`, with their new shares (before the cap).
  std::vector<std::pair<int, int>> probe(int64_t now_ns);
  // A round launched; `round_ns` is the length of the one before it (the time between their launches; 0 where not
  // known).  True where the round starting takes another cap: every share(slot) is to be published again.
  bool round(int64_t round_ns, int tokens = 1, int rounds = 1);  // rounds: how many launches the length spans
  // The share a slot's next visit takes, and the cap the round starting takes.
  int share(int slot) const {
    return slot >= 0 && slot < kHybridSlots
               ? std::min({tune_[arm_mode()][slot].share, cap(), int(slot_ceiling_[slot])})
               : 0;
  }
  // A plan's prior (plan_apply): every slot no visit has measured yet takes `share`, at least kStep (so the take still
  // measures it) and at most the ceiling; a measured slot keeps what it learned.
  void seed(int share);
  // Seed one tuning slot (2 * layer + wide) and optionally pin its per-slot ceiling (ColdWorkExecutor::set_layer_policy).
  void seed_slot(int slot, int share, bool pin_ceiling = false);
  // The modes this load hands visits in: `both`, the tuner chooses between them, starting from `whole`; else the mode
  // stays `whole`.
  void set_modes(bool both, bool whole);
  // A prior for the mode: taken only while both modes are open and no mode trial has decided.
  void seed_mode(bool whole);
  bool modes() const { return modes_; }
  // Whether the round starting hands whole pairs (a mode trial's candidate rounds take the other mode).
  bool whole_pair() const { return trial_.on && trial_.mode && candidate_round(trial_.round) ? !whole_ : whole_; }
  int arm_mode() const { return whole_pair() ? 1 : 0; }
  bool spin_trial() const { return trial_.on && trial_.spin; }
  int cap() const { return trial_.on && candidate_round(trial_.round) ? trial_.candidate : cap_; }
  // Per token: the round starting hands nothing and its incumbent hands nothing either, so it runs the plain mapped
  // round, without the hand-off's kernels (another graph than the hybrid's; a spin reference against a positive
  // incumbent keeps the hybrid's graph with zero shares).
  bool plain() const { return per_token_ && cap_ == 0 && cap() == 0; }
  // A round graph captured in `ns` of host time, the plain one or the hybrid's: from an incumbent at zero a probe of a
  // positive share needs the hybrid's graph, captured once, and the plain graph's own capture predicts its cost.
  void captured(int64_t ns, bool plain_graph);
  const Stats& stats() const { return stats_; }

 private:
  struct Tune {
    int share = 255, early = 0;
    bool used = false;
    int64_t last_ns = 0, probe_ms = kProbeMinMs;
  };
  struct Trial {
    bool on = false, spin = false, reversed = false, mode = false;  // mode: the candidate is the other mode
    bool captured = false;  // a mode trial's current pair spans a graph capture (the other mode's first switch)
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
  // Per token: a trial pair's spend (kExploreBudget), the trials' state against it, and the candidate's cost per token
  // against the incumbent's over the trial's first n pairs (with the variance of that estimate where asked).
  void explored(const Trial::Pair& pair);
  bool over_budget() const { return double(explore_ns_) > kExploreBudget * double(elapsed_ns_); }
  double per_token_effect(int n, double* variance) const;
  Tune tune_[2][kHybridSlots];  // a slot's take in each mode (gate|up, whole pairs)
  uint8_t slot_ceiling_[kHybridSlots];
  Stats stats_;
  Trial trial_;
  Trial::Pair spin_pairs_[kTrialPairs]{};
  int spin_pairs = 0, spin_cap = -1;
  int ceiling_ = 255, restart_share_ = kCapStep;
  bool per_token_ = false;
  int cap_ = 255, dir_ = -1, step_ = kCapStep;
  int64_t gap_ = kTrialGapMin, wait_ = kTrialGapMin, round_ewma_ns_ = 0;
  // The trials' budget: the rounds' time (and the plain rounds' part of it), and what the trials spent (a capture's
  // predicted cost until the hybrid's graph is captured; negative where the candidates' windows cost less).
  int64_t elapsed_ns_ = 0, plain_ns_ = 0, explore_ns_ = 0, capture_predicted_ns_ = -1;
  bool hybrid_captured_ = false;
  bool modes_ = false, whole_ = false, mode_decided_ = false;
  uint64_t mode_due_ = 1;  // the trial count from which the next mode trial may start
  int mode_gap_ = kModeGapMin;
  // Each mode's cap where it was last the incumbent (-1: never): a mode trial runs the other mode at its own cap, at
  // the ceiling before it has one.  The incumbent's cap balances its own mode's CPU work against the GPU's: whole
  // pairs give the CPU more a visit, so at the cap whole pairs settled to, gate|up can tie while at its own it wins.
  int mode_cap_[2] = {-1, -1};
};

// Pageable host bytes held by HybridPool's two Visit slots for whole-expert scratch at max intermediate width `max_I`
// (gu_scratch: 2*max_I floats, act_float: max_I floats, act_q8: max_I/32 ColdQ8 groups, per kHybridMaxPairs pairs).
inline size_t hybrid_whole_scratch_bytes(int max_I) {
  if (max_I <= 0) return 0;
  const size_t pairs = size_t(kHybridMaxPairs);
  const size_t I = size_t(max_I);
  const size_t per_slot = pairs * (2 * I * sizeof(float) + I * sizeof(float) + size_t(I / 32) * sizeof(ColdQ8));
  return 2 * per_slot;
}

// Shape of all pageable host scratch held by HybridPool (both Visit slots' input/whole buffers + per-worker row
// scratch) so load-time pre-sizing and load_layout.cpp share the exact same sizing formula.
struct HybridScratchShape {
  int max_K = 0;          // widest hybrid gate|up hidden width (0: none)
  bool need_f32 = false;  // any eligible gate|up takes float32 inputs (FLYX_DT_NVFP4 or Q4_K)
  bool need_q8 = false;   // any eligible gate|up takes 8-bit mailbox inputs
  int max_down_I = 0;     // widest whole-expert down intermediate width (0: none)
  int worker_K = 0;       // widest cols passed to cold_split_project (0: Q8_0 / GGML_NVFP4 only)
};

inline size_t hybrid_scratch_bytes(const HybridScratchShape& s, int threads) {
  size_t total = hybrid_whole_scratch_bytes(s.max_down_I);
  if (s.max_K > 0) {
    const size_t rows = size_t(kHybridMaxRows);
    const size_t K = size_t(s.max_K);
    const size_t per_slot =
        (s.need_f32 ? rows * K * sizeof(float) : 0) + (s.need_q8 ? rows * size_t(K / 32) * sizeof(ColdQ8) : 0);
    total += 2 * per_slot;
  }
  if (s.worker_K > 0 && threads > 0) total += size_t(threads) * cold_split_scratch_bytes(s.worker_K);
  return total;
}

class HybridPool {
 public:
  // threads: workers (0: pool_threads of this process's cpu_budget, at most kDefaultMaxThreads; the engine passes its
  // ledger's: hybrid_pool_threads); isa: the widest instruction set to use.  A worker the system cannot start (a
  // container's pids limit, ulimit -u) throws the std::system_error after the workers started so far are stopped and
  // joined: the caller goes on without the pool.
  HybridPool(int threads, CpuIsa isa);
  ~HybridPool();
  // Testing: the worker of this index fails to start, as if the system refused its thread (-1: none).
  static inline std::atomic<int> fail_worker_for_test{-1};
  // Testing: whole-expert scratch allocation throws std::bad_alloc (reserve_whole and start).
  static inline std::atomic<bool> fail_scratch_for_test{false};
  HybridPool(const HybridPool&) = delete;
  HybridPool& operator=(const HybridPool&) = delete;

  // Pre-size both visit slots' input + whole-expert scratch and all per-worker row scratch up front before dispatch,
  // so workers do not allocate on the hot path and allocation failure is handled cleanly at load time.
  bool reserve_scratch(const HybridScratchShape& s) noexcept;
  bool reserve_whole(int max_I) noexcept;
  size_t scratch_bytes() const;

  // A plane of expert pages the CPU may read once marked readable: `pages` pages of `granule` bytes from `base`.
  // Pages change between readable and not only while quiesced.
  void add_plane(const uint8_t* base, size_t pages, size_t granule);
  void set_readable(const uint8_t* base, size_t page, bool readable);
  void clear_planes();
  void register_readable_slab(const uint8_t* base, size_t bytes);
  bool readable(const void* at, size_t bytes);
  // A sequence's mailbox.  remove returns once no worker uses it.
  void add(HybridMailbox* box);
  void remove(HybridMailbox* box);
  // A round launch: the workers watch the mailboxes until twice the rounds' recent length past it (the time between
  // launches, gaps of kRoundMaxMs or more not counted; at least kAwakeMs), and kAwakeMs past the last visit started.
  // A round without the hand-off's kernels (hands_off false: the per-token controller's plain rounds) only counts
  // toward the rounds' length: the workers need not watch for it.
  void wake(bool hands_off = true);
  // Before expert pages change content or backing: no new visit is taken, the current one ends, and a visit rung and
  // not yet answered is refused; resume() lets the workers take visits again.
  void quiesce();
  void resume();
  bool paused() const { return paused_.load(std::memory_order_acquire); }
  bool all_sleeping() const {
    return sleeping_.load(std::memory_order_acquire) >= 1 &&
           helpers_waiting_.load(std::memory_order_acquire) >= int(workers_.size()) - 1;
  }
  int threads() const { return int(workers_.size()); }
  CpuIsa isa() const { return isa_; }
  // Seconds the workers take for one visit's jobs (as a mailbox carries them), timed `repeat` times: the calibration
  // of the share the CPU takes (mapped_experts.cpp).  The box is the caller's, in ordinary memory, not added.
  double time_visit(HybridMailbox* box, int repeat);
  // The online take: `share` (kHybridSlots bytes the GPU's publish reads, HybridPublish::share), every slot `start` at
  // first, tuned by a HybridTuner from each visit's wait as the next one starts (HybridMailbox::waited_ns).  Null: the
  // take stays the table's.  Before any visit (the calibration runs without it).
  // whole_pair: the mode it starts in; both_modes: the load hands visits either way (every layer's planes readable for
  // whole pairs where it can), so the tuner chooses the mode too.
  void tune(volatile uint8_t* share, int start, int ceiling = 255, bool per_token = false, bool spin_first = false,
            bool whole_pair = false, bool both_modes = false);
  // Tag submissions with the current arm. An older in-flight round may span a change and is discarded.  Bit 0 says
  // whether rounds of that row class run the plain round (HybridTuner::plain); bit 1 says whether they run whole-pair
  // visits (gate|up + exact SiTU + down): one value, read once a round, so a round's graph, wake and timing arm agree.
  uint64_t revision(int rows) const { return revision_[rows >= kHybridTakeWideRows].load(std::memory_order_acquire); }
  static bool plain_arm(uint64_t revision) { return (revision & 1) != 0; }
  static bool down_arm(uint64_t revision) { return (revision & 2) != 0; }
  // Per-row-class visit mode (rows < kHybridTakeWideRows: narrow; >=: wide): false = gate|up-only (mode 1),
  // true = whole-pair (mode 2).  Changes bump revision(rows) so the next round's graph and timing arm agree.
  // Where the tuner chooses the mode (both_modes), set_mode is a prior for both row classes' controllers, taken only
  // until their first mode trial decides (seed_mode); elsewhere it sets the class's mode.
  void set_mode(int rows, bool whole_pair);
  bool down_mode(int rows) const { return down_arm(revision(rows)); }
  // The modes this load can hand visits in: bit 1 gate|up, bit 2 whole pairs (0: no online take).
  int modes() const { return !share_ ? 0 : both_modes_ ? (1 << 1) | (1 << 2) : 1 << (down_mode_[0] ? 2 : 1); }
  // The per-token controller (expert_hybrid_share=-3): rounds of each row class timed, and plain rounds at zero.
  bool timed() const { return wide_ != nullptr; }
  // The GPU completion thread's: a timed round ended.  It never waits for the lead; where no worker holds the lead's
  // lock (they sleep while rounds are plain) it takes the observation itself.
  void completed(int rows, int tokens, int64_t elapsed_ns, uint64_t revision);
  // A round graph for `rows` captured in `ns` of host time, with or without the hand-off's kernels.
  void captured(int rows, int64_t ns, bool plain);

  HybridTuner::Stats tune_stats() const;
  // Between requests (plan_apply: no round in flight): the online take restarted, every slot at `start` within the
  // ceiling `cap` (-1 for either: the load's; never above the load's ceiling), and optional mode prior `mode` (0: keep,
  // 1: gate|up, 2: whole pairs).  A per-token controller started at 0 runs its plain rounds first.  Its revision moves,
  // so an observation from before is discarded.  False where no online take was set up (tune) or `mode` is not
  // supported by this pool.
  bool restart(int start, int cap, int mode = 0);
  // The same as a prior (HybridTuner::seed, both row classes): what the take learned stays.  False without an online
  // take.
  bool seed(int share);
  // Seed and optionally pin a layer's two tuning slots (2*layer + wide) from its ColdLayerSplit::cpu_share_of_255.
  void set_layer_share(int layer_index, uint8_t share, bool pin_ceiling = true);
  int layer_share(int layer_index, int rows) const;
  bool tuned() const { return share_ != nullptr; }
  int ceiling() const { return load_ceiling_; }

  static constexpr int kAwakeMs = 50, kRoundMaxMs = 1000;
  static constexpr int kDefaultMaxThreads = 16;

 private:
  // A worker's loop (`index` 0: the lead), until stop_workers.
  void work(int index);
  // Stops the workers and joins them (the destructor's, and a constructor's whose worker could not start).
  void stop_workers() noexcept;
  struct Box {
    HybridMailbox* box = nullptr;
    uint32_t seen = 0;
    int whole = 0;  // the last visit started from it was handed in whole pairs (its mailbox carried down)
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
    int dtype = 0, up_dtype = 0, K = 0, N = 0, jobs = 0, columns = 0, half_per_job = 0, per_job = 0;
    int down_dtype = 0, down_N = 0, I = 0, down_columns = 0, down_per_job = 0, gu_chunks = 0, down_chunks = 0;
    float situ_beta = 0.f, situ_linear_beta = 0.f;
    HybridJob job[kHybridMaxJobs];
    std::atomic<int> chunks{0}, done{0};
    std::atomic<int> job_done[kHybridMaxJobs]{};
    std::atomic<int> jobs_ready{0};
    std::atomic<bool> failed{false};
    // Set after its ticket is written: only then does the leader start another visit, so no slot is reused while a
    // worker still reads it.
    std::atomic<bool> answered{false};
    // Whole-expert scratch + staged inputs (resized in start() under lead_mu_, reused across visits): gate|up float
    // outputs, SiTU/SwiGLU float outputs, quantized q8 inputs/activations (for Q8_0 / GGML_NVFP4 / IQ*), and float
    // inputs (for FLYX_DT_NVFP4 vec rounds and Q4_K).
    std::vector<float> gu_scratch;
    std::vector<float> act_float;
    std::vector<ColdQ8> act_q8;
    std::vector<float> in_float;
    std::vector<ColdQ8> in_q8;
  };
  bool take_chunk(int worker_index);
  bool lead();
  bool start(Box& box, uint32_t bell);  // under lead_mu_
  void run_chunk(Visit& v, int chunk, int worker_index);
  void run_down_chunk(Visit& v, int chunk, int worker_index);
  bool current_done() const;            // under lead_mu_
  void wait_current();                  // under lead_mu_

  CpuIsa isa_;
  std::vector<std::vector<uint8_t>> worker_scratch_;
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
  int load_start_ = 255, load_ceiling_ = 255;  // tune()'s, for restart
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
  void publish_arm(int wide);          // under lead_mu_: the class's shares, then its revision, plain and down bits
  std::atomic<uint64_t> revision_[2]{};
  bool down_mode_[2]{false, false};    // under lead_mu_: whole-pair mode per row class (narrow, wide)
  bool both_modes_ = false;            // tune(): the controllers choose the mode
  HybridTuner& controller(int slot) { return wide_ && (slot & 1) ? *wide_ : tuner_; }
  mutable std::mutex stats_mu_;
  HybridTuner::Stats stats_, wide_stats_;  // snapshots for tune_stats
  int64_t next_probe_ns_ = 0;
  void apply_slot_shares();  // under lead_mu_
  std::array<std::atomic<int16_t>, kHybridSlots> slot_shares_{};
  std::array<bool, kHybridSlots> slot_pinned_{};
};

}  // namespace flyx::cuda
