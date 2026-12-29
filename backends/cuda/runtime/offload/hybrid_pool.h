// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The CPU side of the hybrid cold experts (weight-offload.md).  Worker threads watch the sequences' mailboxes while
// rounds run: a visit's jobs split into column chunks that the workers take in turn, each computing its columns' raw
// gate|up (and, whole-expert mode, down) using exact 32-stream CUDA-order SIMD on GGML_NVFP4 / Q8_0 (cold_q8.cpp),
// 16-row panel Q4_K (q4k_panel.cpp) and bf16 rows (cold_bf16.cpp), or float32 dots on IQ* / vec NVFP4 (cold_dot.cpp),
// and the worker finishing the last chunk answers with the visit's generation.  The GPU rings a mailbox only once its
// last generation is answered, so a mailbox never changes under the workers, and it waits a bounded time for each answer
// before computing the same pairs itself: the workers' speed, their absence or a refusal changes no value on bit-exact
// types, only how much crosses the link.
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "backends/cuda/kernels/hybrid_mailbox.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/offload/q4k_panel.h"

namespace flyx::cuda {

// The floats a float32 input row of `cols` values takes in the pool: a bf16 kernel's packed whole blocks of them
// (cold_bf16_pack), else the row as it is.
inline size_t hybrid_float_row(int cols, bool bf16) { return bf16 ? cold_bf16_packed_values(cols) : size_t(cols); }

// Pageable host bytes held by HybridPool's two Visit slots for whole-expert scratch at max intermediate width `max_I`
// (gu_scratch: 2*max_I floats, act_float: a float row of max_I, act_q8: max_I/32 ColdQ8 groups, per kHybridMaxPairs
// pairs).
inline size_t hybrid_whole_scratch_bytes(int max_I, bool bf16 = false) {
  if (max_I <= 0) return 0;
  const size_t pairs = size_t(kHybridMaxPairs);
  const size_t I = size_t(max_I);
  const size_t per_slot =
      pairs * (2 * I * sizeof(float) + hybrid_float_row(max_I, bf16) * sizeof(float) + size_t(I / 32) * sizeof(ColdQ8));
  return 2 * per_slot;
}

// Shape of all pageable host scratch held by HybridPool (both Visit slots' input/whole buffers + per-worker row
// scratch) so load-time pre-sizing and the pool share the exact same sizing formula.
struct HybridScratchShape {
  int max_K = 0;            // widest hybrid gate|up hidden width (0: none)
  bool need_f32 = false;    // any eligible gate|up takes float32 inputs (kColdBf16Rows, FLYX_DT_NVFP4)
  bool bf16 = false;        // any eligible gate|up or down is bf16 rows, whose float inputs are packed
  bool need_q8 = false;     // any eligible gate|up takes 8-bit mailbox inputs
  int max_down_I = 0;       // widest whole-expert down intermediate width (0: none)
  int worker_K = 0;         // widest cols passed to cold_split_project (0: Q8_0 / GGML_NVFP4 / Q4_K / bf16 only)
  bool need_down_q4k = false;  // any eligible whole-expert down is Q4_K (needs act_q8_cuda scratch)
};

inline size_t hybrid_scratch_bytes(const HybridScratchShape& s, int threads) {
  size_t total = hybrid_whole_scratch_bytes(s.max_down_I, s.bf16);
  if (s.need_down_q4k && s.max_down_I >= 256) {
    total += 2 * size_t(kHybridMaxPairs) * size_t(s.max_down_I / 256) * sizeof(Q8CudaSB);
  }
  if (s.max_K > 0) {
    const size_t rows = size_t(kHybridMaxRows);
    const size_t K = size_t(s.max_K);
    const size_t per_slot = (s.need_f32 ? rows * hybrid_float_row(s.max_K, s.bf16) * sizeof(float) : 0) +
                            (s.need_q8 ? rows * size_t(K / 32) * sizeof(ColdQ8) : 0) +
                            (s.need_q8 && s.max_K >= 256 ? rows * size_t(K / 256) * sizeof(Q8CudaSB) : 0);
    total += 2 * per_slot;
  }
  if (s.worker_K > 0 && threads > 0) total += size_t(threads) * cold_split_scratch_bytes(s.worker_K);
  return total;
}

class HybridPool {
 public:
  // threads: workers (0: default_threads of this process's cpu_pool_threads; at most kMaxThreads; the engine passes
  // its ledger's: hybrid_pool_threads); isa: the widest instruction set to use.  A worker the system cannot start (a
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

  // Pre-repacked 16-row Q4_K panel cache (host-only pageable copies keyed by payload; never mutates the
  // pinned source slabs read by GPU DMA / mapped kernels).  Accounting deltas are delivered through
  // set_panel_bytes_callback so reported pageable host memory tracks exact storage bytes.
  struct Q4KPanelDesc {
    const uint8_t* payload = nullptr;
    size_t payload_stride = 0;
    int rows = 0;
    int cols = 0;
    uint64_t tag = 0;
  };
  bool sync_q4k_panels(const std::vector<Q4KPanelDesc>& descs) noexcept;
  // Drop only cached panels whose source slabs are no longer readable (preserves decode panels
  // across temporary prefill phase transitions where compute_target switches away from CPU without moving slabs).
  void prune_unreadable_q4k_panels() noexcept;
  void clear_q4k_panels() noexcept;
  size_t panel_bytes() const noexcept { return panel_bytes_.load(std::memory_order_acquire); }
  size_t panel_count() const noexcept { return panel_count_.load(std::memory_order_acquire); }
  void set_panel_bytes_callback(std::function<void(int64_t)> cb);
  // Testing: force a specific Q4KPanelIsa (Q4KPanelIsa::auto_best derives from CpuIsa).
  void set_q4k_isa_override_for_test(Q4KPanelIsa isa) {
    q4k_isa_override_.store(int(isa), std::memory_order_release);
  }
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
  bool paused() const { return paused_.load(std::memory_order_acquire); }
  // Every worker in its wait between looks.  A wait also ends every 200 ms and starts again, so this reads false for a
  // moment at any time (the longer, the busier the host): poll it, never read it once.
  bool all_sleeping() const {
    return sleeping_.load(std::memory_order_acquire) >= 1 &&
           helpers_waiting_.load(std::memory_order_acquire) >= int(workers_.size()) - 1;
  }
  // Testing: the steady-clock time (ns) up to which the workers watch the mailboxes instead of waiting (wake(), a visit
  // started); 0 from quiesce() until a wake() while not paused.  A waiting worker leaves its wait only before it.
  int64_t awake_until_for_test() const { return awake_until_.load(std::memory_order_acquire); }
  int threads() const { return int(workers_.size()); }
  CpuIsa isa() const { return isa_; }
  // Tag submissions with the current arm. An older in-flight round may span a change and is discarded.  Bit 1 says
  // whether rounds of that row class run whole-pair visits (gate|up + exact SiTU + down): one value, read once a
  // round, so a round's graph and wake agree.
  uint64_t revision(int rows) const { return revision_[rows >= kHybridTakeWideRows].load(std::memory_order_acquire); }
  static bool down_arm(uint64_t revision) { return (revision & 2) != 0; }
  // Per-row-class visit mode (rows < kHybridTakeWideRows: narrow; >=: wide): false = gate|up-only (mode 1),
  // true = whole-pair (mode 2).  Changes bump revision(rows) so the next round's graph agrees.
  void set_mode(int rows, bool whole_pair);
  bool down_mode(int rows) const { return down_arm(revision(rows)); }

  static constexpr int kAwakeMs = 50, kRoundMaxMs = 1000;
  // The pool's own ceiling (a visit's chunks and the job budget are sized for it), for a count given or the default.
  static constexpr int kMaxThreads = 64;
  // The workers by default for `cores` usable cores: every core but the lead's, up to kMaxThreads.  No lower cap: the
  // planner prices the hybrid by rates measured on these same workers (expert_path_rates.cpp), so a server whose
  // memory feeds more of them than a desktop's (12 DDR5 channels against 2) is priced with them.
  static int default_threads(int cores) { return std::clamp(cores - 1, 1, kMaxThreads); }

 private:
  // A worker's loop (`index` 0: the lead), until stop_workers.
  void work(int index);
  // Stops the workers and joins them (the destructor's, and a constructor's whose worker could not start).
  void stop_workers() noexcept;
  struct Box {
    HybridMailbox* box = nullptr;
    uint32_t seen = 0;
  };
  struct Plane {
    const uint8_t* base = nullptr;
    size_t bytes = 0;
    size_t pages = 0, granule = 0;
    bool all_readable = false;
    std::vector<uint8_t> readable;
  };
  struct PollBox {
    HybridMailbox* box = nullptr;
    std::atomic<uint32_t> seen{0};
  };
  struct PollSnap {
    std::unique_ptr<PollBox[]> items;
    size_t count = 0;
    size_t capacity = 0;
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
    // outputs, SiTU/SwiGLU float outputs, quantized q8 inputs/activations (ColdQ8 for Q8_0 / GGML_NVFP4 / IQ*;
    // Q8CudaSB for Q4_K 16-row panel SIMD), and float inputs (bf16 rows' and FLYX_DT_NVFP4 vec rounds').  A bf16
    // down's float outputs and a bf16 gate|up's float inputs are packed for the pool's instruction set.
    std::vector<float> gu_scratch;
    std::vector<float> act_float;
    std::vector<ColdQ8> act_q8;
    std::vector<Q8CudaSB> act_q8_cuda;
    std::vector<float> in_float;
    std::vector<ColdQ8> in_q8;
    std::vector<Q8CudaSB> in_q8_cuda;
    // Pre-repacked Q4_K panel pointers resolved in start() under lead_mu_ (null -> on-the-fly split fallback).
    const Q4KPanelMatrix* q4k_gu_panel[kHybridMaxJobs]{};
    const Q4KPanelMatrix* q4k_up_panel[kHybridMaxJobs]{};
    const Q4KPanelMatrix* q4k_down_panel[kHybridMaxJobs]{};
  };
  struct Q4KPanelEntry {
    uint64_t tag = 0;
    Q4KPanelMatrix mat;
  };
  void insert_plane_locked(Plane&& plane);
  bool readable_locked(const void* at, size_t bytes) const noexcept;
  void wait_lead_poll_quiescent() const noexcept;
  const Q4KPanelMatrix* find_q4k_panel_locked(uint64_t payload, int rows, int cols) const noexcept;
  void update_panel_bytes_locked(size_t new_total) noexcept;
  Q4KPanelIsa active_q4k_isa() const noexcept;
  bool take_chunk(int worker_index);
  bool lead();
  bool start(Box& box, uint32_t bell);  // under lead_mu_
  void run_chunk(Visit& v, int chunk, int worker_index);
  void run_down_chunk(Visit& v, int chunk, int worker_index);
  bool current_done() const;
  void wait_current();                  // under lead_mu_

  CpuIsa isa_;
  std::atomic<int> q4k_isa_override_{int(Q4KPanelIsa::auto_best)};
  std::vector<std::vector<uint8_t>> worker_scratch_;
  std::vector<std::thread> workers_;
  std::mutex planes_mu_;
  std::vector<Plane> planes_;
  bool planes_disjoint_ = true;
  std::mutex lead_mu_;  // the leader's: starts a visit; add, remove, quiesce and panel cache sync take it too
  std::unordered_map<uintptr_t, std::unique_ptr<Q4KPanelEntry>> q4k_panels_;  // by payload address
  std::atomic<size_t> panel_bytes_{0};
  std::atomic<size_t> panel_count_{0};
  std::function<void(int64_t)> panel_bytes_cb_;
  std::vector<Box> boxes_;                 // under lead_mu_
  size_t next_box_ = 0;                    // under lead_mu_
  std::unique_ptr<PollSnap> active_snap_;  // under lead_mu_: owns current published lock-free poll snapshot
  std::atomic<const PollSnap*> poll_snap_{nullptr};
  // Single-reader RCU epoch written only by worker 0 (lead): odd while polling poll_snap_, even when quiescent.
  alignas(64) std::atomic<uint64_t> lead_poll_epoch_{0};
  Visit visits_[2];
  std::atomic<uint64_t> visit_id_{0};  // written under lead_mu_ by worker 0: the last visit started
  std::atomic<uint64_t> cursor_{0};    // (visit id << 32) | its next chunk
  std::atomic<bool> paused_{false}, stop_{false};
  std::atomic<int64_t> awake_until_{0};  // steady clock nanoseconds
  std::atomic<int64_t> last_wake_ns_{0}, round_ns_{0};  // the last launch, and the rounds' recent length (wake)
  void awake_at_least(int64_t until_ns);
  std::atomic<int> sleeping_{0};
  std::mutex sleep_mu_;
  std::condition_variable sleep_cv_;
  // The helpers' wait between visits: the visits started (under visit_mu_) and the helpers waiting for the next.
  uint64_t visits_started_ = 0;
  std::atomic<int> helpers_waiting_{0};
  std::mutex visit_mu_;
  std::condition_variable visit_cv_;
  void publish_arm(int wide);  // under lead_mu_: the class's revision with its whole-pair bit
  std::atomic<uint64_t> revision_[2]{};
  bool down_mode_[2]{false, false};  // under lead_mu_: whole-pair mode per row class (narrow, wide)
};

}  // namespace flyx::cuda
