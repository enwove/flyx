// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Manifest-driven step executor: obeys the resource walk's pull, allocate, write-back, and release lists with zero
// policy decisions of its own.
#pragma once

#include "backends/cuda/runtime/paged/staging_ring.h"
#include "backends/cuda/runtime/paged/transfer_schedule.h"
#include "backends/cuda/runtime/paged/host_transfer_engine.h"
#include "backends/cuda/runtime/paged/object_table.h"
#include "backends/cuda/runtime/paged/restore_pacing.h"

#include <atomic>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace flyx::cuda::paged {

inline constexpr size_t kNoArenaOffset = ~size_t(0);

struct StepPiece {
  int object = -1;
  int slice = 0;
  size_t bytes = 0;
  size_t offset = 0;
  size_t arena_offset = kNoArenaOffset;  // byte offset inside streaming arena, or kNoArenaOffset (lent/fixed-VA)
  int copy_group = -1;                   // >= 0: consecutive pull pieces sharing copy_group form one CoalescedCopy
  bool promote_in_place = false;         // FLYX_RES_PIECE_PROMOTE: lands at its decode slot and survives to pass end
};

struct StepEntry {
  int kind = 0;  // matches core/interfaces/resource_manifest.h StepKind
  int visit = -1;
  int physical_layer = -1;
  int chunk = 0;
  int slice = 0;
  int rows = 0;
  size_t workspace_bytes = 0;
  size_t workspace_arena_offset = kNoArenaOffset;  // byte offset inside streaming arena, or kNoArenaOffset (fixed VA)
  std::vector<StepPiece> pull_for_next;
  std::vector<StepPiece> allocate;
  std::vector<StepPiece> write_back;
  std::vector<StepPiece> release;
  std::vector<StepPiece> release_host;  // whole objects whose host backing is freed after this step (walk-driven)
  std::vector<StepPiece> stage;         // pageable pieces to copy into the pinned staging ring at this step
};

struct StepLists {
  int workspace_object = -1;  // ObjectTable id for the shared fixed-VA step workspace (-1 if none)
  int pull_ahead = 1;         // steps ahead to issue pull_for_next pieces (>= 1); step i's pull targets step i+pull_ahead
  int stage_ahead = 0;        // steps before the pull issue a stage is emitted (informational; lists carry timing)
  size_t carried_prefill_bytes = 0;  // [0, carried_prefill_bytes) written by prefill compute from step 0
  size_t stage_ring_bytes = 0;  // capacity priced by ResourceWalk, including FIFO wrap
  std::vector<StepPiece> pull_before_first;
  std::vector<StepPiece> stage_before_first;
  std::vector<StepEntry> steps;

  size_t largest_stage() const {
    size_t largest = 0;
    for (const auto& p : stage_before_first) largest = std::max(largest, p.bytes);
    for (const auto& st : steps)
      for (const auto& p : st.stage) largest = std::max(largest, p.bytes);
    return largest;
  }
};

// A streamed pull piece promoted in-place into its decode pool slot on a clean final-pass finish (Cut 3d).
struct PromotedArenaSlot {
  int object = -1;
  size_t offset = 0;
  size_t bytes = 0;
};

// Optional async eviction fence & promotion bridge owned by PagedRuntime (zero overhead when null).
struct EvictFenceBridge {
  virtual ~EvictFenceBridge() = default;
  virtual bool has_pending_eviction_for_object(int object) const noexcept = 0;
  virtual void wait_evict_fences_for_range(cudaStream_t stream, size_t lo, size_t hi) = 0;
  virtual void wait_evict_for_object(int object, cudaStream_t stream, bool host_cpu_read) = 0;
  virtual bool poll_evict_object_ready(int object) = 0;
  virtual void poll_evictions() = 0;
  virtual void drain_evictions() = 0;
  virtual void record_promoted_slots(const std::vector<PromotedArenaSlot>& slots) = 0;
};
// Resident objects are not executor lists: PagedRuntime pins them at load_plan time (see paged_runtime.h) and the
// executor never acquires or releases them.

struct StepExecStats {
  VmmStats vmm;       // device VMM operations (matches walk()'s VMM pricing 1-to-1)
  VmmStats host_vmm;  // pinned host pool VMM operations (ensure_host_backing)
  uint64_t h2d_bytes = 0;
  uint64_t d2d_bytes = 0;
  uint64_t d2h_bytes = 0;
  uint64_t pull_ops = 0;     // H2D cudaMemcpyAsync transfers issued (1 per contiguous CoalescedCopy run)
  uint64_t pull_pieces = 0;  // raw pull pieces transferred across those copies
  uint64_t alloc_ops = 0;
  uint64_t write_back_ops = 0;
  uint64_t release_ops = 0;
  uint64_t unreleased_pass_acquisitions = 0;  // acquisitions finish_pass had to retire itself (a walk bug; see M-2)
  uint64_t unreleased_pass_bytes = 0;
  uint64_t stage_ops = 0;     // pageable->pinned staging copies issued
  uint64_t stage_bytes = 0;
  double stage_ms = 0.0;       // cumulative memcpy duration measured inside the CPU stage thread
  double stage_wait_ms = 0.0;  // cumulative main-thread wait for stage completion before issue_pull
  double h2d_ms = 0.0;
  double d2h_ms = 0.0;
  double compute_ms = 0.0;
  size_t steps_executed = 0;

  void reset() { *this = {}; }
};

// The shadow check of each pass's fences (Phase 6C-1): start_pass compiles the pass's step lists into the bind-time
// FenceProgram (fence_program.h), checks it acyclic with consistent issue windows, and checks that every hazard the
// legacy fences (compile_arena_fences) order the program orders too.  It changes nothing the pass does: the legacy
// fences still run it, and the check runs on a worker beside the pass (tens of milliseconds for a 32K-token pass of
// thousands of pieces; start_pass only hands it over), joined before the pass ends.  A failed check is printed on
// stderr every time; strict (set_fence_shadow_strict) runs it in start_pass instead and refuses the pass.
struct FenceShadowStats {
  uint64_t passes_checked = 0;
  uint64_t passes_skipped = 0;   // passes with no steps (nothing to fence)
  uint64_t mismatches = 0;       // passes whose program failed to compile or verify, or left a legacy hazard unordered
  uint64_t cycles = 0;           // ... of them, programs with a cycle (a deadlock)
  uint64_t hazards = 0;          // legacy-ordered hazards compared, every pass
  uint64_t program_missing = 0;  // ... the program left unordered (must stay 0)
  uint64_t legacy_missing = 0;   // hazards the legacy fences themselves left unordered (must stay 0)
  uint64_t ops = 0;              // program ops, every pass
  double total_ms = 0.0;
  double max_ms = 0.0;
  // The last pass checked.
  size_t last_steps = 0;
  size_t last_ops = 0;
  size_t last_waits = 0;
  int last_hazards = 0;
  int last_tighter = 0;  // pulls whose program wait names an earlier compute than the legacy fence
  int last_dropped = 0;  // pieces outside the arena or past the last step (not compared)
  double last_ms = 0.0;        // the check itself (on its worker)
  double last_start_us = 0.0;  // what start_pass spent on it (handing it over; the whole check when strict)
  std::string last_error;      // empty when the last pass checked clean
};

// Every StepExecutor's shadow checks in this process (tests read them after a run).
struct FenceShadowTotals {
  uint64_t passes_checked = 0;
  uint64_t mismatches = 0;
};
FenceShadowTotals fence_shadow_process_totals() noexcept;

enum class PassState : uint8_t { Idle = 0, BetweenSteps = 1, InStep = 2, Aborted = 3 };

class StepExecutor {
 public:
  explicit StepExecutor(ObjectTable& table, HostTransferEngine* transfer_engine = nullptr);
  StepExecutor(const StepExecutor&) = delete;
  StepExecutor& operator=(const StepExecutor&) = delete;
  ~StepExecutor();

  // Start executing `lists` on `compute_stream`. Issues pull_before_first on the copy stream.
  // Throws std::logic_error if a pass is already active.
  void start_pass(const StepLists& lists, cudaStream_t compute_stream, bool time_events = false);

  // Prepare step `i`: delta-resize workspace, allocate write-only/lent pieces, make compute_stream wait for step `i`'s
  // prefetch, and (unless `defer_pull_for_next` is true) launch pull_for_next(i) on copy_stream_. Passing
  // `defer_pull_for_next=true` lets the caller enqueue step `i`'s compute kernels first before calling
  // `issue_next_pull()`, so host-side wait_stage() never blocks kernel submission.
  void begin_step(size_t step_index, bool defer_pull_for_next = false);

  // Issue the deferred pull_for_next(current_step_) on copy_stream_ after step compute kernels have been enqueued.
  // No-op if begin_step already issued it or if the step has no pull_for_next.
  void issue_next_pull();

  // Pre-allocate (or reuse if existing capacity >= required) the pinned staging ring at plan publish so start_pass
  // does not stall on cudaHostAlloc mid-pass or trigger Windows working-set trims right before step 0.
  void preallocate_stage_ring(const StepLists& lists, size_t max_bytes = std::numeric_limits<size_t>::max());
  void release_stage_ring();

  // Optional per-step GPU + host + staging-thread JSON trace path (empty = disabled, zero overhead).
  // When multiple passes run in one process, writes both <stem>.pass<k>.json and <path> (latest pass).
  void set_trace_path(std::string path) {
    if (trace_path_ != path) {
      trace_path_ = std::move(path);
      trace_pass_index_ = 0;
    }
  }
  bool trace_enabled() const { return trace_enabled_; }
  void add_trace_rebind_ms(size_t step_index, double ms) {
    if (trace_enabled_ && step_index < trace_steps_.size()) trace_steps_[step_index].rebind_ms += ms;
  }

  // Finish step `i`: issue write_back(i) on the copy stream, drain streams before cuMemUnmap, verify persistent
  // cleanliness, release per-piece intervals back to PagePool, then free host backing for release_host(i) objects
  // (after their write-backs have committed).
  void end_step(size_t step_index);

  // Complete the pass, drain streams, finalize deferred timings and pending write-backs, and unmap workspace.
  // When `return_to_decode` is true and the pass completes cleanly with zero unconsumed stages or unreleased
  // acquisitions, promotes any FLYX_RES_PIECE_PROMOTE pull slots in-place so enter_decode skips re-copying them.
  // Throws std::logic_error (after retiring them and resetting to Idle) if the pass acquired ranges its steps
  // never released: on the success path that list is non-empty only when the walk forgot a release (M-2).
  void finish_pass(bool return_to_decode = false);

  // Deterministically abort a pass from any state without throwing (drains streams and unmaps workspace).
  void abort_pass() noexcept;

  // Non-throwing stream drain for teardown ordering (~PagedRuntime calls this before release_all_device).
  void drain() noexcept;

  // High-zone VRAM-resident single-copy sources surviving above prefill's streaming arena: issue_pull copies them
  // via 800 GB/s cudaMemcpyDeviceToDevice into their arena_offset without D2H retire or host staging.
  struct HighZoneSource {
    size_t offset = 0;
    size_t bytes = 0;
  };
  void set_high_zone_sources(std::unordered_map<int, HighZoneSource> sources) {
    high_zone_sources_ = std::move(sources);
  }
  void clear_high_zone_sources() noexcept { high_zone_sources_.clear(); }
  const HighZoneSource* find_high_zone_source(int tid) const noexcept {
    const auto it = high_zone_sources_.find(tid);
    return it != high_zone_sources_.end() ? &it->second : nullptr;
  }

  // Two-phase streamed pull helper: validates every piece (valid host range + arena offset inside the pre-mapped
  // streaming arena), binds every piece in ObjectTable with zero VMM calls, coalesces adjacent members of each
  // copy_group whose host sources and arena offsets are contiguous into one cudaMemcpyAsync on copy_stream_, and
  // records done_event. Throws if any bytes > 0 piece lacks a valid host copy or streaming-arena offset.
  void issue_pull(const std::vector<StepPiece>& pieces, cudaEvent_t done_event);

  PassState state() const { return state_; }
  bool in_pass() const { return state_ != PassState::Idle; }
  int pull_ahead() const { return pull_ahead_; }

  const StepExecStats& stats() const { return stats_; }
  const StepExecStats& last_pass_stats() const { return last_pass_stats_; }
  const FenceShadowStats& fence_shadow_stats() const { return fence_shadow_; }
  // Strict: start_pass refuses (std::logic_error, the executor left idle) a pass whose shadow check failed.  On by
  // default in builds with assertions; a failed check is printed either way.
  void set_fence_shadow_strict(bool strict) noexcept { fence_shadow_strict_ = strict; }
  void reset_stats() {
    stats_.reset();
    last_pass_stats_.reset();
  }
  size_t stage_ring_bytes() const { return transfer_engine_->pass_stage_bytes(); }
  bool stage_busy() const { return stage_inflight_atomic_.load(std::memory_order_acquire) > 0; }
  cudaStream_t copy_stream() const { return copy_stream_; }
  // Held while a pull's copies are issued (issue_pull_timed): the tail preload issues no background chunk meanwhile,
  // so a pull and a chunk issued at once reach the copy engine pull first (restore_pacing.h).
  const CriticalTransferGate& critical_gate() const noexcept { return critical_gate_; }

  void set_evict_fence_bridge(EvictFenceBridge* bridge) noexcept { evict_bridge_ = bridge; }

 private:
  struct PendingWriteBack {
    int object = -1;
    size_t offset = 0;
    size_t bytes = 0;
    uint8_t* bounce_src = nullptr;  // non-null when staged via pinned bounce for a HostTier::pageable destination
  };

  struct TimedSpan {
    CudaEvent start;
    CudaEvent end;
    bool recorded = false;
  };

  void ensure_streams();
  // The shadow check of `legacy` (compile_arena_fences(lists)) against the fence program of `lists`; see
  // FenceShadowStats.  Returns the failure (empty when clean), printed and counted.
  std::string shadow_check_fences(const StepLists& lists, const std::vector<StepFences>& legacy) noexcept;
  // start_pass: the check on a worker (joined by finish_pass, abort_pass and the destructor, before `lists` may go),
  // or here when strict, throwing when it failed.
  void start_fence_shadow(const StepLists& lists, const std::vector<StepFences>& legacy);
  void join_fence_shadow() noexcept;
  // (Re)create the pull/compute/write-back event ring with pull_ahead + 1 slots. Slot index is the issuing step mod
  // ring size; pull_before_first counts as issued by step -1. Called at start_pass while idle.
  void ensure_ring(int pull_ahead);
  // Pageable staging: one CPU thread copies pageable ranges into a fixed pinned ring ((pull_ahead + 1) slots of the
  // largest staged piece, cudaHostRegister-in-place was measured and rejected: it counts against the same pinned
  // budget and unregister stalls streams). A pull matching a staged piece waits for its copy, H2Ds from the slot,
  // and the slot frees when that pull's event completes. No policy: the walk's lists alone drive both sides.
  void ensure_stage_pool();
  bool try_alloc_stage_space(size_t aligned_len, size_t batch_rem_bytes, size_t* out_off);
  size_t alloc_stage_space(size_t aligned_len, size_t batch_rem_bytes = 0);
  void reclaim_stage_slot(int slot);
  void pop_released_stage_front();
  void build_stage_schedule(const StepLists& lists);
  size_t coalesce_stage_run(size_t start_pos, size_t max_end, size_t* out_total_bytes) const;
  void enqueue_stage_run(size_t start_pos, size_t count, size_t ring_off, size_t total_aligned_len);
  void enqueue_stage_piece(const StepPiece& p, size_t ring_off, size_t aligned_len);
  void submit_stage_copy(uint64_t seq, uint32_t ref_count, const uint8_t* src, uint8_t* dst, size_t bytes);
  void pump_stage_queue(int cur_step);
  void issue_stage(const std::vector<StepPiece>& pieces);
  void wait_stage(uint64_t seq);
  void drain_stage_workers();
  size_t slot_for_issuer(int64_t issuer) const;
  int find_pull_slot(cudaEvent_t done_event) const;  // ring slot owning done_event, or -1
  void resize_workspace_for(size_t target_bytes);
  void issue_allocate(const std::vector<StepPiece>& pieces);
  void commit_pending_wb(size_t slot);
  void sync_and_commit_wb_for(const std::vector<StepPiece>& pieces);
  // True iff [offset, offset + bytes) is valid in host memory OR has an already-enqueued D2H on copy_stream_
  // (which CUDA's FIFO stream orders strictly before any subsequent H2D on copy_stream_ without host sync).
  bool host_range_valid_or_pending_wb(int object, size_t offset, size_t bytes) const;
  // Sync any in-flight H2D pull slot reading an object in `pieces` before cuMemUnmap frees its pinned host pages.
  void sync_and_commit_pulls_for(const std::vector<StepPiece>& pieces);
  // True iff every dirty sub-range of `object` inside [offset, offset + bytes) is already covered by an in-flight
  // D2H write-back or H2D pull clear on copy_stream_ (so releasing its arena binding needs no host stall).
  bool dirty_covered_by_pending(int object, size_t offset, size_t bytes) const;
  // Pull dirtiness clears queued per ring slot, applied once that slot's event has completed (M-5).
  void queue_pull_clears(size_t slot, const std::vector<StepPiece>& pieces);
  void reset_pass_state() noexcept;
  void commit_pending_pull_clears(size_t slot);
  void reclaim_completed_pulls();
  void commit_all_pull_clears();  // after the copy stream has drained
  void issue_pull_timed(const std::vector<StepPiece>& pieces, cudaEvent_t done_event, TimedSpan* h2d_span);
  void write_step_trace();
  // Release every range acquired during this pass, newest first (best effort, never throws). Resident holds are
  // PagedRuntime-owned and deliberately not in this list. Used by abort_pass (silent) and start_pass cleanup.
  void release_pass_acquisitions() noexcept;
  // Subtract a released piece from the tracked acquisitions, newest contributions first, splitting entries so
  // partially overlapping acquires/releases stay exact (M-2).
  void forget_acquisition(const StepPiece& piece);

  ObjectTable& table_;
  std::unique_ptr<HostTransferEngine> owned_transfer_engine_;
  HostTransferEngine* transfer_engine_ = nullptr;
  EvictFenceBridge* evict_bridge_ = nullptr;
  CudaStream copy_stream_;
  // Event ring, pull_ahead + 1 slots each, indexed by issuing step (see slot_for_issuer).
  std::vector<CudaEvent> pull_done_;
  std::vector<CudaEvent> wb_done_;
  bool streams_ready_ = false;

  PassState state_ = PassState::Idle;
  size_t next_step_ = 0;
  size_t current_step_ = 0;
  const StepLists* lists_ = nullptr;
  cudaStream_t compute_stream_ = nullptr;
  bool time_events_ = false;
  int pull_ahead_ = 1;
  std::vector<uint8_t> pull_pending_;
  std::vector<uint8_t> wb_pending_;
  uint64_t wb_inflight_bytes_ = 0;
  std::vector<std::vector<PendingWriteBack>> pending_wb_;
  std::vector<std::vector<StepPiece>> pending_pull_clears_;
  std::vector<StepFences> fences_;
  FenceShadowStats fence_shadow_;  // written by the check's worker; read once it was joined
  std::future<void> fence_shadow_job_;
#ifdef NDEBUG
  bool fence_shadow_strict_ = false;
#else
  bool fence_shadow_strict_ = true;
#endif
  std::vector<CudaEvent> compute_done_step_;
  bool next_pull_pending_ = false;
  // One tracked acquisition contribution (may be a fragment of a piece after partial-overlap releases, see
  // forget_acquisition). `step` is the issuing step (-1 for pull_before_first), `target_step` the step it serves.
  struct PassAcquisition {
    StepPiece piece;
    int step = -1;
    int target_step = -1;
  };
  // Every device range this pass acquired via issue_pull/issue_allocate, in acquisition order. end_step's release
  // pieces subtract from these entries; abort_pass() releases whatever remains (quietly), finish_pass() refuses
  // loudly if anything remains (M-2).
  std::vector<PassAcquisition> pass_acquisitions_;
  std::vector<PromotedArenaSlot> pass_promoted_;
  int tracking_step_ = -1;  // issuing step stamped onto acquisitions made right now (begin_step/start_pass set it)

  struct StageScheduleItem {
    StepPiece piece;
    int min_step = -1;     // earliest step when safe to stage (-1 for read-only weights)
    size_t batch_id = 0;   // groups consecutive pieces from the same stage list for contiguous wrap
    bool is_pageable = false;
  };
  struct StagePending {
    StepPiece piece;
    size_t ring_off = 0;
    size_t ring_len = 0;
    uint64_t seq = 0;
  };
  struct StageAlloc {
    size_t off = 0;
    size_t len = 0;
    uint64_t seq = 0;
    int pull_slot = -1;
    bool released = false;
  };
  size_t stage_align_ = 256;
  size_t stage_head_ = 0;
  size_t stage_tail_ = 0;
  std::deque<StageAlloc> stage_live_;
  std::deque<StagePending> stage_pending_;
  std::unordered_map<int, uint32_t> stage_pending_by_obj_;
  std::unordered_set<int> stage_schedule_objs_;
  std::vector<StageScheduleItem> stage_schedule_;
  std::vector<size_t> stage_batch_rem_;  // remaining bytes from index i to end of its batch
  size_t stage_schedule_pos_ = 0;
  size_t stage_prefetched_pos_ = 0;
  std::mutex stage_mu_;
  std::condition_variable stage_done_cv_;
  std::unordered_set<uint64_t> stage_done_;
  std::unordered_map<uint64_t, uint32_t> stage_done_refs_;
  size_t stage_inflight_tasks_ = 0;
  std::atomic<size_t> stage_inflight_atomic_{0};
  uint64_t stage_next_seq_ = 0;
  std::atomic<uint64_t> stage_copy_ns_{0};

  // Per-pass deferred timing spans: recorded asynchronously during the pass and read once in finish_pass() so
  // time_events=true never injects host synchronization observer effects between steps.
  std::vector<TimedSpan> timed_h2d_;
  std::vector<TimedSpan> timed_d2h_;
  std::vector<TimedSpan> timed_comp_;

  // Optional per-step GPU + host + staging-thread trace (--backend-opt paged_step_trace=<path>; zero overhead unset).
  struct StepTraceRow {
    int index = -1;
    int kind = 0;
    int visit = -1;
    int physical_layer = -1;
    int slice = 0;
    int rows = 0;
    size_t ws_bytes = 0;
    double begin_wall_ms = 0.0;
    double end_wall_ms = 0.0;
    double wb_sync_ms = 0.0;
    double ws_alloc_ms = 0.0;
    double pull_clear_sync_ms = 0.0;
    double stage_issue_ms = 0.0;
    double stage_wait_ms = 0.0;
    double pull_enqueue_ms = 0.0;
    double rebind_ms = 0.0;
    double kernel_launch_ms = 0.0;
    double end_host_alloc_ms = 0.0;
    double end_vmm_rel_ms = 0.0;
    double end_hrel_ms = 0.0;
    double end_other_ms = 0.0;
    uint64_t h2d_bytes = 0;
    uint64_t h2d_ops = 0;
    uint64_t h2d_pieces = 0;
    uint64_t d2h_bytes = 0;
    uint64_t d2h_ops = 0;
    uint64_t stage_bytes = 0;
    uint64_t stage_jobs = 0;
    double stage_cpu_ms = 0.0;
    double stage_t0_ms = -1.0;
    double stage_t1_ms = -1.0;
  };
  struct StageTimingRec {
    int issuer_step = -1;
    size_t bytes = 0;
    double t0_ms = 0.0;
    double t1_ms = 0.0;
    double dur_ms = 0.0;
  };
  std::string trace_path_;
  size_t trace_pass_index_ = 0;
  bool trace_enabled_ = false;
  std::chrono::steady_clock::time_point trace_pass_t0_{};
  double trace_start_pass_ms_ = 0.0;
  double trace_stage_pool_alloc_ms_ = 0.0;
  double trace_finish_drain_ms_ = 0.0;
  uint64_t trace_ws_before_bytes_ = 0;
  uint64_t trace_ws_after_bytes_ = 0;
  uint64_t trace_private_after_bytes_ = 0;
  uint64_t trace_page_faults_before_ = 0;
  uint64_t trace_page_faults_after_ = 0;
  CudaEvent trace_pass_start_ev_;
  CudaEvent trace_pass_end_ev_;
  std::vector<CudaEvent> trace_wait_start_;
  std::vector<CudaEvent> trace_wait_end_;
  StepTraceRow trace_before_first_;
  std::vector<StepTraceRow> trace_steps_;
  std::mutex trace_stage_mu_;
  std::vector<StageTimingRec> trace_stage_recs_;

  CriticalTransferGate critical_gate_;
  StepExecStats stats_;
  StepExecStats pass_start_stats_;
  StepExecStats last_pass_stats_;
  std::unordered_map<int, HighZoneSource> high_zone_sources_;
};

}  // namespace flyx::cuda::paged
