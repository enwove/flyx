// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// One engine for a pass's transfers: the bind-time FenceProgram (fence_program.h), the lane arbiter
// (transfer_arbiter.h) and the device it drives, behind TransferBackend.  The engine is plain C++: the CUDA backend
// (cuda_transfer_backend.h: the critical, tail and D2H copy streams, event pools, host workers) is one implementation,
// a discrete-event simulator in tests/backends/cuda/runtime/paged/fence_program_test.cpp is another.
//
// A pass, driven by the thread that launches compute:
//
//   engine.compile_pass(pass);           // FenceProgram + cycle check + issue-window check
//   for (int s = 0; s < n; ++s) {
//     engine.on_step_begin(s);           // opens window 2s, issues what may go
//     engine.wait_critical_for_compute(s);  // blocks until compute(s)'s inputs are issued or done; compute waits
//     ... launch step s's kernels on the compute stream ...
//     engine.on_step_end(s);             // records compute(s), opens window 2s+1 (write-backs, restores)
//   }
//   engine.finish_pass();                // everything issued and complete
//
// Outside the program: run_now (a critical H2D issued at once: a load's or bind's uploads, a prefill's sparse K/V
// materialization, a checkpoint restore, a resident upload), submit_d2h (a D2H issued at once: a checkpoint save, a
// load's tail save, a pinned eviction), submit_bounced_d2d (a device-to-device move through a pinned bounce),
// register_external_offer (a PrefetchOffer's copy finished: compute waiting for it may go; nothing is re-issued).
// Each holds CriticalHold while it is issued, and its token is a runtime one the engine retires like any other.  Work
// outside the program may still be in flight when the next program loads (load_program only refuses a previous
// program's ops in flight); order_after_background makes a lane's later copies follow every copy the background lane
// issued (bind_paged_weights' uploads after it drained the tail preload).
//
// Online batches (a phase switch's in-place pool swaps, phase_switch.cpp): copies the caller issues on the kH2DCritical
// or kD2H stream between order_batch and close_batch.  A batch waits only for the latest batch of the other lane that
// touched its bytes in a conflicting way (read after write, write after read or write); its own lane's order is the
// stream's.  Host work a batch makes possible (freeing a promotion's pinned source, publishing an eviction's host copy)
// is deferred to the batch's completion and run in issue order by pump, wait, sync and settle; recover() after a
// failure runs only the work of batches that verifiably completed (and only work marked to survive a failure).
//
// The background lane (kH2DBackground, BackgroundLane below): restores that outlive passes (the tail-of-pass decode
// preload, phase_copies.cpp), issued by the lane's own thread in paced chunks (restore_pacing.h) so a kernel launch on
// the compute thread never waits for one.  Critical copies being issued (StepExecutor's pulls, run_now, a bounced
// move) hold CriticalHold: the lane issues no chunk meanwhile, so the critical copy reaches the copy engine first.
//
// Events: the engine waits for a token only while it is in flight (never one it saw complete), so a backend may reuse
// a token's event as soon as done(token) reported it.
#pragma once

#include "backends/cuda/runtime/paged/fence_program.h"
#include "backends/cuda/runtime/paged/transfer_arbiter.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace flyx::cuda::paged {

// The work a custom op enqueues on its stream (the backend's native stream handle, e.g. a cudaStream_t).
using CustomCopy = std::function<void(void* stream)>;

// Tokens are runtime ones: (stream, n) for the n-th thing the engine put on that stream (compiled ops, chunks, custom
// ops, compute steps).  Host streams' tokens complete on a worker; GPU streams' are events.  A background restore's
// host phase takes a token of the kExternal stream (offers themselves have no runtime tokens).
class TransferBackend {
 public:
  virtual ~TransferBackend() = default;
  // Later work on GPU stream `waiter` waits for GPU token `token` (issued, not seen complete).
  virtual void stream_wait(FenceStream waiter, FenceRef token) = 0;
  // Enqueue bytes [chunk_lo, chunk_lo + chunk_bytes) of `op`'s copy on its GPU stream, then record `token`.
  virtual void enqueue_copy(const FenceOp& op, size_t chunk_lo, size_t chunk_bytes, FenceRef token) = 0;
  // Start host op `op` (or a background op's host phase) on a worker; `token` completes when it is done.
  virtual void start_host(const FenceOp& op, bool host_phase, FenceRef token) = 0;
  // Record `token` on the compute stream, after the step's kernels.
  virtual void record_compute(FenceRef token) = 0;
  // Enqueue custom work on GPU stream `stream`, then record `token`.
  virtual void enqueue_custom(FenceStream stream, const CustomCopy& work, FenceRef token) = 0;
  virtual bool done(FenceRef token) = 0;
  // Block until something in flight may have completed; `hint` names the token the engine needs most (may be none).
  virtual void wait_progress(FenceRef hint) = 0;
  // Block until everything enqueued on GPU stream `s` completed (an online batch's copies included).
  virtual void sync_stream(FenceStream s) = 0;
  // Forget a token the engine will never ask about again (recover() after a failure); clears a sticky error report.
  virtual void discard(FenceRef token) noexcept { (void)token; }
};

// ---- The background lane ------------------------------------------------------------------------------------------

// One restore: `bytes` from host `src` to device `dst`, after the device events in `after` (the compute step that last
// reads the slot, its write-backs, evictions still reading it).  Opaque events: cudaEvent_t on CUDA.
struct RestoreJob {
  int tid = -1;
  uint8_t* dst = nullptr;
  const uint8_t* src = nullptr;
  size_t bytes = 0;
  size_t pool_offset = ~size_t(0);  // echoed in RestoreDone
  bool pinned = true;               // a DMA-able source: chunked on the lane; else a pageable copy through the host
  bool low_zone = false;            // stop_low_zone takes it back unless its first chunk went
  // Listed in drain's completions (a restore the caller publishes).  False: a copy its caller waits for with
  // wait_idle and publishes nothing for (the decode dense ring's layer copies).
  bool report = true;
  std::vector<void*> after;
  TransferTicket ticket;  // the queue's order (push_by_deadline)
};

struct RestoreDone {
  int tid = -1;
  size_t bytes = 0;
  size_t pool_offset = ~size_t(0);
};

// What the lane drives (CudaTransferBackend: the tail stream and two pairs of timed chunk events; a model in
// fence_program_test.cpp).  The bg_ calls run on the lane's thread, bg_sync on the caller's once the lane is idle.
class BackgroundDevice {
 public:
  virtual ~BackgroundDevice() = default;
  virtual void bg_thread_start() = 0;                          // once, on the lane's thread
  virtual void bg_wait(const std::vector<void*>& events) = 0;  // the lane's later copies follow these events
  virtual void bg_chunk_start(int slot) = 0;                   // a chunk opens (its start time)
  virtual void bg_copy(uint8_t* dst, const uint8_t* src, size_t bytes) = 0;
  virtual void bg_chunk_end(int slot) = 0;                     // the open chunk closes (its end)
  // Blocks until chunk `slot` ended; its device milliseconds when `timed` (< 0: not measured).
  virtual double bg_chunk_finish(int slot, bool timed) = 0;
  // A pageable source through the host; `before_chunk` returning false stops it between chunks.
  virtual void bg_copy_pageable(uint8_t* dst, const uint8_t* src, size_t bytes,
                                const std::function<bool()>& before_chunk) = 0;
  virtual size_t bg_granule() = 0;    // the device pool's granule: chunk sizes are whole granules
  virtual bool bg_host_busy() = 0;    // the CPU staging a pass's pulls need: a pageable restore yields to it
  virtual void bg_sync() = 0;         // every copy the lane issued completed
  // Later work on GPU stream `waiter` follows every copy the lane issued so far (no host wait); on the caller's
  // thread once the lane is idle.
  virtual void bg_order_after(FenceStream waiter) = 0;
};

// Restores that outlive passes, on their own thread: queued by deadline (push_by_deadline), pinned ones cut into
// chunks of what the measured link moves in the latency budget (restore_pacing.h) with at most two chunks in flight,
// none issued while a critical copy is being issued (CriticalHold).  arm() opens a schedule; drain() collects what
// completed (stop_low_zone: queued low-zone jobs are dropped and one not yet begun is taken back, while a pinned job
// already copying runs to its end and counts; a pageable one cut between its chunks does not); cancel() drops
// everything.  A job counts as done only when all its bytes were issued: what drain returns is valid once the device
// reaches the lane's copies (bg_sync, or a stream wait for the lane).
class BackgroundLane {
 public:
  explicit BackgroundLane(BackgroundDevice* device) : device_(device) {}
  ~BackgroundLane();
  BackgroundLane(const BackgroundLane&) = delete;
  BackgroundLane& operator=(const BackgroundLane&) = delete;

  class CriticalHold {
   public:
    explicit CriticalHold(BackgroundLane* lane) noexcept : lane_(lane) {
      if (lane_) lane_->critical_.fetch_add(1, std::memory_order_acq_rel);
    }
    ~CriticalHold() {
      if (lane_) lane_->critical_.fetch_sub(1, std::memory_order_acq_rel);
    }
    CriticalHold(const CriticalHold&) = delete;
    CriticalHold& operator=(const CriticalHold&) = delete;

   private:
    BackgroundLane* lane_;
  };
  CriticalHold hold_critical() noexcept { return CriticalHold(this); }
  bool critical_held() const noexcept { return critical_.load(std::memory_order_acquire) > 0; }

  bool available() const noexcept { return device_ != nullptr; }
  // A new schedule: clears the cancel, flush and low-zone stops (the lane is idle: cancelled or drained).
  void arm() noexcept;
  void submit(std::vector<RestoreJob> jobs);
  // Low-zone stop (when asked) and flush, then waits until the lane is idle: the jobs it finished, and the first error
  // its thread met (the caller rethrows it after its own cleanup).
  std::exception_ptr drain(bool stop_low_zone, std::vector<RestoreDone>* done);
  // Flush, then waits until the lane is idle (every job issued whole) without taking drain's completions: the first
  // error its thread met (the caller rethrows it).  The lane's copies are on the device once a stream waits for the
  // lane (order_after_background).
  std::exception_ptr wait_idle();
  // Drops the queue, stops what runs, waits until the lane is idle; forgets completions and errors.
  void cancel() noexcept;
  // cancel(), then waits until the device completed every copy the lane issued (errors ignored): for teardown.
  void cancel_and_sync() noexcept;
  // Later work on GPU stream `waiter` follows every copy the lane issued (the lane idle: after drain or cancel).
  // Nothing to order without a device or before the lane's thread ever ran.
  void order_after(FenceStream waiter);
  bool running() const noexcept { return running_; }
  bool idle();
  // A low-zone stop reached the lane (drain(true) or cancel(); arm() clears it): a low-zone job not yet begun copies
  // nothing from here on.
  bool low_zone_stopped() const noexcept { return stop_low_zone_.load(std::memory_order_acquire); }
  const RestoreTelemetry& telemetry() const noexcept { return telemetry_; }
  void reset_telemetry() noexcept { telemetry_.reset(); }

 private:
  void ensure_thread();
  void run();
  void run_job(const RestoreJob& job);  // sets job_whole_: every byte issued
  bool stopped(const RestoreJob& job) const noexcept;
  void critical_wait();
  void close_chunk();
  void finish_chunk(int slot);
  void open_copy(uint8_t* dst, const uint8_t* src, size_t n, size_t chunk);

  BackgroundDevice* device_ = nullptr;
  std::atomic<int> critical_{0};
  std::mutex mu_;
  std::condition_variable work_cv_, idle_cv_;
  std::deque<RestoreJob> queue_;
  std::vector<RestoreDone> done_;
  std::exception_ptr error_;
  size_t in_flight_ = 0;
  bool stop_ = false;
  bool running_ = false;
  std::atomic<bool> flush_{false}, cancel_{false}, stop_low_zone_{false};
  std::thread thread_;
  RestoreTelemetry telemetry_;
  // The lane thread's pacing: chunk slots (two in flight at most), the open chunk, the measured link.
  LinkRateMeter link_;
  int slot_ = 0;
  bool armed_[2] = {false, false};
  size_t slot_bytes_[2] = {0, 0};  // a closed chunk's bytes; 0: not timed (it waited on something else)
  size_t open_ = 0;                // bytes of the open chunk (slot slot_)
  bool open_timed_ = true;         // nothing but its own copies between its start and end
  size_t min_timed_ = 0;           // the granule: shorter chunks time their launch, not the link
  bool job_whole_ = false;
};

struct TransferEngineStats {
  uint64_t stream_waits = 0;        // GPU event waits made
  uint64_t skipped_waits = 0;       // waits not needed (already complete)
  uint64_t custom_ops = 0;
  uint64_t batches = 0;             // online batches closed
  uint64_t batch_waits = 0;         // cross-lane waits they needed
};

class TransferEngine {
 public:
  // `background`: what the background lane drives (none: the lane is unavailable).
  explicit TransferEngine(TransferBackend& backend, ArbiterConfig config = {}, BackgroundDevice* background = nullptr);

  // Compiles `pass`, checks the program is acyclic and its issue windows consistent; false (and error()) otherwise.
  bool compile_pass(const PassDescription& pass);
  // A program compiled elsewhere (checked the same way).
  bool load_program(FenceProgram program);
  const std::string& error() const { return error_; }
  const FenceProgram& program() const { return program_; }
  const TransferArbiter& arbiter() const { return arbiter_; }
  const TransferEngineStats& stats() const { return stats_; }

  void on_step_begin(int step);
  void wait_critical_for_compute(int step);
  void on_step_end(int step);
  void finish_pass();
  // Polls completions and issues what the arbiter allows; true when anything changed.
  bool pump();

  void register_external_offer(int offer);
  // A critical host-to-device copy issued now (ahead of compiled pulls not yet issued), after `after` (runtime tokens).
  TransferToken run_now(const std::vector<FenceRef>& after, const CustomCopy& copy);
  // A device-to-host copy issued now on the D2H lane (under the critical hold, as run_now), after `after`.
  TransferToken submit_d2h(const std::vector<FenceRef>& after, const CustomCopy& copy);
  // A device-to-device move through a pinned bounce: `d2h` on the D2H lane, then `h2d` on the critical lane.
  TransferToken submit_bounced_d2d(const std::vector<FenceRef>& after, const CustomCopy& d2h, const CustomCopy& h2d);
  bool done(TransferToken token);
  bool done(FenceRef runtime_token);

  // The runtime token of a compiled op once issued (a background op: its last chunk); invalid before.
  FenceRef token_of(uint32_t op) const { return op < tokens_.size() ? tokens_[op] : FenceRef{}; }

  // ---- Online batches (kH2DCritical: promotions, relocations, bounces; kD2H: evictions) ----
  // Before the caller issues copies touching `accesses` on `lane`: the lane's stream waits for the latest pending batch
  // of the other lane they conflict with (none when complete or already waited for).
  void order_batch(FenceStream lane, const std::vector<ArenaAccess>& accesses);
  // After it issued them: the batch's token, recorded behind them.
  FenceRef close_batch(FenceStream lane, const std::vector<ArenaAccess>& accesses);
  // Host work that may run only once batch `batch` completed (in issue order with its lane's other work).  With
  // `on_recover`, recover() still runs it when the batch verifiably completed.  Throws for a completed or unknown batch.
  void defer(FenceRef batch, std::function<void()> work, bool on_recover = false);
  // The latest batch of `lane` at or before `mark` with deferred work (invalid: none), to complete before the host
  // depends on that work (the pinned room a promotion's source frees).
  FenceRef deferred_through(FenceStream lane, FenceRef mark) const;
  // The latest batch closed on `lane` (invalid: none).
  FenceRef last_batch(FenceStream lane) const;
  // Blocks until `token` completed, retiring (and running the deferred work of) everything before it.
  void wait(FenceRef token);
  // Blocks until `lane`'s stream drained (a bounce or host staging is reused next); retires all its batches.
  void sync(FenceStream lane);
  void settle();
  // After a failure, with the streams drained: runs the on_recover work of the batches that verifiably completed,
  // forgets the rest and every in-flight token.  Never throws.
  void recover() noexcept;
  size_t deferred_count() const;

  BackgroundLane& background() { return background_; }
  const BackgroundLane& background() const { return background_; }
  // Critical copies being issued (StepExecutor's pulls): the background lane holds back its chunks.
  BackgroundLane::CriticalHold hold_critical() noexcept { return background_.hold_critical(); }
  // Later work on GPU lane `waiter` follows every copy the background lane issued (the lane idle: drained).
  void order_after_background(FenceStream waiter) { background_.order_after(waiter); }

 private:
  struct InFlight {
    FenceRef token;
    uint32_t op = ~uint32_t(0);  // ~0: a custom op
    enum Kind : uint8_t { kOp, kChunk, kLastChunk, kHostPhase, kCompute, kCustom, kBatch } kind = kOp;
  };
  struct Deferred {
    uint32_t seq = 0;
    std::function<void()> work;
    bool on_recover = false;
  };
  struct BatchLane {
    RangeReaders touched;  // the latest batch reading or writing each byte
    RangeReaders written;  // the latest batch writing each byte
    uint32_t last = 0;     // the latest batch closed
    uint32_t waited_on_other = 0;  // the latest batch of the other lane this lane's stream already waits for
    std::deque<Deferred> deferred;
  };
  static size_t batch_lane(FenceStream s);
  static FenceStream other_batch_stream(FenceStream s);
  void run_deferred(FenceRef token);
  void forget_batches_if_idle();
  FenceRef next_token(FenceStream s);
  void perform(const ArbiterAction& a);
  void make_waits(FenceStream waiter, uint32_t op);
  void await_tokens(FenceStream waiter, const std::vector<FenceRef>& after);
  // A custom op on GPU lane `s` after `after`, its token taken only once the backend enqueued it (a copy that throws
  // leaves no token behind that nothing would ever complete).
  FenceRef issue_custom(FenceStream s, const std::vector<FenceRef>& after, const CustomCopy& copy);
  bool program_in_flight() const;  // a compiled op, chunk, host phase or compute step still in flight
  bool poll();
  void retire(const InFlight& f);
  FenceRef hint() const;
  bool anything_in_flight() const;
  void block(FenceRef hint, const char* where);
  bool reset_program(FenceProgram program);

  TransferBackend& backend_;
  ArbiterConfig config_;
  FenceProgram program_;
  TransferArbiter arbiter_;
  std::string error_;
  std::vector<FenceRef> tokens_;
  std::array<uint32_t, kFenceStreamCount> next_seq_{};
  std::array<std::deque<InFlight>, kFenceStreamCount> gpu_in_flight_;  // per GPU stream, issue order
  std::vector<InFlight> host_in_flight_;
  // The latest runtime token per stream seen complete: every stream completes in its order (GPU streams are FIFO, a
  // host lane runs one op at a time, and background host phases, which take the kExternal stream's runtime tokens,
  // one at a time).
  std::array<uint32_t, kFenceStreamCount> completed_through_{};
  std::vector<char> compute_waited_;
  TransferEngineStats stats_;
  std::array<BatchLane, 2> batches_;
  BackgroundLane background_;
};

}  // namespace flyx::cuda::paged
