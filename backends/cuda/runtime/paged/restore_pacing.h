// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// How background decode-restore copies (the tail-of-pass preload: phase_copies.cpp) share the host-to-device link with
// the critical pulls a prefill's next step waits for (StepExecutor), in plain C++ (tested without a GPU:
// tests/backends/cuda/runtime/paged/restore_pacing_test.cpp).  MEMORY_SCHEDULE.md §3: issue first what blocks the
// nearest compute; cut long copies into chunks and bound what is queued ahead, so that no future copy holds up a copy
// needed now.
//
// - Chunks: a copy engine takes copies in the order they reach it, whichever stream they come from, so a critical pull
//   issued behind a background chunk waits for that chunk.  A chunk is what the link moves in a latency budget
//   (restore_chunk_bytes), from the link rate the restore measures on its own chunks (LinkRateMeter): a fast link takes
//   long chunks (few launches), a slow one short chunks (the same wait).  At most two chunks are queued at once (the
//   worker paces itself on the older one), so a critical pull waits for at most two budgets.
// - Gate: a critical pull being issued holds CriticalTransferGate; a background chunk is issued only when none does, so
//   a pull and a chunk issued at the same moment reach the engine pull first.
// - Order: the restore's own jobs leave its queue critical first, then by earliest deadline step, then in the order
//   they came (transfer_before; push_by_deadline).
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <thread>

namespace flyx::cuda::paged {

// ---- Chunk size --------------------------------------------------------------------------------------------------
// The longest a critical pull should wait behind one background chunk: a fraction of a prefill step at any context the
// tail preload runs beside (it runs only beside passes long enough to stream weights), on any GPU.
inline constexpr double kRestoreLatencyBudgetMs = 2.0;
// A chunk's bounds, in allocation granules (the device pool's: the driver's VMM granularity): at least one (a shorter
// copy costs its launch more than it moves), at most 64 (the old fixed 128 MiB pacing burst at a 2 MiB granule: no
// link pays more launches than before), 8 while the link is unmeasured (HostTransferEngine's 16 MiB ring chunk at a
// 2 MiB granule: what a staged copy already takes).
inline constexpr size_t kRestoreMinGranules = 1;
inline constexpr size_t kRestoreMaxGranules = 64;
inline constexpr size_t kRestoreFallbackGranules = 8;

struct RestoreChunking {
  size_t granule = 0;
  size_t min_chunk = 0, max_chunk = 0, fallback = 0;
};
inline RestoreChunking restore_chunking(size_t granule) {
  const size_t g = std::max<size_t>(granule, 1);
  return {g, g * kRestoreMinGranules, g * kRestoreMaxGranules, g * kRestoreFallbackGranules};
}

// The bytes a background chunk takes: what the link moves in budget_ms (link_bytes_per_ms: bytes a millisecond, 0 or
// less: unmeasured), rounded down to whole granules, within [min_chunk, max_chunk]; c.fallback while the link is
// unmeasured.
inline size_t restore_chunk_bytes(double link_bytes_per_ms, double budget_ms, const RestoreChunking& c) {
  if (!(link_bytes_per_ms > 0) || !(budget_ms > 0)) return std::clamp(c.fallback, c.min_chunk, c.max_chunk);
  const double want = link_bytes_per_ms * budget_ms;
  if (want >= double(c.max_chunk)) return c.max_chunk;
  const size_t whole = size_t(want) / c.granule * c.granule;
  return std::clamp(whole, c.min_chunk, c.max_chunk);
}

// ---- Measured link rate ------------------------------------------------------------------------------------------
// The host-to-device rate the restore's chunks see (their bytes over their event-timed copy, which includes waiting
// for other streams' copies on the engine: the share left to the restore), as a moving average.  Copies shorter than
// `min_bytes` (the launch dominates) are not counted.  Written and read by the restore's own thread.
class LinkRateMeter {
 public:
  explicit LinkRateMeter(size_t min_bytes = 0) : min_bytes_(min_bytes) {}
  void add(size_t bytes, double ms) noexcept {
    if (bytes == 0 || bytes < min_bytes_ || !(ms > 0)) return;
    const double sample = double(bytes) / ms;
    rate_ = samples_ == 0 ? sample : rate_ + kWeight * (sample - rate_);
    ++samples_;
  }
  double bytes_per_ms() const noexcept { return rate_; }  // 0 until a copy is measured
  uint64_t samples() const noexcept { return samples_; }

 private:
  static constexpr double kWeight = 0.25;
  size_t min_bytes_ = 0;
  double rate_ = 0;
  uint64_t samples_ = 0;
};

// ---- Critical pulls first ----------------------------------------------------------------------------------------
// Held while a critical pull's copies are being issued (StepExecutor's pull_for_next and pull_before_first: a few
// microseconds of cudaMemcpyAsync calls); the restore issues no chunk while any is held.  One relaxed-cost atomic per
// pull on the prefill path; decode rounds issue no pulls and never touch it.
class CriticalTransferGate {
 public:
  class Hold {
   public:
    explicit Hold(CriticalTransferGate* g) noexcept : g_(g) {
      if (g_) g_->held_.fetch_add(1, std::memory_order_acq_rel);
    }
    ~Hold() {
      if (g_) g_->held_.fetch_sub(1, std::memory_order_acq_rel);
    }
    Hold(const Hold&) = delete;
    Hold& operator=(const Hold&) = delete;

   private:
    CriticalTransferGate* g_;
  };
  bool held() const noexcept { return held_.load(std::memory_order_acquire) > 0; }
  // The restore's side: waits (yielding the core) while a pull is being issued; the nanoseconds it waited (0: none).
  uint64_t wait_clear() const noexcept {
    if (!held()) return 0;
    const auto t0 = std::chrono::steady_clock::now();
    while (held()) std::this_thread::yield();
    const auto waited = std::chrono::steady_clock::now() - t0;
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(waited).count());
  }

 private:
  std::atomic<int> held_{0};
};

// What the restore's chunks did, for the verbose report and tests (written by its thread, read after it drained).
struct RestoreTelemetry {
  std::atomic<uint64_t> chunks{0}, bytes{0};
  std::atomic<uint64_t> gate_waits{0}, gate_wait_ns{0};  // chunks held back while a critical pull was being issued
  std::atomic<uint64_t> pace_waits{0}, pace_wait_ns{0};  // waits for the older of the two chunks in flight
  std::atomic<uint64_t> chunk_bytes{0};                  // the chunk size last used
  std::atomic<uint64_t> link_bytes_per_ms{0};            // the link rate last measured (0: unmeasured)
  void reset() noexcept {
    for (auto* a : {&chunks, &bytes, &gate_waits, &gate_wait_ns, &pace_waits, &pace_wait_ns, &chunk_bytes,
                    &link_bytes_per_ms})
      a->store(0, std::memory_order_relaxed);
  }
};

// ---- Order of the restore's own jobs -----------------------------------------------------------------------------
// A transfer's place: critical (an imminent compute waits for it) before background, then the earliest deadline step,
// then the order of arrival.
struct TransferTicket {
  bool critical = false;
  int deadline_step = 0;
  uint64_t seq = 0;
};
inline bool transfer_before(const TransferTicket& a, const TransferTicket& b) noexcept {
  if (a.critical != b.critical) return a.critical;
  if (a.deadline_step != b.deadline_step) return a.deadline_step < b.deadline_step;
  return a.seq < b.seq;
}
// Inserts `job` (with a `ticket` member) into `q`, kept in transfer_before order: after every job not after it, so
// jobs of the same class and deadline stay in arrival order.
template <class Job>
void push_by_deadline(std::deque<Job>& q, Job job) {
  const auto at = std::upper_bound(q.begin(), q.end(), job, [](const Job& a, const Job& b) {
    return transfer_before(a.ticket, b.ticket);
  });
  q.insert(at, std::move(job));
}

}  // namespace flyx::cuda::paged
