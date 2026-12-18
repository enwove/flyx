// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Which transfer of a FenceProgram goes next, in plain C++ (no CUDA; tested without a GPU:
// tests/backends/cuda/runtime/paged/fence_program_test.cpp).  TransferEngine asks after every step boundary and every
// completion; only the head of each lane is ever looked at (O(1) per lane), and a lane is never reordered.
//
// - Issue rule.  An op is issued (a GPU copy enqueued) or started (a host copy) only inside its window, at its lane's
//   head, once every GPU op it waits for was issued (its event recorded: a wait on an event not yet recorded would be a
//   silent no-op) and every host op or external offer it waits for completed; host work (a host op, a background
//   restore's host phase) also waits for the completion of the GPU ops it depends on (an eviction writing the host copy
//   a restore reads; the staging-ring slot's previous reader).  A host lane runs one op at a time.
// - Host-to-device.  kH2DCritical first, always.  kH2DBackground (the tail restores) goes only while no critical pull is
//   in flight, in chunks (ArbiterConfig::background_chunk_bytes: what the link moves in restore_pacing.h's 2 ms budget)
//   with at most two in flight, so a pull issued behind them waits for two chunks at most.  A background op a critical
//   op depends on (a tail restore a later pull overwrites) inherited criticality and goes regardless.
// - Device-to-host.  A critical eviction or write-back (one a pull or a compute waits for) before host work.
// - CPU memcpy pool.  kCpuStage before kCpuDrain before a pageable tail restore's host phase.
#pragma once

#include "backends/cuda/runtime/paged/fence_program.h"
#include "backends/cuda/runtime/paged/restore_pacing.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace flyx::cuda::paged {

struct ArbiterConfig {
  int max_background_chunks = 2;     // background chunks in flight at once
  size_t background_chunk_bytes = 0;  // 0: a background op goes whole
  int cpu_pool_slots = 1;            // host copies (stage, drain, restore host phase) at once
};

// ---- Byte ranges shared by two FIFO lanes (TransferEngine's online batches) ----------------------------------------
// The latest batch reading or writing each byte of a device arena: a wait on one batch of a FIFO lane covers every
// earlier one of that lane, so only the latest matters.  Splits only at a new range's endpoints.
class RangeReaders {
 public:
  void read(size_t lo, size_t bytes, int64_t seq) {
    if (!bytes) return;
    const size_t hi = end(lo, bytes);
    auto after = readers_.upper_bound(hi);
    const int64_t prior = after == readers_.begin() ? -1 : std::prev(after)->second;
    auto first = readers_.lower_bound(lo);
    readers_.erase(first, after);
    readers_.emplace_hint(after, lo, seq);
    readers_.emplace_hint(after, hi, prior);
  }
  // The latest batch touching [lo, lo + bytes) (-1: none).
  int64_t before_write(size_t lo, size_t bytes) const {
    if (!bytes) return -1;
    const size_t hi = end(lo, bytes);
    auto it = readers_.upper_bound(lo);
    int64_t seq = it == readers_.begin() ? -1 : std::prev(it)->second;
    for (; it != readers_.end() && it->first < hi; ++it) seq = std::max(seq, it->second);
    return seq;
  }
  void clear() noexcept { readers_.clear(); }
  bool empty() const noexcept { return readers_.empty(); }

 private:
  static size_t end(size_t lo, size_t bytes) {
    if (bytes > std::numeric_limits<size_t>::max() - lo) throw std::out_of_range("arena range overflow");
    return lo + bytes;
  }
  std::map<size_t, int64_t> readers_;
};

// One access of an online batch to the device arena.
struct ArenaAccess {
  size_t lo = 0;
  size_t bytes = 0;
  bool write = false;
};

// The background chunk: what a link of `link_bytes_per_ms` moves in the restore latency budget (2 ms), in whole
// granules (restore_pacing.h).
inline size_t background_chunk_bytes(double link_bytes_per_ms, size_t granule) {
  return restore_chunk_bytes(link_bytes_per_ms, kRestoreLatencyBudgetMs, restore_chunking(granule));
}

enum class ArbiterActionKind : uint8_t {
  kNone,
  kIssue,           // enqueue a GPU lane op whole
  kIssueChunk,      // enqueue the next chunk of the background lane's head
  kStartHost,       // start a host lane op
  kStartHostPhase,  // start a background op's host phase (pageable source into a pinned bounce)
};

struct ArbiterAction {
  ArbiterActionKind kind = ArbiterActionKind::kNone;
  uint32_t op = 0;
  size_t chunk_lo = 0, chunk_bytes = 0;
  bool first_chunk = false, last_chunk = false;
  explicit operator bool() const { return kind != ArbiterActionKind::kNone; }
};

struct ArbiterStats {
  uint64_t issued[kFenceStreamCount] = {};
  uint64_t background_chunks = 0;
  int max_background_in_flight = 0;
  uint64_t background_beside_critical = 0;  // chunks issued while a critical pull was in flight (inherited only)
  uint64_t cpu_pool_grants[3] = {};          // stage, drain, restore host phase
};

class TransferArbiter {
 public:
  TransferArbiter() = default;
  TransferArbiter(const FenceProgram* program, ArbiterConfig config) { reset(program, config); }

  void reset(const FenceProgram* program, ArbiterConfig config) {
    p_ = program;
    cfg_ = config;
    if (cfg_.max_background_chunks < 1) cfg_.max_background_chunks = 1;
    if (cfg_.cpu_pool_slots < 1) cfg_.cpu_pool_slots = 1;
    const size_t n = p_ ? p_->ops.size() : 0;
    state_.assign(n, kPending);
    head_.fill(0);
    in_flight_.fill(0);
    window_ = -1;
    offers_.assign(p_ ? size_t(p_->num_offers) : 0, 0);
    bg_ = {};
    cpu_busy_ = 0;
    custom_critical_ = 0;
    stats_ = {};
    remaining_ = 0;
    for (uint32_t i = 0; i < n; ++i)
      if (p_->ops[i].stream != FenceStream::kExternal) ++remaining_;
  }

  const FenceProgram& program() const { return *p_; }
  int window() const { return window_; }
  void open_window(int w) { window_ = std::max(window_, w); }
  // Critical host-to-device work outside the program (TransferEngine::run_now) in flight: background waits for it too.
  void custom_critical(int delta) { custom_critical_ += delta; }

  void register_external_offer(int offer) {
    if (offer < 0 || size_t(offer) >= offers_.size()) throw std::out_of_range("transfer arbiter: no such offer");
    offers_[size_t(offer)] = 1;
  }
  bool offer_registered(int offer) const { return offers_.at(size_t(offer)) != 0; }

  bool issued(uint32_t op) const { return state_[op] >= kIssued; }
  bool completed(uint32_t op) const {
    const FenceOp& o = p_->ops[op];
    if (o.kind == FenceOpKind::kOffer) return offers_[o.seq - 1] != 0;
    return state_[op] == kComplete;
  }
  bool all_complete() const { return remaining_ == 0; }
  size_t in_flight(FenceStream s) const { return in_flight_[size_t(s)]; }
  int background_in_flight() const { return bg_.chunks_in_flight; }
  const ArbiterStats& stats() const { return stats_; }

  // The waits of `op` are satisfied for issuing it (GPU op) or starting it (host op, or a background op's host phase:
  // the CPU reads what the GPU ops it waits for write, so they must have completed, not only been issued).
  bool deps_ready(uint32_t op, bool on_host = false) const {
    const FenceOp& o = p_->ops[op];
    const bool host_op = on_host || stream_on_host(o.stream);
    for (const FenceRef& w : o.waits) {
      const uint32_t t = p_->index(w);
      const bool need_complete = host_op || stream_on_host(w.stream);
      if (need_complete ? !completed(t) : !issued(t)) return false;
    }
    if (o.ring_wait.valid() && !completed(p_->index(o.ring_wait))) return false;
    return true;
  }

  // compute(step)'s waits may be made: its window is open, the previous step's token recorded, its dependencies ready.
  bool compute_ready(int step) const {
    if (window_ < 2 * step) return false;
    if (step > 0 && !issued(p_->compute_op[size_t(step) - 1])) return false;
    return deps_ready(p_->compute_op[size_t(step)]);
  }
  void compute_issued(int step) { mark_issued(p_->compute_op[size_t(step)]); }
  void compute_complete(int step) { complete(p_->compute_op[size_t(step)]); }

  // The next thing to do, recorded as done (issued or started); kNone when nothing may go now.
  ArbiterAction next() {
    if (!p_) return {};
    // 1. Critical pulls.
    if (ArbiterAction a = try_gpu(FenceStream::kH2DCritical)) return a;
    // 2. Device-to-host a critical op waits for.
    if (head_critical(FenceStream::kD2H))
      if (ArbiterAction a = try_gpu(FenceStream::kD2H)) return a;
    // 3. Disk reads (their own thread).
    if (ArbiterAction a = try_host(FenceStream::kDisk, -1)) return a;
    // 4. The CPU memcpy pool: stage > drain > restore host phase.
    if (cpu_busy_ < cfg_.cpu_pool_slots) {
      if (ArbiterAction a = try_host(FenceStream::kCpuStage, 0)) return a;
      if (ArbiterAction a = try_host(FenceStream::kCpuDrain, 1)) return a;
      if (ArbiterAction a = try_background_host_phase()) return a;
    }
    // 5. The rest of device-to-host.
    if (ArbiterAction a = try_gpu(FenceStream::kD2H)) return a;
    // 6. Background restores, paced.
    return try_background_chunk();
  }

  // Completions.  GPU lane ops complete in their lane's order.
  void complete(uint32_t op) {
    const FenceOp& o = p_->ops[op];
    if (state_[op] != kIssued) throw std::logic_error("transfer arbiter: completion of an op not in flight");
    state_[op] = kComplete;
    --remaining_;
    --in_flight_[size_t(o.stream)];
    if (o.stream == FenceStream::kCpuStage || o.stream == FenceStream::kCpuDrain) --cpu_busy_;
  }
  void chunk_complete(uint32_t op, bool last) {
    if (bg_.chunks_in_flight <= 0) throw std::logic_error("transfer arbiter: chunk completion with none in flight");
    --bg_.chunks_in_flight;
    if (last) complete(op);
  }
  void host_phase_complete(uint32_t op) {
    if (bg_.phase_op != op || bg_.phase != kPhaseRunning)
      throw std::logic_error("transfer arbiter: host phase completion of an op not in its host phase");
    bg_.phase = kPhaseDone;
    --cpu_busy_;
  }

 private:
  enum State : uint8_t { kPending = 0, kIssued = 1, kComplete = 2 };
  enum Phase : uint8_t { kPhaseNone, kPhaseRunning, kPhaseDone };

  bool has_head(FenceStream s) const { return head_[size_t(s)] < p_->stream_ops[size_t(s)].size(); }
  uint32_t head(FenceStream s) const { return p_->stream_ops[size_t(s)][head_[size_t(s)]]; }
  bool head_critical(FenceStream s) const { return has_head(s) && p_->ops[head(s)].critical; }
  bool in_window(uint32_t op) const { return p_->ops[op].window <= window_; }

  void mark_issued(uint32_t op) {
    const FenceOp& o = p_->ops[op];
    if (state_[op] != kPending) throw std::logic_error("transfer arbiter: op issued twice");
    if (stream_is_fifo(o.stream) && head(o.stream) != op) throw std::logic_error("transfer arbiter: lane reordered");
    state_[op] = kIssued;
    ++head_[size_t(o.stream)];
    ++in_flight_[size_t(o.stream)];
    ++stats_.issued[size_t(o.stream)];
  }

  ArbiterAction try_gpu(FenceStream s) {
    if (!has_head(s)) return {};
    const uint32_t op = head(s);
    if (!in_window(op) || !deps_ready(op)) return {};
    mark_issued(op);
    return {ArbiterActionKind::kIssue, op, 0, p_->ops[op].bytes, true, true};
  }

  // pool: -1 own thread, 0 stage, 1 drain (CPU memcpy pool classes)
  ArbiterAction try_host(FenceStream s, int pool) {
    if (!has_head(s) || in_flight_[size_t(s)] > 0) return {};
    const uint32_t op = head(s);
    if (!in_window(op) || !deps_ready(op)) return {};
    mark_issued(op);
    if (pool >= 0) {
      ++cpu_busy_;
      ++stats_.cpu_pool_grants[pool];
    }
    return {ArbiterActionKind::kStartHost, op, 0, p_->ops[op].bytes, true, true};
  }

  ArbiterAction try_background_host_phase() {
    const FenceStream s = FenceStream::kH2DBackground;
    if (!has_head(s)) return {};
    const uint32_t op = head(s);
    const FenceOp& o = p_->ops[op];
    if (!o.host_phase || !in_window(op) || !deps_ready(op, /*on_host=*/true)) return {};
    if (bg_.phase_op == op && bg_.phase != kPhaseNone) return {};
    bg_.phase_op = op;
    bg_.phase = kPhaseRunning;
    ++cpu_busy_;
    ++stats_.cpu_pool_grants[2];
    return {ArbiterActionKind::kStartHostPhase, op, 0, o.bytes, false, false};
  }

  ArbiterAction try_background_chunk() {
    const FenceStream s = FenceStream::kH2DBackground;
    if (!has_head(s) || bg_.chunks_in_flight >= cfg_.max_background_chunks) return {};
    const uint32_t op = head(s);
    const FenceOp& o = p_->ops[op];
    if (!in_window(op) || !deps_ready(op)) return {};
    if (o.host_phase && !(bg_.phase_op == op && bg_.phase == kPhaseDone)) return {};
    const bool critical_busy = in_flight_[size_t(FenceStream::kH2DCritical)] > 0 || custom_critical_ > 0;
    if (critical_busy && !o.critical) return {};
    if (bg_.op != op) {
      bg_.op = op;
      bg_.next = 0;
    }
    const size_t chunk = cfg_.background_chunk_bytes ? cfg_.background_chunk_bytes : std::max<size_t>(o.bytes, 1);
    ArbiterAction a{ArbiterActionKind::kIssueChunk, op, bg_.next, std::min(chunk, o.bytes - bg_.next), bg_.next == 0,
                    false};
    bg_.next += a.chunk_bytes;
    a.last_chunk = bg_.next >= o.bytes;
    if (a.last_chunk) {
      mark_issued(op);  // dependents may wait for it once its last chunk is enqueued
      bg_.op = ~uint32_t(0);
    }
    ++bg_.chunks_in_flight;
    ++stats_.background_chunks;
    stats_.max_background_in_flight = std::max(stats_.max_background_in_flight, bg_.chunks_in_flight);
    if (critical_busy) ++stats_.background_beside_critical;
    return a;
  }

  const FenceProgram* p_ = nullptr;
  ArbiterConfig cfg_;
  std::vector<uint8_t> state_;
  std::array<size_t, kFenceStreamCount> head_{};
  std::array<size_t, kFenceStreamCount> in_flight_{};
  int window_ = -1;
  std::vector<uint8_t> offers_;
  struct Background {
    uint32_t op = ~uint32_t(0);  // the op being chunked
    size_t next = 0;             // its next chunk's offset
    int chunks_in_flight = 0;
    uint32_t phase_op = ~uint32_t(0);
    Phase phase = kPhaseNone;
  } bg_;
  int cpu_busy_ = 0;
  int custom_critical_ = 0;
  size_t remaining_ = 0;
  ArbiterStats stats_;
};

}  // namespace flyx::cuda::paged
