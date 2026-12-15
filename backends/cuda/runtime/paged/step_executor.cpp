// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/step_executor.h"

#include "backends/cuda/runtime/paged/host_copy.h"
#include "backends/cuda/runtime/paged/vmm.h"
#include "backends/cuda/runtime/working_set.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>

namespace flyx::cuda::paged {

size_t compute_stage_ring_bytes(const StepLists& lists) {
  size_t max_piece = 0;
  for (const auto& p : lists.stage_before_first) max_piece = std::max(max_piece, p.bytes);
  for (const auto& st : lists.steps)
    for (const auto& p : st.stage) max_piece = std::max(max_piece, p.bytes);
  if (max_piece == 0) return 0;

  const size_t align = max_piece >= 256 ? 256 : 1;
  auto align_up = [&](size_t v) -> size_t { return align == 1 ? v : ((v + align - 1) & ~(align - 1)); };

  const int ring_slots = std::max(1, lists.pull_ahead) + 1;
  auto slot_for = [&](int64_t issuer) -> int {
    int64_t s = issuer % ring_slots;
    return int(s < 0 ? s + ring_slots : s);
  };

  enum class OpKind : uint8_t { alloc, tag, reclaim };
  struct Op {
    OpKind kind;
    int id = 0;
    size_t len = 0;
    int slot = -1;
  };
  struct StageKey {
    int object = -1;
    int slice = 0;
    size_t offset = 0;
    size_t bytes = 0;
    bool operator==(const StageKey& o) const = default;
  };
  struct StageKeyHash {
    size_t operator()(const StageKey& k) const noexcept {
      uint64_t h = uint64_t(uint32_t(k.object)) * 11400714819323198485ull;
      h ^= uint64_t(uint32_t(k.slice)) * 14029467366897019727ull;
      h ^= uint64_t(k.offset) * 1609587929392839161ull;
      h ^= uint64_t(k.bytes) * 9650029242287828579ull;
      return size_t(h ^ (h >> 33));
    }
  };

  std::vector<Op> ops;
  std::unordered_map<StageKey, std::deque<int>, StageKeyHash> pending;
  std::unordered_set<int> staged_objs;
  std::vector<size_t> alloc_len;
  std::vector<int> alloc_slot;
  std::vector<uint8_t> alloc_released;
  size_t live_now = 0;
  size_t peak_live = 0;
  size_t front_idx = 0;

  auto emit_stage = [&](const std::vector<StepPiece>& pieces) {
    for (const auto& p : pieces) {
      if (p.bytes == 0) continue;
      const size_t len = align_up(p.bytes);
      const int id = int(alloc_len.size());
      alloc_len.push_back(len);
      alloc_slot.push_back(-1);
      alloc_released.push_back(0);
      staged_objs.insert(p.object);
      pending[{p.object, p.slice, p.offset, p.bytes}].push_back(id);
      ops.push_back({OpKind::alloc, id, len, -1});
      live_now += len;
      peak_live = std::max(peak_live, live_now);
    }
  };
  auto emit_pull = [&](const std::vector<StepPiece>& pieces, int slot) {
    if (pending.empty()) return;
    for (const auto& p : pieces) {
      if (p.bytes == 0 || staged_objs.count(p.object) == 0) continue;
      auto it = pending.find({p.object, p.slice, p.offset, p.bytes});
      if (it != pending.end() && !it->second.empty()) {
        const int aid = it->second.front();
        it->second.pop_front();
        if (it->second.empty()) pending.erase(it);
        alloc_slot[size_t(aid)] = slot;
        ops.push_back({OpKind::tag, aid, 0, slot});
      }
    }
  };
  auto emit_reclaim = [&](int slot) {
    ops.push_back({OpKind::reclaim, 0, 0, slot});
    for (size_t i = front_idx; i < alloc_len.size(); ++i) {
      if (alloc_slot[i] == slot) alloc_released[i] = 1;
    }
    while (front_idx < alloc_len.size() && alloc_released[front_idx] != 0) {
      live_now -= alloc_len[front_idx];
      ++front_idx;
    }
  };

  const int ahead = std::max(1, lists.pull_ahead);
  emit_stage(lists.stage_before_first);
  emit_pull(lists.pull_before_first, slot_for(-1));
  for (size_t s = 0; s < lists.steps.size(); ++s) {
    const int64_t done_issuer = int64_t(s) - int64_t(ahead);
    if (done_issuer >= -1) emit_reclaim(slot_for(done_issuer));
    const int cur = slot_for(int64_t(s));
    emit_stage(lists.steps[s].stage);
    emit_pull(lists.steps[s].pull_for_next, cur);
  }

  const size_t max_piece_aligned = align_up(max_piece);
  const size_t lo = std::max(size_t(ring_slots) * max_piece_aligned, peak_live);
  size_t hi = std::max(lo, peak_live + 2 * max_piece_aligned);

  struct LiveSpan {
    size_t off = 0;
    int slot = -1;
    bool released = false;
  };
  auto fits = [&](size_t cap) -> bool {
    std::vector<LiveSpan> spans(alloc_len.size());
    size_t f = 0, n_alloc = 0;
    size_t head = 0, tail = 0;
    for (const Op& op : ops) {
      if (op.kind == OpKind::alloc) {
        const size_t len = op.len;
        if (f == n_alloc) {
          head = 0;
          tail = 0;
        }
        size_t off = 0;
        if (tail >= head) {
          if (cap - tail >= len) {
            off = tail;
            tail += len;
          } else if (head >= len) {
            off = 0;
            tail = len;
          } else {
            return false;
          }
        } else {
          if (head - tail >= len) {
            off = tail;
            tail += len;
          } else {
            return false;
          }
        }
        spans[size_t(op.id)] = {off, -1, false};
        ++n_alloc;
      } else if (op.kind == OpKind::tag) {
        spans[size_t(op.id)].slot = op.slot;
      } else {
        for (size_t i = f; i < n_alloc; ++i) {
          if (spans[i].slot == op.slot) spans[i].released = true;
        }
        while (f < n_alloc && spans[f].released) ++f;
        head = (f == n_alloc) ? 0 : spans[f].off;
        if (f == n_alloc) tail = 0;
      }
    }
    return true;
  };

  if (fits(lo)) return lo;
  while (!fits(hi)) hi *= 2;
  size_t l = align == 1 ? lo : (lo / align);
  size_t h = align == 1 ? hi : ((hi + align - 1) / align);
  while (l < h) {
    const size_t mid = l + (h - l) / 2;
    if (fits(mid * align)) h = mid;
    else l = mid + 1;
  }
  const size_t res = h * align;
  if (!fits(res)) {
    throw std::logic_error("paged compute_stage_ring_bytes: binary search result (" + std::to_string(res) +
                           " B) does not fit ring schedule");
  }
  return res;
}

StepExecutor::StepExecutor(ObjectTable& table, HostTransferEngine* transfer_engine) : table_(table) {
  if (transfer_engine) {
    transfer_engine_ = transfer_engine;
  } else {
    owned_transfer_engine_ = std::make_unique<HostTransferEngine>();
    transfer_engine_ = owned_transfer_engine_.get();
  }
}

StepExecutor::~StepExecutor() {
  drain();
  try {
    release_stage_ring();
  } catch (...) {
  }
}

void StepExecutor::preallocate_stage_ring(const StepLists& lists, size_t max_bytes) {
  const size_t want = compute_stage_ring_bytes(lists);
  if (want == 0) return;
  size_t max_piece = 0;
  for (const auto& p : lists.stage_before_first) max_piece = std::max(max_piece, p.bytes);
  for (const auto& st : lists.steps)
    for (const auto& p : st.stage) max_piece = std::max(max_piece, p.bytes);
  stage_align_ = max_piece >= 256 ? 256 : 1;

  if (transfer_engine_->pass_stage_buf() && transfer_engine_->pass_stage_bytes() >= want) {
    stage_head_ = 0;
    stage_tail_ = 0;
    stage_live_.clear();
    return;
  }
  if (transfer_engine_->pass_stage_buf()) {
    drain_stage_workers();
    release_stage_ring();
  }
  size_t alloc_bytes = want;
  // For multi-hundred-MiB streaming rings, round up to a 64 MiB boundary with >= 32 MiB slack (clamped to
  // max_bytes) so slight prompt-length variations (e.g. 16384 -> 15810 rows) reuse the contiguous WC ring
  // without ~170 ms WDDM cudaFreeHost + cudaHostAlloc churn.
  if (want >= (size_t(64) << 20)) {
    constexpr size_t kSlack = size_t(32) << 20;
    constexpr size_t kRound = size_t(64) << 20;
    const size_t padded = ((want + kSlack + kRound - 1) / kRound) * kRound;
    alloc_bytes = (max_bytes >= want) ? std::min(padded, max_bytes) : want;
  }
  double alloc_ms = 0.0;
  (void)transfer_engine_->allocate_pass_stage_ring(alloc_bytes, &alloc_ms);
  if (trace_enabled_) {
    trace_stage_pool_alloc_ms_ += alloc_ms;
  }
  stage_head_ = 0;
  stage_tail_ = 0;
  stage_live_.clear();
}

void StepExecutor::ensure_stage_pool() {
  if (!lists_) return;
  const size_t want = compute_stage_ring_bytes(*lists_);
  if (want == 0) return;
  if (!transfer_engine_->pass_stage_buf() || transfer_engine_->pass_stage_bytes() < want) {
    preallocate_stage_ring(*lists_);
  }
  transfer_engine_->ensure_workers();
}

void StepExecutor::pop_released_stage_front() {
  while (!stage_live_.empty() && stage_live_.front().released) {
    stage_live_.pop_front();
  }
  if (stage_live_.empty()) {
    stage_head_ = 0;
    stage_tail_ = 0;
  } else {
    stage_head_ = stage_live_.front().off;
  }
}

void StepExecutor::reclaim_stage_slot(int slot) {
  bool any = false;
  for (auto& e : stage_live_) {
    if (e.pull_slot == slot) {
      e.released = true;
      any = true;
    }
  }
  if (any) pop_released_stage_front();
}

bool StepExecutor::try_alloc_stage_space(size_t aligned_len, size_t batch_rem_bytes, size_t* out_off) {
  const size_t cap = transfer_engine_->pass_stage_bytes();
  if (!transfer_engine_->pass_stage_buf() || aligned_len > cap) return false;
  if (stage_live_.empty()) {
    stage_head_ = 0;
    stage_tail_ = 0;
    *out_off = 0;
    stage_tail_ = aligned_len;
    return true;
  }
  // Ring is 100% full when live entries exist and tail has caught back up to head.
  if (stage_tail_ == stage_head_) return false;
  size_t cand = 0;
  size_t next_tail = 0;
  bool ok = false;
  if (stage_tail_ > stage_head_) {
    // Keep consecutive pieces of the same batch back-to-back in pass_stage_buf when pre-wrapping the whole batch
    // fits at [0, stage_head_), preserving H2D CoalescedCopy across staged expert groups.
    if (batch_rem_bytes > aligned_len && cap - stage_tail_ < batch_rem_bytes && stage_head_ >= batch_rem_bytes) {
      cand = 0;
      next_tail = aligned_len;
      ok = true;
    } else if (cap - stage_tail_ >= aligned_len) {
      cand = stage_tail_;
      next_tail = stage_tail_ + aligned_len;
      ok = true;
    } else if (stage_head_ >= aligned_len) {
      cand = 0;
      next_tail = aligned_len;
      ok = true;
    }
  } else if (stage_head_ - stage_tail_ >= aligned_len) {
    cand = stage_tail_;
    next_tail = stage_tail_ + aligned_len;
    ok = true;
  }
  if (!ok) return false;
  // Defensive ring invariant: never hand out a range overlapping any live staged slot.
  const size_t cand_end = cand + aligned_len;
  for (const auto& e : stage_live_) {
    if (cand < e.off + e.len && e.off < cand_end) return false;
  }
  *out_off = cand;
  stage_tail_ = next_tail;
  return true;
}

size_t StepExecutor::alloc_stage_space(size_t aligned_len, size_t batch_rem_bytes) {
  if (!transfer_engine_->pass_stage_buf() || aligned_len > transfer_engine_->pass_stage_bytes()) {
    throw std::runtime_error("paged StepExecutor::issue_stage: piece exceeds staging ring buffer");
  }
  size_t off = 0;
  if (try_alloc_stage_space(aligned_len, batch_rem_bytes, &off)) return off;
  reclaim_completed_pulls();
  while (!try_alloc_stage_space(aligned_len, batch_rem_bytes, &off)) {
    if (stage_live_.empty()) {
      throw std::runtime_error("paged StepExecutor::issue_stage: staging ring buffer exhausted");
    }
    const int wait_slot = stage_live_.front().pull_slot;
    if (wait_slot < 0) {
      throw std::runtime_error("paged StepExecutor::issue_stage: staging ring full of un-pulled staged pieces");
    }
    commit_pending_pull_clears(size_t(wait_slot));
  }
  return off;
}

void StepExecutor::build_stage_schedule(const StepLists& lists) {
  stage_schedule_.clear();
  stage_schedule_objs_.clear();
  stage_batch_rem_.clear();
  stage_schedule_pos_ = 0;
  stage_prefetched_pos_ = 0;

  // Any object written back during the pass cannot be staged before the step the walk emitted its stage;
  // read-only weight objects never appear in any write_back and can stream ahead as far as ring capacity allows.
  std::unordered_set<int> written_objs;
  for (const auto& st : lists.steps) {
    for (const auto& wb : st.write_back) {
      if (wb.bytes > 0) written_objs.insert(wb.object);
    }
  }

  // Map each staged piece (preserving min_step for write-back-dependent objects) and emit stage_schedule_ in exact
  // pull order (pull_before_first, then steps[0..N-1].pull_for_next). This aligns FIFO ring allocation with FIFO pull
  // consumption (preventing future-step pieces in stage_before_first from wedging ahead of current-step pieces) and
  // keeps CoalescedCopy pull runs contiguous inside stage_buf_.
  using PieceKey = std::tuple<int, int, size_t, size_t>;
  struct RawStageEntry {
    StepPiece piece;
    int min_step = -1;
    bool is_pageable = false;
    bool matched = false;
  };
  std::vector<RawStageEntry> raw_entries;
  std::map<PieceKey, std::deque<size_t>> raw_by_key;
  auto collect_stage = [&](const std::vector<StepPiece>& pieces, int step_idx) {
    for (const auto& p : pieces) {
      if (p.bytes == 0) continue;
      if (p.object < 0) throw std::invalid_argument("paged StepExecutor::issue_stage: negative object id");
      const auto& rec = table_.get(p.object);
      if (p.offset > rec.va_bytes || p.bytes > rec.va_bytes - p.offset)
        throw std::out_of_range("paged StepExecutor::issue_stage: range exceeds VA for " + rec.name);
      const int min_s = (written_objs.count(p.object) != 0) ? step_idx : -1;
      if (min_s < 0 && !rec.host_ptr())
        throw std::logic_error("paged StepExecutor::issue_stage: no host copy to stage for " + rec.name);
      const size_t idx = raw_entries.size();
      raw_entries.push_back({p, min_s, rec.host_pageable, false});
      raw_by_key[{p.object, p.slice, p.offset, p.bytes}].push_back(idx);
      stage_schedule_objs_.insert(p.object);
    }
  };
  collect_stage(lists.stage_before_first, -1);
  for (size_t s = 0; s < lists.steps.size(); ++s) {
    collect_stage(lists.steps[s].stage, int(s));
  }

  size_t next_batch = 0;
  auto match_pull_batch = [&](const std::vector<StepPiece>& pulls) {
    const size_t bid = next_batch++;
    for (const auto& p : pulls) {
      if (p.bytes == 0) continue;
      auto it = raw_by_key.find({p.object, p.slice, p.offset, p.bytes});
      if (it == raw_by_key.end() || it->second.empty()) continue;
      const size_t idx = it->second.front();
      it->second.pop_front();
      auto& re = raw_entries[idx];
      re.matched = true;
      stage_schedule_.push_back({re.piece, re.min_step, bid, re.is_pageable});
    }
  };
  match_pull_batch(lists.pull_before_first);
  for (size_t s = 0; s < lists.steps.size(); ++s) {
    match_pull_batch(lists.steps[s].pull_for_next);
  }
  const size_t orphan_bid = next_batch++;
  for (const auto& re : raw_entries) {
    if (!re.matched) stage_schedule_.push_back({re.piece, re.min_step, orphan_bid, re.is_pageable});
  }

  stage_batch_rem_.assign(stage_schedule_.size(), 0);
  for (size_t i = stage_schedule_.size(); i > 0; --i) {
    const size_t idx = i - 1;
    const size_t len = stage_align_ == 1 ? stage_schedule_[idx].piece.bytes
                                         : ((stage_schedule_[idx].piece.bytes + stage_align_ - 1) & ~(stage_align_ - 1));
    const bool same_next = (idx + 1 < stage_schedule_.size() &&
                            stage_schedule_[idx + 1].batch_id == stage_schedule_[idx].batch_id);
    stage_batch_rem_[idx] = len + (same_next ? stage_batch_rem_[idx + 1] : 0);
  }
}

size_t StepExecutor::coalesce_stage_run(size_t start_pos, size_t max_end, size_t* out_total_bytes) const {
  const auto& first = stage_schedule_[start_pos];
  const size_t aligned0 =
      stage_align_ == 1 ? first.piece.bytes : ((first.piece.bytes + stage_align_ - 1) & ~(stage_align_ - 1));
  *out_total_bytes = aligned0;
  // Coalesce read-only weight pieces (min_step < 0) whose host pointers are strictly contiguous inside the same
  // pageable HostSlab and whose byte sizes are exact multiples of stage_align_.
  if (first.min_step >= 0 || first.piece.bytes != aligned0 || start_pos + 1 >= max_end) return 1;
  const auto& rec0 = table_.get(first.piece.object);
  const uint8_t* const base_src = rec0.host_ptr() ? (rec0.host_ptr() + first.piece.offset) : nullptr;
  if (!base_src) return 1;
  const size_t max_run_bytes = std::max(aligned0, std::min(transfer_engine_->pass_stage_bytes() / 3, size_t(128) << 20));
  size_t total = aligned0;
  size_t count = 1;
  for (size_t idx = start_pos + 1; idx < max_end; ++idx) {
    const auto& next = stage_schedule_[idx];
    if (next.batch_id != first.batch_id || next.min_step >= 0) break;
    const size_t al =
        stage_align_ == 1 ? next.piece.bytes : ((next.piece.bytes + stage_align_ - 1) & ~(stage_align_ - 1));
    if (next.piece.bytes != al || total + al > max_run_bytes) break;
    const auto& nrec = table_.get(next.piece.object);
    if (!nrec.host_ptr() || (nrec.host_ptr() + next.piece.offset) != base_src + total) break;
    if (evict_bridge_ && !evict_bridge_->poll_evict_object_ready(next.piece.object)) break;
    total += al;
    ++count;
  }
  *out_total_bytes = total;
  return count;
}

void StepExecutor::submit_stage_copy(uint64_t seq, uint32_t ref_count, const uint8_t* src, uint8_t* dst,
                                     size_t bytes) {
  auto task = std::make_shared<HostTransferEngine::AsyncCopyTask>();
  task->src = src;
  task->dst = dst;
  task->bytes = bytes;
  task->dst_write_combined = true;
  task->time_origin = trace_pass_t0_;
  const size_t n_workers = transfer_engine_->worker_count();
  // DDR5 contention backoff (Design C):
  //   - Startup / DMA-idle: full worker stripes for lowest latency.
  //   - Active DMA + already buffered ahead (or active D2H write-back): throttle to 1 stripe so WC copy yields DDR5
  //     headroom to PCIe H2D/D2H DMA instead of collapsing GPU DMA under 4-thread contention.
  //   - Critical path during active H2D (nothing ready ahead): cap at 2 stripes (preserves full GPU PCIe bandwidth).
  bool dma_active = (wb_inflight_bytes_ > 0);
  if (!dma_active) {
    for (uint8_t p : pull_pending_) {
      if (p) {
        dma_active = true;
        break;
      }
    }
  }
  size_t ready_ahead = 0;
  {
    std::lock_guard<std::mutex> lock(stage_mu_);
    ready_ahead = stage_done_.size();
  }
  size_t stripe_cap = n_workers;
  if (dma_active) {
    // Cap BOTH per-task stripes AND total active async DDR workers to 2 when PCIe DMA is active (or 1 when D2H
    // write-back is simultaneously in flight and >= 2 staged tasks are already ready ahead), preventing 4-thread
    // DDR5 contention from collapsing GPU PCIe bandwidth while preserving low per-task stage latency.
    stripe_cap = (wb_inflight_bytes_ > 0 && ready_ahead >= 2) ? size_t(1) : std::min<size_t>(n_workers, size_t(2));
  }
  transfer_engine_->set_async_concurrency_limit(stripe_cap);
  task->n_stripes = (bytes >= HostTransferEngine::kParallelThreshold && stripe_cap > 1) ? stripe_cap : 1;
  const int issuer_step = tracking_step_;
  const bool trace_on = trace_enabled_;
  task->on_complete = [this, seq, issuer_step, bytes, trace_on](int64_t t0_ns, int64_t end_ns, uint64_t dur_ns) {
    if (bytes > 0) {
      stage_copy_ns_.fetch_add(dur_ns, std::memory_order_relaxed);
      if (trace_on) {
        std::lock_guard<std::mutex> tlock(trace_stage_mu_);
        trace_stage_recs_.push_back(
            {issuer_step, bytes, double(t0_ns) * 1e-6, double(end_ns) * 1e-6, double(dur_ns) * 1e-6});
      }
    }
    std::lock_guard<std::mutex> lock(stage_mu_);
    stage_done_.insert(seq);
    if (stage_inflight_tasks_ > 0) --stage_inflight_tasks_;
    stage_inflight_atomic_.store(stage_inflight_tasks_, std::memory_order_release);
    // Notify while holding stage_mu_ so drain_stage_workers() + ~StepExecutor() cannot destroy stage_done_cv_.
    stage_done_cv_.notify_all();
  };
  {
    std::lock_guard<std::mutex> lock(stage_mu_);
    stage_done_refs_[seq] = ref_count;
    ++stage_inflight_tasks_;
    stage_inflight_atomic_.store(stage_inflight_tasks_, std::memory_order_release);
  }
  transfer_engine_->submit_async_copy(std::move(task));
  ++stats_.stage_ops;
  stats_.stage_bytes += bytes;
}

void StepExecutor::enqueue_stage_run(size_t start_pos, size_t count, size_t ring_off, size_t total_aligned_len) {
  if (count <= 1) {
    enqueue_stage_piece(stage_schedule_[start_pos].piece, ring_off, total_aligned_len);
    return;
  }
  const auto& first = stage_schedule_[start_pos].piece;
  const auto& rec0 = table_.get(first.object);
  const uint64_t seq = stage_next_seq_++;
  size_t rel = 0;
  for (size_t i = 0; i < count; ++i) {
    const auto& p = stage_schedule_[start_pos + i].piece;
    // Track each piece individually in stage_live_ so pieces pulled in different ring slots (e.g. from
    // stage_before_first) retire at their exact pull completion slot while still sharing one striped copy task.
    stage_live_.push_back({ring_off + rel, p.bytes, seq, -1, false});
    stage_pending_.push_back({p, ring_off + rel, p.bytes, seq});
    ++stage_pending_by_obj_[p.object];
    rel += p.bytes;
  }
  submit_stage_copy(seq, uint32_t(count), rec0.host_ptr() + first.offset, transfer_engine_->pass_stage_buf() + ring_off,
                    rel);
}

void StepExecutor::enqueue_stage_piece(const StepPiece& p, size_t ring_off, size_t aligned_len) {
  const auto& rec = table_.get(p.object);
  if (!rec.host_ptr()) {
    throw std::logic_error("paged StepExecutor::issue_stage: no host copy to stage for " + rec.name);
  }
  const uint64_t seq = stage_next_seq_++;
  stage_live_.push_back({ring_off, aligned_len, seq, -1, false});
  stage_pending_.push_back({p, ring_off, aligned_len, seq});
  ++stage_pending_by_obj_[p.object];
  submit_stage_copy(seq, 1u, rec.host_ptr() + p.offset, transfer_engine_->pass_stage_buf() + ring_off, p.bytes);
}

void StepExecutor::pump_stage_queue(int cur_step) {
  if (stage_schedule_pos_ >= stage_schedule_.size()) return;
  ensure_stage_pool();
  if (!transfer_engine_->pass_stage_buf()) return;
  reclaim_completed_pulls();
  while (stage_schedule_pos_ < stage_schedule_.size()) {
    const auto& item = stage_schedule_[stage_schedule_pos_];
    if (item.min_step > cur_step) break;
    if (evict_bridge_ && !evict_bridge_->poll_evict_object_ready(item.piece.object)) break;
    size_t run_bytes = 0;
    size_t count = coalesce_stage_run(stage_schedule_pos_, stage_schedule_.size(), &run_bytes);
    size_t ring_off = 0;
    bool allocated = try_alloc_stage_space(run_bytes, stage_batch_rem_[stage_schedule_pos_], &ring_off);
    while (!allocated && count > 1) {
      count /= 2;
      run_bytes = 0;
      for (size_t i = 0; i < count; ++i) run_bytes += stage_schedule_[stage_schedule_pos_ + i].piece.bytes;
      allocated = try_alloc_stage_space(run_bytes, stage_batch_rem_[stage_schedule_pos_], &ring_off);
    }
    if (!allocated) {
      // Ring is saturated ahead of the GPU: advise the OS to prefetch the next waiting pageable piece.
      if (stage_prefetched_pos_ <= stage_schedule_pos_ && item.is_pageable) {
        const auto& rec = table_.get(item.piece.object);
        if (rec.host_ptr()) prefetch_host_range(rec.host_ptr() + item.piece.offset, run_bytes);
        stage_prefetched_pos_ = stage_schedule_pos_ + count;
      }
      break;
    }
    if (item.min_step >= 0) {
      std::vector<StepPiece> one{item.piece};
      sync_and_commit_wb_for(one);
    }
    enqueue_stage_run(stage_schedule_pos_, count, ring_off, run_bytes);
    stage_schedule_pos_ += count;
  }
}

void StepExecutor::issue_stage(const std::vector<StepPiece>& pieces) {
  if (pieces.empty()) return;
  ensure_stage_pool();
  if (!transfer_engine_->pass_stage_buf()) {
    throw std::logic_error("paged StepExecutor::issue_stage: stage pieces but no staging ring (no lists?)");
  }
  sync_and_commit_wb_for(pieces);
  for (const auto& p : pieces) {
    if (p.bytes == 0) continue;
    if (p.object < 0) throw std::invalid_argument("paged StepExecutor::issue_stage: negative object id");
    const auto& rec = table_.get(p.object);
    if (p.offset > rec.va_bytes || p.bytes > rec.va_bytes - p.offset)
      throw std::out_of_range("paged StepExecutor::issue_stage: range exceeds VA for " + rec.name);
    if (!rec.host_ptr())
      throw std::logic_error("paged StepExecutor::issue_stage: no host copy to stage for " + rec.name);
    if (evict_bridge_) evict_bridge_->wait_evict_for_object(p.object, nullptr, /*host_cpu_read=*/true);
    const size_t aligned_len = stage_align_ == 1 ? p.bytes : ((p.bytes + stage_align_ - 1) & ~(stage_align_ - 1));
    const size_t ring_off = alloc_stage_space(aligned_len);
    enqueue_stage_piece(p, ring_off, aligned_len);
  }
}

void StepExecutor::wait_stage(uint64_t seq) {
  const auto t0 = std::chrono::steady_clock::now();
  {
    std::unique_lock<std::mutex> lock(stage_mu_);
    stage_done_cv_.wait(lock, [this, seq] { return stage_done_.count(seq) > 0; });
    auto rit = stage_done_refs_.find(seq);
    if (rit == stage_done_refs_.end() || rit->second <= 1u) {
      stage_done_.erase(seq);
      if (rit != stage_done_refs_.end()) stage_done_refs_.erase(rit);
    } else {
      --(rit->second);
    }
  }
  const auto t1 = std::chrono::steady_clock::now();
  stats_.stage_wait_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void StepExecutor::drain_stage_workers() {
  {
    std::unique_lock<std::mutex> lock(stage_mu_);
    stage_done_cv_.wait(lock, [this] { return stage_inflight_tasks_ == 0; });
    stage_done_.clear();
    stage_done_refs_.clear();
  }
  const uint64_t ns = stage_copy_ns_.exchange(0, std::memory_order_relaxed);
  stats_.stage_ms += double(ns) * 1e-6;
}

void StepExecutor::release_stage_ring() {
  drain_stage_workers();
  transfer_engine_->release_wb_bounce();
  transfer_engine_->release_pass_stage_ring();
  stage_head_ = 0;
  stage_tail_ = 0;
  stage_live_.clear();
  stage_pending_.clear();
  stage_pending_by_obj_.clear();
  stage_schedule_.clear();
  stage_schedule_objs_.clear();
  stage_batch_rem_.clear();
  stage_schedule_pos_ = 0;
  stage_prefetched_pos_ = 0;
}

void StepExecutor::drain() noexcept {
  if (streams_ready_) (void)cudaStreamSynchronize(copy_stream_);
  if (compute_stream_) (void)cudaStreamSynchronize(compute_stream_);
}

void StepExecutor::ensure_streams() {
  if (streams_ready_) return;
  copy_stream_.create();
  streams_ready_ = true;
}

size_t StepExecutor::slot_for_issuer(int64_t issuer) const {
  const int64_t n = int64_t(pull_done_.size());
  if (n <= 0) return 0;
  int64_t slot = issuer % n;
  if (slot < 0) slot += n;
  return size_t(slot);
}

void StepExecutor::ensure_ring(int pull_ahead) {
  ensure_streams();
  const size_t want = size_t(pull_ahead) + 1;
  pull_ahead_ = pull_ahead;
  if (pull_done_.size() == want) return;
  pull_done_.clear();
  compute_done_.clear();
  wb_done_.clear();
  pull_done_.resize(want);
  compute_done_.resize(want);
  wb_done_.resize(want);
  for (size_t i = 0; i < want; ++i) {
    pull_done_[i].create(cudaEventDisableTiming | cudaEventBlockingSync);
    compute_done_[i].create(cudaEventDisableTiming | cudaEventBlockingSync);
    wb_done_[i].create(cudaEventDisableTiming | cudaEventBlockingSync);
  }
  pull_pending_.assign(want, 0);
  wb_pending_.assign(want, 0);
  wb_inflight_bytes_ = 0;
  pending_wb_.assign(want, {});
  pending_pull_clears_.assign(want, {});
  arena_release_log_.clear();
  next_pull_pending_ = false;
}

int StepExecutor::find_pull_slot(cudaEvent_t done_event) const {
  if (!done_event) return -1;
  for (size_t i = 0; i < pull_done_.size(); ++i) {
    if (cudaEvent_t(pull_done_[i]) == done_event) return int(i);
  }
  return -1;
}

void StepExecutor::queue_pull_clears(size_t slot, const std::vector<StepPiece>& pieces) {
  if (slot >= pending_pull_clears_.size()) return;
  for (const auto& p : pieces) {
    if (p.bytes > 0) pending_pull_clears_[slot].push_back(p);
  }
}

void StepExecutor::prune_arena_releases() {
  while (!arena_release_log_.empty()) {
    const size_t step = arena_release_log_.front().step_idx;
    if (step < compute_done_step_.size()) {
      const cudaError_t status = cudaEventQuery(compute_done_step_[step]);
      if (status == cudaErrorNotReady) break;
      CK(status);
    }
    arena_release_log_.pop_front();
  }
}

void StepExecutor::commit_pending_pull_clears(size_t slot) {
  bool has_stage = false;
  for (const auto& e : stage_live_) {
    if (e.pull_slot == int(slot)) {
      has_stage = true;
      break;
    }
  }
  const bool has_clears = slot < pending_pull_clears_.size() && !pending_pull_clears_[slot].empty();
  if (!has_clears && !has_stage) return;
  // The slot's event completes only after every H2D enqueued into it, so syncing it is safe for both
  // dirty-range clearing and freeing the staging ring bytes consumed by that pull.
  if (slot < pull_done_.size()) CK(cudaEventSynchronize(pull_done_[slot]));
  if (has_clears) {
    for (const auto& p : pending_pull_clears_[slot]) {
      table_.clear_dirty_range(p.object, p.offset, p.bytes);
    }
    pending_pull_clears_[slot].clear();
  }
  if (has_stage) reclaim_stage_slot(int(slot));
}

void StepExecutor::reclaim_completed_pulls() {
  for (size_t slot = 0; slot < pull_done_.size(); ++slot) {
    bool has_stage = false;
    for (const auto& e : stage_live_) {
      if (e.pull_slot == int(slot)) {
        has_stage = true;
        break;
      }
    }
    const bool has_clears = slot < pending_pull_clears_.size() && !pending_pull_clears_[slot].empty();
    if (!has_clears && !has_stage) continue;
    const cudaError_t q = cudaEventQuery(pull_done_[slot]);
    if (q == cudaSuccess) {
      commit_pending_pull_clears(slot);
    } else if (q != cudaErrorNotReady) {
      CK(q);
    }
  }
}

void StepExecutor::commit_all_pull_clears() {
  for (size_t slot = 0; slot < pending_pull_clears_.size(); ++slot) commit_pending_pull_clears(slot);
}

void StepExecutor::release_pass_acquisitions() noexcept {
  for (auto it = pass_acquisitions_.rbegin(); it != pass_acquisitions_.rend(); ++it) {
    try {
      if (it->piece.arena_offset != kNoArenaOffset) {
        table_.unbind_arena_range(it->piece.object, it->piece.offset, it->piece.bytes, it->piece.arena_offset);
      } else {
        table_.release_device_range(it->piece.object, it->piece.offset, it->piece.bytes, &stats_.vmm);
      }
      ++stats_.release_ops;
    } catch (...) {
      // Best effort: one bad entry must not strand the rest of the pass's ranges.
    }
  }
  pass_acquisitions_.clear();
}

void StepExecutor::forget_acquisition(const StepPiece& piece) {
  if (piece.bytes == 0) return;
  using Interval = std::pair<size_t, size_t>;
  auto subtract_one = [](std::vector<Interval>& list, size_t begin, size_t end) {
    std::vector<Interval> next;
    next.reserve(list.size() + 1);
    for (const auto& iv : list) {
      if (iv.second <= begin || iv.first >= end) {
        next.push_back(iv);
      } else {
        if (iv.first < begin) next.push_back({iv.first, begin});
        if (iv.second > end) next.push_back({end, iv.second});
      }
    }
    list.swap(next);
  };

  // The release cancels one layer of tracked references over its range, newest contributions first (M-2): walk
  // entries backwards, carving the still-unconsumed part of the release interval out of each entry (splitting
  // entries on partial overlaps) so what remains tracked matches active bindings/refcounts exactly.
  std::vector<Interval> remaining{{piece.offset, piece.offset + piece.bytes}};
  std::vector<PassAcquisition> reversed;
  reversed.reserve(pass_acquisitions_.size());
  for (auto it = pass_acquisitions_.rbegin(); it != pass_acquisitions_.rend(); ++it) {
    PassAcquisition entry = *it;
    if (entry.piece.object != piece.object || entry.piece.bytes == 0 || remaining.empty()) {
      reversed.push_back(entry);
      continue;
    }
    const size_t begin = entry.piece.offset;
    const size_t end = begin + entry.piece.bytes;
    std::vector<Interval> fragments{{begin, end}};
    for (const auto& iv : remaining) subtract_one(fragments, iv.first, iv.second);
    subtract_one(remaining, begin, end);
    for (const auto& frag : fragments) {
      PassAcquisition kept = entry;
      kept.piece.offset = frag.first;
      kept.piece.bytes = frag.second - frag.first;
      if (entry.piece.arena_offset != kNoArenaOffset) {
        kept.piece.arena_offset = entry.piece.arena_offset + (frag.first - begin);
      }
      reversed.push_back(kept);
    }
  }
  pass_acquisitions_.assign(reversed.rbegin(), reversed.rend());
}

void StepExecutor::commit_pending_wb(size_t slot) {
  if (!wb_pending_[slot]) return;
  CK(cudaEventSynchronize(wb_done_[slot]));
  for (const auto& wb : pending_wb_[slot]) {
    if (wb.bounce_src) {
      const auto& rec = table_.get(wb.object);
      if (rec.host_ptr()) std::memcpy(rec.host_ptr() + wb.offset, wb.bounce_src, wb.bytes);
    }
    table_.add_host_valid_range(wb.object, wb.offset, wb.bytes);
    table_.clear_dirty_range(wb.object, wb.offset, wb.bytes);
    wb_inflight_bytes_ = wb_inflight_bytes_ >= wb.bytes ? (wb_inflight_bytes_ - wb.bytes) : 0;
  }
  pending_wb_[slot].clear();
  wb_pending_[slot] = false;
}

void StepExecutor::sync_and_commit_wb_for(const std::vector<StepPiece>& pieces) {
  for (size_t slot = 0; slot < wb_pending_.size(); ++slot) {
    if (!wb_pending_[slot]) continue;
    bool overlaps = false;
    for (const auto& p : pieces) {
      if (p.bytes == 0) continue;
      for (const auto& wb : pending_wb_[slot]) {
        if (wb.object == p.object) {
          overlaps = true;
          break;
        }
      }
      if (overlaps) break;
    }
    if (overlaps) commit_pending_wb(slot);
  }
}

bool StepExecutor::host_range_valid_or_pending_wb(int object, size_t offset, size_t bytes) const {
  if (bytes == 0) return true;
  const auto& rec = table_.get(object);
  if (rec.host_range_valid(offset, bytes)) return true;
  if (!rec.host_ptr()) return false;
  if (offset > rec.va_bytes || bytes > rec.va_bytes - offset) return false;
  if (rec.external_host && rec.external_host_bytes > 0 && offset + bytes > rec.external_host_bytes) return false;
  if (rec.host_span_ptr && offset + bytes > rec.host_span.bytes) return false;
  if (evict_bridge_ && evict_bridge_->has_pending_eviction_for_object(object)) {
    const size_t lim = rec.logical_bytes > 0 ? rec.logical_bytes : rec.va_bytes;
    if (offset <= lim && bytes <= lim - offset) return true;
  }

  // Check whether [offset, offset + bytes) is covered by the union of already-committed host_valid ranges and
  // already-enqueued D2H write-backs on copy_stream_ (CUDA's FIFO copy_stream_ orders the pending D2H strictly
  // ahead of any subsequent H2D on copy_stream_ with zero host sync).
  std::vector<std::pair<size_t, size_t>> rem = {{offset, offset + bytes}};
  auto sub = [&](size_t a, size_t b) {
    if (b <= a || rem.empty()) return;
    std::vector<std::pair<size_t, size_t>> next;
    for (const auto& iv : rem) {
      if (iv.second <= a || iv.first >= b) {
        next.push_back(iv);
      } else {
        if (iv.first < a) next.push_back({iv.first, a});
        if (iv.second > b) next.push_back({b, iv.second});
      }
    }
    rem.swap(next);
  };
  for (const auto& iv : rec.host_valid) sub(iv.first, iv.second);
  for (size_t slot = 0; slot < wb_pending_.size(); ++slot) {
    if (!wb_pending_[slot]) continue;
    for (const auto& wb : pending_wb_[slot]) {
      if (wb.object == object) sub(wb.offset, wb.offset + wb.bytes);
    }
  }
  return rem.empty();
}

void StepExecutor::sync_and_commit_pulls_for(const std::vector<StepPiece>& pieces) {
  for (size_t slot = 0; slot < pending_pull_clears_.size(); ++slot) {
    if (pending_pull_clears_[slot].empty()) continue;
    bool overlaps = false;
    for (const auto& p : pieces) {
      if (p.bytes == 0) continue;
      for (const auto& pull : pending_pull_clears_[slot]) {
        if (pull.object == p.object) {
          overlaps = true;
          break;
        }
      }
      if (overlaps) break;
    }
    if (overlaps) commit_pending_pull_clears(slot);
  }
}

bool StepExecutor::dirty_covered_by_pending(int object, size_t offset, size_t bytes) const {
  if (bytes == 0) return true;
  const auto& rec = table_.get(object);
  using Interval = std::pair<size_t, size_t>;
  std::vector<Interval> uncovered;
  const size_t lo = offset, hi = offset + bytes;
  for (const auto& iv : rec.dirty_ranges) {
    const size_t a = std::max(iv.first, lo), b = std::min(iv.second, hi);
    if (a < b) uncovered.push_back({a, b});
  }
  if (uncovered.empty()) return true;
  auto subtract = [&](size_t begin, size_t end) {
    if (end <= begin || uncovered.empty()) return;
    std::vector<Interval> next;
    for (const auto& iv : uncovered) {
      if (iv.second <= begin || iv.first >= end) {
        next.push_back(iv);
      } else {
        if (iv.first < begin) next.push_back({iv.first, begin});
        if (iv.second > end) next.push_back({end, iv.second});
      }
    }
    uncovered.swap(next);
  };
  for (size_t slot = 0; slot < wb_pending_.size(); ++slot) {
    if (!wb_pending_[slot]) continue;
    for (const auto& wb : pending_wb_[slot]) {
      if (wb.object == object) subtract(wb.offset, wb.offset + wb.bytes);
    }
  }
  for (size_t slot = 0; slot < pending_pull_clears_.size(); ++slot) {
    for (const auto& p : pending_pull_clears_[slot]) {
      if (p.object == object) subtract(p.offset, p.offset + p.bytes);
    }
  }
  return uncovered.empty();
}

void StepExecutor::check_no_release_pull_overlap(const std::vector<StepPiece>& release,
                                                 const std::vector<StepPiece>& pull_for_next) const {
  if (release.empty() || pull_for_next.empty()) return;
  const size_t gran = table_.granule();
  for (const auto& r : release) {
    if (r.bytes == 0) continue;
    for (const auto& p : pull_for_next) {
      if (p.bytes == 0) continue;
      if (r.arena_offset != kNoArenaOffset && p.arena_offset != kNoArenaOffset) {
        if (r.arena_offset < p.arena_offset + p.bytes && p.arena_offset < r.arena_offset + r.bytes) {
          throw std::logic_error("paged StepExecutor: release arena range [" + std::to_string(r.arena_offset) + ", " +
                                 std::to_string(r.arena_offset + r.bytes) + ") overlaps in-flight pull_for_next [" +
                                 std::to_string(p.arena_offset) + ", " + std::to_string(p.arena_offset + p.bytes) +
                                 ")");
        }
        continue;
      }
      if (p.object != r.object) continue;
      const size_t r_g0 = r.offset / gran;
      const size_t r_g1 = (r.offset + r.bytes + gran - 1) / gran;
      const size_t p_g0 = p.offset / gran;
      const size_t p_g1 = (p.offset + p.bytes + gran - 1) / gran;
      if (r_g0 < p_g1 && p_g0 < r_g1) {
        throw std::logic_error("paged StepExecutor: release overlaps in-flight pull_for_next on object " +
                               std::to_string(r.object));
      }
    }
  }
}

void StepExecutor::issue_pull(const std::vector<StepPiece>& pieces, cudaEvent_t done_event) {
  issue_pull_timed(pieces, done_event, nullptr);
}

void StepExecutor::issue_pull_timed(const std::vector<StepPiece>& pieces, cudaEvent_t done_event, TimedSpan* h2d_span) {
  ensure_streams();
  // No host sync for pending D2H write-backs on copy_stream_: CUDA's FIFO stream orders prior D2H writes strictly
  // ahead of subsequent H2D reads on the same copy_stream_.

  // Phase 1: validate EVERY piece before mutating bindings or enqueuing any H2D copy.
  // Every streamed pull MUST land inside the pre-mapped streaming arena (zero per-pull VMM calls, no fallback).
  const size_t arena_mapped = table_.stream_arena_mapped_bytes();
  for (const auto& p : pieces) {
    if (p.object < 0) throw std::invalid_argument("paged StepExecutor::issue_pull: negative object id");
    const auto& rec = table_.get(p.object);
    if (p.offset > rec.va_bytes || p.bytes > rec.va_bytes - p.offset) {
      throw std::out_of_range("paged StepExecutor::issue_pull: range exceeds VA for " + rec.name);
    }
    if (p.bytes == 0) continue;
    const HighZoneSource* hz = !rec.has_host_backing() ? find_high_zone_source(p.object) : nullptr;
    if (hz) {
      if (p.offset > hz->bytes || p.bytes > hz->bytes - p.offset ||
          hz->offset > arena_mapped || p.offset + p.bytes > arena_mapped - hz->offset) {
        throw std::out_of_range("paged StepExecutor::issue_pull: high-zone VRAM range exceeds arena for " + rec.name);
      }
    } else if (!host_range_valid_or_pending_wb(p.object, p.offset, p.bytes)) {
      throw std::logic_error("paged StepExecutor::issue_pull: no valid host copy for " + rec.name + " [" +
                             std::to_string(p.offset) + ", " + std::to_string(p.offset + p.bytes) + ")");
    }
    if (p.arena_offset == kNoArenaOffset) {
      throw std::invalid_argument("paged StepExecutor::issue_pull: piece for '" + rec.name +
                                  "' has no streaming-arena offset (per-pull VMM mapping is deleted; streamed pulls "
                                  "must carry an arena_offset from plan_stream_arena)");
    }
    if (p.arena_offset > arena_mapped || p.bytes > arena_mapped - p.arena_offset) {
      throw std::out_of_range("paged StepExecutor::issue_pull: arena range [" + std::to_string(p.arena_offset) + ", " +
                              std::to_string(p.arena_offset + p.bytes) + ") exceeds mapped streaming arena (" +
                              std::to_string(arena_mapped) + " B) for " + rec.name);
    }
    if (hz && p.arena_offset < hz->offset + p.offset + p.bytes &&
        hz->offset + p.offset < p.arena_offset + p.bytes) {
      throw std::logic_error("paged StepExecutor::issue_pull: high-zone source overlaps destination arena slot for " +
                             rec.name);
    }
  }

  // Phase 2: bind every piece in ObjectTable atomically (metadata only: zero VMM calls).
  std::vector<StepPiece> bound;
  bound.reserve(pieces.size());
  try {
    for (const auto& p : pieces) {
      if (p.bytes == 0) continue;
      table_.bind_arena_range(p.object, p.offset, p.bytes, p.arena_offset);
      bound.push_back(p);
    }
  } catch (...) {
    for (auto it = bound.rbegin(); it != bound.rend(); ++it) {
      try {
        table_.unbind_arena_range(it->object, it->offset, it->bytes, it->arena_offset);
      } catch (...) {
      }
    }
    throw;
  }

  // Phase 3: resolve host sources (waiting on staged pinned-ring slots where staged) and issue one cudaMemcpyAsync
  // per contiguous CoalescedCopy run into the pre-mapped streaming arena.
  uint8_t* const arena_base = table_.stream_arena_ptr();
  std::vector<StagePending> consumed_stages;
  for (const auto& p : pieces) {
    if (p.bytes == 0) continue;
    const auto& rec = table_.get(p.object);
    if (!rec.host_ptr() && !find_high_zone_source(p.object)) {
      throw std::logic_error("paged StepExecutor::issue_pull: object " + rec.name + " has no host copy");
    }
  }
  struct ResolvedPull {
    const StepPiece* piece = nullptr;
    const uint8_t* src = nullptr;
    bool staged = false;
    bool is_d2d = false;
    bool pageable_direct = false;
  };
  std::vector<ResolvedPull> resolved;
  resolved.reserve(bound.size());
  double trace_wait_ms = 0.0;
  uint64_t trace_h2d_bytes = 0;
  uint64_t trace_h2d_ops = 0;
  uint64_t trace_h2d_pieces = 0;
  bool h2d_span_started = false;
  auto same_host_alloc = [&](const ResolvedPull& a, const ResolvedPull& b) -> bool {
    if (a.staged && b.staged) return true;  // both inside single contiguous stage_buf_
    if (a.staged != b.staged) return false;
    const auto& rec_a = table_.get(a.piece->object);
    const auto& rec_b = table_.get(b.piece->object);
    // Objects packed inside the same ObjectTable VMM pinned arena segment share one cuMemAddressReserve VA:
    // cudaMemcpyAsync spans contiguous 2 MiB VMM handles mapped in one reservation cleanly.
    if (!rec_a.external_host && !rec_b.external_host &&
        rec_a.host_tier == HostTier::pinned && rec_b.host_tier == HostTier::pinned &&
        rec_a.host_alloc_base() != nullptr && rec_a.host_alloc_base() == rec_b.host_alloc_base()) {
      return true;
    }
    unsigned long long id_a = 0, id_b = 0;
    const auto& drv = vmm::driver();
    if (drv.pointer_get_attr(&id_a, CU_POINTER_ATTRIBUTE_BUFFER_ID, reinterpret_cast<CUdeviceptr>(a.src)) !=
            CUDA_SUCCESS ||
        drv.pointer_get_attr(&id_b, CU_POINTER_ATTRIBUTE_BUFFER_ID, reinterpret_cast<CUdeviceptr>(b.src)) !=
            CUDA_SUCCESS) {
      return false;  // fail closed: never coalesce across host pointers whose BUFFER_ID cannot be verified
    }
    return id_a == id_b;
  };
  auto emit_resolved_h2d = [&]() {
    if (resolved.empty()) return;
    // Overlap-aware GPU WAR fence: prune completed GPU steps from arena_release_log_, then order copy_stream_
    // after the highest still-in-flight step whose released arena interval overlaps this pull's destination
    // (zero host stall; safe even when CPU submission runs arbitrarily many steps ahead of compute_stream_).
    prune_arena_releases();
    bool any_overlap = false;
    size_t max_overlap_step = 0;
    for (const auto& rel : arena_release_log_) {
      for (const auto& r : resolved) {
        const size_t p_lo = r.piece->arena_offset;
        const size_t p_hi = p_lo + r.piece->bytes;
        if (p_lo < rel.hi && rel.lo < p_hi) {
          if (!any_overlap || rel.step_idx > max_overlap_step) {
            any_overlap = true;
            max_overlap_step = rel.step_idx;
          }
          break;
        }
      }
    }
    if (any_overlap && max_overlap_step < compute_done_step_.size()) {
      CK(cudaStreamWaitEvent(copy_stream_, compute_done_step_[max_overlap_step], 0));
    }
    if (evict_bridge_) {
      for (const auto& r : resolved) {
        evict_bridge_->wait_evict_fences_for_range(copy_stream_, r.piece->arena_offset,
                                                   r.piece->arena_offset + r.piece->bytes);
        if (!r.staged && !r.is_d2d) {
          evict_bridge_->wait_evict_for_object(r.piece->object, copy_stream_, /*host_cpu_read=*/false);
        }
      }
    }
    // Record h2d_span->start AFTER wait_stage so h2d_ms measures pure PCIe DMA, not host stage-wait idle.
    if (h2d_span && !h2d_span_started) {
      CK(cudaEventRecord(h2d_span->start, copy_stream_));
      h2d_span_started = true;
    }
    // Group H2D before D2D (all arena destinations in one batch are disjoint) so WDDM avoids alternating Copy Engine
    // directions per expert when high-zone VRAM and pinned host experts interleave by expert id.
    std::stable_partition(resolved.begin(), resolved.end(), [](const ResolvedPull& r) { return !r.is_d2d; });
    size_t i = 0;
    while (i < resolved.size()) {
      if (resolved[i].pageable_direct) {
        const StepPiece& first = *resolved[i].piece;
        copy_h2d_host_aware(arena_base + first.arena_offset, resolved[i].src, HostTier::pageable, first.bytes,
                            copy_stream_);
        stats_.h2d_bytes += first.bytes;
        trace_h2d_bytes += first.bytes;
        stats_.pull_pieces += 1;
        ++stats_.pull_ops;
        trace_h2d_pieces += 1;
        ++trace_h2d_ops;
        ++i;
        continue;
      }
      const StepPiece& first = *resolved[i].piece;
      const uint8_t* run_src = resolved[i].src;
      const bool run_d2d = resolved[i].is_d2d;
      const size_t run_arena_off = first.arena_offset;
      size_t run_bytes = first.bytes;
      size_t run_pieces = 1;
      size_t j = i + 1;
      // Coalesce consecutive members sharing a copy_group >= 0 whose sources and arena offsets are back-to-back
      // inside the same underlying allocation (WDDM refuses an H2D spanning distinct cudaHostAlloc blocks; D2D
      // runs live inside the single stream_arena_va_ reservation).
      if (first.copy_group >= 0 || run_d2d) {
        while (j < resolved.size()) {
          if (resolved[j].pageable_direct || resolved[j].is_d2d != run_d2d) break;
          const StepPiece& next = *resolved[j].piece;
          if (!run_d2d && next.copy_group != first.copy_group) break;
          if (next.arena_offset != run_arena_off + run_bytes) break;
          if (resolved[j].src != run_src + run_bytes) break;
          if (!run_d2d && !same_host_alloc(resolved[j - 1], resolved[j])) break;
          run_bytes += next.bytes;
          ++run_pieces;
          ++j;
        }
      }
      const cudaError_t ce =
          cudaMemcpyAsync(arena_base + run_arena_off, run_src, run_bytes,
                          run_d2d ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice, copy_stream_);
      if (ce != cudaSuccess) {
        throw std::runtime_error("paged StepExecutor::issue_pull: cudaMemcpyAsync(dst=" +
                                 std::to_string(uintptr_t(arena_base + run_arena_off)) + ", src=" +
                                 std::to_string(uintptr_t(run_src)) + ", bytes=" + std::to_string(run_bytes) +
                                 ", d2d=" + std::to_string(int(run_d2d)) + ", pieces=" + std::to_string(run_pieces) +
                                 ", obj=" + table_.get(first.object).name + "): " + cudaGetErrorString(ce));
      }
      if (run_d2d) {
        stats_.d2d_bytes += run_bytes;
      } else {
        stats_.h2d_bytes += run_bytes;
        trace_h2d_bytes += run_bytes;
      }
      stats_.pull_pieces += run_pieces;
      ++stats_.pull_ops;
      trace_h2d_pieces += run_pieces;
      ++trace_h2d_ops;
      i = j;
    }
    resolved.clear();
  };
  auto flush_consumed_to_free_ring = [&]() {
    if (consumed_stages.empty()) return;
    emit_resolved_h2d();
    CK(cudaStreamSynchronize(copy_stream_));
    for (const auto& c : consumed_stages) {
      for (auto& sl : stage_live_) {
        if (sl.seq == c.seq && sl.off == c.ring_off) {
          sl.released = true;
          break;
        }
      }
    }
    pop_released_stage_front();
    consumed_stages.clear();
  };
  try {
    for (const auto& p : bound) {
      const auto& rec = table_.get(p.object);
      if (!rec.has_host_backing()) {
        if (const HighZoneSource* hz = find_high_zone_source(p.object)) {
          resolved.push_back({&p, arena_base + hz->offset + p.offset, /*staged=*/false, /*is_d2d=*/true});
          continue;
        }
      }
      const uint8_t* src_ptr = rec.host_ptr() + p.offset;
      bool from_stage = false;
      auto find_in_pending = [&]() -> bool {
        const auto cit = stage_pending_by_obj_.find(p.object);
        if (cit == stage_pending_by_obj_.end() || cit->second == 0) return false;
        for (auto it = stage_pending_.begin(); it != stage_pending_.end(); ++it) {
          if (it->piece.object == p.object && it->piece.slice == p.slice && it->piece.offset == p.offset &&
              it->piece.bytes == p.bytes) {
            const auto tw0 = trace_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            wait_stage(it->seq);
            if (trace_enabled_) {
              trace_wait_ms +=
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
            }
            src_ptr = transfer_engine_->pass_stage_buf() + it->ring_off;
            from_stage = true;
            consumed_stages.push_back(*it);
            stage_pending_.erase(it);
            --(cit->second);
            return true;
          }
        }
        return false;
      };
      if (!find_in_pending() && stage_schedule_objs_.count(p.object) != 0) {
        // If greedy lookahead paused earlier because the ring was full, advance the schedule through this piece
        // (flushing already-consumed pieces from this batch if needed, then retiring in-flight pulls) before waiting.
        size_t match_idx = stage_schedule_.size();
        for (size_t idx = stage_schedule_pos_; idx < stage_schedule_.size(); ++idx) {
          const auto& sp = stage_schedule_[idx].piece;
          if (sp.object == p.object && sp.slice == p.slice && sp.offset == p.offset && sp.bytes == p.bytes) {
            match_idx = idx;
            break;
          }
        }
        if (match_idx < stage_schedule_.size()) {
          ensure_stage_pool();
          reclaim_completed_pulls();
          while (stage_schedule_pos_ <= match_idx) {
            const auto& item = stage_schedule_[stage_schedule_pos_];
            size_t run_bytes = 0;
            size_t count = coalesce_stage_run(stage_schedule_pos_, stage_schedule_.size(), &run_bytes);
            size_t ring_off = 0;
            bool allocated = try_alloc_stage_space(run_bytes, stage_batch_rem_[stage_schedule_pos_], &ring_off);
            if (!allocated) {
              reclaim_completed_pulls();
              allocated = try_alloc_stage_space(run_bytes, 0, &ring_off);
            }
            while (!allocated && count > 1) {
              count /= 2;
              run_bytes = 0;
              for (size_t i = 0; i < count; ++i) run_bytes += stage_schedule_[stage_schedule_pos_ + i].piece.bytes;
              allocated = try_alloc_stage_space(run_bytes, 0, &ring_off);
            }
            if (!allocated && !consumed_stages.empty()) {
              flush_consumed_to_free_ring();
              allocated = try_alloc_stage_space(run_bytes, 0, &ring_off);
            }
            if (!allocated) {
              ring_off = alloc_stage_space(run_bytes, 0);
            }
            if (item.min_step >= 0) {
              std::vector<StepPiece> one{item.piece};
              sync_and_commit_wb_for(one);
            }
            if (evict_bridge_) {
              for (size_t k = 0; k < count; ++k) {
                evict_bridge_->wait_evict_for_object(stage_schedule_[stage_schedule_pos_ + k].piece.object, nullptr,
                                                     /*host_cpu_read=*/true);
              }
            }
            enqueue_stage_run(stage_schedule_pos_, count, ring_off, run_bytes);
            stage_schedule_pos_ += count;
          }
          (void)find_in_pending();
        }
      }
      bool pageable_direct = false;
      if (rec.host_pageable && !from_stage) {
        if (rec.planned_host_pageable == 1) {
          throw std::logic_error("paged StepExecutor::issue_pull: pageable object '" + rec.name + "' slice " +
                                 std::to_string(p.slice) + " [" + std::to_string(p.offset) + ", " +
                                 std::to_string(p.offset + p.bytes) +
                                 ") has no matching staged piece (refusing direct pull from pageable memory)");
        }
        // Runtime OOM write-back spill: planned pinned, spilled to PageablePool mid-pass when OS pinned RAM tightened.
        pageable_direct = true;
      }
      resolved.push_back({&p, src_ptr, from_stage, /*is_d2d=*/false, pageable_direct});
    }

    emit_resolved_h2d();
    if (h2d_span && !h2d_span_started) {
      CK(cudaEventRecord(h2d_span->start, copy_stream_));
      h2d_span_started = true;
    }
    if (h2d_span) {
      CK(cudaEventRecord(h2d_span->end, copy_stream_));
      h2d_span->recorded = true;
    }
    if (done_event) CK(cudaEventRecord(done_event, copy_stream_));
    if (trace_enabled_) {
      StepTraceRow* row = (tracking_step_ < 0)
                              ? &trace_before_first_
                              : (size_t(tracking_step_) < trace_steps_.size() ? &trace_steps_[size_t(tracking_step_)]
                                                                              : nullptr);
      if (row) {
        row->stage_wait_ms += trace_wait_ms;
        row->h2d_bytes += trace_h2d_bytes;
        row->h2d_ops += trace_h2d_ops;
        row->h2d_pieces += trace_h2d_pieces;
      }
    }
  } catch (...) {
    try {
      (void)cudaStreamSynchronize(copy_stream_);
    } catch (...) {
    }
    for (const auto& c : consumed_stages) {
      for (auto& sl : stage_live_) {
        if (sl.seq == c.seq && sl.off == c.ring_off) {
          sl.released = true;
          break;
        }
      }
    }
    pop_released_stage_front();
    for (auto it = bound.rbegin(); it != bound.rend(); ++it) {
      try {
        table_.unbind_arena_range(it->object, it->offset, it->bytes, it->arena_offset);
      } catch (...) {
      }
    }
    throw;
  }
    // Clear dirtiness on completion (deferred per ring slot, M-5), or drain copy_stream_ when called with no ring slot.
  const int slot = find_pull_slot(done_event);
  if (slot >= 0) {
    for (const auto& c : consumed_stages) {
      for (auto& sl : stage_live_) {
        if (sl.seq == c.seq && sl.off == c.ring_off) {
          sl.pull_slot = slot;
          break;
        }
      }
    }
    queue_pull_clears(size_t(slot), bound);
  } else {
    CK(cudaStreamSynchronize(copy_stream_));
    for (const auto& p : bound) table_.clear_dirty_range(p.object, p.offset, p.bytes);
    for (const auto& c : consumed_stages) {
      for (auto& sl : stage_live_) {
        if (sl.seq == c.seq && sl.off == c.ring_off) {
          sl.released = true;
          break;
        }
      }
    }
    pop_released_stage_front();
  }
  for (const auto& p : bound) {
    PassAcquisition entry;
    entry.piece = p;
    entry.step = tracking_step_;
    entry.target_step = tracking_step_ < 0 ? 0 : tracking_step_ + pull_ahead_;
    pass_acquisitions_.push_back(entry);
    if (p.promote_in_place && p.offset == 0 && p.bytes > 0 && p.arena_offset != kNoArenaOffset) {
      pass_promoted_.push_back({p.object, p.arena_offset, p.bytes});
    }
  }
}

void StepExecutor::issue_allocate(const std::vector<StepPiece>& pieces) {
  if (pieces.empty()) return;
  const size_t arena_mapped = table_.stream_arena_mapped_bytes();
  // Phase 1: validate all pieces.
  for (const auto& p : pieces) {
    if (p.object < 0) throw std::invalid_argument("paged StepExecutor::allocate: negative object id");
    const auto& rec = table_.get(p.object);
    if (p.offset > rec.va_bytes || p.bytes > rec.va_bytes - p.offset) {
      throw std::out_of_range("paged StepExecutor::allocate: range exceeds VA for " + rec.name);
    }
    if (p.bytes > 0 && p.arena_offset != kNoArenaOffset) {
      if (p.arena_offset > arena_mapped || p.bytes > arena_mapped - p.arena_offset) {
        throw std::out_of_range("paged StepExecutor::allocate: arena range [" + std::to_string(p.arena_offset) + ", " +
                                std::to_string(p.arena_offset + p.bytes) + ") exceeds mapped streaming arena (" +
                                std::to_string(arena_mapped) + " B) for " + rec.name);
      }
    }
  }
  // If any newly allocated arena range overlaps an in-flight D2H write-back on copy_stream_, order compute_stream_
  // after that write-back's event (GPU-side wait, zero host stall) so compute never overwrites unread D2H bytes.
  if (compute_stream_) {
    for (size_t slot = 0; slot < wb_pending_.size(); ++slot) {
      if (!wb_pending_[slot]) continue;
      bool overlaps = false;
      for (const auto& p : pieces) {
        if (p.bytes == 0 || p.arena_offset == kNoArenaOffset) continue;
        for (const auto& wb : pending_wb_[slot]) {
          if (wb.arena_offset == kNoArenaOffset || wb.bytes == 0) continue;
          if (p.arena_offset < wb.arena_offset + wb.bytes && wb.arena_offset < p.arena_offset + p.bytes) {
            overlaps = true;
            break;
          }
        }
        if (overlaps) break;
      }
      if (overlaps) CK(cudaStreamWaitEvent(compute_stream_, wb_done_[slot], 0));
    }
    if (evict_bridge_) {
      for (const auto& p : pieces) {
        if (p.bytes > 0 && p.arena_offset != kNoArenaOffset) {
          evict_bridge_->wait_evict_fences_for_range(compute_stream_, p.arena_offset, p.arena_offset + p.bytes);
        }
      }
    }
  }

  // Phase 2: bind arena ranges (Keep::streamed, zero VMM) or acquire fixed-VA ranges (Keep::lent) atomically.
  std::vector<StepPiece> acquired;
  acquired.reserve(pieces.size());
  try {
    for (const auto& p : pieces) {
      if (p.bytes == 0) continue;
      if (p.arena_offset != kNoArenaOffset) {
        table_.bind_arena_range(p.object, p.offset, p.bytes, p.arena_offset);
      } else {
        table_.acquire_device_range(p.object, p.offset, p.bytes, &stats_.vmm);
      }
      acquired.push_back(p);
      ++stats_.alloc_ops;
    }
  } catch (...) {
    for (auto it = acquired.rbegin(); it != acquired.rend(); ++it) {
      try {
        if (it->arena_offset != kNoArenaOffset) {
          table_.unbind_arena_range(it->object, it->offset, it->bytes, it->arena_offset);
        } else {
          table_.release_device_range(it->object, it->offset, it->bytes, nullptr);
        }
      } catch (...) {
      }
    }
    throw;
  }
  for (const auto& p : acquired) {
    PassAcquisition entry;
    entry.piece = p;
    entry.step = tracking_step_;
    entry.target_step = tracking_step_;  // allocated for the issuing step itself
    pass_acquisitions_.push_back(entry);
  }
}

void StepExecutor::resize_workspace_for(size_t target_bytes) {
  if (!lists_ || lists_->workspace_object < 0) return;
  const int ws_id = lists_->workspace_object;
  const auto& rec = table_.get(ws_id);
  const size_t target_rounded = vmm::round_up(target_bytes, table_.granule());
  if (target_rounded == rec.mapped_bytes) return;  // zero calls, zero sync
  if (target_rounded < rec.mapped_bytes && compute_stream_) {
    // cuMemUnmap is synchronous on the host; wait until prior compute finishes reading the tail being unmapped.
    CK(cudaStreamSynchronize(compute_stream_));
  }
  table_.map_device(ws_id, target_rounded, &stats_.vmm);
}

void StepExecutor::start_pass(const StepLists& lists, cudaStream_t compute_stream, bool time_events) {
  if (state_ != PassState::Idle) {
    throw std::logic_error("paged StepExecutor::start_pass: pass already active");
  }
  const int64_t max_ahead = std::max<int64_t>(1, int64_t(lists.steps.size()));
  if (lists.pull_ahead < 1 || int64_t(lists.pull_ahead) > max_ahead) {
    throw std::invalid_argument("paged StepExecutor::start_pass: pull_ahead " + std::to_string(lists.pull_ahead) +
                                " is outside [1, " + std::to_string(max_ahead) + "] for " +
                                std::to_string(lists.steps.size()) +
                                " steps (a deeper ring could never be waited on; each slot is one CUDA event)");
  }
  ensure_ring(lists.pull_ahead);
  if (lists.workspace_object >= 0) (void)table_.get(lists.workspace_object);
  for (const auto& step : lists.steps) {
    check_no_release_pull_overlap(step.release, step.pull_for_next);
  }

  timed_h2d_.clear();
  timed_d2h_.clear();
  timed_comp_.clear();
  trace_enabled_ = !trace_path_.empty();
  const bool record_events = time_events || trace_enabled_;
  if (record_events) {
    // Slot 0 = pull_before_first; slots 1..steps.size() = per-step pull_for_next.
    timed_h2d_.resize(lists.steps.size() + 1);
    timed_d2h_.resize(lists.steps.size());
    timed_comp_.resize(lists.steps.size());
    for (auto& span : timed_h2d_) {
      span.start.create(cudaEventDefault);
      span.end.create(cudaEventDefault);
    }
    for (auto& span : timed_d2h_) {
      span.start.create(cudaEventDefault);
      span.end.create(cudaEventDefault);
    }
    for (auto& span : timed_comp_) {
      span.start.create(cudaEventDefault);
      span.end.create(cudaEventDefault);
    }
  }
  trace_wait_start_.clear();
  trace_wait_end_.clear();
  trace_steps_.clear();
  trace_before_first_ = {};
  trace_start_pass_ms_ = 0.0;
  trace_stage_pool_alloc_ms_ = 0.0;
  trace_finish_drain_ms_ = 0.0;
  {
    std::lock_guard<std::mutex> tlock(trace_stage_mu_);
    trace_stage_recs_.clear();
  }
  trace_pass_t0_ = std::chrono::steady_clock::now();
  if (trace_enabled_) {
    const ProcessMemorySample pm0 = sample_process_memory();
    trace_ws_before_bytes_ = pm0.working_set_bytes;
    trace_page_faults_before_ = pm0.page_faults;
    trace_pass_start_ev_.create(cudaEventDefault);
    trace_pass_end_ev_.create(cudaEventDefault);
    trace_wait_start_.resize(lists.steps.size());
    trace_wait_end_.resize(lists.steps.size());
    trace_steps_.resize(lists.steps.size());
    for (size_t i = 0; i < lists.steps.size(); ++i) {
      trace_wait_start_[i].create(cudaEventDefault);
      trace_wait_end_[i].create(cudaEventDefault);
      auto& r = trace_steps_[i];
      r.index = int(i);
      r.kind = lists.steps[i].kind;
      r.visit = lists.steps[i].visit;
      r.physical_layer = lists.steps[i].physical_layer;
      r.slice = lists.steps[i].slice;
      r.rows = lists.steps[i].rows;
      r.ws_bytes = lists.steps[i].workspace_bytes;
    }
    if (compute_stream) CK(cudaEventRecord(trace_pass_start_ev_, compute_stream));
  }

  lists_ = &lists;
  compute_stream_ = compute_stream;
  time_events_ = time_events;
  pass_start_stats_ = stats_;
  commit_all_pull_clears();  // settle any between-pass direct pull clears before resetting slot state
  std::fill(pull_pending_.begin(), pull_pending_.end(), uint8_t(0));
  std::fill(wb_pending_.begin(), wb_pending_.end(), uint8_t(0));
  wb_inflight_bytes_ = 0;
  for (auto& pending : pending_wb_) pending.clear();
  for (auto& pending : pending_pull_clears_) pending.clear();
  if (compute_done_step_.size() < lists.steps.size()) {
    const size_t prev = compute_done_step_.size();
    compute_done_step_.resize(lists.steps.size());
    for (size_t i = prev; i < compute_done_step_.size(); ++i) compute_done_step_[i].create();
  }
  arena_release_log_.clear();
  next_pull_pending_ = false;
  pass_acquisitions_.clear();  // tracking starts fresh; ranges from between passes are the caller's to release
  pass_promoted_.clear();
  tracking_step_ = -1;

  const size_t pf_slot = slot_for_issuer(-1);
  try {
    if (lists.carried_prefill_bytes > 0 && compute_stream_ && evict_bridge_) {
      evict_bridge_->wait_evict_fences_for_range(compute_stream_, 0, lists.carried_prefill_bytes);
    }
    ensure_stage_pool();
    build_stage_schedule(lists);
    // Saturate the staging ring immediately with stage_before_first + as many upcoming read-only weight pieces
    // in walk order as fit in stage_buf_ (greedy ring-capacity lookahead).
    pump_stage_queue(-1);
    if (!lists.pull_before_first.empty()) {
      const auto tp0 = trace_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      issue_pull_timed(lists.pull_before_first, pull_done_[pf_slot], record_events ? &timed_h2d_[0] : nullptr);
      if (trace_enabled_) {
        trace_before_first_.pull_enqueue_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
      }
      pull_pending_[pf_slot] = 1;
      pump_stage_queue(-1);
    }
  } catch (...) {
    // pull_before_first is itself atomic; this also covers a throwing timed-event record after it succeeded.
    try {
      (void)cudaStreamSynchronize(copy_stream_);
    } catch (...) {
    }
    try {
      commit_all_pull_clears();
    } catch (...) {
    }
    release_stage_ring();
    release_pass_acquisitions();
    pass_promoted_.clear();
    tracking_step_ = -1;
    lists_ = nullptr;
    compute_stream_ = nullptr;
    time_events_ = false;
    trace_enabled_ = false;
    std::fill(pull_pending_.begin(), pull_pending_.end(), uint8_t(0));
    throw;
  }

  if (trace_enabled_) {
    trace_start_pass_ms_ =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - trace_pass_t0_).count();
  }
  state_ = PassState::BetweenSteps;
  next_step_ = 0;
  current_step_ = 0;
}

void StepExecutor::begin_step(size_t step_index, bool defer_pull_for_next) {
  if (state_ != PassState::BetweenSteps) {
    throw std::logic_error("paged StepExecutor::begin_step: invalid state (expected BetweenSteps)");
  }
  if (!lists_ || step_index >= lists_->steps.size()) {
    throw std::out_of_range("paged StepExecutor::begin_step: step index out of range");
  }
  if (step_index != next_step_) {
    throw std::logic_error("paged StepExecutor::begin_step: out-of-order step " + std::to_string(step_index) +
                           " (expected " + std::to_string(next_step_) + ")");
  }

  const auto t_step0 = trace_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  const auto& step = lists_->steps[step_index];
  // Ring slot owned by this step as issuer (its pull_for_next and its write-back/compute events live here).
  const size_t cur = slot_for_issuer(int64_t(step_index));
  const size_t pf_slot = slot_for_issuer(-1);
  const size_t ahead = size_t(pull_ahead_);
  const bool record_events = time_events_ || trace_enabled_;

  try {
    tracking_step_ = int(step_index);
    // Finalize any older write-back occupying this slot before reusing it (a write-back from ring_size_ steps ago).
    if (wb_pending_[cur]) {
      const auto twb0 = trace_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      commit_pending_wb(cur);
      if (trace_enabled_) {
        trace_steps_[step_index].wb_sync_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - twb0).count();
      }
    }

    // 1. Bind per-step workspace inside the pre-mapped transient streaming arena (zero VMM calls) when the walk
    // packed workspace into the arena, or delta-resize the fixed-VA workspace otherwise.
    const auto tws0 = trace_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const bool ws_in_arena = (lists_->workspace_object >= 0 && step.workspace_bytes > 0 &&
                              step.workspace_arena_offset != kNoArenaOffset);
    if (ws_in_arena) {
      const int ws_id = lists_->workspace_object;
      const size_t arena_mapped = table_.stream_arena_mapped_bytes();
      if (step.workspace_arena_offset > arena_mapped ||
          step.workspace_bytes > arena_mapped - step.workspace_arena_offset) {
        throw std::out_of_range("paged StepExecutor::begin_step: workspace arena range [" +
                                std::to_string(step.workspace_arena_offset) + ", " +
                                std::to_string(step.workspace_arena_offset + step.workspace_bytes) +
                                ") exceeds mapped streaming arena (" + std::to_string(arena_mapped) + " B)");
      }
      if (table_.get(ws_id).mapped_bytes > 0) {
        if (compute_stream_) CK(cudaStreamSynchronize(compute_stream_));
        table_.unmap_device(ws_id, &stats_.vmm);
      }
      // Order compute_stream_ after any in-flight D2H write-back reading overlapping arena bytes (GPU-side wait).
      if (compute_stream_) {
        const size_t ws_lo = step.workspace_arena_offset;
        const size_t ws_hi = ws_lo + step.workspace_bytes;
        for (size_t slot = 0; slot < wb_pending_.size(); ++slot) {
          if (!wb_pending_[slot]) continue;
          bool overlaps = false;
          for (const auto& wb : pending_wb_[slot]) {
            if (wb.arena_offset == kNoArenaOffset || wb.bytes == 0) continue;
            if (ws_lo < wb.arena_offset + wb.bytes && wb.arena_offset < ws_hi) {
              overlaps = true;
              break;
            }
          }
          if (overlaps) CK(cudaStreamWaitEvent(compute_stream_, wb_done_[slot], 0));
        }
        if (evict_bridge_) {
          evict_bridge_->wait_evict_fences_for_range(compute_stream_, ws_lo, ws_hi);
        }
      }
      table_.bind_arena_range(ws_id, 0, step.workspace_bytes, step.workspace_arena_offset);
      PassAcquisition ws_acq;
      ws_acq.piece = {ws_id, 0, step.workspace_bytes, 0, step.workspace_arena_offset, -1};
      ws_acq.step = tracking_step_;
      ws_acq.target_step = tracking_step_;
      pass_acquisitions_.push_back(ws_acq);
    } else {
      resize_workspace_for(step.workspace_bytes);
    }

    // 2. Map write-only / lent pieces for this step (zero H2D).
    issue_allocate(step.allocate);
    if (trace_enabled_) {
      trace_steps_[step_index].ws_alloc_ms +=
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tws0).count();
    }

    // 2b. This step's compute may write its allocate pieces and the ranges its write-back list names: mark both
    // dirty now, before compute runs, so the persistent-release guard in end_step sees real dirtiness even when
    // the write-back piece was omitted from the plan.
    for (const auto& p : step.allocate) {
      if (p.bytes > 0) table_.mark_dirty_range(p.object, p.offset, p.bytes);
    }
    for (const auto& p : step.write_back) {
      if (p.bytes > 0) table_.mark_dirty_range(p.object, p.offset, p.bytes);
    }

    // 3. Ensure this step's prefetched objects have arrived before compute reads them. Steps before pull_ahead
    // were served by pull_before_first (issuer -1, waited on by every such step); later steps wait on the slot of
    // the step that issued their pull, pull_ahead steps earlier.
    if (trace_enabled_) CK(cudaEventRecord(trace_wait_start_[step_index], compute_stream_));
    if (step_index < ahead) {
      if (pull_pending_[pf_slot]) {
        CK(cudaStreamWaitEvent(compute_stream_, pull_done_[pf_slot], 0));
        const size_t pf_steps = std::min(ahead, lists_->steps.size());
        if (step_index + 1 >= pf_steps) pull_pending_[pf_slot] = 0;
      }
    } else {
      const size_t issuer_slot = slot_for_issuer(int64_t(step_index) - int64_t(ahead));
      if (pull_pending_[issuer_slot]) {
        CK(cudaStreamWaitEvent(compute_stream_, pull_done_[issuer_slot], 0));
        pull_pending_[issuer_slot] = 0;
      }
    }
    if (trace_enabled_) CK(cudaEventRecord(trace_wait_end_[step_index], compute_stream_));

    // 3b. Reclaim staging ring space for any pull that already completed on copy_stream_ and keep staging
    // workers fed up to full ring capacity in walk order.
    {
      const auto ts0 = trace_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      pump_stage_queue(int(step_index));
      if (trace_enabled_) {
        trace_steps_[step_index].stage_issue_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
      }
    }

    current_step_ = step_index;
    state_ = PassState::InStep;
    next_pull_pending_ = !step.pull_for_next.empty();

    // 4. Issue pull_for_next now unless the caller asked to defer it until after step compute kernels are enqueued
    // (so wait_stage / host pull stalls never block compute_stream_ from launching step_index's kernels!).
    if (next_pull_pending_ && !defer_pull_for_next) {
      issue_next_pull();
    }

    if (record_events) CK(cudaEventRecord(timed_comp_[step_index].start, compute_stream_));
    if (trace_enabled_) {
      trace_steps_[step_index].begin_wall_ms +=
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
    }
  } catch (...) {
    state_ = PassState::Aborted;
    next_pull_pending_ = false;
    throw;
  }
}

void StepExecutor::issue_next_pull() {
  if (state_ != PassState::InStep || !next_pull_pending_ || !lists_) return;
  next_pull_pending_ = false;
  const size_t step_index = current_step_;
  const auto& step = lists_->steps[step_index];
  if (step.pull_for_next.empty()) return;
  const size_t cur = slot_for_issuer(int64_t(step_index));
  const bool record_events = time_events_ || trace_enabled_;
  try {
    const auto tpc0 = trace_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    commit_pending_pull_clears(cur);
    if (trace_enabled_) {
      trace_steps_[step_index].pull_clear_sync_ms +=
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tpc0).count();
    }
    const auto tp0 = trace_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    issue_pull_timed(step.pull_for_next, pull_done_[cur], record_events ? &timed_h2d_[step_index + 1] : nullptr);
    if (trace_enabled_) {
      trace_steps_[step_index].pull_enqueue_ms +=
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
    }
    pull_pending_[cur] = 1;
    pump_stage_queue(int(step_index));
  } catch (...) {
    state_ = PassState::Aborted;
    throw;
  }
}

void StepExecutor::end_step(size_t step_index) {
  if (state_ != PassState::InStep) {
    throw std::logic_error("paged StepExecutor::end_step: invalid state (expected InStep)");
  }
  if (!lists_ || step_index >= lists_->steps.size() || step_index != current_step_) {
    throw std::logic_error("paged StepExecutor::end_step: step index does not match active step");
  }

  // Ensure any deferred pull_for_next is flushed before step exit (e.g. a step that had no compute launch hook).
  if (next_pull_pending_) issue_next_pull();

  const auto t_end0 = trace_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  const auto& step = lists_->steps[step_index];
  const size_t cur = slot_for_issuer(int64_t(step_index));
  const bool record_events = time_events_ || trace_enabled_;

  try {
    if (record_events) {
      CK(cudaEventRecord(timed_comp_[step_index].end, compute_stream_));
      timed_comp_[step_index].recorded = true;
    }

    const bool has_wb = !step.write_back.empty();
    const bool has_rel = !step.release.empty();
    const bool has_hrel = !step.release_host.empty();
    const bool ws_in_arena = (lists_->workspace_object >= 0 && step.workspace_bytes > 0 &&
                              step.workspace_arena_offset != kNoArenaOffset);

    // Two-phase validation for write_back and release BEFORE enqueuing any D2H or mutating any binding/VA.
    if (has_wb) {
      for (const auto& p : step.write_back) {
        if (p.object < 0) throw std::invalid_argument("paged StepExecutor::end_step: negative write_back object id");
        const auto& rec = table_.get(p.object);
        if (p.offset > rec.va_bytes || p.bytes > rec.va_bytes - p.offset) {
          throw std::out_of_range("paged StepExecutor::end_step: write_back range exceeds VA for " + rec.name);
        }
        if (p.bytes > 0 && !table_.device_range_resident_or_bound(p.object, p.offset, p.bytes)) {
          throw std::logic_error("paged StepExecutor::end_step: write_back device range is not mapped/bound for " +
                                 rec.name);
        }
      }
    }
    if (has_rel) {
      check_no_release_pull_overlap(step.release, step.pull_for_next);
      for (const auto& p : step.release) {
        if (p.object < 0) throw std::invalid_argument("paged StepExecutor::end_step: negative release object id");
        const auto& rec = table_.get(p.object);
        if (p.offset > rec.va_bytes || p.bytes > rec.va_bytes - p.offset) {
          throw std::out_of_range("paged StepExecutor::end_step: release range exceeds VA for " + rec.name);
        }
      }
    }
    if (has_hrel) {
      for (const auto& p : step.release_host) {
        if (p.object < 0)
          throw std::invalid_argument("paged StepExecutor::end_step: negative release_host object id");
        const auto& rec = table_.get(p.object);
        if (p.offset > rec.va_bytes || p.bytes > rec.va_bytes - p.offset) {
          throw std::out_of_range("paged StepExecutor::end_step: release_host range exceeds VA for " + rec.name);
        }
      }
    }

    // Acquire all host backing for write_back pieces BEFORE enqueuing any D2H copy.
    if (has_wb) {
      const auto tha0 = trace_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      for (const auto& p : step.write_back) {
        if (p.bytes == 0) continue;
        try {
          table_.ensure_host_backing_range(p.object, p.offset, p.bytes, &stats_.host_vmm);
        } catch (const OutOfHostMemory&) {
          const auto& rec = table_.get(p.object);
          // Only spill transient write-backs (row_result / feature_tap) on live OS/WDDM pinned OOM;
          // persistent objects and explicit zero-cap pool tests must still surface OutOfHostMemory.
          if (rec.persistent || rec.has_host_backing() || rec.host_pageable || rec.external_host) throw;
          (void)cudaGetLastError();
          table_.ensure_host_backing_range(p.object, p.offset, p.bytes, HostTier::pageable, &stats_.host_vmm);
        }
      }
      if (trace_enabled_) {
        trace_steps_[step_index].end_host_alloc_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tha0).count();
      }
    }

    if (has_wb || has_rel || ws_in_arena) {
      CK(cudaEventRecord(compute_done_step_[step_index], compute_stream_));
    }

    if (has_wb) {
      CK(cudaStreamWaitEvent(copy_stream_, compute_done_step_[step_index], 0));
      if (record_events) CK(cudaEventRecord(timed_d2h_[step_index].start, copy_stream_));
      pending_wb_[cur].clear();
      uint64_t step_d2h_bytes = 0;
      uint64_t step_d2h_ops = 0;
      constexpr size_t kMaxAsyncWbSlotBytes = size_t(64) << 20;
      size_t pageable_slot_need = 0;
      for (const auto& p : step.write_back) {
        if (p.bytes == 0) continue;
        const auto& rec = table_.get(p.object);
        if (rec.host_tier == HostTier::pageable && p.bytes <= kMaxAsyncWbSlotBytes) {
          pageable_slot_need += (p.bytes + 255u) & ~size_t(255u);
        }
      }
      const bool use_slot_bounce = (pageable_slot_need > 0 && pageable_slot_need <= kMaxAsyncWbSlotBytes);
      uint8_t* wb_slot_buf = nullptr;
      if (use_slot_bounce) {
        try {
          wb_slot_buf = transfer_engine_->ensure_wb_bounce_slot(cur, pageable_slot_need);
        } catch (const OutOfHostMemory&) {
          (void)cudaGetLastError();
          wb_slot_buf = nullptr;
        }
      }
      size_t wb_bounce_off = 0;
      for (const auto& p : step.write_back) {
        if (p.bytes == 0) continue;
        const auto& rec = table_.get(p.object);
        const uint8_t* dev_src = table_.current_device_ptr(p.object, p.offset, p.bytes);
        size_t wb_arena_off = p.arena_offset;
        if (wb_arena_off == kNoArenaOffset && rec.is_arena_bound() && table_.stream_arena_ptr()) {
          wb_arena_off = size_t(dev_src - table_.stream_arena_ptr());
        }
        if (rec.host_tier == HostTier::pageable) {
          if (wb_slot_buf && p.bytes <= kMaxAsyncWbSlotBytes) {
            uint8_t* const bptr = wb_slot_buf + wb_bounce_off;
            wb_bounce_off += (p.bytes + 255u) & ~size_t(255u);
            CK(cudaMemcpyAsync(bptr, dev_src, p.bytes, cudaMemcpyDeviceToHost, copy_stream_));
            pending_wb_[cur].push_back({p.object, p.offset, p.bytes, wb_arena_off, bptr});
          } else {
            copy_d2h_host_aware(rec.host_ptr() + p.offset, HostTier::pageable, dev_src, p.bytes, copy_stream_);
            table_.add_host_valid_range(p.object, p.offset, p.bytes);
            table_.clear_dirty_range(p.object, p.offset, p.bytes);
          }
        } else {
          CK(cudaMemcpyAsync(rec.host_ptr() + p.offset, dev_src, p.bytes, cudaMemcpyDeviceToHost, copy_stream_));
          pending_wb_[cur].push_back({p.object, p.offset, p.bytes, wb_arena_off, nullptr});
        }
        stats_.d2h_bytes += p.bytes;
        ++stats_.write_back_ops;
        step_d2h_bytes += p.bytes;
        ++step_d2h_ops;
      }
      if (record_events) {
        CK(cudaEventRecord(timed_d2h_[step_index].end, copy_stream_));
        timed_d2h_[step_index].recorded = true;
      }
      if (trace_enabled_) {
        trace_steps_[step_index].d2h_bytes += step_d2h_bytes;
        trace_steps_[step_index].d2h_ops += step_d2h_ops;
      }
      if (!pending_wb_[cur].empty()) {
        for (const auto& wb : pending_wb_[cur]) wb_inflight_bytes_ += wb.bytes;
        CK(cudaEventRecord(wb_done_[cur], copy_stream_));
        wb_pending_[cur] = 1;
      }
    }

    // Track arena intervals released by this step for overlap-aware GPU WAR fencing in subsequent issue_pull calls.
    if (has_rel || ws_in_arena) {
      bool has_vmm_release = false;
      bool has_arena_release = ws_in_arena;
      for (const auto& p : step.release) {
        if (p.bytes == 0) continue;
        if (p.arena_offset != kNoArenaOffset)
          has_arena_release = true;
        else
          has_vmm_release = true;
      }

      const auto tv0 = trace_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      if (has_vmm_release) {
        // Keep::lent VMM unmap does not synchronize GPU streams: wait until compute AND any overlapping in-flight
        // copy-stream work (write-back or prefetched H2Ds) have completed before cuMemUnmap.
        if (has_wb) {
          commit_pending_wb(cur);
          commit_all_pull_clears();
        } else {
          CK(cudaEventSynchronize(compute_done_step_[step_index]));
          // Only sync an in-flight pull slot if its pending pieces overlap a VMM piece being released here.
          const size_t gran = table_.granule();
          for (size_t slot = 0; slot < pull_pending_.size(); ++slot) {
            if (!pull_pending_[slot] && pending_pull_clears_[slot].empty()) continue;
            bool overlaps = false;
            for (const auto& p : pending_pull_clears_[slot]) {
              if (p.bytes == 0 || p.arena_offset != kNoArenaOffset) continue;
              const size_t p_g0 = p.offset / gran, p_g1 = (p.offset + p.bytes + gran - 1) / gran;
              for (const auto& r : step.release) {
                if (r.bytes == 0 || r.arena_offset != kNoArenaOffset || r.object != p.object) continue;
                const size_t r_g0 = r.offset / gran, r_g1 = (r.offset + r.bytes + gran - 1) / gran;
                if (r_g0 < p_g1 && p_g0 < r_g1) {
                  overlaps = true;
                  break;
                }
              }
              if (overlaps) break;
            }
            if (overlaps) commit_pending_pull_clears(slot);
          }
        }
      } else if (has_arena_release) {
        // Prune already-completed GPU steps and record every released arena interval tagged with step_index so any
        // future overlapping H2D pull waits on compute_done_step_[step_index] even across deep CPU lookahead.
        prune_arena_releases();
        for (const auto& p : step.release) {
          if (p.bytes > 0 && p.arena_offset != kNoArenaOffset) {
            arena_release_log_.push_back({step_index, p.arena_offset, p.arena_offset + p.bytes});
          }
        }
        if (ws_in_arena) {
          arena_release_log_.push_back(
              {step_index, step.workspace_arena_offset, step.workspace_arena_offset + step.workspace_bytes});
        }
      }

      // Two-phase persistent-dirty verification across ALL release pieces BEFORE unbinding or unmapping piece 0.
      for (const auto& p : step.release) {
        if (p.bytes == 0) continue;
        const auto& rec = table_.get(p.object);
        if (rec.persistent && rec.has_dirty_in(p.offset, p.bytes) &&
            !dirty_covered_by_pending(p.object, p.offset, p.bytes)) {
          throw std::logic_error("paged StepExecutor: releasing dirty persistent range without write-back: " +
                                 rec.name);
        }
      }

      // Apply releases: streamed pieces unbind in ObjectTable (0 VMM calls); lent pieces unmap their intervals.
      for (const auto& p : step.release) {
        if (p.bytes == 0) continue;
        if (p.arena_offset != kNoArenaOffset) {
          table_.unbind_arena_range(p.object, p.offset, p.bytes, p.arena_offset);
        } else {
          table_.release_device_range(p.object, p.offset, p.bytes, &stats_.vmm);
        }
        ++stats_.release_ops;
        forget_acquisition(p);  // this pass no longer owns the range; abort/finish must not release it again
      }
      if (ws_in_arena) {
        const int ws_id = lists_->workspace_object;
        const StepPiece ws_piece{ws_id, 0, step.workspace_bytes, 0, step.workspace_arena_offset, -1};
        table_.unbind_arena_range(ws_id, 0, step.workspace_bytes, step.workspace_arena_offset);
        forget_acquisition(ws_piece);
      }
      if (trace_enabled_) {
        trace_steps_[step_index].end_vmm_rel_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
      }
    }

    if (has_hrel) {
      const auto thr0 = trace_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      // Only host-sync objects that actually invoke cuMemUnmap (non-host-arena-backed objects). Pre-mapped
      // host-scratch-arena slices keep their pinned pages mapped for the whole pass, and FIFO copy_stream_
      // orders any prior D2H/H2D strictly ahead of subsequent reuse on the same copy_stream_.
      std::vector<StepPiece> unmap_hrel;
      for (const auto& p : step.release_host) {
        if (p.bytes == 0) continue;
        const auto& rec = table_.get(p.object);
        if (!rec.external_host && !(rec.is_transient_host_span() && rec.host_tier == HostTier::pinned)) {
          unmap_hrel.push_back(p);
        }
      }
      if (!unmap_hrel.empty()) {
        sync_and_commit_wb_for(unmap_hrel);
        sync_and_commit_pulls_for(unmap_hrel);
      }
      std::vector<int> freed;
      for (const auto& p : step.release_host) {
        if (p.bytes == 0) continue;
        bool seen = false;
        for (int id : freed) seen = seen || id == p.object;
        if (seen) continue;
        freed.push_back(p.object);
        table_.release_host_backing(p.object, &stats_.host_vmm);
      }
      if (trace_enabled_) {
        trace_steps_[step_index].end_hrel_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - thr0).count();
      }
    }

    // Reclaim any newly completed pulls and evictions, and refill the staging ring ahead of the GPU.
    if (evict_bridge_) evict_bridge_->poll_evictions();
    pump_stage_queue(int(step_index));

    if (trace_enabled_) {
      const double tot =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_end0).count();
      auto& r = trace_steps_[step_index];
      r.end_wall_ms += tot;
      r.end_other_ms += std::max(0.0, tot - (r.end_host_alloc_ms + r.end_vmm_rel_ms + r.end_hrel_ms));
    }
  } catch (...) {
    state_ = PassState::Aborted;
    throw;
  }

  ++stats_.steps_executed;
  next_step_ = step_index + 1;
  state_ = PassState::BetweenSteps;
}

void StepExecutor::write_step_trace() {
  if (!trace_enabled_ || trace_path_.empty() || !lists_) return;

  const auto pass_wall_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - trace_pass_t0_).count();
  const ProcessMemorySample pm1 = sample_process_memory();
  trace_ws_after_bytes_ = pm1.working_set_bytes;
  trace_private_after_bytes_ = pm1.private_bytes;
  trace_page_faults_after_ = pm1.page_faults;

  float pass_gpu_ms = 0.0f;
  (void)cudaEventElapsedTime(&pass_gpu_ms, trace_pass_start_ev_, trace_pass_end_ev_);

  auto ev_ms = [&](const CudaEvent& ev) -> double {
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, trace_pass_start_ev_, ev) == cudaSuccess) return double(ms);
    return -1.0;
  };
  auto span_ms = [&](const TimedSpan& sp, double* t0, double* t1) -> double {
    if (!sp.recorded) {
      *t0 = -1.0;
      *t1 = -1.0;
      return 0.0;
    }
    *t0 = ev_ms(sp.start);
    *t1 = ev_ms(sp.end);
    float d = 0.0f;
    if (cudaEventElapsedTime(&d, sp.start, sp.end) == cudaSuccess) return double(d);
    return 0.0;
  };

  // Aggregate CPU staging worker timing records by issuer_step (-1 = before_first).
  {
    std::lock_guard<std::mutex> tlock(trace_stage_mu_);
    for (const auto& rec : trace_stage_recs_) {
      StepTraceRow* row = (rec.issuer_step < 0)
                              ? &trace_before_first_
                              : (size_t(rec.issuer_step) < trace_steps_.size() ? &trace_steps_[size_t(rec.issuer_step)]
                                                                               : nullptr);
      if (!row) continue;
      row->stage_bytes += rec.bytes;
      ++row->stage_jobs;
      row->stage_cpu_ms += rec.dur_ms;
      if (row->stage_t0_ms < 0.0 || rec.t0_ms < row->stage_t0_ms) row->stage_t0_ms = rec.t0_ms;
      if (rec.t1_ms > row->stage_t1_ms) row->stage_t1_ms = rec.t1_ms;
    }
  }

  auto write_one_file = [&](const std::string& path) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return;
    char buf[1024];
    double bf_h2d_t0 = -1.0, bf_h2d_t1 = -1.0;
    const double bf_h2d_ms = !timed_h2d_.empty() ? span_ms(timed_h2d_[0], &bf_h2d_t0, &bf_h2d_t1) : 0.0;
    std::snprintf(buf, sizeof(buf),
                  "{\n"
                  "  \"pass_index\": %zu,\n"
                  "  \"pull_ahead\": %d,\n"
                  "  \"stage_ahead\": %d,\n"
                  "  \"stage_threads\": %zu,\n"
                  "  \"stage_cap_bytes\": %zu,\n"
                  "  \"n_steps\": %zu,\n"
                  "  \"pass_wall_ms\": %.4f,\n"
                  "  \"pass_gpu_ms\": %.4f,\n"
                  "  \"start_pass_wall_ms\": %.4f,\n"
                  "  \"stage_pool_alloc_ms\": %.4f,\n"
                  "  \"finish_drain_ms\": %.4f,\n"
                  "  \"ws_before_bytes\": %llu,\n"
                  "  \"ws_after_bytes\": %llu,\n"
                  "  \"private_after_bytes\": %llu,\n"
                  "  \"page_faults_delta\": %llu,\n",
                  trace_pass_index_, lists_->pull_ahead, lists_->stage_ahead, transfer_engine_->worker_count(),
                  transfer_engine_->pass_stage_bytes(),
                  trace_steps_.size(), pass_wall_ms, double(pass_gpu_ms), trace_start_pass_ms_,
                  trace_stage_pool_alloc_ms_, trace_finish_drain_ms_,
                  static_cast<unsigned long long>(trace_ws_before_bytes_),
                  static_cast<unsigned long long>(trace_ws_after_bytes_),
                  static_cast<unsigned long long>(trace_private_after_bytes_),
                  static_cast<unsigned long long>(trace_page_faults_after_ >= trace_page_faults_before_
                                                      ? trace_page_faults_after_ - trace_page_faults_before_
                                                      : 0));
    out << buf;
    std::snprintf(buf, sizeof(buf),
                  "  \"before_first\": {\"h2d_t0_ms\": %.4f, \"h2d_t1_ms\": %.4f, \"h2d_ms\": %.4f, "
                  "\"h2d_bytes\": %llu, \"h2d_ops\": %llu, \"h2d_pieces\": %llu, "
                  "\"stage_bytes\": %llu, \"stage_jobs\": %llu, \"stage_cpu_ms\": %.4f, "
                  "\"stage_t0_ms\": %.4f, \"stage_t1_ms\": %.4f, \"stage_wait_ms\": %.4f, "
                  "\"pull_enqueue_ms\": %.4f},\n"
                  "  \"steps\": [\n",
                  bf_h2d_t0, bf_h2d_t1, bf_h2d_ms, static_cast<unsigned long long>(trace_before_first_.h2d_bytes),
                  static_cast<unsigned long long>(trace_before_first_.h2d_ops),
                  static_cast<unsigned long long>(trace_before_first_.h2d_pieces),
                  static_cast<unsigned long long>(trace_before_first_.stage_bytes),
                  static_cast<unsigned long long>(trace_before_first_.stage_jobs), trace_before_first_.stage_cpu_ms,
                  trace_before_first_.stage_t0_ms, trace_before_first_.stage_t1_ms, trace_before_first_.stage_wait_ms,
                  trace_before_first_.pull_enqueue_ms);
    out << buf;
    for (size_t i = 0; i < trace_steps_.size(); ++i) {
      const auto& r = trace_steps_[i];
      double c0 = -1.0, c1 = -1.0, h0 = -1.0, h1 = -1.0, d0 = -1.0, d1 = -1.0;
      const double comp_ms = i < timed_comp_.size() ? span_ms(timed_comp_[i], &c0, &c1) : 0.0;
      const double h2d_ms = (i + 1) < timed_h2d_.size() ? span_ms(timed_h2d_[i + 1], &h0, &h1) : 0.0;
      const double d2h_ms = i < timed_d2h_.size() ? span_ms(timed_d2h_[i], &d0, &d1) : 0.0;
      const double wt0 = i < trace_wait_start_.size() ? ev_ms(trace_wait_start_[i]) : -1.0;
      const double wt1 = i < trace_wait_end_.size() ? ev_ms(trace_wait_end_[i]) : -1.0;
      const double wait_gpu_ms = (wt0 >= 0.0 && wt1 >= wt0) ? (wt1 - wt0) : 0.0;
      const double post_wait_gap_ms = (wt1 >= 0.0 && c0 >= wt1) ? (c0 - wt1) : 0.0;
      std::snprintf(
          buf, sizeof(buf),
          "    {\"index\": %d, \"kind\": %d, \"visit\": %d, \"physical_layer\": %d, \"slice\": %d, \"rows\": %d, "
          "\"ws_bytes\": %zu, \"wait_t0_ms\": %.4f, \"wait_t1_ms\": %.4f, \"pull_wait_gpu_ms\": %.4f, "
          "\"post_wait_gap_ms\": %.4f, \"comp_t0_ms\": %.4f, \"comp_t1_ms\": %.4f, \"comp_ms\": %.4f, "
          "\"h2d_t0_ms\": %.4f, \"h2d_t1_ms\": %.4f, \"h2d_ms\": %.4f, \"h2d_bytes\": %llu, \"h2d_ops\": %llu, "
          "\"h2d_pieces\": %llu, \"d2h_t0_ms\": %.4f, \"d2h_t1_ms\": %.4f, \"d2h_ms\": %.4f, \"d2h_bytes\": %llu, "
          "\"d2h_ops\": %llu, \"stage_bytes\": %llu, \"stage_jobs\": %llu, \"stage_cpu_ms\": %.4f, "
          "\"stage_t0_ms\": %.4f, \"stage_t1_ms\": %.4f, \"begin_wall_ms\": %.4f, \"end_wall_ms\": %.4f, "
          "\"wb_sync_ms\": %.4f, \"ws_alloc_ms\": %.4f, \"pull_clear_sync_ms\": %.4f, \"stage_issue_ms\": %.4f, "
          "\"stage_wait_ms\": %.4f, \"pull_enqueue_ms\": %.4f, \"rebind_ms\": %.4f, \"kernel_launch_ms\": %.4f, "
          "\"end_host_alloc_ms\": %.4f, \"end_vmm_rel_ms\": %.4f, \"end_hrel_ms\": %.4f, \"end_other_ms\": %.4f}%s\n",
          r.index, r.kind, r.visit, r.physical_layer, r.slice, r.rows, r.ws_bytes, wt0, wt1, wait_gpu_ms,
          post_wait_gap_ms, c0, c1, comp_ms, h0, h1, h2d_ms, static_cast<unsigned long long>(r.h2d_bytes),
          static_cast<unsigned long long>(r.h2d_ops), static_cast<unsigned long long>(r.h2d_pieces), d0, d1, d2h_ms,
          static_cast<unsigned long long>(r.d2h_bytes), static_cast<unsigned long long>(r.d2h_ops),
          static_cast<unsigned long long>(r.stage_bytes), static_cast<unsigned long long>(r.stage_jobs), r.stage_cpu_ms,
          r.stage_t0_ms, r.stage_t1_ms, r.begin_wall_ms, r.end_wall_ms, r.wb_sync_ms, r.ws_alloc_ms,
          r.pull_clear_sync_ms, r.stage_issue_ms, r.stage_wait_ms, r.pull_enqueue_ms, r.rebind_ms, r.kernel_launch_ms,
          r.end_host_alloc_ms, r.end_vmm_rel_ms, r.end_hrel_ms, r.end_other_ms,
          (i + 1 < trace_steps_.size()) ? "," : "");
      out << buf;
    }
    out << "  ]\n}\n";
  };

  // Write per-pass numbered trace (<stem>.pass<k>.json) AND latest pass (<trace_path_>) so multi-request runs keep
  // every pass's full per-step timeline.
  write_one_file(trace_path_);
  const size_t dot = trace_path_.find_last_of('.');
  const std::string indexed = (dot != std::string::npos)
                                  ? (trace_path_.substr(0, dot) + ".pass" + std::to_string(trace_pass_index_) +
                                     trace_path_.substr(dot))
                                  : (trace_path_ + ".pass" + std::to_string(trace_pass_index_));
  write_one_file(indexed);
  ++trace_pass_index_;
}

void StepExecutor::finish_pass(bool return_to_decode) {
  if (state_ == PassState::Idle) return;
  if (state_ == PassState::InStep) {
    throw std::logic_error("paged StepExecutor::finish_pass: cannot finish inside a step (call end_step or abort_pass)");
  }
  if (state_ == PassState::Aborted) {
    abort_pass();
    return;
  }

  const auto td0 = trace_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (trace_enabled_ && compute_stream_) CK(cudaEventRecord(trace_pass_end_ev_, compute_stream_));
  if (streams_ready_) CK(cudaStreamSynchronize(copy_stream_));
  if (compute_stream_) CK(cudaStreamSynchronize(compute_stream_));
  if (evict_bridge_) evict_bridge_->drain_evictions();
  transfer_engine_->set_async_concurrency_limit(0);
  if (trace_enabled_) {
    trace_finish_drain_ms_ =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
  }

  // Commit any trailing async write-backs now that copy_stream_ has drained.
  for (size_t slot = 0; slot < wb_pending_.size(); ++slot) commit_pending_wb(slot);
  commit_all_pull_clears();
  const size_t unconsumed_stage_count =
      stage_pending_.size() + (stage_schedule_.size() > stage_schedule_pos_
                                   ? (stage_schedule_.size() - stage_schedule_pos_)
                                   : 0);
  std::string unconsumed_stage_desc;
  if (!stage_pending_.empty()) {
    const auto& first_stage = stage_pending_.front().piece;
    const auto& rec = table_.get(first_stage.object);
    unconsumed_stage_desc = "'" + rec.name + "' slice " + std::to_string(first_stage.slice) + " [" +
                            std::to_string(first_stage.offset) + ", " +
                            std::to_string(first_stage.offset + first_stage.bytes) + ")";
  } else if (stage_schedule_pos_ < stage_schedule_.size()) {
    const auto& first_stage = stage_schedule_[stage_schedule_pos_].piece;
    const auto& rec = table_.get(first_stage.object);
    unconsumed_stage_desc = "'" + rec.name + "' slice " + std::to_string(first_stage.slice) + " [" +
                            std::to_string(first_stage.offset) + ", " +
                            std::to_string(first_stage.offset + first_stage.bytes) + ")";
  }
  // Keep stage_buf_ allocated and worker threads warm across prefill passes of the same capacity so back-to-back
  // requests avoid repeating cudaHostAlloc(2.6 GiB) and first-touch faults; release_stage_ring() runs on
  // load_plan(nullptr), abort_pass(), capacity change, or ~StepExecutor().
  drain_stage_workers();
  stage_head_ = 0;
  stage_tail_ = 0;
  stage_live_.clear();
  stage_pending_.clear();
  stage_pending_by_obj_.clear();
  stage_schedule_.clear();
  stage_schedule_objs_.clear();
  stage_batch_rem_.clear();
  stage_schedule_pos_ = 0;
  stage_prefetched_pos_ = 0;

  if (time_events_) {
    auto sum_spans = [](const std::vector<TimedSpan>& spans) -> double {
      double total = 0.0;
      for (const auto& sp : spans) {
        if (!sp.recorded) continue;
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, sp.start, sp.end));
        total += double(ms);
      }
      return total;
    };
    stats_.h2d_ms += sum_spans(timed_h2d_);
    stats_.d2h_ms += sum_spans(timed_d2h_);
    stats_.compute_ms += sum_spans(timed_comp_);
  }
  {
    StepExecStats delta{};
    delta.h2d_bytes = stats_.h2d_bytes - pass_start_stats_.h2d_bytes;
    delta.d2d_bytes = stats_.d2d_bytes - pass_start_stats_.d2d_bytes;
    delta.d2h_bytes = stats_.d2h_bytes - pass_start_stats_.d2h_bytes;
    delta.stage_bytes = stats_.stage_bytes - pass_start_stats_.stage_bytes;
    delta.h2d_ms = std::max(0.0, stats_.h2d_ms - pass_start_stats_.h2d_ms);
    delta.d2h_ms = std::max(0.0, stats_.d2h_ms - pass_start_stats_.d2h_ms);
    delta.stage_ms = std::max(0.0, stats_.stage_ms - pass_start_stats_.stage_ms);
    delta.compute_ms = std::max(0.0, stats_.compute_ms - pass_start_stats_.compute_ms);
    delta.steps_executed = stats_.steps_executed - pass_start_stats_.steps_executed;
    last_pass_stats_ = delta;
  }
  if (trace_enabled_) {
    write_step_trace();
  }

  // Whatever this pass acquired that its steps never released is a walk bug on this success path (M-2): retire the
  // ranges so nothing leaks, but refuse loudly below after the pass state has been reset. Resident holds are
  // runtime-owned and not tracked here.
  std::vector<PassAcquisition> leftover = pass_acquisitions_;
  pass_acquisitions_.clear();
  std::vector<PromotedArenaSlot> promoted = std::move(pass_promoted_);
  pass_promoted_.clear();
  uint64_t leftover_bytes = 0;
  for (auto it = leftover.rbegin(); it != leftover.rend(); ++it) {
    leftover_bytes += it->piece.bytes;
    try {
      if (it->piece.arena_offset != kNoArenaOffset) {
        table_.unbind_arena_range(it->piece.object, it->piece.offset, it->piece.bytes, it->piece.arena_offset);
      } else {
        table_.release_device_range(it->piece.object, it->piece.offset, it->piece.bytes, &stats_.vmm);
      }
      ++stats_.release_ops;
    } catch (...) {
    }
  }
  if (!leftover.empty()) {
    stats_.unreleased_pass_acquisitions += leftover.size();
    stats_.unreleased_pass_bytes += leftover_bytes;
  }

  if (lists_ && lists_->workspace_object >= 0) {
    table_.unmap_device(lists_->workspace_object, &stats_.vmm);
  }

  reset_pass_state();

  if (unconsumed_stage_count > 0) {
    throw std::logic_error("paged StepExecutor::finish_pass: " + std::to_string(unconsumed_stage_count) +
                           " staged piece(s) were never consumed by a pull; first: " + unconsumed_stage_desc);
  }
  if (!leftover.empty()) {
    const PassAcquisition& first = leftover.front();
    const auto& rec = table_.get(first.piece.object);
    throw std::logic_error("paged StepExecutor::finish_pass: " + std::to_string(leftover.size()) +
                           " pass acquisition(s) (" + std::to_string(leftover_bytes) +
                           " B) were never released by the step lists; first: '" + rec.name + "' [" +
                           std::to_string(first.piece.offset) + ", " +
                           std::to_string(first.piece.offset + first.piece.bytes) + ") acquired at step " +
                           std::to_string(first.step) + " for step " + std::to_string(first.target_step) +
                           "; the walk must release every pulled/allocated range");
  }
  if (return_to_decode && !promoted.empty() && evict_bridge_) {
    evict_bridge_->record_promoted_slots(promoted);
  }
}

void StepExecutor::reset_pass_state() noexcept {
  std::fill(pull_pending_.begin(), pull_pending_.end(), uint8_t(0));
  std::fill(wb_pending_.begin(), wb_pending_.end(), uint8_t(0));
  wb_inflight_bytes_ = 0;
  for (auto& pending : pending_wb_) pending.clear();
  for (auto& pending : pending_pull_clears_) pending.clear();
  arena_release_log_.clear();
  next_pull_pending_ = false;
  tracking_step_ = -1;
  timed_h2d_.clear();
  timed_d2h_.clear();
  timed_comp_.clear();
  trace_wait_start_.clear();
  trace_wait_end_.clear();
  trace_steps_.clear();
  trace_enabled_ = false;
  lists_ = nullptr;
  compute_stream_ = nullptr;
  time_events_ = false;
  next_step_ = 0;
  current_step_ = 0;
  state_ = PassState::Idle;
}

void StepExecutor::abort_pass() noexcept {
  if (state_ == PassState::Idle) return;
  transfer_engine_->set_async_concurrency_limit(0);
  drain();
  // NEVER discard in-flight single-copy evictions on pass abort: VRAM slots may already be clobbered,
  // so drain them cleanly to host validity for lossless recovery on the next publish.
  if (evict_bridge_) {
    try {
      evict_bridge_->drain_evictions();
    } catch (...) {
    }
  }
  try {
    commit_all_pull_clears();
  } catch (...) {
  }
  try {
    release_stage_ring();
  } catch (...) {
  }
  // Hand back every range this pass pulled or allocated and never released, newest first, so an aborted pass
  // leaks no device references. Ranges held before the pass (e.g. PagedRuntime's resident pins) are untouched.
  // Unlike finish_pass this stays silent (M-2): an abort is already an error path.
  release_pass_acquisitions();
  pass_promoted_.clear();
  if (lists_ && lists_->workspace_object >= 0) {
    try {
      table_.unmap_device(lists_->workspace_object, nullptr);
    } catch (...) {
    }
  }
  reset_pass_state();
}

}  // namespace flyx::cuda::paged
