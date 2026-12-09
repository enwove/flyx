// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/step_executor.h"

#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace flyx::cuda::paged {

StepExecutor::StepExecutor(ObjectTable& table) : table_(table) {}

StepExecutor::~StepExecutor() {
  drain();
  try {
    stop_stage_pool();
    release_stage_ring();
  } catch (...) {
  }
}

void StepExecutor::ensure_stage_pool() {
  if (stage_buf_ || !lists_) return;
  // Compute the exact peak live bytes in the circular pinned staging buffer by simulating the pass's stage
  // and pull schedule (pending unpulled pieces + in-flight H2D pieces across the pull_ahead + 1 event ring),
  // plus one max_piece_bytes wrap slack so no staged piece splits across the wrap boundary.
  size_t max_piece_bytes = 0;
  size_t total_stage_pieces = 0;
  for (const auto& p : lists_->stage_before_first) {
    if (p.bytes > 0) {
      max_piece_bytes = std::max(max_piece_bytes, p.bytes);
      ++total_stage_pieces;
    }
  }
  for (const auto& st : lists_->steps) {
    for (const auto& p : st.stage) {
      if (p.bytes > 0) {
        max_piece_bytes = std::max(max_piece_bytes, p.bytes);
        ++total_stage_pieces;
      }
    }
  }
  if (total_stage_pieces == 0 || max_piece_bytes == 0) return;

  const size_t ring_n = size_t(std::max(1, pull_ahead_)) + 1;
  std::deque<StepPiece> sim_pending;
  std::vector<size_t> sim_slot_bytes(ring_n, 0);
  size_t live_pending = 0;
  size_t live_inflight = 0;
  size_t peak_live = 0;
  auto sim_stage = [&](const std::vector<StepPiece>& ps) {
    for (const auto& p : ps) {
      if (p.bytes == 0) continue;
      sim_pending.push_back(p);
      live_pending += p.bytes;
    }
    peak_live = std::max(peak_live, live_pending + live_inflight);
  };
  auto sim_pull = [&](const std::vector<StepPiece>& ps, size_t slot) {
    if (ps.empty()) return;
    live_inflight -= sim_slot_bytes[slot];
    sim_slot_bytes[slot] = 0;
    for (const auto& p : ps) {
      if (p.bytes == 0) continue;
      for (auto it = sim_pending.begin(); it != sim_pending.end(); ++it) {
        if (it->object == p.object && it->offset == p.offset && it->bytes == p.bytes) {
          live_pending -= it->bytes;
          sim_pending.erase(it);
          sim_slot_bytes[slot] += p.bytes;
          live_inflight += p.bytes;
          break;
        }
      }
    }
    peak_live = std::max(peak_live, live_pending + live_inflight);
  };
  sim_stage(lists_->stage_before_first);
  sim_pull(lists_->pull_before_first, slot_for_issuer(-1));
  for (size_t si = 0; si < lists_->steps.size(); ++si) {
    sim_stage(lists_->steps[si].stage);
    sim_pull(lists_->steps[si].pull_for_next, slot_for_issuer(int64_t(si)));
  }

  // Round up to 256 B; add max_piece_bytes wrap margin so a piece near the buffer tail can wrap cleanly to 0
  // without colliding with live staged/in-flight ranges at the front of the buffer.
  const size_t cap = ((peak_live + max_piece_bytes) + 255) & ~size_t(255);
  CK(cudaHostAlloc(reinterpret_cast<void**>(&stage_buf_), cap, cudaHostAllocDefault));
  stage_cap_ = cap;
  stage_write_pos_ = 0;
  stage_pending_.clear();
  stage_in_flight_.clear();
  if (!stage_running_) {
    stage_stop_ = false;
    stage_thread_ = std::thread([this] {
      for (;;) {
        StageJob job;
        {
          std::unique_lock<std::mutex> lock(stage_mu_);
          stage_cv_.wait(lock, [this] { return stage_stop_ || !stage_queue_.empty(); });
          if (stage_queue_.empty()) return;
          job = stage_queue_.front();
          stage_queue_.pop();
        }
        if (job.bytes > 0) std::memcpy(job.dst, job.src, job.bytes);
        {
          std::lock_guard<std::mutex> lock(stage_mu_);
          stage_done_.insert(job.seq);
        }
        stage_done_cv_.notify_all();
      }
    });
    stage_running_ = true;
  }
}

void StepExecutor::issue_stage(const std::vector<StepPiece>& pieces) {
  if (pieces.empty()) return;
  ensure_stage_pool();
  if (!stage_buf_ || stage_cap_ == 0) {
    throw std::logic_error("paged StepExecutor::issue_stage: stage pieces but no staging ring (no lists?)");
  }
  for (const auto& p : pieces) {
    if (p.bytes == 0) continue;
    if (p.object < 0) throw std::invalid_argument("paged StepExecutor::issue_stage: negative object id");
    const auto& rec = table_.get(p.object);
    if (p.offset > rec.va_bytes || p.bytes > rec.va_bytes - p.offset)
      throw std::out_of_range("paged StepExecutor::issue_stage: range exceeds VA for " + rec.name);
    if (!rec.host_ptr())
      throw std::logic_error("paged StepExecutor::issue_stage: no host copy to stage for " + rec.name);
    if (p.bytes > stage_cap_) {
      throw std::out_of_range("paged StepExecutor::issue_stage: piece (" + std::to_string(p.bytes) +
                              " B) exceeds staging ring capacity (" + std::to_string(stage_cap_) + " B) for " +
                              rec.name);
    }

    size_t off = stage_write_pos_;
    if (off + p.bytes > stage_cap_) off = 0;
    const size_t end = off + p.bytes;

    // Retire any in-flight H2D pull reading from [off, end) before the CPU staging thread writes into it.
    for (;;) {
      int overlap_slot = -1;
      for (const auto& inf : stage_in_flight_) {
        if (inf.buf_off < end && off < inf.buf_off + inf.buf_bytes) {
          overlap_slot = inf.pull_slot;
          break;
        }
      }
      if (overlap_slot < 0) break;
      CK(cudaEventSynchronize(pull_done_[size_t(overlap_slot)]));
      stage_in_flight_.erase(std::remove_if(stage_in_flight_.begin(), stage_in_flight_.end(),
                                            [overlap_slot](const StageInFlight& e) {
                                              return e.pull_slot == overlap_slot;
                                            }),
                             stage_in_flight_.end());
    }

    // Fail loudly rather than silently overwriting an unpulled staged piece.
    for (const auto& pend : stage_pending_) {
      if (pend.buf_off < end && off < pend.buf_off + pend.buf_bytes) {
        throw std::logic_error("paged StepExecutor::issue_stage: staging ring overflow for '" + rec.name +
                               "' ([" + std::to_string(off) + ", " + std::to_string(end) +
                               ") overlaps unpulled staged piece [" + std::to_string(pend.buf_off) + ", " +
                               std::to_string(pend.buf_off + pend.buf_bytes) + ") in cap " +
                               std::to_string(stage_cap_) + " B)");
      }
    }

    stage_write_pos_ = (end == stage_cap_) ? 0 : end;

    StageJob job;
    job.seq = stage_next_seq_++;
    job.src = rec.host_ptr() + p.offset;
    job.dst = stage_buf_ + off;
    job.bytes = p.bytes;
    stage_pending_.push_back({p, off, p.bytes, job.seq});
    {
      std::lock_guard<std::mutex> lock(stage_mu_);
      stage_queue_.push(job);
    }
    stage_cv_.notify_one();
    ++stats_.stage_ops;
    stats_.stage_bytes += p.bytes;
  }
}

void StepExecutor::wait_stage(uint64_t seq) {
  std::unique_lock<std::mutex> lock(stage_mu_);
  stage_done_cv_.wait(lock, [this, seq] { return stage_done_.count(seq) > 0; });
}

void StepExecutor::stop_stage_pool() {
  if (!stage_running_) return;
  {
    std::lock_guard<std::mutex> lock(stage_mu_);
    stage_stop_ = true;
  }
  stage_cv_.notify_all();
  if (stage_thread_.joinable()) stage_thread_.join();
  stage_running_ = false;
  stage_stop_ = false;
}

void StepExecutor::release_stage_ring() {
  if (stage_buf_) {
    (void)cudaFreeHost(stage_buf_);
    stage_buf_ = nullptr;
  }
  stage_cap_ = 0;
  stage_write_pos_ = 0;
  stage_pending_.clear();
  stage_in_flight_.clear();
  std::lock_guard<std::mutex> lock(stage_mu_);
  stage_done_.clear();
  while (!stage_queue_.empty()) stage_queue_.pop();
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
  pending_wb_.assign(want, {});
  pending_pull_clears_.assign(want, {});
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

void StepExecutor::commit_pending_pull_clears(size_t slot) {
  if (slot >= pending_pull_clears_.size() || pending_pull_clears_[slot].empty()) return;
  // The slot's event completes only after every H2D enqueued into it, so syncing it is clearing on completion.
  CK(cudaEventSynchronize(pull_done_[slot]));
  for (const auto& p : pending_pull_clears_[slot]) {
    table_.clear_dirty_range(p.object, p.offset, p.bytes);
  }
  pending_pull_clears_[slot].clear();
  stage_in_flight_.erase(
      std::remove_if(stage_in_flight_.begin(), stage_in_flight_.end(),
                     [slot](const StageInFlight& e) { return e.pull_slot == int(slot); }),
      stage_in_flight_.end());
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
    table_.add_host_valid_range(wb.object, wb.offset, wb.bytes);
    table_.clear_dirty_range(wb.object, wb.offset, wb.bytes);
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
  ensure_streams();
  sync_and_commit_wb_for(pieces);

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
    if (!rec.host_range_valid(p.offset, p.bytes)) {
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
  struct ResolvedPull {
    const StepPiece* piece = nullptr;
    const uint8_t* src = nullptr;
    const uint8_t* alloc_base = nullptr;  // distinct CUDA host allocations cannot be merged into one cudaMemcpyAsync
  };
  std::vector<ResolvedPull> resolved;
  resolved.reserve(bound.size());
  try {
    for (const auto& p : bound) {
      const auto& rec = table_.get(p.object);
      const uint8_t* src_ptr = rec.host_ptr() + p.offset;
      const uint8_t* alloc_base = rec.host_alloc_base();
      for (auto it = stage_pending_.begin(); it != stage_pending_.end(); ++it) {
        if (it->piece.object == p.object && it->piece.offset == p.offset && it->piece.bytes == p.bytes) {
          wait_stage(it->seq);
          src_ptr = stage_buf_ + it->buf_off;
          alloc_base = stage_buf_;  // single contiguous pinned ring buffer enables CoalescedCopy across staged pieces
          consumed_stages.push_back(*it);
          stage_pending_.erase(it);
          break;
        }
      }
      resolved.push_back({&p, src_ptr, alloc_base});
    }

    size_t i = 0;
    while (i < resolved.size()) {
      const StepPiece& first = *resolved[i].piece;
      const uint8_t* run_src = resolved[i].src;
      const uint8_t* run_alloc_base = resolved[i].alloc_base;
      const size_t run_arena_off = first.arena_offset;
      size_t run_bytes = first.bytes;
      size_t run_pieces = 1;
      size_t j = i + 1;
      // Coalesce consecutive members sharing a copy_group >= 0 whose host sources lie inside the SAME underlying
      // host allocation (required by CUDA's UVA extent check on WDDM) and whose arena offsets are back-to-back.
      if (first.copy_group >= 0) {
        while (j < resolved.size()) {
          const StepPiece& next = *resolved[j].piece;
          if (next.copy_group != first.copy_group) break;
          if (next.arena_offset != run_arena_off + run_bytes) break;
          if (resolved[j].alloc_base != run_alloc_base) break;
          if (resolved[j].src != run_src + run_bytes) break;
          run_bytes += next.bytes;
          ++run_pieces;
          ++j;
        }
      }
      const cudaError_t ce =
          cudaMemcpyAsync(arena_base + run_arena_off, run_src, run_bytes, cudaMemcpyHostToDevice, copy_stream_);
      if (ce != cudaSuccess) {
        throw std::runtime_error("paged StepExecutor::issue_pull: cudaMemcpyAsync(dst=" +
                                 std::to_string(uintptr_t(arena_base + run_arena_off)) + ", src=" +
                                 std::to_string(uintptr_t(run_src)) + ", bytes=" + std::to_string(run_bytes) +
                                 ", pieces=" + std::to_string(run_pieces) + ", obj=" +
                                 table_.get(first.object).name + "): " + cudaGetErrorString(ce));
      }
      stats_.h2d_bytes += run_bytes;
      stats_.pull_pieces += run_pieces;
      ++stats_.pull_ops;
      i = j;
    }
    if (done_event) CK(cudaEventRecord(done_event, copy_stream_));
  } catch (...) {
    try {
      (void)cudaStreamSynchronize(copy_stream_);
    } catch (...) {
    }
    for (auto it = bound.rbegin(); it != bound.rend(); ++it) {
      try {
        table_.unbind_arena_range(it->object, it->offset, it->bytes, it->arena_offset);
      } catch (...) {
      }
    }
    throw;
  }
  const int pslot = find_pull_slot(done_event);
  if (pslot >= 0) {
    for (const auto& c : consumed_stages) {
      stage_in_flight_.push_back({c.buf_off, c.buf_bytes, pslot});
    }
  }

  // Clear dirtiness on completion (deferred per ring slot, M-5), or drain copy_stream_ when called with no ring slot.
  const int slot = find_pull_slot(done_event);
  if (slot >= 0) {
    queue_pull_clears(size_t(slot), bound);
  } else {
    CK(cudaStreamSynchronize(copy_stream_));
    for (const auto& p : bound) table_.clear_dirty_range(p.object, p.offset, p.bytes);
  }
  for (const auto& p : bound) {
    PassAcquisition entry;
    entry.piece = p;
    entry.step = tracking_step_;
    entry.target_step = tracking_step_ < 0 ? 0 : tracking_step_ + pull_ahead_;
    pass_acquisitions_.push_back(entry);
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
  if (time_events) {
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

  lists_ = &lists;
  compute_stream_ = compute_stream;
  time_events_ = time_events;
  commit_all_pull_clears();  // settle any between-pass direct pull clears before resetting slot state
  std::fill(pull_pending_.begin(), pull_pending_.end(), uint8_t(0));
  std::fill(wb_pending_.begin(), wb_pending_.end(), uint8_t(0));
  for (auto& pending : pending_wb_) pending.clear();
  for (auto& pending : pending_pull_clears_) pending.clear();
  pass_acquisitions_.clear();  // tracking starts fresh; ranges from between passes are the caller's to release
  tracking_step_ = -1;

  const size_t pf_slot = slot_for_issuer(-1);
  try {
    issue_stage(lists.stage_before_first);
    if (!lists.pull_before_first.empty()) {
      if (time_events_) CK(cudaEventRecord(timed_h2d_[0].start, copy_stream_));
      issue_pull(lists.pull_before_first, pull_done_[pf_slot]);
      if (time_events_) {
        CK(cudaEventRecord(timed_h2d_[0].end, copy_stream_));
        timed_h2d_[0].recorded = true;
      }
      pull_pending_[pf_slot] = 1;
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
    stop_stage_pool();
    release_stage_ring();
    release_pass_acquisitions();
    tracking_step_ = -1;
    lists_ = nullptr;
    compute_stream_ = nullptr;
    time_events_ = false;
    std::fill(pull_pending_.begin(), pull_pending_.end(), uint8_t(0));
    throw;
  }

  state_ = PassState::BetweenSteps;
  next_step_ = 0;
  current_step_ = 0;
}

void StepExecutor::begin_step(size_t step_index) {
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

  const auto& step = lists_->steps[step_index];
  // Ring slot owned by this step as issuer (its pull_for_next and its write-back/compute events live here).
  const size_t cur = slot_for_issuer(int64_t(step_index));
  const size_t pf_slot = slot_for_issuer(-1);
  const size_t ahead = size_t(pull_ahead_);

  try {
    tracking_step_ = int(step_index);
    // Finalize any older write-back occupying this slot before reusing it (a write-back from ring_size_ steps ago).
    if (wb_pending_[cur]) commit_pending_wb(cur);

    // 1. Delta-resize workspace for this step.
    resize_workspace_for(step.workspace_bytes);

    // 2. Map write-only / lent pieces for this step (zero H2D).
    issue_allocate(step.allocate);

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

    // 3b. Stage this step's pageable pieces into the pinned ring (CPU thread, overlapped with compute).
    issue_stage(step.stage);

    // 4. Issue this step's pull_for_next on copy_stream_ so the H2D for step step_index+pull_ahead overlaps with
    // the compute between here and there.
    if (!step.pull_for_next.empty()) {
      // This slot's previous pull (ring_size_ steps ago) must have completed before we overwrite its event.
      commit_pending_pull_clears(cur);
      if (time_events_) CK(cudaEventRecord(timed_h2d_[step_index + 1].start, copy_stream_));
      issue_pull(step.pull_for_next, pull_done_[cur]);
      if (time_events_) {
        CK(cudaEventRecord(timed_h2d_[step_index + 1].end, copy_stream_));
        timed_h2d_[step_index + 1].recorded = true;
      }
      pull_pending_[cur] = 1;
    }

    if (time_events_) CK(cudaEventRecord(timed_comp_[step_index].start, compute_stream_));
  } catch (...) {
    state_ = PassState::Aborted;
    throw;
  }

  current_step_ = step_index;
  state_ = PassState::InStep;
}

void StepExecutor::end_step(size_t step_index) {
  if (state_ != PassState::InStep) {
    throw std::logic_error("paged StepExecutor::end_step: invalid state (expected InStep)");
  }
  if (!lists_ || step_index >= lists_->steps.size() || step_index != current_step_) {
    throw std::logic_error("paged StepExecutor::end_step: step index does not match active step");
  }

  const auto& step = lists_->steps[step_index];
  const size_t cur = slot_for_issuer(int64_t(step_index));

  try {
    if (time_events_) {
      CK(cudaEventRecord(timed_comp_[step_index].end, compute_stream_));
      timed_comp_[step_index].recorded = true;
    }

    const bool has_wb = !step.write_back.empty();
    const bool has_rel = !step.release.empty();
    const bool has_hrel = !step.release_host.empty();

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
      for (const auto& p : step.write_back) {
        if (p.bytes == 0) continue;
        table_.ensure_host_backing_range(p.object, p.offset, p.bytes, &stats_.host_vmm);
      }
    }

    if (has_wb || has_rel) {
      CK(cudaEventRecord(compute_done_[cur], compute_stream_));
    }

    if (has_wb) {
      CK(cudaStreamWaitEvent(copy_stream_, compute_done_[cur], 0));
      if (time_events_) CK(cudaEventRecord(timed_d2h_[step_index].start, copy_stream_));
      pending_wb_[cur].clear();
      for (const auto& p : step.write_back) {
        if (p.bytes == 0) continue;
        const auto& rec = table_.get(p.object);
        const uint8_t* dev_src = table_.current_device_ptr(p.object, p.offset, p.bytes);
        size_t wb_arena_off = p.arena_offset;
        if (wb_arena_off == kNoArenaOffset && rec.is_arena_bound() && table_.stream_arena_ptr()) {
          wb_arena_off = size_t(dev_src - table_.stream_arena_ptr());
        }
        CK(cudaMemcpyAsync(rec.host_ptr() + p.offset, dev_src, p.bytes, cudaMemcpyDeviceToHost, copy_stream_));
        pending_wb_[cur].push_back({p.object, p.offset, p.bytes, wb_arena_off});
        stats_.d2h_bytes += p.bytes;
        ++stats_.write_back_ops;
      }
      if (time_events_) {
        CK(cudaEventRecord(timed_d2h_[step_index].end, copy_stream_));
        timed_d2h_[step_index].recorded = true;
      }
      CK(cudaEventRecord(wb_done_[cur], copy_stream_));
      wb_pending_[cur] = 1;
    }

    if (has_rel) {
      bool has_vmm_release = false;
      bool has_arena_release = false;
      for (const auto& p : step.release) {
        if (p.bytes == 0) continue;
        if (p.arena_offset != kNoArenaOffset)
          has_arena_release = true;
        else
          has_vmm_release = true;
      }

      if (has_vmm_release) {
        // Keep::lent VMM unmap does not synchronize GPU streams: wait until compute AND any overlapping in-flight
        // copy-stream work (write-back or prefetched H2Ds) have completed before cuMemUnmap.
        if (has_wb) {
          commit_pending_wb(cur);
          commit_all_pull_clears();
        } else {
          CK(cudaEventSynchronize(compute_done_[cur]));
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
      } else if (has_arena_release && !has_wb) {
        // Streamed arena release: zero VMM calls and zero host stall. Order copy_stream_ after compute_done_[cur]
        // on the GPU so a subsequent step's H2D pull reusing these arena offsets never overwrites unread compute data.
        // (When has_wb is true, copy_stream_ already waited on compute_done_[cur] and FIFO-orders future H2Ds after D2H.)
        CK(cudaStreamWaitEvent(copy_stream_, compute_done_[cur], 0));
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
    }

    if (has_hrel) {
      // Free whole-object host backing the walk retired at this step only after every copy-stream D2H writing into
      // it AND every copy-stream H2D reading from it has completed (under the streaming arena, end_step releases
      // device bindings without a host stall, so an H2D pull issued pull_ahead steps ago can still be reading the
      // pinned host pages until its pull_done_ event completes).
      sync_and_commit_wb_for(step.release_host);
      sync_and_commit_pulls_for(step.release_host);
      std::vector<int> freed;
      for (const auto& p : step.release_host) {
        if (p.bytes == 0) continue;
        bool seen = false;
        for (int id : freed) seen = seen || id == p.object;
        if (seen) continue;
        freed.push_back(p.object);
        table_.release_host_backing(p.object, &stats_.host_vmm);
      }
    }
  } catch (...) {
    state_ = PassState::Aborted;
    throw;
  }

  ++stats_.steps_executed;
  next_step_ = step_index + 1;
  state_ = PassState::BetweenSteps;
}

void StepExecutor::finish_pass() {
  if (state_ == PassState::Idle) return;
  if (state_ == PassState::InStep) {
    throw std::logic_error("paged StepExecutor::finish_pass: cannot finish inside a step (call end_step or abort_pass)");
  }
  if (state_ == PassState::Aborted) {
    abort_pass();
    return;
  }

  if (streams_ready_) CK(cudaStreamSynchronize(copy_stream_));
  if (compute_stream_) CK(cudaStreamSynchronize(compute_stream_));

  // Commit any trailing async write-backs now that copy_stream_ has drained.
  for (size_t slot = 0; slot < wb_pending_.size(); ++slot) commit_pending_wb(slot);
  commit_all_pull_clears();
  stop_stage_pool();
  release_stage_ring();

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

  // Whatever this pass acquired that its steps never released is a walk bug on this success path (M-2): retire the
  // ranges so nothing leaks, but refuse loudly below after the pass state has been reset. Resident holds are
  // runtime-owned and not tracked here.
  std::vector<PassAcquisition> leftover = pass_acquisitions_;
  pass_acquisitions_.clear();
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

  std::fill(pull_pending_.begin(), pull_pending_.end(), uint8_t(0));
  std::fill(wb_pending_.begin(), wb_pending_.end(), uint8_t(0));
  for (auto& pending : pending_wb_) pending.clear();
  for (auto& pending : pending_pull_clears_) pending.clear();
  tracking_step_ = -1;
  timed_h2d_.clear();
  timed_d2h_.clear();
  timed_comp_.clear();
  lists_ = nullptr;
  compute_stream_ = nullptr;
  time_events_ = false;
  next_step_ = 0;
  current_step_ = 0;
  state_ = PassState::Idle;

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
}

void StepExecutor::abort_pass() noexcept {
  if (state_ == PassState::Idle) return;
  drain();
  try {
    commit_all_pull_clears();
  } catch (...) {
  }
  try {
    stop_stage_pool();
    release_stage_ring();
  } catch (...) {
  }
  // Hand back every range this pass pulled or allocated and never released, newest first, so an aborted pass
  // leaks no device references. Ranges held before the pass (e.g. PagedRuntime's resident pins) are untouched.
  // Unlike finish_pass this stays silent (M-2): an abort is already an error path.
  release_pass_acquisitions();
  tracking_step_ = -1;
  if (lists_ && lists_->workspace_object >= 0) {
    try {
      table_.unmap_device(lists_->workspace_object, nullptr);
    } catch (...) {
    }
  }
  std::fill(pull_pending_.begin(), pull_pending_.end(), uint8_t(0));
  std::fill(wb_pending_.begin(), wb_pending_.end(), uint8_t(0));
  for (auto& pending : pending_wb_) pending.clear();
  for (auto& pending : pending_pull_clears_) pending.clear();
  timed_h2d_.clear();
  timed_d2h_.clear();
  timed_comp_.clear();
  lists_ = nullptr;
  compute_stream_ = nullptr;
  time_events_ = false;
  next_step_ = 0;
  current_step_ = 0;
  state_ = PassState::Idle;
}

}  // namespace flyx::cuda::paged
