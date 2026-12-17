// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/paged_weights_state.h"
#include "backends/cuda/runtime/paged/span_overlap.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace flyx::cuda::paged {

namespace {

void ensure_tail_worker(flyx_bmodel* m, PagedWeightsState& st) {
  if (st.tail_running) return;
  st.tail_owner = m;
  st.tail_stop = false;
  st.tail_cancel.store(false, std::memory_order_release);
  st.tail_flush.store(false, std::memory_order_release);
  st.tail_thread = std::thread([&st] {
    try {
      CK(cudaSetDevice(st.device));
    } catch (...) {
      std::lock_guard<std::mutex> lk(st.tail_mu);
      st.tail_err = std::current_exception();
      return;
    }
    // Background chunks (restore_pacing.h): the pinned copies go out in bursts of one chunk (a large copy cut, small
    // ones gathered), each burst's start and end timed on copy_stream: the link rate the chunk follows.  At most two
    // bursts are queued (the worker waits for the older before closing a third), and no copy is issued while a
    // critical pull is being issued.
    auto runtime = [&st]() -> PagedRuntime* { return st.tail_owner ? st.tail_owner->paged.get() : nullptr; };
    LinkRateMeter link;
    RestoreTelemetry& tel = st.tail_telemetry;
    int pace_slot = 0;
    bool pace_armed[2] = {false, false};
    size_t pace_bytes[2] = {0, 0};  // a closed burst's bytes; 0: not timed (it waited on compute or a pull)
    size_t burst = 0;               // bytes of the open burst (slot pace_slot)
    bool burst_timed = true;        // nothing but its own copies between its start and end
    size_t min_timed = 0;           // the granule: shorter bursts time their launch, not the link
    // Waits for the burst in slot `slot` (the older of the two queued) and takes its timing.
    auto settle = [&](int slot) {
      if (!pace_armed[slot]) return;
      const auto t0 = std::chrono::steady_clock::now();
      CK(cudaEventSynchronize(st.tail_pace_ev[slot]));
      tel.pace_waits.fetch_add(1, std::memory_order_relaxed);
      tel.pace_wait_ns.fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                              std::chrono::steady_clock::now() - t0)
                                              .count()),
                                 std::memory_order_relaxed);
      float ms = 0;
      if (pace_bytes[slot] >= min_timed && pace_bytes[slot] > 0) {
        if (cudaEventElapsedTime(&ms, st.tail_pace_start_ev[slot], st.tail_pace_ev[slot]) == cudaSuccess)
          link.add(pace_bytes[slot], double(ms));
        else
          (void)cudaGetLastError();
        tel.link_bytes_per_ms.store(uint64_t(link.bytes_per_ms()), std::memory_order_relaxed);
      }
      pace_armed[slot] = false;
    };
    auto gate_wait = [&] {
      PagedRuntime* rt = runtime();
      if (!rt) return;
      if (const uint64_t ns = rt->executor().critical_gate().wait_clear()) {
        tel.gate_waits.fetch_add(1, std::memory_order_relaxed);
        tel.gate_wait_ns.fetch_add(ns, std::memory_order_relaxed);
        if (burst > 0) burst_timed = false;  // the stream idled inside the open burst
      }
    };
    // Closes the open burst: its end recorded, then the older queued burst waited for (at most two queued).
    auto close_burst = [&] {
      CK(cudaEventRecord(st.tail_pace_ev[pace_slot], st.copy_stream));
      pace_armed[pace_slot] = true;
      pace_bytes[pace_slot] = burst_timed ? burst : 0;
      tel.chunks.fetch_add(1, std::memory_order_relaxed);
      burst = 0;
      burst_timed = true;
      pace_slot ^= 1;
      settle(pace_slot);
    };
    // One pinned copy of at most `chunk` - burst bytes: opens a burst if none is open, closes it at `chunk` bytes.
    auto burst_copy = [&](uint8_t* dst, const uint8_t* src, size_t n, size_t chunk) {
      for (int i = 0; i < 2; ++i) {
        if (!st.tail_pace_ev[i]) CK(cudaEventCreateWithFlags(&st.tail_pace_ev[i], cudaEventBlockingSync));
        if (!st.tail_pace_start_ev[i]) CK(cudaEventCreateWithFlags(&st.tail_pace_start_ev[i], cudaEventDefault));
      }
      if (burst == 0) CK(cudaEventRecord(st.tail_pace_start_ev[pace_slot], st.copy_stream));
      CK(cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, st.copy_stream));
      burst += n;
      tel.bytes.fetch_add(n, std::memory_order_relaxed);
      if (burst >= chunk) close_burst();
    };
    for (;;) {
      TailCopyJob job;
      {
        std::unique_lock<std::mutex> lk(st.tail_mu);
        st.tail_cv.wait(lk, [&] { return st.tail_stop || !st.tail_queue.empty(); });
        if (st.tail_stop && st.tail_queue.empty()) return;
        job = st.tail_queue.front();
        st.tail_queue.pop_front();
        ++st.tail_inflight;
      }
      try {
        const bool skip_low = job.low_zone && st.tail_stop_low_zone.load(std::memory_order_acquire);
        if (!skip_low && !st.tail_cancel.load(std::memory_order_acquire) && job.bytes > 0 && job.dev_dst &&
            job.host_src) {
          auto wait_until_stage_idle = [&]() -> bool {
            // Only pageable WC copies use CPU memcpy workers and need to yield to StepExecutor's CPU staging thread;
            // pinned GPU DMA copies consume zero CPU cores and overlap cleanly with late-pass compute & staging.
            if (!job.gpu_accessible) {
              while (!st.tail_flush.load(std::memory_order_acquire) &&
                     !st.tail_cancel.load(std::memory_order_acquire) &&
                     !(job.low_zone && st.tail_stop_low_zone.load(std::memory_order_acquire)) &&
                     st.tail_owner && st.tail_owner->paged && st.tail_owner->paged->executor().stage_busy()) {
                std::this_thread::sleep_for(std::chrono::microseconds(200));
              }
            }
            return !st.tail_cancel.load(std::memory_order_acquire) &&
                   !(job.low_zone && st.tail_stop_low_zone.load(std::memory_order_acquire));
          };
          if (wait_until_stage_idle()) {
            if (job.wait_event) {
              CK(cudaStreamWaitEvent(st.copy_stream, job.wait_event, 0));
            }
            if (job.wait_wb_event) {
              CK(cudaStreamWaitEvent(st.copy_stream, job.wait_wb_event, 0));
            }
            for (cudaEvent_t ev : job.wait_evict_events) {
              if (ev) CK(cudaStreamWaitEvent(st.copy_stream, ev, 0));
            }
            bool whole = true;
            // Waits inside an open burst would be timed as its copies (a burst opened after them starts after them).
            if (burst > 0 && (job.wait_event || job.wait_wb_event || !job.wait_evict_events.empty()))
              burst_timed = false;
            if (job.gpu_accessible) {
              // A job once begun runs to its end unless the preload is cancelled, or, before its first copy, a
              // low-zone stop takes it back (as the one copy it was before it was cut).
              if (job.low_zone && st.tail_stop_low_zone.load(std::memory_order_acquire)) whole = false;
              PagedRuntime* rt = runtime();
              const RestoreChunking chunking = restore_chunking(rt ? rt->objects().granule() : 0);
              min_timed = chunking.granule;
              const size_t chunk = chunking.granule > 1
                                       ? restore_chunk_bytes(link.bytes_per_ms(), kRestoreLatencyBudgetMs, chunking)
                                       : job.bytes;
              tel.chunk_bytes.store(chunk, std::memory_order_relaxed);
              for (size_t off = 0; whole && off < job.bytes;) {
                if (st.tail_cancel.load(std::memory_order_acquire)) {
                  whole = false;
                  break;
                }
                if (burst >= chunk) close_burst();  // the chunk shrank under an open burst
                const size_t n = std::min(chunk - burst, job.bytes - off);
                gate_wait();
                burst_copy(job.dev_dst + off, job.host_src + off, n, chunk);
                off += n;
              }
            } else {
              // Staging is idle right now (or pass has finished and tail_flush is set); 4-thread striped WC copy on
              // 16 MiB chunks finishes each chunk in ~0.3-0.4 ms and yields to wait_until_stage_idle between chunks
              // (and to a critical pull being issued).  Its CPU-staged copies are not the link's rate: an open
              // burst they fall in is not timed.
              if (burst > 0) burst_timed = false;
              if (st.tail_owner && st.tail_owner->paged) {
                st.tail_owner->paged->transfer_engine().copy_pageable_h2d(
                    job.dev_dst, job.host_src, job.bytes, st.copy_stream, /*parallel=*/true, [&] {
                      gate_wait();
                      return wait_until_stage_idle();
                    });
              }
            }
            if (whole && !st.tail_cancel.load(std::memory_order_acquire)) {
              std::lock_guard<std::mutex> lk(st.tail_mu);
              st.tail_completed.push_back(TailCompleted{job.tid, job.bytes, job.pool_offset});
            }
          }
        }
      } catch (...) {
        std::lock_guard<std::mutex> lk(st.tail_mu);
        if (!st.tail_err) st.tail_err = std::current_exception();
      }
      {
        std::lock_guard<std::mutex> lk(st.tail_mu);
        if (st.tail_inflight > 0) --st.tail_inflight;
        if (st.tail_queue.empty() && st.tail_inflight == 0) {
          // Idle: what is queued drains by itself; the next copy opens a new burst (an open one would time the gap).
          pace_armed[0] = pace_armed[1] = false;
          burst = 0;
          burst_timed = true;
          st.tail_done_cv.notify_all();
        }
      }
    }
  });
  st.tail_running = true;
}

void drain_tail_preload_locked(flyx_bmodel* m) {
  if (!m || !m->paged_weights) return;
  PagedWeightsState& st = *m->paged_weights;
  std::vector<TailCompleted> completed;
  std::exception_ptr err;
  if (st.tail_running) {
    // Stop queuing any further low-zone speculative copies once phase=1 publish is ready (post-heat resident set
    // is now authoritative), while letting high-zone copies and the already-launched in-flight burst complete.
    st.tail_stop_low_zone.store(true, std::memory_order_release);
    st.tail_flush.store(true, std::memory_order_release);
    std::unique_lock<std::mutex> lk(st.tail_mu);
    st.tail_queue.erase(std::remove_if(st.tail_queue.begin(), st.tail_queue.end(),
                                       [](const TailCopyJob& j) { return j.low_zone; }),
                        st.tail_queue.end());
    st.tail_done_cv.wait(lk, [&] { return st.tail_queue.empty() && st.tail_inflight == 0; });
    completed.swap(st.tail_completed);
    err = st.tail_err;
    st.tail_err = nullptr;
  }
  st.tail_schedule.clear();
  st.tail_cursor = 0;
  st.tail_step_needs_event.clear();
  st.tail_wb_needs_event.clear();
  if (err) std::rethrow_exception(err);
  size_t actual_bytes = 0;
  for (const auto& done : completed) {
    if (done.pool_offset != ObjectRecord::kNoPoolOffset && m->paged) {
      m->paged->mark_pool_contents_valid(done.tid, done.pool_offset, done.bytes);
    } else if (m->paged) {
      m->paged->mark_runtime_populated(done.tid, done.bytes);
    }
    st.resident_populated[done.tid] = done.bytes;
    actual_bytes += done.bytes;
  }
  st.tail_preloaded_bytes = actual_bytes;
}

}  // namespace

void drain_paged_weight_streams(flyx_bmodel* m) {
  if (!m || !m->paged_weights) return;
  drain_tail_preload_locked(m);
  if (m->paged_weights->copy_stream) {
    CK(cudaStreamSynchronize(m->paged_weights->copy_stream));
    if (m->paged) m->paged->transfer_engine().clear_wc_ring_pending();
  }
  for (auto& el : m->paged_weights->expert_layers) {
    for (int s = 0; s < ExpertLayer::kDevBasesSlots; ++s) {
      if (el.base_slot_pending[s]) {
        CK(cudaEventSynchronize(el.base_slot_done[s]));
        el.base_slot_pending[s] = 0;
      }
    }
  }
}

void cancel_tail_decode_preload(flyx_bmodel* m) noexcept {
  if (!m || !m->paged_weights) return;
  PagedWeightsState& st = *m->paged_weights;
  st.tail_cancel.store(true, std::memory_order_release);
  st.tail_stop_low_zone.store(true, std::memory_order_release);
  st.tail_flush.store(true, std::memory_order_release);
  if (st.tail_running) {
    std::unique_lock<std::mutex> lk(st.tail_mu);
    st.tail_queue.clear();
    st.tail_done_cv.wait(lk, [&] { return st.tail_queue.empty() && st.tail_inflight == 0; });
    st.tail_completed.clear();
    st.tail_err = nullptr;
  }
  st.tail_step_needs_event.clear();
  st.tail_wb_needs_event.clear();
  if (st.copy_stream) {
    (void)cudaStreamSynchronize(st.copy_stream);
    if (m->paged) m->paged->transfer_engine().clear_wc_ring_pending();
  }
  st.tail_schedule.clear();
  st.tail_cursor = 0;
  st.tail_preloaded_bytes = 0;
  st.tail_total_decode_only_bytes = 0;
  st.tail_scheduled_bytes = 0;
  st.tail_headroom_bytes = 0;
  if (m->paged) {
    for (int tid : st.tail_pinned_tids) {
      try {
        m->paged->unpin_resident_object(tid);
      } catch (...) {
      }
      st.resident_populated.erase(tid);
    }
  }
  st.tail_pinned_tids.clear();
}

void prepare_tail_decode_preload(flyx_bmodel* m, const StepLists& active_lists) {
  if (!has_paged_weights(m) || !m->paged) return;
  PagedRuntime& rt = *m->paged;
  PagedWeightsState& st = *m->paged_weights;
  // If a prior prefill pass on the same phase-0 plan ran without an intervening decode publish (e.g. multi-pass
  // prompt > 32K), unpin any leftover tail-preloaded fixed VAs before StepExecutor::start_pass binds the arena.
  if (!st.tail_pinned_tids.empty() || !st.tail_schedule.empty()) {
    cancel_tail_decode_preload(m);
  }
  if (rt.plan_phase() != 0u || active_lists.steps.empty() || rt.last_decode_resident_holds().empty()) return;
  st.tail_telemetry.reset();  // the worker is idle here (cancel_tail_decode_preload waited for it, or none ran)

  // Shared phase pool mode:
  //   1) High-zone decode weights (disjoint from [0, prefill_arena_end) and other active phase-0 pool residents)
  //      start copying at step 0 with zero compute dependency (already empty when pre-populated at load).
  //   2) Low-zone pinned decode weights whose pool slot [offset, offset+bytes) is released after step `last_s`
  //      (and never touched again by any step > last_s) wait on step `last_s`'s compute-stream event and stream back
  //      asynchronously at full PCIe bandwidth during the remaining prefill steps, head, router heat, and decode plan!
  if (rt.has_shared_phase_pool()) {
    const auto all_decode = rt.decode_pool_weights();
    if (all_decode.empty() || !rt.objects().stream_arena_ptr()) return;
    const ObjectTable& tbl = rt.objects();
    struct HostInfo {
      const uint8_t* ptr = nullptr;
      bool gpu_accessible = false;
    };
    std::unordered_map<int, HostInfo> host_by_tid;
    for (const auto& d : st.dense_objs) {
      const auto& rec = tbl.get(d.tid);
      const uint8_t* ptr = (st.from_test || rec.has_host_backing()) ? rec.host_ptr() : nullptr;
      if (ptr) host_by_tid[d.tid] = {ptr, st.from_test ? d.test_gpu_accessible : rec.is_host_gpu_accessible()};
    }
    for (const auto& el : st.expert_layers) {
      for (const auto& ge : el.groups) {
        const auto& rec = tbl.get(ge.tid);
        const uint8_t* ptr =
            ge.host_ptr ? ge.host_ptr : ((st.from_test || rec.has_host_backing()) ? rec.host_ptr() : nullptr);
        if (ptr) host_by_tid[ge.tid] = {ptr, ge.gpu_accessible};
      }
    }

    // Build exact per-interval last-touch step over the active prefill pass's stream_arena uses.
    const int n_steps = int(active_lists.steps.size());
    std::vector<StepSpan> touches;
    std::vector<StepSpan> wb_touches;
    touches.reserve(active_lists.steps.size() * 8);
    wb_touches.reserve(active_lists.steps.size() * 2);
    // Track live arena pieces by (object, offset, bytes, arena_offset) -> release step (default n_steps - 1).
    struct LiveKey {
      int obj;
      size_t off;
      size_t bytes;
      size_t arena_off;
      bool operator==(const LiveKey& o) const noexcept {
        return obj == o.obj && off == o.off && bytes == o.bytes && arena_off == o.arena_off;
      }
    };
    struct LiveHash {
      size_t operator()(const LiveKey& k) const noexcept {
        size_t h = std::hash<int>{}(k.obj);
        h ^= std::hash<size_t>{}(k.arena_off) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= std::hash<size_t>{}(k.bytes) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        return h;
      }
    };
    std::unordered_map<LiveKey, int, LiveHash> live_arena;
    auto note_acquire = [&](const StepPiece& p) {
      if (p.bytes == 0 || p.arena_offset == kNoArenaOffset) return;
      live_arena[LiveKey{p.object, p.offset, p.bytes, p.arena_offset}] = n_steps - 1;
    };
    auto note_wb = [&](const StepPiece& p, int step_idx) {
      if (p.bytes == 0) return;
      if (p.arena_offset != kNoArenaOffset) {
        wb_touches.push_back({p.arena_offset, p.arena_offset + p.bytes, step_idx});
        touches.push_back({p.arena_offset, p.arena_offset + p.bytes, step_idx});
        return;
      }
      const size_t plo = p.offset;
      const size_t phi = p.offset + p.bytes;
      for (const auto& [lk, last_s] : live_arena) {
        (void)last_s;
        if (lk.obj != p.object) continue;
        const size_t llo = lk.off;
        const size_t lhi = lk.off + lk.bytes;
        const size_t ov_lo = std::max(plo, llo);
        const size_t ov_hi = std::min(phi, lhi);
        if (ov_hi <= ov_lo) continue;
        const size_t alo = lk.arena_off + (ov_lo - llo);
        const size_t ahi = lk.arena_off + (ov_hi - llo);
        wb_touches.push_back({alo, ahi, step_idx});
        touches.push_back({alo, ahi, step_idx});
      }
    };
    auto note_release = [&](const StepPiece& p, int step_idx) {
      if (p.bytes == 0 || p.arena_offset == kNoArenaOffset) return;
      const LiveKey lk{p.object, p.offset, p.bytes, p.arena_offset};
      touches.push_back({p.arena_offset, p.arena_offset + p.bytes, step_idx});
      live_arena.erase(lk);
    };
    // Any piece tagged FLYX_RES_PIECE_PROMOTE lands directly in its decode slot during this pass and is never
    // overwritten later in the pass, so tail_preload must skip it (and never overwrite its span).
    std::vector<SpanRange> promoted_ranges;
    auto note_promoted = [&](const StepPiece& p) {
      if (p.promote_in_place && p.offset == 0 && p.bytes > 0 && p.arena_offset != kNoArenaOffset) {
        promoted_ranges.push_back({p.arena_offset, p.arena_offset + p.bytes});
      }
    };
    for (const auto& p : active_lists.pull_before_first) {
      note_acquire(p);
      note_promoted(p);
    }
    for (int si = 0; si < n_steps; ++si) {
      const auto& step = active_lists.steps[size_t(si)];
      if (step.workspace_bytes > 0 && step.workspace_arena_offset != kNoArenaOffset) {
        touches.push_back({step.workspace_arena_offset, step.workspace_arena_offset + step.workspace_bytes, si});
      }
      for (const auto& p : step.allocate) note_acquire(p);
      for (const auto& p : step.pull_for_next) {
        note_acquire(p);
        note_promoted(p);
      }
      for (const auto& p : step.write_back) note_wb(p, si);
      for (const auto& p : step.release) note_release(p, si);
    }
    for (const auto& [lk, last_s] : live_arena) {
      touches.push_back({lk.arena_off, lk.arena_off + lk.bytes, last_s});
    }

    // Active phase-0 pool-resident objects (must never be overwritten by another tid).
    std::vector<TailSlotSpan> phase0_res;
    for (size_t i = 0; i < tbl.size(); ++i) {
      const auto& rec = tbl.get(int(i));
      if (rec.is_pool_resident() && rec.resident_pool_bytes > 0) {
        phase0_res.push_back({int(i), rec.resident_pool_offset, rec.resident_pool_bytes});
      }
    }

    // The slots that pass the cheap per-slot filters, in all_decode order; their overlap questions are answered for
    // all of them at once by indexes over the pass's touches (span_overlap.h), not by a scan per slot.
    struct TailCandidate {
      const PagedRuntime::PoolSlot* slot = nullptr;
      const HostInfo* host = nullptr;
    };
    std::vector<TailCandidate> candidates;
    std::vector<TailSlotSpan> candidate_spans;
    candidates.reserve(all_decode.size());
    candidate_spans.reserve(all_decode.size());
    for (const auto& slot : all_decode) {
      if (rt.is_pool_contents_valid(slot.tid, slot.bytes)) continue;
      auto hit = host_by_tid.find(slot.tid);
      if (hit == host_by_tid.end() || !hit->second.ptr) continue;
      // [0, carried_prefill_bytes) holds live carried prefill buffers (tokens, x, taps, choice) for the entire pass
      // and is still read by prefill_done() right after ~PagedPassScope(), so tail_preload must never overwrite it.
      if (slot.offset < active_lists.carried_prefill_bytes) continue;
      candidates.push_back({&slot, &hit->second});
      candidate_spans.push_back({slot.tid, slot.offset, slot.bytes});
    }
    const std::vector<TailSlotOverlap> overlaps =
        tail_slot_overlaps(candidate_spans, promoted_ranges, phase0_res, touches, wb_touches);

    size_t sched_bytes = 0;
    st.tail_schedule.clear();
    st.tail_step_needs_event.assign(size_t(n_steps), 0);
    st.tail_wb_needs_event.assign(size_t(n_steps), 0);
    for (size_t ci = 0; ci < candidates.size(); ++ci) {
      const PagedRuntime::PoolSlot& slot = *candidates[ci].slot;
      const HostInfo& host = *candidates[ci].host;
      const TailSlotOverlap& ov = overlaps[ci];
      // A promote-in-place piece lands in this slot during the pass; another active pool resident sits on it.
      if (ov.promoted || ov.collides_other_res) continue;
      const int last_touch = ov.last_touch;
      const int last_wb = ov.last_wb;
      const bool is_low = (last_touch >= 0 || last_wb >= 0);
      // Only overlap pinned low-zone slots (full PCIe DMA, zero CPU memcpy contention with prefill staging).
      if (is_low && !host.gpu_accessible) continue;

      TailPreloadItem item;
      item.tid = slot.tid;
      item.ready_after_step = is_low ? std::max(last_touch, last_wb) : 0;
      item.wait_compute_step = last_touch;
      item.wait_wb_step = last_wb;
      item.bytes = slot.bytes;
      item.gran_bytes = 0;
      item.pool_offset = slot.offset;
      item.host_src = host.ptr;
      item.gpu_accessible = host.gpu_accessible;
      item.low_zone = is_low;
      item.is_expert = (tbl.get(slot.tid).kind == ObjectClass::expert_group);
      if (last_touch >= 0 && last_touch < n_steps) st.tail_step_needs_event[size_t(last_touch)] = 1;
      if (last_wb >= 0 && last_wb < n_steps) st.tail_wb_needs_event[size_t(last_wb)] = 1;
      st.tail_schedule.push_back(item);
      sched_bytes += slot.bytes;
    }
    if (st.tail_schedule.empty()) return;
    st.hist_cached_for_gather = false;
    std::sort(st.tail_schedule.begin(), st.tail_schedule.end(),
              [](const TailPreloadItem& a, const TailPreloadItem& b) {
                if (a.low_zone != b.low_zone) return !a.low_zone;
                if (a.ready_after_step != b.ready_after_step) return a.ready_after_step < b.ready_after_step;
                // Copy always-resident non-expert weights (dense/head/embed/drafter) before experts so speculative
                // low-zone overlap never spends early step48 bandwidth on experts that prompt heat might evict.
                if (a.is_expert != b.is_expert) return !a.is_expert;
                return a.pool_offset < b.pool_offset;
              });
    st.tail_cursor = 0;
    st.tail_total_decode_only_bytes = sched_bytes;
    st.tail_scheduled_bytes = sched_bytes;
    st.tail_headroom_bytes = rt.objects().stream_arena_mapped_bytes() > rt.shared_pool_prefill_arena_end_bytes()
                                 ? (rt.objects().stream_arena_mapped_bytes() - rt.shared_pool_prefill_arena_end_bytes())
                                 : 0;
    st.tail_preloaded_bytes = 0;
    st.tail_cancel.store(false, std::memory_order_release);
    st.tail_stop_low_zone.store(false, std::memory_order_release);
    st.tail_flush.store(false, std::memory_order_release);
    if (m->verbose) {
      size_t early_b = 0, s_penult_b = 0, s_last_b = 0;
      for (const auto& it : st.tail_schedule) {
        if (!it.low_zone || it.ready_after_step < n_steps - 2) early_b += it.bytes;
        else if (it.ready_after_step == n_steps - 2) s_penult_b += it.bytes;
        else s_last_b += it.bytes;
      }
      std::fprintf(stderr,
                   "flyx-cuda: tail preload schedule (%zu objs, %.1f MiB): early(<%d)=%.1f MiB, step%d=%.1f MiB, "
                   "step%d=%.1f MiB\n",
                   st.tail_schedule.size(), double(sched_bytes) / double(1 << 20), n_steps - 2,
                   double(early_b) / double(1 << 20), n_steps - 2, double(s_penult_b) / double(1 << 20), n_steps - 1,
                   double(s_last_b) / double(1 << 20));
    }
    ensure_tail_worker(m, st);
    return;
  }

  const size_t created = rt.device_pool().created_bytes();
  const size_t sim_peak = rt.simulated_peak_dev_bytes();
  const size_t pool_free = rt.device_pool().free_bytes();
  const size_t headroom = (created > sim_peak) ? std::min(created - sim_peak, pool_free) : 0;
  if (headroom == 0) return;

  const ObjectTable& tbl = rt.objects();
  const size_t gran = tbl.granule();

  // Compute the last prefill step that uses each layer / embed / head and each object tid.
  int last_embed_step = -1;
  int last_head_step = -1;
  int last_drafter_step = -1;
  std::unordered_map<int, int> last_phys_step;
  std::unordered_map<int, int> last_tid_step;
  auto bump = [](std::unordered_map<int, int>& map, int key, int step) {
    auto it = map.find(key);
    if (it == map.end() || step > it->second) map[key] = step;
  };
  for (int si = 0; si < int(active_lists.steps.size()); ++si) {
    const auto& step = active_lists.steps[size_t(si)];
    if (step.kind == FLYX_RES_STEP_EMBED) last_embed_step = si;
    else if (step.kind == FLYX_RES_STEP_HEAD) last_head_step = si;
    else if (step.kind == FLYX_RES_STEP_DRAFTER_CONTEXT || step.kind == FLYX_RES_STEP_DRAFTER_ROUND)
      last_drafter_step = si;
    else if (step.kind == FLYX_RES_STEP_LAYER && step.physical_layer >= 0) bump(last_phys_step, step.physical_layer, si);
    for (const auto& p : step.release) bump(last_tid_step, p.object, si);
    for (const auto& p : step.pull_for_next) bump(last_tid_step, p.object, si);
    for (const auto& p : step.allocate) bump(last_tid_step, p.object, si);
  }

  // Index weight host slabs by table id for O(1) lookup.
  struct HostInfo {
    const uint8_t* ptr = nullptr;
    bool gpu_accessible = false;
  };
  std::unordered_map<int, HostInfo> host_by_tid;
  for (const auto& d : st.dense_objs) {
    const auto& rec = tbl.get(d.tid);
    const uint8_t* ptr = rec.host_ptr();
    if (ptr) host_by_tid[d.tid] = {ptr, st.from_test ? d.test_gpu_accessible : rec.is_host_gpu_accessible()};
  }
  for (const auto& el : st.expert_layers) {
    for (const auto& ge : el.groups) {
      const auto& rec = tbl.get(ge.tid);
      const uint8_t* ptr = ge.host_ptr ? ge.host_ptr : rec.host_ptr();
      if (ptr) host_by_tid[ge.tid] = {ptr, ge.gpu_accessible};
    }
  }

  std::vector<TailPreloadItem> candidates;
  size_t total_decode_only = 0;
  for (const auto& dp : rt.last_decode_resident_holds()) {
    if (dp.object < 0 || dp.bytes == 0) continue;
    if (is_object_resident(rt, dp.object)) continue;
    auto pop_it = st.resident_populated.find(dp.object);
    if (pop_it != st.resident_populated.end() && pop_it->second == dp.bytes) continue;
    auto hit = host_by_tid.find(dp.object);
    if (hit == host_by_tid.end() || !hit->second.ptr) continue;
    const auto& rec = tbl.get(dp.object);
    int ready_step = -1;
    if (rec.kind == ObjectClass::embed_weights) {
      ready_step = last_embed_step;
    } else if (rec.kind == ObjectClass::head_weights) {
      ready_step = last_head_step;
    } else if (rec.kind == ObjectClass::drafter_weights) {
      ready_step = last_drafter_step;
    } else if ((rec.kind == ObjectClass::dense_weights || rec.kind == ObjectClass::expert_group) &&
               rec.owner_kind == FLYX_RES_OWNER_LAYER) {
      if (auto pit = last_phys_step.find(rec.owner_index); pit != last_phys_step.end()) ready_step = pit->second;
    }
    if (auto tit = last_tid_step.find(dp.object); tit != last_tid_step.end()) {
      ready_step = std::max(ready_step, tit->second);
    }
    if (ready_step < 0) continue;
    total_decode_only += dp.bytes;
    TailPreloadItem item;
    item.tid = dp.object;
    item.ready_after_step = ready_step;
    item.bytes = dp.bytes;
    item.gran_bytes = vmm::round_up(dp.bytes, gran);
    item.host_src = hit->second.ptr;
    item.gpu_accessible = hit->second.gpu_accessible;
    candidates.push_back(item);
  }
  if (candidates.empty()) return;

  std::sort(candidates.begin(), candidates.end(), [](const TailPreloadItem& a, const TailPreloadItem& b) {
    if (a.ready_after_step != b.ready_after_step) return a.ready_after_step < b.ready_after_step;
    return a.tid < b.tid;
  });

  size_t rem_budget = headroom;
  size_t sched_bytes = 0;
  st.tail_schedule.clear();
  for (const auto& c : candidates) {
    if (c.gran_bytes <= rem_budget) {
      rem_budget -= c.gran_bytes;
      sched_bytes += c.bytes;
      st.tail_schedule.push_back(c);
    }
  }
  if (st.tail_schedule.empty()) return;

  st.tail_cursor = 0;
  st.tail_total_decode_only_bytes = total_decode_only;
  st.tail_scheduled_bytes = sched_bytes;
  st.tail_headroom_bytes = headroom;
  st.tail_preloaded_bytes = 0;
  st.tail_cancel.store(false, std::memory_order_release);
  st.tail_flush.store(false, std::memory_order_release);
  ensure_tail_worker(m, st);
}

void record_tail_step_event(flyx_bmodel* m, size_t step_idx, cudaStream_t compute_stream,
                            cudaStream_t exec_copy_stream) {
  if (!has_paged_weights(m)) return;
  PagedWeightsState& st = *m->paged_weights;
  if (compute_stream && step_idx < st.tail_step_needs_event.size() && st.tail_step_needs_event[step_idx]) {
    if (st.tail_step_events.size() <= step_idx) st.tail_step_events.resize(step_idx + 1, nullptr);
    if (!st.tail_step_events[step_idx]) {
      CK(cudaEventCreateWithFlags(&st.tail_step_events[step_idx], cudaEventDisableTiming));
    }
    CK(cudaEventRecord(st.tail_step_events[step_idx], compute_stream));
  }
  if (step_idx < st.tail_wb_needs_event.size() && st.tail_wb_needs_event[step_idx]) {
    cudaStream_t wb_st = exec_copy_stream ? exec_copy_stream : compute_stream;
    if (wb_st) {
      if (st.tail_wb_events.size() <= step_idx) st.tail_wb_events.resize(step_idx + 1, nullptr);
      if (!st.tail_wb_events[step_idx]) {
        CK(cudaEventCreateWithFlags(&st.tail_wb_events[step_idx], cudaEventDisableTiming));
      }
      CK(cudaEventRecord(st.tail_wb_events[step_idx], wb_st));
    }
  }
}

void advance_tail_decode_preload(flyx_bmodel* m, size_t completed_step, size_t total_steps, bool is_last_step) {
  if (!has_paged_weights(m) || !m->paged) return;
  PagedWeightsState& st = *m->paged_weights;
  if (st.tail_cursor >= st.tail_schedule.size()) return;
  PagedRuntime& rt = *m->paged;
  const ObjectTable& tbl = rt.objects();

  // Spread cuMemMap across the first half of the remaining steps so late-ready looped layers (e.g. L6-L17
  // finishing at step 83) finish mapping well before the pass ends, giving tail_thread time to complete H2D
  // copies while the final layers compute and reducing post-pass drain to ~0 ms.
  constexpr size_t kMinMapPerStep = size_t(512) << 20;
  constexpr size_t kMaxMapPerStep = size_t(2048) << 20;
  size_t map_budget = kMinMapPerStep;
  if (!is_last_step) {
    size_t ready_bytes = 0;
    for (size_t i = st.tail_cursor; i < st.tail_schedule.size(); ++i) {
      if (st.tail_schedule[i].ready_after_step > int(completed_step)) break;
      ready_bytes += st.tail_schedule[i].gran_bytes;
    }
    const size_t rem_steps =
        (total_steps > completed_step + 6) ? (total_steps - completed_step - 6) : size_t(1);
    const size_t target_steps_left = std::max<size_t>(1, rem_steps / 2);
    const size_t pace_bytes = (ready_bytes + target_steps_left - 1) / target_steps_left;
    map_budget = std::clamp(pace_bytes, kMinMapPerStep, kMaxMapPerStep);
  }
  size_t mapped_this_step = 0;
  std::vector<TailCopyJob> batch;
  while (st.tail_cursor < st.tail_schedule.size()) {
    const auto& item = st.tail_schedule[st.tail_cursor];
    if (item.ready_after_step > int(completed_step)) break;
    if (!is_last_step && mapped_this_step >= map_budget) break;
    ++st.tail_cursor;
    if (item.pool_offset != ObjectRecord::kNoPoolOffset) {
      uint8_t* arena_base = tbl.stream_arena_ptr();
      if (!arena_base || item.pool_offset + item.bytes > tbl.stream_arena_mapped_bytes()) continue;
      cudaEvent_t wait_ev = nullptr;
      if (item.wait_compute_step >= 0 && size_t(item.wait_compute_step) < st.tail_step_events.size()) {
        wait_ev = st.tail_step_events[size_t(item.wait_compute_step)];
      }
      cudaEvent_t wait_wb_ev = nullptr;
      if (item.wait_wb_step >= 0 && size_t(item.wait_wb_step) < st.tail_wb_events.size()) {
        wait_wb_ev = st.tail_wb_events[size_t(item.wait_wb_step)];
      }
      if (item.wait_compute_step >= 0 && !wait_ev) continue;  // never write low-zone without its compute-step fence
      if (item.wait_wb_step >= 0 && !wait_wb_ev) continue;    // never overwrite an in-flight write-back D2H span
      std::vector<cudaEvent_t> wait_evict_evs =
          rt.collect_evict_events_for_range(item.pool_offset, item.pool_offset + item.bytes);
      if (rt.has_pending_eviction_for_object(item.tid)) {
        if (item.gpu_accessible) {
          auto obj_evs = rt.collect_evict_events_for_object(item.tid);
          wait_evict_evs.insert(wait_evict_evs.end(), obj_evs.begin(), obj_evs.end());
        } else {
          rt.wait_evict_for_object(item.tid, nullptr, /*host_cpu_read=*/true);
        }
      }
      st.tail_preloaded_bytes += item.bytes;
      batch.push_back({item.tid, arena_base + item.pool_offset, item.host_src, item.bytes, item.pool_offset,
                       item.gpu_accessible, item.low_zone, wait_ev, wait_wb_ev, std::move(wait_evict_evs),
                       TransferTicket{false, item.ready_after_step, ++st.tail_seq}});
      continue;
    }
    const auto& rec = tbl.get(item.tid);
    if (rec.is_arena_bound() || rec.mapped_bytes > 0 || is_object_resident(rt, item.tid)) continue;
    if (rt.device_pool().free_bytes() < item.gran_bytes) continue;
    if (rt.has_pending_eviction_for_object(item.tid)) {
      rt.wait_evict_for_object(item.tid, nullptr, /*host_cpu_read=*/true);
    }
    rt.pin_resident_object(item.tid, item.bytes);
    uint8_t* dev_dst = const_cast<uint8_t*>(rt.resident_device_ptr(item.tid));
    if (!dev_dst) continue;
    st.tail_pinned_tids.push_back(item.tid);
    st.tail_preloaded_bytes += item.bytes;
    mapped_this_step += item.gran_bytes;
    TailCopyJob job{item.tid, dev_dst, item.host_src, item.bytes, ObjectRecord::kNoPoolOffset, item.gpu_accessible};
    job.ticket = TransferTicket{false, item.ready_after_step, ++st.tail_seq};
    batch.push_back(std::move(job));
  }
  if (!batch.empty()) {
    {
      std::lock_guard<std::mutex> lk(st.tail_mu);
      for (auto& job : batch) push_by_deadline(st.tail_queue, std::move(job));
    }
    st.tail_cv.notify_one();
  }
}

}  // namespace flyx::cuda::paged
