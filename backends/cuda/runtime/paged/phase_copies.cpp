// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/paged_weights_state.h"
#include "backends/cuda/runtime/paged/span_overlap.h"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace flyx::cuda::paged {

namespace {

void clear_tail_schedule(PagedWeightsState& st) noexcept {
  st.tail_schedule.clear();
  st.tail_cursor = 0;
  st.tail_step_needs_event.clear();
  st.tail_wb_needs_event.clear();
}

void arm_tail_schedule(PagedWeightsState& st, PagedRuntime& rt, size_t sched_bytes, size_t headroom) {
  st.tail_cursor = 0;
  st.tail_scheduled_bytes = sched_bytes;
  st.tail_headroom_bytes = headroom;
  st.tail_preloaded_bytes = 0;
  st.tail_engine = &rt.transfers();
  rt.transfers().background().arm();
}

RestoreJob make_tail_restore_job(const TailPreloadItem& item, uint8_t* pool, uint64_t& seq) {
  RestoreJob job;
  job.tid = item.tid;
  job.dst = pool + item.pool_offset;
  job.src = item.host_src;
  job.bytes = item.bytes;
  job.pool_offset = item.pool_offset;
  job.pinned = item.gpu_accessible;
  job.low_zone = item.low_zone;
  job.ticket = TransferTicket{false, item.ready_after_step, ++seq};
  return job;
}

void drain_tail_preload_locked(flyx_bmodel* m) {
  if (!m || !m->paged_weights) return;
  PagedWeightsState& st = *m->paged_weights;
  std::vector<RestoreDone> completed;
  std::exception_ptr err;
  if (m->paged) {
    // Stop the low-zone speculative copies not begun once the phase=1 publish is ready (the post-heat resident set
    // is now authoritative), while letting high-zone copies and the job in progress complete.
    err = m->paged->transfers().background().drain(/*stop_low_zone=*/true, &completed);
  }
  clear_tail_schedule(st);
  if (err) {
    try {
      m->paged->lanes().backend.bg_sync();  // nothing the lane issued outlives the failure
    } catch (...) {
    }
    std::rethrow_exception(err);
  }
  size_t actual_bytes = 0;
  for (const auto& done : completed) {
    m->paged->mark_pool_contents_valid(done.tid, done.pool_offset, done.bytes);
    st.resident_populated[done.tid] = done.bytes;
    actual_bytes += done.bytes;
  }
  st.tail_preloaded_bytes = actual_bytes;
}

}  // namespace

void drain_paged_weight_streams(flyx_bmodel* m) {
  if (!m || !m->paged_weights) return;
  if (m->paged_weights->dense_cpu_mlp) m->paged_weights->dense_cpu_mlp->drain();
  drain_tail_preload_locked(m);
  if (m->paged) {
    m->paged->lanes().backend.bg_sync();  // the restores drain returned are on the device
    // Every bulk copy the weights issued (load, bind, tables) went on the runtime's lanes: drained with them.
    m->paged->lanes().sync_all();
    m->paged->transfer_engine().clear_wc_ring_pending();
  }
}

void cancel_tail_decode_preload(flyx_bmodel* m) noexcept {
  if (!m || !m->paged_weights) return;
  PagedWeightsState& st = *m->paged_weights;
  if (m->paged) {
    m->paged->transfers().background().cancel();
    try {
      m->paged->lanes().backend.bg_sync();
    } catch (...) {
    }
    try {
      m->paged->lanes().sync_all();
    } catch (...) {
      (void)cudaGetLastError();
    }
    m->paged->transfer_engine().clear_wc_ring_pending();
  }
  clear_tail_schedule(st);
  clear_tail_stats(st);
}

void prepare_tail_decode_preload(flyx_bmodel* m, const StepLists& active_lists) {
  if (!has_paged_weights(m) || !m->paged) return;
  PagedRuntime& rt = *m->paged;
  PagedWeightsState& st = *m->paged_weights;
  // If a prior prefill pass on the same phase-0 plan ran without an intervening decode publish (e.g. multi-pass
  // prompt > 32K), drop what is left of its preload before StepExecutor::start_pass binds the arena.
  if (!st.tail_schedule.empty()) cancel_tail_decode_preload(m);
  if (rt.plan_phase() != 0u || active_lists.steps.empty() || rt.last_decode_resident_holds().empty()) return;
  rt.transfers().background().reset_telemetry();  // the lane is idle here (cancel_tail_decode_preload waited, or none ran)
  if (rt.weights_settled()) return;  // every decode weight is in its slot, and the pass writes over none

  if (!rt.has_shared_phase_pool()) return;
  // Two kinds of decode slots in the shared phase pool are copied ahead of the decode plan:
  //   1) High-zone ones (disjoint from the prefill arena and the pass's other residents) from step 0, waiting for
  //      nothing (none left where the load filled them).
  //   2) Low-zone ones of pinned weights, whose slot no step after `last_s` touches: they wait for step `last_s`'s
  //      event and stream back beside the pass's remaining steps, its head, the router's heat and the decode plan.
  const auto all_decode = rt.decode_pool_weights();
  if (all_decode.empty() || !rt.objects().stream_arena_ptr()) return;
  const ObjectTable& tbl = rt.objects();
  const auto host_by_tid = build_weight_host_map(st, tbl);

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
    const WeightHostRef* host = nullptr;
  };
  std::vector<TailCandidate> candidates;
  std::vector<TailSlotSpan> candidate_spans;
  candidates.reserve(all_decode.size());
  candidate_spans.reserve(all_decode.size());
  for (const auto& slot : all_decode) {
    if (rt.is_pool_contents_valid(slot.tid, slot.bytes)) continue;
    auto hit = host_by_tid.find(slot.tid);
    if (hit == host_by_tid.end() || !hit->second.ptr) continue;
    // The arena's first carried_prefill_bytes hold live carried prefill buffers (tokens, x, taps, choice) for the
    // entire pass and are still read by prefill_done() right after ~PagedPassScope(), so tail_preload must never
    // overwrite them.
    if (slot.offset < active_lists.arena_begin + active_lists.carried_prefill_bytes &&
        active_lists.arena_begin < slot.offset + slot.bytes)
      continue;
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
    const WeightHostRef& host = *candidates[ci].host;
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
  const size_t mapped = rt.objects().stream_arena_mapped_bytes(), arena = rt.shared_pool_prefill_arena_bytes();
  arm_tail_schedule(st, rt, sched_bytes, mapped > arena ? mapped - arena : 0);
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
}

void record_tail_step_event(flyx_bmodel* m, size_t step_idx, cudaStream_t compute_stream,
                            cudaStream_t exec_copy_stream) {
  if (!has_paged_weights(m) || !m->paged) return;
  PagedWeightsState& st = *m->paged_weights;
  CudaTransferBackend& lanes = m->paged->lanes().backend;
  if (compute_stream && step_idx < st.tail_step_needs_event.size() && st.tail_step_needs_event[step_idx])
    (void)lanes.mark(PassMark::kCompute, step_idx, compute_stream);
  if (step_idx < st.tail_wb_needs_event.size() && st.tail_wb_needs_event[step_idx]) {
    cudaStream_t wb_st = exec_copy_stream ? exec_copy_stream : compute_stream;
    if (wb_st) (void)lanes.mark(PassMark::kWriteBack, step_idx, wb_st);
  }
}

void advance_tail_decode_preload(flyx_bmodel* m, size_t completed_step) {
  if (!has_paged_weights(m) || !m->paged) return;
  PagedWeightsState& st = *m->paged_weights;
  if (st.tail_cursor >= st.tail_schedule.size()) return;
  PagedRuntime& rt = *m->paged;
  const ObjectTable& tbl = rt.objects();

  const CudaTransferBackend& lanes = rt.lanes().backend;
  std::vector<RestoreJob> batch;
  while (st.tail_cursor < st.tail_schedule.size()) {
    const auto& item = st.tail_schedule[st.tail_cursor];
    if (item.ready_after_step > int(completed_step)) break;
    ++st.tail_cursor;
    uint8_t* arena_base = tbl.stream_arena_ptr();
    if (!arena_base || item.pool_offset + item.bytes > tbl.stream_arena_mapped_bytes()) continue;
    const cudaEvent_t wait_ev =
        item.wait_compute_step >= 0 ? lanes.mark_event(PassMark::kCompute, size_t(item.wait_compute_step)) : nullptr;
    const cudaEvent_t wait_wb_ev =
        item.wait_wb_step >= 0 ? lanes.mark_event(PassMark::kWriteBack, size_t(item.wait_wb_step)) : nullptr;
    if (item.wait_compute_step >= 0 && !wait_ev) continue;  // never write low-zone without its compute-step fence
    if (item.wait_wb_step >= 0 && !wait_wb_ev) continue;    // never overwrite an in-flight write-back D2H span
    std::vector<void*> after;
    if (wait_ev) after.push_back(wait_ev);
    if (wait_wb_ev) after.push_back(wait_wb_ev);
    for (cudaEvent_t ev : rt.collect_evict_events_for_range(item.pool_offset, item.pool_offset + item.bytes))
      after.push_back(ev);
    if (rt.has_pending_eviction_for_object(item.tid)) {
      if (item.gpu_accessible) {
        for (cudaEvent_t ev : rt.collect_evict_events_for_object(item.tid)) after.push_back(ev);
      } else {
        rt.wait_evict_for_object(item.tid, nullptr, /*host_cpu_read=*/true);
      }
    }
    // A slot touching a final-step release cannot be issued until after end_step has tracked that source.
    rt.executor().tail_writes(item.pool_offset, item.bytes);
    RestoreJob job = make_tail_restore_job(item, arena_base, st.tail_seq);
    job.after = std::move(after);
    st.tail_preloaded_bytes += item.bytes;
    batch.push_back(std::move(job));
  }
  rt.transfers().background().submit(std::move(batch));
}

}  // namespace flyx::cuda::paged
