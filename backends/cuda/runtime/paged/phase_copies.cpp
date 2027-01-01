// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/arena_touches.h"
#include "backends/cuda/runtime/paged/paged_weights_state.h"
#include "backends/cuda/runtime/paged/span_overlap.h"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace flyx::cuda::paged {

namespace {

void clear_tail_schedule(PagedWeightsState& st) noexcept {
  st.tail_schedule.clear();
  st.tail_cursor = 0;
  st.tail_step_needs_event.clear();
  st.tail_wb_needs_event.clear();
}

RestoreJob make_tail_restore_job(const TailPreloadItem& item, uint8_t* pool, uint64_t& seq) {
  RestoreJob job;
  job.tid = item.tid;
  job.dst = pool + item.pool_offset;
  job.src = item.host_src;
  job.bytes = item.bytes;
  job.pool_offset = item.pool_offset;
  job.pinned = item.gpu_accessible;
  job.low_zone = item.low_zone();
  job.ticket = TransferTicket{false, item.ready_after_step(), ++seq};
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

namespace {

// The decode plan's slots in the shared phase pool that the pass leaves alone from some step on, with the host memory
// each is filled from.  A slot the pass never touches (the high zone) is filled from step 0 on.  One it does (the low
// zone) waits for its last touch and then streams back beside the pass's remaining steps, its head, the router's heat
// and the decode plan; only from pinned memory, whose copies take nothing from the threads that stage the pass's pulls.
std::vector<TailPreloadItem> slots_to_fill(const PagedRuntime& rt, const PagedWeightsState& st,
                                           const StepLists& lists) {
  const ObjectTable& tbl = rt.objects();
  const auto hosts = build_weight_host_map(st, tbl);
  std::vector<TailPreloadItem> slots;
  std::vector<TailSlotSpan> spans;
  for (const PagedRuntime::PoolSlot& slot : rt.decode_pool_weights()) {
    if (rt.is_pool_contents_valid(slot.tid, slot.bytes)) continue;
    const auto host = hosts.find(slot.tid);
    if (host == hosts.end() || !host->second.ptr) continue;
    // The arena's first bytes are the rows a prompt's passes carry, which prefill_done() still reads after the pass.
    if (slot.offset < lists.arena_begin + lists.carried_prefill_bytes && lists.arena_begin < slot.offset + slot.bytes)
      continue;
    TailPreloadItem item;
    item.tid = slot.tid;
    item.bytes = slot.bytes;
    item.pool_offset = slot.offset;
    item.host_src = host->second.ptr;
    item.gpu_accessible = host->second.gpu_accessible;
    item.is_expert = tbl.get(slot.tid).kind == ObjectClass::expert_group;
    slots.push_back(item);
    spans.push_back({slot.tid, slot.offset, slot.bytes});
  }

  std::vector<TailSlotSpan> residents;  // what the pass itself keeps in the pool
  for (int i = 0; i < int(tbl.size()); ++i)
    if (const ObjectRecord& rec = tbl.get(i); rec.is_pool_resident() && rec.resident_pool_bytes > 0)
      residents.push_back({i, rec.resident_pool_offset, rec.resident_pool_bytes});
  const ArenaTouches pass = arena_touches(lists);
  const std::vector<TailSlotOverlap> overlaps =
      tail_slot_overlaps(spans, pass.promoted, residents, pass.touches, pass.write_backs);
  size_t kept = 0;
  for (size_t i = 0; i < slots.size(); ++i) {
    const TailSlotOverlap& over = overlaps[i];
    if (over.promoted || over.collides_other_res) continue;
    TailPreloadItem item = slots[i];
    item.last_touch = over.last_touch;
    item.last_write_back = over.last_wb;
    if (!item.low_zone() || item.gpu_accessible) slots[kept++] = item;
  }
  slots.resize(kept);
  // The high zone first, then by when a slot is free; of those, the weights every round reads before the experts, which
  // the prompt's heat may yet send away.
  const auto order = [](const TailPreloadItem& t) {
    return std::tuple(t.low_zone(), t.last_touch, t.is_expert, t.pool_offset);
  };
  std::sort(slots.begin(), slots.end(), [&](const auto& a, const auto& b) { return order(a) < order(b); });
  return slots;
}

void report_tail_schedule(const PagedWeightsState& st, int n_steps) {
  double early = 0, before_last = 0, last = 0;
  for (const TailPreloadItem& t : st.tail_schedule)
    (t.ready_after_step() == n_steps - 1 && t.low_zone() ? last
     : t.ready_after_step() == n_steps - 2 && t.low_zone() ? before_last : early) += double(t.bytes);
  const double mib = double(1 << 20);
  std::fprintf(stderr,
               "flyx-cuda: tail preload schedule (%zu objs, %.1f MiB): early(<%d)=%.1f MiB, step%d=%.1f MiB, "
               "step%d=%.1f MiB\n",
               st.tail_schedule.size(), double(st.tail_scheduled_bytes) / mib, n_steps - 2, early / mib, n_steps - 2,
               before_last / mib, n_steps - 1, last / mib);
}

}  // namespace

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
  if (!rt.has_shared_phase_pool() || !rt.objects().stream_arena_ptr()) return;

  clear_tail_schedule(st);
  st.tail_schedule = slots_to_fill(rt, st, active_lists);
  if (st.tail_schedule.empty()) return;
  st.hist_cached_for_gather = false;
  st.tail_scheduled_bytes = st.tail_preloaded_bytes = 0;
  st.tail_step_needs_event.assign(active_lists.steps.size(), 0);
  st.tail_wb_needs_event.assign(active_lists.steps.size(), 0);
  for (const TailPreloadItem& t : st.tail_schedule) {
    st.tail_scheduled_bytes += t.bytes;
    if (t.last_touch >= 0) st.tail_step_needs_event[size_t(t.last_touch)] = 1;
    if (t.last_write_back >= 0) st.tail_wb_needs_event[size_t(t.last_write_back)] = 1;
  }
  const size_t mapped = rt.objects().stream_arena_mapped_bytes(), arena = rt.shared_pool_prefill_arena_bytes();
  st.tail_headroom_bytes = mapped > arena ? mapped - arena : 0;
  st.tail_engine = &rt.transfers();
  rt.transfers().background().arm();
  if (m->verbose) report_tail_schedule(st, int(active_lists.steps.size()));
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
    if (item.ready_after_step() > int(completed_step)) break;
    ++st.tail_cursor;
    uint8_t* arena_base = tbl.stream_arena_ptr();
    if (!arena_base || item.pool_offset + item.bytes > tbl.stream_arena_mapped_bytes()) continue;
    const cudaEvent_t wait_ev =
        item.last_touch >= 0 ? lanes.mark_event(PassMark::kCompute, size_t(item.last_touch)) : nullptr;
    const cudaEvent_t wait_wb_ev =
        item.last_write_back >= 0 ? lanes.mark_event(PassMark::kWriteBack, size_t(item.last_write_back)) : nullptr;
    if (item.last_touch >= 0 && !wait_ev) continue;          // never write low-zone without its compute-step fence
    if (item.last_write_back >= 0 && !wait_wb_ev) continue;  // never overwrite an in-flight write-back D2H span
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
