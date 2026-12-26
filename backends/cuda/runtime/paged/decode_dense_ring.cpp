// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The decode dense ring (bind_weights.h decode_dense_*): a decode plan's streamed dense weights (Keep::streamed
// dense_weights in phase 1), and the rests of the layers whose MLP the CPU computes, copied a layer ahead into one of
// two device slots, the layer's blocks bound to the slot for its nodes.
//
// Every copy is the paged runtime's TransferEngine's: a restore job on its background lane (no report: the ring
// publishes nothing), which issues a pinned source in paced chunks on the tail stream and stages a pageable one
// through the host's ring on the lane's own thread, yielding to critical copies (CriticalHold).  So the compute thread
// never stages bytes itself: while the lane copies layer i+1 it launches layer i's nodes, and it waits (wait_idle,
// then order_after_background) only when it reaches layer i+1.  A copy follows the compute stream's marks
// (PassMark::kDecodeRing) of its slot's last reader and of the last round's end, whichever sequence's stream ran it.
//
// The bytes are the object's host copy, read whole: the kernels see the same packed bytes a resident or host_read
// binding gives them, so a streamed round computes what any other placement does (Gate 4).
//
// A layer whose MLP the CPU computes (dense_cpu_mlp_runtime.h) rides the same slots: the ring copies its rest, the
// bytes before and after its MLP's gate|up and down blocks (DenseObject::cpu_lo, cpu_hi), one after the other, and
// binds those blocks to the host copy the CPU reads them from.  The GPU then reads the layer's attention from device
// memory rather than in place over the link.  The slots are the largest of what they carry (a streamed layer, else a
// rest), as the plan prices them (core/plan/dense_offload.h), in the span of the shared phase pool the core's decode
// plan gives them: a prompt's arena reuses those granules, and no publish maps or unmaps the ring.
#include "backends/cuda/runtime/paged/paged_weights_state.h"

#include "backends/cuda/kernels/block_layout.h"
#include "backends/cuda/runtime/paged/bind_weights.h"
#include "backends/cuda/runtime/paged/cuda_transfer_backend.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/paged/plan_translate.h"
#include "backends/cuda/runtime/paged/transfer_engine.h"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace flyx::cuda::paged {

namespace {

constexpr size_t kSlotAlign = DecodeDenseRing::kSlotAlign;
// PassMark::kDecodeRing steps: 0 and 1 the slots' last readers, 2 a round's end, 3 and 4 the critical H2D and the D2H
// lanes at the publish that bound the ring.
constexpr size_t kRoundEndMark = 2;
constexpr size_t kBindH2dMark = 3;
constexpr size_t kBindD2hMark = 4;

size_t slot_stride(const DecodeDenseRing& r) { return r.slot_stride(); }

BackgroundLane& lane_of(flyx_bmodel* m) { return m->paged->transfers().background(); }
CudaTransferBackend& device_of(flyx_bmodel* m) { return m->paged->lanes().backend; }

// The object's blocks bound to `base`, or (host: its host copy) to a slot holding its rest, [0, cpu_lo) then
// [cpu_hi, packed_bytes), the MLP's blocks between them to the host copy.
void bind_dense_at(DenseObject& obj, uint8_t* base, uint8_t* host = nullptr) {
  const bool split = host != nullptr;
  if (obj.last_bound_base == base && obj.last_bound_split == split) return;
  const size_t gap = obj.cpu_hi - obj.cpu_lo;
  for (const auto& fix : obj.fixups) {
    if (!split || fix.offset < obj.cpu_lo) fix.set(base + fix.offset);
    else if (fix.offset >= obj.cpu_hi) fix.set(base + (fix.offset - gap));
    else fix.set(host + fix.offset);
  }
  obj.last_bound_base = base;
  obj.last_bound_split = split;
}

// The copy the ring queued: every byte issued by the lane, then `st`'s later work follows it on the device.
void wait_queued(flyx_bmodel* m, DecodeDenseRing& r, cudaStream_t st) {
  if (!r.queued) return;
  r.queued = false;
  if (std::exception_ptr err = lane_of(m).wait_idle()) std::rethrow_exception(err);
  device_of(m).order_after_background(st);
}

// Queues dense object `idx`'s copy into slot `slot` on the lane, after the compute stream `compute` passed what was
// submitted so far (the nodes of the layer the slot held) and the last round's end.
void fill_slot(flyx_bmodel* m, PagedWeightsState& st, size_t idx, int slot, cudaStream_t compute) {
  DecodeDenseRing& r = st.dense_ring;
  if (r.queued) throw std::logic_error("paged decode dense ring: a copy queued while another is in flight");
  DenseObject& obj = st.dense_objs[idx];
  const ObjectRecord& rec = m->paged->objects().get(obj.tid);
  const uint8_t* src = rec.host_ptr();
  if (!src) throw std::logic_error("paged decode dense ring: dense object '" + rec.name + "' has no host copy");
  if (obj.ring_bytes() > r.slot_bytes)
    throw std::logic_error("paged decode dense ring: '" + rec.name + "' is larger than the ring's slots");
  CudaTransferBackend& dev = device_of(m);
  RestoreJob part;
  part.tid = obj.tid;
  part.pool_offset = ObjectRecord::kNoPoolOffset;
  part.pinned = rec.is_host_gpu_accessible();
  part.report = false;
  part.after.push_back(dev.mark(PassMark::kDecodeRing, size_t(slot), compute));
  if (r.round_marked) part.after.push_back(dev.mark_event(PassMark::kDecodeRing, kRoundEndMark));
  if (r.fresh) {
    part.after.push_back(dev.mark_event(PassMark::kDecodeRing, kBindH2dMark));
    part.after.push_back(dev.mark_event(PassMark::kDecodeRing, kBindD2hMark));
  }
  uint8_t* const dst = r.base + size_t(slot) * slot_stride(r);
  std::vector<RestoreJob> jobs;
  // Bytes [from, to) of the host copy, to `at` in the slot.
  const auto copy = [&](size_t from, size_t to, size_t at) {
    if (to <= from) return;
    jobs.push_back(part);
    jobs.back().dst = dst + at;
    jobs.back().src = src + from;
    jobs.back().bytes = to - from;
  };
  if (obj.cpu_split) {
    copy(0, obj.cpu_lo, 0);
    copy(obj.cpu_hi, obj.packed_bytes, obj.cpu_lo);
  } else {
    copy(0, obj.packed_bytes, 0);
  }
  // The bind's copies stay ahead of the ring's first copy that runs.
  if (!jobs.empty()) r.fresh = false;
  lane_of(m).submit(std::move(jobs));
  r.queued = true;
  r.slot_obj[slot] = int(idx);
  ++r.copies;
  if (!rec.is_host_gpu_accessible()) ++r.pageable_copies;
  r.copied_bytes += obj.ring_bytes();
}

}  // namespace

void note_cpu_mlp(const flyx_bmodel* m, DenseObject& obj, const uint8_t* base) {
  obj.cpu_lo = obj.cpu_hi = 0;
  for (int bi : obj.blocks) {
    if (bi < 0 || size_t(bi) >= m->blocks.size()) continue;
    const auto* f = std::get_if<MlpBlock>(&m->blocks[size_t(bi)]);
    if (!f || !dense_mlp_cpu_fit(*f, false, m->opt.kernels.act_group, m->opt.kernels.act_fp4)) continue;
    // Its gate|up and down blocks, Q4_K: K / values blocks a row, their scales in them.
    std::vector<size_t> own;
    size_t lo = obj.packed_bytes, hi = 0;
    bool inside = true;
    const auto add = [&](const void* p, size_t n) {
      if (!p || n == 0) return;
      const auto* q = static_cast<const uint8_t*>(p);
      if (q < base || size_t(q - base) > obj.packed_bytes || n > obj.packed_bytes - size_t(q - base)) {
        inside = false;
        return;
      }
      own.push_back(size_t(q - base));
      lo = std::min(lo, size_t(q - base));
      hi = std::max(hi, size_t(q - base) + n);
    };
    const auto add_lin = [&](const Lin& w, int K) {
      for (const BlockMat& b : w.blk) {
        const BlockLayout l = blocks_layout(b.dtype);
        if (l.values <= 0) {
          inside = false;
          return;
        }
        const size_t blocks = size_t(b.rows) * size_t(K / l.values);
        add(b.data, blocks * size_t(l.stride));
      }
    };
    add_lin(f->w_gu, f->hidden);
    add_lin(f->w_down, f->inter);
    if (!inside || lo >= hi) continue;
    // The ring moves the bytes after them down by hi - lo: a whole number of kSlotAlign, so every pointer there keeps
    // its alignment (the last few bytes of theirs copied with them).
    hi = lo + (hi - lo) / kSlotAlign * kSlotAlign;
    // Each of their blocks starts among those bytes, and every pointer among them is one of theirs: nothing the GPU
    // reads stays behind in the host copy.
    const bool alone =
        hi > lo && std::all_of(own.begin(), own.end(), [&](size_t o) { return o >= lo && o < hi; }) &&
        std::all_of(obj.fixups.begin(), obj.fixups.end(), [&](const PagedFixup& fx) {
          return fx.offset < lo || fx.offset >= hi || std::find(own.begin(), own.end(), fx.offset) != own.end();
        });
    if (!alone) continue;
    obj.cpu_lo = lo;
    obj.cpu_hi = hi;
    return;
  }
}

void plan_decode_dense_ring(flyx_bmodel* m, PagedWeightsState& st) {
  DecodeDenseRing& r = st.dense_ring;
  r.objs.clear();
  r.member.clear();
  r.slot_bytes = 0;
  r.base = nullptr;
  r.fresh = false;
  for (DenseObject& obj : st.dense_objs) obj.cpu_split = false;
  if (m->paged && m->paged->plan_phase() == 1u) {
    for (size_t i = 0; i < st.dense_objs.size(); ++i) {
      DenseObject& obj = st.dense_objs[i];
      if (obj.kind != ObjectClass::dense_weights) continue;
      if (!m->paged->is_decode_streamed_object(obj.tid)) {
        // A layer whose MLP the CPU computes, bound to its pinned host copy: its rest rides.
        obj.cpu_split = obj.currently_cpu_mlp && obj.cpu_hi > obj.cpu_lo && obj.baseline_base &&
                        obj.baseline_base == m->paged->objects().get(obj.tid).host_ptr();
        if (!obj.cpu_split) continue;
      }
      r.slot_bytes = std::max(r.slot_bytes, obj.ring_bytes());
      r.objs.push_back(i);
      r.member.insert(i);
    }
  }
  m->paged_streamed_dense_decode = !r.objs.empty();
  if (r.objs.empty()) return;
  // The core sized the span from the same packing (flyx_res_layout::out_object_cpu_mlp_bytes): a plan whose slots it
  // cannot hold fails its publish, never a round.
  const PagedRuntime::PoolSpan span = m->paged->decode_ring_span();
  if (2 * slot_stride(r) > span.bytes)
    throw std::logic_error("paged decode dense ring: the plan's span holds " + std::to_string(span.bytes) +
                           " B, its two slots take " + std::to_string(2 * slot_stride(r)) + " B");
  r.base = span.ptr;
  r.fresh = true;
  r.slot_obj[0] = r.slot_obj[1] = -1;
  r.round_marked = false;  // no round of this plan read the slots yet
  r.copies = r.pageable_copies = r.copied_bytes = 0;
  // The publish's own copies over the span (an eviction's read, a promotion, the switch's scratch) are issued: the
  // ring's first copy follows both lanes past them.
  CudaTransferBackend& dev = device_of(m);
  dev.mark(PassMark::kDecodeRing, kBindH2dMark, dev.stream(FenceStream::kH2DCritical));
  dev.mark(PassMark::kDecodeRing, kBindD2hMark, dev.stream(FenceStream::kD2H));
  if (m->verbose) {
    size_t rests = 0;
    for (size_t idx : r.objs) rests += st.dense_objs[idx].cpu_split ? 1 : 0;
    std::fprintf(stderr,
                 "flyx-cuda: decode dense ring %zu streamed layers and %zu CPU layers' rests, 2 x %.1f MiB at pool "
                 "offset %zu\n",
                 r.objs.size() - rests, rests, double(slot_stride(r)) / double(1 << 20),
                 size_t(span.ptr - m->paged->objects().stream_arena_ptr()));
  }
}

void quiesce_decode_dense_ring(flyx_bmodel* m, PagedWeightsState& st) {
  DecodeDenseRing& r = st.dense_ring;
  if (!r.base) return;  // set by plan_decode_dense_ring alone, from the paged runtime's span
  // Nothing reads or writes the slots once the publish starts: the lane's copies issued and complete, the last round's
  // nodes complete.
  r.queued = false;
  std::exception_ptr err = lane_of(m).wait_idle();
  device_of(m).bg_sync();
  if (r.round_marked) CK(cudaEventSynchronize(device_of(m).mark_event(PassMark::kDecodeRing, kRoundEndMark)));
  r.base = nullptr;  // the next plan's ring starts its own slots and counts (plan_decode_dense_ring)
  r.fresh = false;
  if (err) std::rethrow_exception(err);
  if (m->verbose && r.copies)
    std::fprintf(stderr,
                 "flyx-cuda: decode dense ring stopped: %llu layer copies (%llu pageable), %.2f GiB through the "
                 "transfer engine's background lane\n",
                 static_cast<unsigned long long>(r.copies), static_cast<unsigned long long>(r.pageable_copies),
                 double(r.copied_bytes) / double(1ull << 30));
}

void report_cpu_mlp_bytes(const flyx_bmodel* m, const flyx_res_object* objects, uint32_t n, uint64_t* out) {
  if (!out) return;
  std::fill(out, out + n, uint64_t(0));
  if (!m->paged_weights) return;
  std::unordered_map<int, const DenseObject*> by_tid;
  for (const DenseObject& obj : m->paged_weights->dense_objs)
    if (obj.kind == ObjectClass::dense_weights && obj.cpu_hi > obj.cpu_lo) by_tid.emplace(obj.tid, &obj);
  for (uint32_t i = 0; i < n; ++i) {
    const flyx_res_object& fo = objects[i];
    const auto it = by_tid.find(m->paged->objects().find_by_key(fo.key ? fo.key : fallback_object_key(fo)));
    if (it != by_tid.end()) out[i] = it->second->cpu_hi - it->second->cpu_lo;
  }
}

void decode_dense_round_begin(flyx_bmodel* m, const flyx_plan* p, size_t begin, size_t end, cudaStream_t st) {
  if (!m->paged_streamed_dense_decode || !has_paged_weights(m)) return;
  PagedWeightsState& wst = *m->paged_weights;
  DecodeDenseRing& r = wst.dense_ring;
  if (!r.base)
    throw std::logic_error("paged decode dense ring: a round of a plan streaming dense weights without its ring");
  r.order.clear();
  for (size_t i = begin; i < end && i < p->nodes.size(); ++i) {
    if (p->nodes[i].kind != FLYX_NODE_RUN || !p->block[i]) continue;
    const auto it = wst.block_to_dense.find(p->nodes[i].block);
    if (it == wst.block_to_dense.end() || r.member.count(it->second) == 0) continue;
    if (r.order.empty() || r.order.back() != it->second) r.order.push_back(it->second);
  }
  r.cursor = 0;
  r.current = -1;
  r.current_slot = -1;
  r.fallback = false;
  // The lane is idle between rounds (round_end waited for the ring's copies; a decode bind drained the tail preload):
  // a new schedule, so a stop an earlier one left does not drop this round's copies.
  if (std::exception_ptr err = lane_of(m).wait_idle()) std::rethrow_exception(err);
  lane_of(m).arm();
  r.queued = false;
  if (!r.order.empty()) fill_slot(m, wst, r.order[0], 0, st);
  r.in_round = true;
}

bool decode_dense_will_switch(const flyx_bmodel* m, int block) {
  if (!m || !m->paged_streamed_dense_decode || !has_paged_weights(m)) return false;
  const PagedWeightsState& wst = *m->paged_weights;
  const DecodeDenseRing& r = wst.dense_ring;
  if (!r.in_round) return false;
  const auto it = wst.block_to_dense.find(block);
  if (it == wst.block_to_dense.end() || r.member.count(it->second) == 0) return false;
  return r.current != int(it->second);
}

void decode_dense_acquire(flyx_bmodel* m, int block, cudaStream_t st) {
  if (!m->paged_streamed_dense_decode || !has_paged_weights(m)) return;
  PagedWeightsState& wst = *m->paged_weights;
  DecodeDenseRing& r = wst.dense_ring;
  if (!r.in_round) return;
  const auto it = wst.block_to_dense.find(block);
  if (it == wst.block_to_dense.end() || r.member.count(it->second) == 0) return;
  const size_t idx = it->second;
  if (r.current >= 0 && size_t(r.current) == idx) return;
  int slot = -1;
  if (!r.fallback && r.cursor < r.order.size() && r.order[r.cursor] == idx && r.slot_obj[r.cursor % 2] == int(idx)) {
    slot = int(r.cursor % 2);
    ++r.cursor;
    wait_queued(m, r, st);  // the copy queued for this layer
  } else {
    // A visit the round's order did not foresee (a node skipped or repeated): every later layer is copied when it is
    // reached, into the slot the current one does not hold.
    r.fallback = true;
    wait_queued(m, r, st);
    slot = r.current_slot >= 0 ? 1 - r.current_slot : 0;
    fill_slot(m, wst, idx, slot, st);
    wait_queued(m, r, st);
  }
  DenseObject& obj = wst.dense_objs[idx];
  bind_dense_at(obj, r.base + size_t(slot) * slot_stride(r), obj.cpu_split ? obj.baseline_base : nullptr);
  r.current = int(idx);
  r.current_slot = slot;
  // The layer after this one lands in the other slot while this one computes: the compute stream has submitted every
  // node of the layer that slot held.
  if (!r.fallback && r.cursor < r.order.size()) fill_slot(m, wst, r.order[r.cursor], int(r.cursor % 2), st);
}

bool decode_dense_in_fallback(const flyx_bmodel* m) {
  if (!m || !m->paged_streamed_dense_decode || !has_paged_weights(m)) return false;
  return m->paged_weights->dense_ring.fallback;
}

bool paged_has_dense_weights(const flyx_bmodel* m) {
  if (!m || !m->paged_weights) return false;
  for (const DenseObject& obj : m->paged_weights->dense_objs)
    if (obj.kind == ObjectClass::dense_weights) return true;
  return false;
}

size_t paged_dense_max_extra_segments(const flyx_bmodel* m, const flyx_plan* p) {
  if (!m || !m->paged_weights || !p || p->adaptive()) return 0;
  const PagedWeightsState& wst = *m->paged_weights;
  const bool exact_situ = m->opt.kernels.moe_situ == kSituExact;
  const int rows = std::max(1, p->width + 1);
  const bool plan_allows_cpu = rows >= 1 && rows <= FLYX_MAX_ROWS;
  auto obj_can_cpu_mlp = [&](const DenseObject& obj) -> bool {
    if (obj.kind != ObjectClass::dense_weights) return false;
    if (obj.cpu_hi > obj.cpu_lo) return true;
    for (int bi : obj.blocks) {
      if (bi < 0 || size_t(bi) >= m->blocks.size()) continue;
      if (const auto* f = std::get_if<MlpBlock>(&m->blocks[size_t(bi)])) {
        if (dense_mlp_cpu_fit(*f, exact_situ, m->opt.kernels.act_group, m->opt.kernels.act_fp4)) return true;
      }
    }
    return false;
  };
  if (!wst.block_to_dense.empty()) {
    // Tight upper bound over all 3^L {resident, streamed, cpu_split} dense-object assignments on this plan's node
    // sequence: eager CPU-MLP nodes are not graphed, so an already-entered object's CPU-MLP only splits the following
    // graphed node (or a trailing copy_ring_tail segment) when that node does not already start a new dense_weights
    // object. Yields L + 1 for standard [Embed, (Attn, Mlp)*L, Head] plans (L without CPU-MLP).
    int cur_obj = -1;
    bool saw_graphed = false;
    bool after_cpu_mlp = false;
    size_t extra = 0;
    for (size_t i = 0; i < p->nodes.size(); ++i) {
      const flyx_node& nd = p->nodes[i];
      int obj_idx = -1;
      const DenseObject* dense_obj = nullptr;
      if (nd.kind == FLYX_NODE_RUN) {
        const auto it = wst.block_to_dense.find(nd.block);
        if (it != wst.block_to_dense.end() && wst.dense_objs[it->second].kind == ObjectClass::dense_weights) {
          obj_idx = int(it->second);
          dense_obj = &wst.dense_objs[it->second];
        }
      }
      bool is_cpu_mlp = false;
      if (dense_obj && plan_allows_cpu && nd.block >= 0 && size_t(nd.block) < m->blocks.size()) {
        if (const auto* f = std::get_if<MlpBlock>(&m->blocks[size_t(nd.block)])) {
          is_cpu_mlp = !f->lora &&
                       (dense_obj->cpu_hi > dense_obj->cpu_lo ||
                        dense_mlp_cpu_fit(*f, exact_situ, m->opt.kernels.act_group, m->opt.kernels.act_fp4));
        }
      }
      if (is_cpu_mlp && obj_idx == cur_obj) {
        after_cpu_mlp = true;
      } else if (obj_idx >= 0 && obj_idx != cur_obj) {
        cur_obj = obj_idx;
        after_cpu_mlp = false;
        if (saw_graphed) ++extra;
        saw_graphed = true;
      } else {
        if (after_cpu_mlp) {
          if (saw_graphed) ++extra;
          after_cpu_mlp = false;
        }
        saw_graphed = true;
      }
    }
    if (after_cpu_mlp && saw_graphed) ++extra;
    return extra;
  }
  // Fallback for synthetic fixtures that populate dense_objs without block_to_dense/plan block pointers.
  size_t dense_objs = 0;
  bool any_cpu_obj = false;
  for (const DenseObject& obj : wst.dense_objs) {
    if (obj.kind != ObjectClass::dense_weights) continue;
    ++dense_objs;
    if (plan_allows_cpu && !any_cpu_obj && obj_can_cpu_mlp(obj)) any_cpu_obj = true;
  }
  return dense_objs + (plan_allows_cpu && any_cpu_obj ? 1 : 0);
}

void restore_decode_dense_ring_after_failed_publish(flyx_bmodel* m) {
  if (!has_paged_weights(m) || !m->paged) return;
  try {
    plan_decode_dense_ring(m, *m->paged_weights);
  } catch (...) {
    m->paged_streamed_dense_decode = false;
  }
}

std::vector<DecodeDenseSegment> decode_dense_plan_segments(const flyx_bmodel* m, const flyx_plan* p, int rows) {
  std::vector<DecodeDenseSegment> segs;
  if (!m || !p) return segs;
  const bool ring_active = m->paged_streamed_dense_decode && has_paged_weights(m);
  const PagedWeightsState* wst = ring_active ? m->paged_weights.get() : nullptr;
  const DecodeDenseRing* r = wst ? &wst->dense_ring : nullptr;
  const bool cpu_mlp_active = m->paged_any_cpu_dense_decode && rows >= 1 && rows <= FLYX_MAX_ROWS;
  const size_t n = p->nodes.size();
  int cur_ring = -1;
  size_t ring_step = 0;
  bool open = false;
  for (size_t i = 0; i < n; ++i) {
    const flyx_node& nd = p->nodes[i];
    const Block* blk = i < p->block.size() ? p->block[i] : nullptr;
    int acquire = -1;
    size_t step_idx = 0;
    if (ring_active && nd.kind == FLYX_NODE_RUN && blk) {
      const auto it = wst->block_to_dense.find(nd.block);
      if (it != wst->block_to_dense.end() && r->member.count(it->second) != 0) {
        const int ro = int(it->second);
        if (ro != cur_ring) {
          acquire = nd.block;
          step_idx = ring_step++;
          cur_ring = ro;
        }
      }
    }
    bool eager_mlp = false;
    if (cpu_mlp_active && nd.kind == FLYX_NODE_RUN && blk) {
      if (const auto* f = std::get_if<MlpBlock>(blk)) {
        eager_mlp = !f->lora && f->paged_cpu_mlp;
      }
    }
    if (eager_mlp) {
      open = false;
      segs.push_back(DecodeDenseSegment{i, i + 1, acquire, step_idx, /*eager_cpu_mlp=*/true,
                                        /*copy_ring_tail=*/false});
    } else if (!open || acquire >= 0) {
      segs.push_back(DecodeDenseSegment{i, i + 1, acquire, step_idx, /*eager_cpu_mlp=*/false,
                                        /*copy_ring_tail=*/false});
      open = true;
    } else {
      segs.back().end = i + 1;
    }
  }
  if (!segs.empty() && !segs.back().eager_cpu_mlp) {
    segs.back().copy_ring_tail = true;
  } else {
    segs.push_back(DecodeDenseSegment{n, n, -1, 0, /*eager_cpu_mlp=*/false, /*copy_ring_tail=*/true});
  }
  return segs;
}

DecodeDenseCaptureBindGuard::DecodeDenseCaptureBindGuard(flyx_bmodel* model, bool enable)
    : m(model), active(enable && model && model->paged_streamed_dense_decode && has_paged_weights(model)) {
  if (!active) return;
  ring_lock = std::unique_lock<std::mutex>(m->paged_weights->dense_ring_mu);
  const DecodeDenseRing& r = m->paged_weights->dense_ring;
  if (r.in_round) {
    active = false;
    ring_lock.unlock();
    throw std::logic_error("paged decode dense ring: capture bind while a round is active");
  }
  if (!r.base) {
    active = false;
    ring_lock.unlock();
    throw std::logic_error("paged decode dense ring: capture bind without an active ring");
  }
}

void DecodeDenseCaptureBindGuard::bind_for_segment(int block, size_t ring_slot_step) {
  if (!active || block < 0) return;
  PagedWeightsState& wst = *m->paged_weights;
  DecodeDenseRing& r = wst.dense_ring;
  const auto it = wst.block_to_dense.find(block);
  if (it == wst.block_to_dense.end() || r.member.count(it->second) == 0) return;
  DenseObject& obj = wst.dense_objs[it->second];
  const size_t slot = ring_slot_step % 2;
  bind_dense_at(obj, r.base + slot * slot_stride(r), obj.cpu_split ? obj.baseline_base : nullptr);
}

DecodeDenseCaptureBindGuard::~DecodeDenseCaptureBindGuard() noexcept {
  if (active && m && m->paged_weights) {
    PagedWeightsState& wst = *m->paged_weights;
    DecodeDenseRing& r = wst.dense_ring;
    for (size_t idx : r.objs) {
      DenseObject& obj = wst.dense_objs[idx];
      if (obj.baseline_base) bind_dense_at(obj, obj.baseline_base);
    }
  }
  if (ring_lock.owns_lock()) ring_lock.unlock();
}

DecodeDenseRoundGuard::DecodeDenseRoundGuard(flyx_bmodel* model, const flyx_plan* p, size_t begin, size_t end,
                                             cudaStream_t stream, bool enable)
    : m(model), st(stream), active(enable && model && model->paged_streamed_dense_decode && has_paged_weights(model)) {
  if (!active) return;
  ring_lock = std::unique_lock<std::mutex>(m->paged_weights->dense_ring_mu);
  try {
    decode_dense_round_begin(m, p, begin, end, st);
  } catch (...) {
    active = false;
    ring_lock.unlock();
    throw;
  }
}

void DecodeDenseRoundGuard::finish() {
  if (!active) return;
  active = false;
  struct Unlock {
    std::unique_lock<std::mutex>& l;
    ~Unlock() noexcept {
      if (l.owns_lock()) l.unlock();
    }
  } unlock{ring_lock};
  decode_dense_round_end(m, st);
}

DecodeDenseRoundGuard::~DecodeDenseRoundGuard() noexcept {
  if (active) {
    active = false;
    try {
      decode_dense_round_end(m, st);
    } catch (...) {
    }
  }
  if (ring_lock.owns_lock()) ring_lock.unlock();
}

void decode_dense_round_end(flyx_bmodel* m, cudaStream_t st) {
  if (!m->paged_streamed_dense_decode || !has_paged_weights(m)) return;
  PagedWeightsState& wst = *m->paged_weights;
  DecodeDenseRing& r = wst.dense_ring;
  if (!r.in_round) return;
  // Always clear round state and rebind the ring's objects back to their baseline pointers, even if waiting for
  // an in-flight copy or recording the end-of-round mark throws.
  struct RestoreBaselines {
    PagedWeightsState& wst;
    DecodeDenseRing& r;
    ~RestoreBaselines() noexcept {
      r.in_round = false;
      for (size_t idx : r.objs) {
        DenseObject& obj = wst.dense_objs[idx];
        if (obj.baseline_base) bind_dense_at(obj, obj.baseline_base);
      }
      r.order.clear();
      r.current = -1;
      r.current_slot = -1;
    }
  } restore{wst, r};
  // A copy queued for an ordered layer the round did not reach completes before the round's end mark, so the next
  // round's copies (after the mark) never overwrite a slot mid-copy.
  std::exception_ptr wait_err;
  try {
    wait_queued(m, r, st);
  } catch (...) {
    wait_err = std::current_exception();
  }
  if (!r.order.empty()) {
    try {
      (void)device_of(m).mark(PassMark::kDecodeRing, kRoundEndMark, st);
      r.round_marked = true;
    } catch (...) {
      if (!wait_err) throw;
    }
  }
  if (wait_err) std::rethrow_exception(wait_err);
}

}  // namespace flyx::cuda::paged
