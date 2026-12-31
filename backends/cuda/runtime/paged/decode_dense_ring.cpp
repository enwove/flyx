// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The decode dense ring (bind_weights.h decode_dense_*): a decode plan's streamed dense weights (Keep::streamed
// dense_weights in phase 1), and the rests of the layers whose MLP the CPU computes, copied ahead of the nodes that
// read them into the room of one layer.
//
// A layer is copied in two parts, the weights its first node reads (its attention) and the rest (its MLP), each into a
// slot of its own: while a layer's MLP runs from slot 1, the next streamed layer's attention lands in slot 0, and its
// MLP lands in slot 1 once this one's is done.  A slot is filled again as soon as its reader's nodes are launched, and
// what runs before the next streamed layer hides the copies.  A layer lies whole across the two slots, its lead ending
// where slot 1 begins, so its blocks are bound to one address for as long as the plan is.
//
// Every copy is the paged runtime's TransferEngine's: a restore job on its background lane (no report: the ring
// publishes nothing), which issues a pinned source in paced chunks on the tail stream and stages a pageable one
// through the host's ring on the lane's own thread, yielding to critical copies (CriticalHold).  So the compute thread
// never stages bytes itself: it launches nodes while the lane copies, and waits (wait_issued, then the copy's event)
// only when it reaches a part.  A copy follows the compute stream's marks (PassMark::kDecodeRing) of its slot's last
// reader and of the last round's end, whichever sequence's stream ran it.
//
// The bytes are the object's host copy, read whole: the kernels see the same packed bytes a resident or host_read
// binding gives them, so a streamed round computes what any other placement does (Gate 4).
//
// A layer whose MLP the CPU computes (dense_cpu_mlp_runtime.h) rides the same slots: the ring copies its bytes before
// and after its MLP's gate|up and down blocks (DenseObject::cpu_lo, cpu_hi), one after the other, and binds those
// blocks to the host copy the CPU reads them from.  The GPU then reads the layer's attention from device memory rather
// than in place over the link.  Each slot is the largest of the parts it takes, as the plan prices them
// (core/plan/dense_offload.h), in the span of the shared phase pool the core's decode plan gives them: a prompt's arena
// reuses those granules, and no publish maps or unmaps the ring.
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
using Part = DecodeDenseRing::Part;
// PassMark::kDecodeRing steps: 0 and 1 the slots' last readers, 2 and 3 the copies into them, 4 a round's end, 5 and 6
// the critical H2D and the D2H lanes at the publish that bound the ring.
constexpr size_t kCopyMark = 2;
constexpr size_t kRoundEndMark = 4;
constexpr size_t kBindH2dMark = 5;
constexpr size_t kBindD2hMark = 6;

BackgroundLane& lane_of(flyx_bmodel* m) { return m->paged->transfers().background(); }
CudaTransferBackend& device_of(flyx_bmodel* m) { return m->paged->lanes().backend; }

// What the ring holds for a node of `block`: the part of its layer the node reads, none where the ring does not carry
// the layer or that part has no bytes (an MLP the CPU computes).
Part part_of(const PagedWeightsState& st, int block) {
  const auto it = st.block_to_dense.find(block);
  if (it == st.block_to_dense.end() || st.dense_ring.member.count(it->second) == 0) return {};
  const DenseObject& obj = st.dense_objs[it->second];
  const int slot = obj.slot_of(block);
  return obj.part_bytes(slot) > 0 ? Part{int(it->second), slot} : Part{};
}

// The nodes a round's launches part at, given what each reads: where a part begins, and where one ends whose slot a
// later part takes, so that its copy starts there.
std::vector<uint8_t> turns_of(const std::vector<Part>& parts) {
  size_t last[2] = {0, 0};  // past the last node reading each slot
  for (size_t i = 0; i < parts.size(); ++i)
    if (parts[i].obj >= 0) last[parts[i].slot] = i + 1;
  std::vector<uint8_t> turns(parts.size(), 0);
  Part reading;
  for (size_t i = 0; i < parts.size(); ++i) {
    if (parts[i] == reading || (parts[i].obj < 0 && last[reading.slot] <= i)) continue;
    turns[i] = 1;
    reading = parts[i];
  }
  return turns;
}

// The first place at or after `from` whose part goes into `slot` (order.size(): none).
size_t next_into(const std::vector<Part>& order, size_t from, int slot) {
  while (from < order.size() && order[from].slot != slot) ++from;
  return from;
}

// The compute stream follows the copy into `slot`, once the lane issued it whole.
void wait_queued(flyx_bmodel* m, DecodeDenseRing& r, int slot, cudaStream_t st) {
  const uint64_t id = std::exchange(r.queued[slot], 0);
  if (id == 0) return;
  if (std::exception_ptr err = lane_of(m).wait_issued(id)) std::rethrow_exception(err);
  CK(cudaStreamWaitEvent(st, device_of(m).mark_event(PassMark::kDecodeRing, kCopyMark + size_t(slot)), 0));
}

// Queues `part`'s copy into its slot on the lane, after the compute stream `compute` passed what was submitted so far
// (the nodes that read what the slot held) and the last round's end.
void fill_slot(flyx_bmodel* m, PagedWeightsState& st, Part part, cudaStream_t compute) {
  DecodeDenseRing& r = st.dense_ring;
  const int slot = part.slot;
  if (r.queued[slot]) throw std::logic_error("paged decode dense ring: a copy queued while another is in flight");
  DenseObject& obj = st.dense_objs[size_t(part.obj)];
  const ObjectRecord& rec = m->paged->objects().get(obj.tid);
  const uint8_t* src = rec.host_ptr();
  if (!src) throw std::logic_error("paged decode dense ring: dense object '" + rec.name + "' has no host copy");
  if (obj.part_bytes(slot) > r.slot_bytes[slot])
    throw std::logic_error("paged decode dense ring: '" + rec.name + "' is larger than the ring's slots");
  CudaTransferBackend& dev = device_of(m);
  RestoreJob job;
  job.tid = obj.tid;
  job.pool_offset = ObjectRecord::kNoPoolOffset;
  job.pinned = rec.is_host_gpu_accessible();
  job.report = false;
  job.after.push_back(dev.mark(PassMark::kDecodeRing, size_t(slot), compute));
  if (r.round_marked) job.after.push_back(dev.mark_event(PassMark::kDecodeRing, kRoundEndMark));
  if (r.fresh[slot]) {
    // The bind's copies stay ahead of the first copy into the slot.
    job.after.push_back(dev.mark_event(PassMark::kDecodeRing, kBindH2dMark));
    job.after.push_back(dev.mark_event(PassMark::kDecodeRing, kBindD2hMark));
    r.fresh[slot] = false;
  }
  uint8_t* const dst = r.base_of(obj);
  std::vector<RestoreJob> jobs;
  // Bytes [from, to) of what the ring carries: the packed bytes without the hole the CPU's MLP leaves.
  const size_t from = slot == 0 ? 0 : obj.ring_lead, to = slot == 0 ? obj.ring_lead : obj.ring_bytes();
  const size_t seam = obj.cpu_split ? obj.cpu_lo : obj.packed_bytes, hole = obj.packed_bytes - obj.ring_bytes();
  const auto copy = [&](size_t lo, size_t hi, size_t skip) {
    if (hi <= lo) return;
    jobs.push_back(job);
    jobs.back().dst = dst + lo;
    jobs.back().src = src + lo + skip;
    jobs.back().bytes = hi - lo;
  };
  copy(from, std::min(to, seam), 0);
  copy(std::max(from, seam), to, hole);
  if (jobs.empty()) throw std::logic_error("paged decode dense ring: a part of '" + rec.name + "' without bytes");
  jobs.back().issued = dev.mark_event(PassMark::kDecodeRing, kCopyMark + size_t(slot));
  r.queued[slot] = lane_of(m).submit(std::move(jobs));
  ++r.copies;
  if (!rec.is_host_gpu_accessible()) ++r.pageable_copies;
  r.copied_bytes += obj.part_bytes(slot);
}

// The slot's next part in the round's order, from its next node on.
void fill_ahead(flyx_bmodel* m, PagedWeightsState& st, int slot, cudaStream_t compute) {
  DecodeDenseRing& r = st.dense_ring;
  const size_t at = next_into(r.order, r.next, slot);
  if (at == r.order.size()) return;
  if (!(r.order[at] == r.reading)) fill_slot(m, st, r.order[at], compute);  // else a layer read twice: it holds it
  r.held[slot] = at;
}

// The ring's objects at their places in the slots, or back at their baselines.
void bind_ring_objects(PagedWeightsState& st, bool to_ring) {
  const DecodeDenseRing& r = st.dense_ring;
  for (size_t idx : r.objs) {
    DenseObject& obj = st.dense_objs[idx];
    if (to_ring) (void)bind_dense_object(obj, r.base_of(obj), obj.cpu_split ? obj.baseline_base : nullptr);
    else if (obj.baseline_base) (void)bind_dense_object(obj, obj.baseline_base);
  }
}

}  // namespace

void note_ring_lead(DenseObject& obj, const std::vector<BlockStart>& first) {
  obj.lead_blocks = obj.lead_bytes = 0;
  size_t least = obj.packed_bytes;  // the larger part of the best cut
  for (size_t k = 1; k < first.size(); ++k) {
    const size_t at = first[k].offset;
    // Past the CPU's MLP a cut would part what the ring leaves out of one piece.
    if (at == 0 || at >= obj.packed_bytes || (obj.cpu_hi > obj.cpu_lo && at > obj.cpu_lo)) continue;
    const bool apart = std::all_of(obj.fixups.begin() + std::ptrdiff_t(first[k].fixups), obj.fixups.end(),
                                   [&](const PagedFixup& fx) { return fx.offset >= at; });
    const size_t larger = std::max(at, obj.packed_bytes - at);
    if (!apart || larger >= least) continue;
    least = larger;
    obj.lead_blocks = k;
    obj.lead_bytes = at;
  }
}

void note_cpu_mlp(const flyx_bmodel* m, DenseObject& obj, const uint8_t* base) {
  obj.cpu_lo = obj.cpu_hi = 0;
  for (int bi : obj.blocks) {
    if (bi < 0 || size_t(bi) >= m->blocks.size()) continue;
    const auto* f = std::get_if<MlpBlock>(&m->blocks[size_t(bi)]);
    if (!f || !dense_mlp_cpu_fit(*f)) continue;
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
  r.slot_bytes[0] = r.slot_bytes[1] = 0;
  r.base = nullptr;
  r.fresh[0] = r.fresh[1] = false;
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
      r.objs.push_back(i);
      r.member.insert(i);
    }
    // In the layers' order, as the plan's own count of the slots (core/plan/dense_offload.h RingSlots).
    std::stable_sort(r.objs.begin(), r.objs.end(), [&](size_t a, size_t b) {
      return st.dense_objs[a].layer_index < st.dense_objs[b].layer_index;
    });
    int last = 1;
    for (size_t idx : r.objs) last = st.dense_objs[idx].take_slots(last);
    for (size_t idx : r.objs)
      for (int slot : {0, 1})
        r.slot_bytes[slot] = std::max(r.slot_bytes[slot], align_up_256(st.dense_objs[idx].part_bytes(slot)));
  }
  m->paged_streamed_dense_decode = !r.objs.empty();
  if (r.objs.empty()) return;
  // The core sized the span from the same packing (flyx_res_layout::out_object_lead_bytes, out_object_cpu_mlp_bytes): a
  // plan whose slots it cannot hold fails its publish, never a round.
  const PagedRuntime::PoolSpan span = m->paged->decode_ring_span();
  const size_t bytes = r.slot_bytes[0] + r.slot_bytes[1];
  if (bytes > span.bytes)
    throw std::logic_error("paged decode dense ring: the plan's span holds " + std::to_string(span.bytes) +
                           " B, its two slots take " + std::to_string(bytes) + " B");
  r.base = span.ptr;
  r.fresh[0] = r.fresh[1] = true;
  r.round_marked = false;  // no round of this plan read the slots yet
  r.copies = r.pageable_copies = r.copied_bytes = 0;
  // The publish's own copies over the span (an eviction's read, a promotion, the switch's scratch) are issued: the
  // first copy into each slot follows both lanes past them.  (The copies' own events are made here, on this thread.)
  CudaTransferBackend& dev = device_of(m);
  dev.mark(PassMark::kDecodeRing, kBindH2dMark, dev.stream(FenceStream::kH2DCritical));
  dev.mark(PassMark::kDecodeRing, kBindD2hMark, dev.stream(FenceStream::kD2H));
  for (size_t slot : {size_t(0), size_t(1)})
    dev.mark(PassMark::kDecodeRing, kCopyMark + slot, dev.stream(FenceStream::kH2DCritical));
  if (m->verbose) {
    size_t rests = 0;
    for (size_t idx : r.objs) rests += st.dense_objs[idx].cpu_split ? 1 : 0;
    std::fprintf(stderr,
                 "flyx-cuda: decode dense ring %zu streamed layers and %zu CPU layers' rests, %.1f + %.1f MiB at pool "
                 "offset %zu\n",
                 r.objs.size() - rests, rests, double(r.slot_bytes[0]) / double(1 << 20),
                 double(r.slot_bytes[1]) / double(1 << 20), size_t(span.ptr - m->paged->objects().stream_arena_ptr()));
  }
}

void quiesce_decode_dense_ring(flyx_bmodel* m, PagedWeightsState& st) {
  DecodeDenseRing& r = st.dense_ring;
  if (!r.base) return;  // set by plan_decode_dense_ring alone, from the paged runtime's span
  // Nothing reads or writes the slots once the publish starts: the lane's copies issued and complete, the last round's
  // nodes complete.
  r.queued[0] = r.queued[1] = 0;
  std::exception_ptr err = lane_of(m).wait_idle();
  device_of(m).bg_sync();
  if (r.round_marked) CK(cudaEventSynchronize(device_of(m).mark_event(PassMark::kDecodeRing, kRoundEndMark)));
  r.base = nullptr;  // the next plan's ring starts its own slots and counts (plan_decode_dense_ring)
  if (err) std::rethrow_exception(err);
  if (m->verbose && r.copies)
    std::fprintf(stderr,
                 "flyx-cuda: decode dense ring stopped: %llu copies (%llu pageable), %.2f GiB through the "
                 "transfer engine's background lane\n",
                 static_cast<unsigned long long>(r.copies), static_cast<unsigned long long>(r.pageable_copies),
                 double(r.copied_bytes) / double(1ull << 30));
}

void report_dense_parts(const flyx_bmodel* m, const flyx_res_object* objects, uint32_t n, uint64_t* cpu_mlp,
                        uint64_t* lead) {
  if (cpu_mlp) std::fill(cpu_mlp, cpu_mlp + n, uint64_t(0));
  if (lead) std::fill(lead, lead + n, uint64_t(0));
  if (!m->paged_weights) return;
  std::unordered_map<int, const DenseObject*> by_tid;
  for (const DenseObject& obj : m->paged_weights->dense_objs)
    if (obj.kind == ObjectClass::dense_weights) by_tid.emplace(obj.tid, &obj);
  for (uint32_t i = 0; i < n; ++i) {
    const flyx_res_object& fo = objects[i];
    const auto it = by_tid.find(m->paged->objects().find_by_key(fo.key ? fo.key : fallback_object_key(fo)));
    if (it == by_tid.end()) continue;
    if (cpu_mlp) cpu_mlp[i] = it->second->cpu_hi - it->second->cpu_lo;
    if (lead) lead[i] = it->second->lead_bytes;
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
    const Part part = part_of(wst, p->nodes[i].block);
    if (part.obj >= 0 && (r.order.empty() || !(r.order.back() == part))) r.order.push_back(part);
  }
  r.next = 0;
  r.reading = {};
  // The lane is idle between rounds (round_end waited for the ring's copies; a decode bind drained the tail preload):
  // a new schedule, so a stop an earlier one left does not drop this round's copies.
  if (std::exception_ptr err = lane_of(m).wait_idle()) std::rethrow_exception(err);
  lane_of(m).arm();
  r.queued[0] = r.queued[1] = 0;
  r.held[0] = r.held[1] = r.order.size();
  bind_ring_objects(wst, /*to_ring=*/true);
  r.in_round = true;
  if (r.order.empty()) return;
  const int first = r.order[0].slot;
  fill_ahead(m, wst, first, st);
  fill_ahead(m, wst, 1 - first, st);
}

bool decode_dense_turns(const flyx_bmodel* m, int block) {
  if (!m || !m->paged_streamed_dense_decode || !has_paged_weights(m)) return false;
  const DecodeDenseRing& r = m->paged_weights->dense_ring;
  if (!r.in_round) return false;
  const Part part = part_of(*m->paged_weights, block);
  return !(part == r.reading) && (part.obj >= 0 || next_into(r.order, r.next, r.reading.slot) < r.order.size());
}

bool decode_dense_lands_at(const flyx_bmodel* m, int block, int next) {
  if (!m || !m->paged_streamed_dense_decode || !has_paged_weights(m)) return false;
  const Part part = part_of(*m->paged_weights, next);
  return part.obj >= 0 && !(part == part_of(*m->paged_weights, block));
}

void decode_dense_turn(flyx_bmodel* m, int block, cudaStream_t st) {
  if (!decode_dense_turns(m, block)) return;
  PagedWeightsState& wst = *m->paged_weights;
  DecodeDenseRing& r = wst.dense_ring;
  // Every node that read the part before is launched: its slot takes the next one.
  if (r.reading.obj >= 0) fill_ahead(m, wst, r.reading.slot, st);
  r.reading = part_of(wst, block);
  if (r.reading.obj < 0) return;
  const int slot = r.reading.slot;
  size_t at = r.next;
  while (at < r.order.size() && !(r.order[at] == r.reading)) ++at;
  const bool ahead = at < r.order.size() && r.held[slot] == at;
  wait_queued(m, r, slot, st);
  if (!ahead) {  // a node the round's order did not foresee (one skipped or repeated): copied now
    fill_slot(m, wst, r.reading, st);
    wait_queued(m, r, slot, st);
  }
  r.held[slot] = r.order.size();
  if (at < r.order.size()) r.next = at + 1;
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
  const int rows = std::max(1, p->width + 1);
  const auto may_compute = [&](const DenseObject& obj) {  // the CPU, its MLP at this plan's rows
    return rows <= FLYX_MAX_ROWS &&
           (obj.cpu_hi > obj.cpu_lo || std::any_of(obj.blocks.begin(), obj.blocks.end(), [&](int bi) {
              const auto* f = bi >= 0 && size_t(bi) < m->blocks.size() ? std::get_if<MlpBlock>(&m->blocks[size_t(bi)])
                                                                       : nullptr;
              return f && !f->lora && dense_mlp_cpu_fit(*f);
            }));
  };
  // The most a decode plan of any placement parts the round's graph: with every layer streamed.  A layer whose MLP the
  // CPU computes parts it as often, before its attention and after its MLP, once more only where the last one is copied
  // in one part.
  if (wst.block_to_dense.empty()) {  // a fixture's objects without their blocks
    size_t layers = 0;
    bool cpu = false;
    for (const DenseObject& obj : wst.dense_objs) {
      if (obj.kind != ObjectClass::dense_weights) continue;
      ++layers;
      cpu = cpu || may_compute(obj);
    }
    return layers + (cpu ? 1 : 0);
  }
  std::vector<Part> parts(p->nodes.size());
  const DenseObject* last = nullptr;
  int slot = 1;
  for (size_t i = 0; i < p->nodes.size(); ++i) {
    if (p->nodes[i].kind != FLYX_NODE_RUN) continue;
    const auto it = wst.block_to_dense.find(p->nodes[i].block);
    if (it == wst.block_to_dense.end() || wst.dense_objs[it->second].kind != ObjectClass::dense_weights) continue;
    const DenseObject& obj = wst.dense_objs[it->second];
    if (obj.lead_blocks > 0) {
      slot = obj.lead_slot_of(p->nodes[i].block);
    } else if (last != &obj) {
      slot = 1 - slot;
    }
    parts[i] = {int(it->second), slot};
    last = &obj;
  }
  const std::vector<uint8_t> turns = turns_of(parts);
  const size_t cuts = size_t(std::count(turns.begin() + (turns.empty() ? 0 : 1), turns.end(), uint8_t(1)));
  return cuts + (last && last->lead_blocks == 0 && may_compute(*last) ? 1 : 0);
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
  const size_t n = p->nodes.size();
  const auto run_block = [&](size_t i) -> const Block* {
    return p->nodes[i].kind == FLYX_NODE_RUN && i < p->block.size() ? p->block[i] : nullptr;
  };
  std::vector<Part> parts(n);
  if (m->paged_streamed_dense_decode && has_paged_weights(m))
    for (size_t i = 0; i < n; ++i)
      if (run_block(i)) parts[i] = part_of(*m->paged_weights, p->nodes[i].block);
  const std::vector<uint8_t> turns = turns_of(parts);
  const bool cpu_mlps = m->paged_any_cpu_dense_decode && rows >= 1 && rows <= FLYX_MAX_ROWS;
  bool open = false;
  for (size_t i = 0; i < n; ++i) {
    const Block* blk = run_block(i);
    const auto* f = cpu_mlps && blk ? std::get_if<MlpBlock>(blk) : nullptr;
    const bool eager_mlp = f && !f->lora && f->paged_cpu_mlp;
    if (open && !eager_mlp && !turns[i]) {
      segs.back().end = i + 1;
      continue;
    }
    segs.push_back({i, i + 1, turns[i] != 0, eager_mlp});
    open = !eager_mlp;
  }
  if (segs.empty() || segs.back().eager_cpu_mlp) segs.push_back({n, n});
  segs.back().copy_ring_tail = true;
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
  bind_ring_objects(*m->paged_weights, /*to_ring=*/true);
}

DecodeDenseCaptureBindGuard::~DecodeDenseCaptureBindGuard() noexcept {
  if (active && m && m->paged_weights) bind_ring_objects(*m->paged_weights, /*to_ring=*/false);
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
    ~RestoreBaselines() noexcept {
      wst.dense_ring.in_round = false;
      wst.dense_ring.order.clear();
      wst.dense_ring.reading = {};
      bind_ring_objects(wst, /*to_ring=*/false);
    }
  } restore{wst};
  // A copy queued for a part the round did not reach completes before the round's end mark, so the next round's copies
  // (after the mark) never overwrite a slot mid-copy.
  std::exception_ptr wait_err;
  for (int slot : {0, 1}) {
    try {
      wait_queued(m, r, slot, st);
    } catch (...) {
      wait_err = std::current_exception();
    }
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
