// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A prompt pass's routed experts off the device copied into device memory before their GEMMs read them, a wave of a
// few at a time on the sequence's pass lane, while the GEMMs of the experts on the device and of the waves already
// copied run (the rounds do the same for their few pairs: MoeRun::gathered_round, paged_gather.h).  Read in place,
// a pass's 64-row MMQ tiles fetch each block of an expert's weights over the bus one block ahead of its use, far below
// the bus's rate, and an expert of more than one tile fetches them again; copied, the bus is kept busy by many loads
// in flight and the GEMMs read device memory.
// Bits: every pair is the prompt MMQ kernel's sum (moe_pass_mmq_takes: that kernel, or a gateless expert's
// moe_mxfp4_q8_pass, which gives its bits at every tile shape, whatever a bank's count of experts) over the same
// staged rows, whether its expert is read through the group table (bank {0, E}) or from its copy (bank {E + w S, S});
// the down pairs are reduced once in moe_sum_slots, k_moe_weighted_sum's order, as the direct pass's
// launch_weighted_sum.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/regions/paged_gather.h"
#include "backends/cuda/runtime/checked_size.h"
#include "backends/cuda/runtime/copy_calendar.h"
#include "backends/cuda/runtime/stage_lane.h"

namespace flyx::cuda {

// A layer as its paged groups hold it (paged::paged_gather_layer), with the experts the bound layout leaves off the
// device.  A pass reads each of those from its pinned host pages through the group table (layer.group_bases), and
// copies them from there.  More may be off it by now, where the layer shares an expert cache with others: a pass copies
// no more than cold_experts and reads the rest in place.
struct PassGatherLayer {
  PagedGatherLayer layer;
  int cold_experts = 0;
};

// Test hooks on a slice's streams (null in the engine): before_gemm on the compute stream before each wave's GEMM,
// after its wait for the wave's copies; before_copy on the lane's stream before each copy into a half of `bytes`,
// after its wait for the GEMMs that read the half last.  Work a hook queues there holds back what follows it.
struct PassGatherProbe {
  void (*before_gemm)(cudaStream_t st, void* ctx) = nullptr;
  void (*before_copy)(cudaStream_t side, uint8_t* half, size_t bytes, void* ctx) = nullptr;
  void* ctx = nullptr;
};

// The events of a pass lane (StageLane::create): a pair a half of the ring.
constexpr size_t kPassGatherLaneEvents = 2;

// A pass's slice of rows.  x [rows, hidden] (the experts' input rows), ids and weights [rows, K] (the router's);
// fuse_act: the gate|up GEMM writes the activations into act (else its raw rows into gu, ld_gu wide, and moe_act_rows
// takes them to act), or act8: stages them there in 8 bits, which the down GEMM reads (moe_mxfp4_act8_staged; gu
// unused); out [rows, hidden] (accumulate: moe_sum_adds), or the down pairs left in sc->down_buf for the
// caller's sum (defer_reduce: the shared expert's product goes in with it).  ring (ring_bytes): the copies' scratch;
// lane: the stage lane the copies run on (kPassGatherLaneEvents pairs of events, one a half of the ring).  count_host
// (pinned) and counted: where the plan's count of copies comes back to the host and the event after its copy, so that
// the pass launches the waves its router asked for; null where the host must not wait for the device (MoeRun:
// paged::pass_waits_for_counts), and then as many as the layer's experts off the device could fill.
struct PassGatherSlice {
  const float* x = nullptr;
  const int* ids = nullptr;
  const float* weights = nullptr;
  int rows = 0;
  bool fuse_act = false;
  float* gu = nullptr;
  int ld_gu = 0;
  float* act = nullptr;
  uint8_t* act8 = nullptr;
  float* out = nullptr;
  bool accumulate = false, defer_reduce = false;
  const MoeScratch* sc = nullptr;
  Launch L{};
  bool exact_situ = false;
  uint8_t* ring = nullptr;
  size_t ring_bytes = 0;
  StageLane* lane = nullptr;
  int* count_host = nullptr;
  cudaEvent_t counted = nullptr;
  const PassGatherProbe* probe = nullptr;
};

// The ring: the plan's copy count, the copies' experts in rank order and the pairs' gathered ids, then two halves, each
// a wave's copies of one projection: its data planes of the wave's slots, then their scales, then their gains.
inline size_t pass_gather_header_bytes(int experts, int pairs) {
  return checkpoint_align(sizeof(int)) + checkpoint_align(size_mul(sizeof(int), size_t(experts))) +
         checkpoint_align(size_mul(sizeof(int), size_t(pairs)));
}
inline size_t pass_gather_half_bytes(const PagedProjectionPlanes& p, bool has_rs, int slots) {
  return checkpoint_align(size_mul(p.data_stride, size_t(slots))) +
         checkpoint_align(size_mul(p.scales_stride, size_t(slots))) +
         (has_rs ? checkpoint_align(size_mul(sizeof(float), size_t(slots))) : 0);
}

// The copies a wave takes in a ring of `ring_bytes` for a slice of `pairs` routed pairs: as many as both halves hold
// of either projection, at most the layer's experts off the device; 0 where the ring holds none.
inline int pass_gather_slots(const PassGatherLayer& pl, int pairs, size_t ring_bytes) {
  const PagedGatherLayer& l = pl.layer;
  const size_t header = pass_gather_header_bytes(l.n_experts, pairs);
  if (ring_bytes <= header || pl.cold_experts <= 0) return 0;
  const size_t half = (ring_bytes - header) / 2;
  auto need = [&](int s) {
    return std::max(pass_gather_half_bytes(l.gate_planes, l.has_rs, s),
                    pass_gather_half_bytes(l.down_planes, l.has_rs, s));
  };
  const size_t per = std::max(l.gate_planes.data_stride + l.gate_planes.scales_stride,
                              l.down_planes.data_stride + l.down_planes.scales_stride) +
                     (l.has_rs ? sizeof(float) : 0);
  if (per == 0) return 0;
  int s = int(std::min<size_t>(size_t(std::min(pl.cold_experts, l.n_experts)), half / per));
  while (s > 0 && need(s) > half) --s;
  return s;
}

// Whether a slice of `rows` rows gathers (null) or why not: one gate|up matrix and no biases or adapters, the shapes
// whose GEMMs have the prompt MMQ kernel's bits for every bank (moe_pass_mmq_takes), the banks' scratch (check_bank)
// and a ring holding a wave of one copy.
inline const char* paged_pass_gather_refusal(const PassGatherLayer& pl, const PassGatherSlice& r) {
  const PagedGatherLayer& l = pl.layer;
  const int E = l.n_experts, K = l.top_k;
  if (!l.group_bases || !l.resident || l.group_experts <= 0) return "no group tables";
  if (pl.cold_experts <= 0) return "every expert on the device";
  if (E > kPassGatherExperts) return "more experts than the plan takes";
  if (l.separate()) return "gate and up stored apart";
  if (l.act.bias || l.down_bias) return "expert biases";
  if (l.lora) return "expert adapters";
  if (r.rows < 1 || K < 1) return "rows";
  if (!r.sc || !r.sc->tasks || !r.sc->pairs || !r.sc->n_tasks || !r.sc->down_buf) return "MoE scratch";
  if (r.rows > std::max(r.sc->chunk_rows, r.sc->group_rows) || K > r.sc->max_top_k || E > r.sc->max_experts)
    return "MoE scratch rows, top_k or experts";
  if (r.sc->down16) return "binary16 pairs";
  if (!l.gate_planes.data_stride || !l.down_planes.data_stride) return "unsized planes";
  if (l.has_rs != (l.gate.rs != nullptr) || l.has_rs != (l.down.rs != nullptr)) return "per-expert gains";
  if (!moe_pass_mmq_takes(l.gate, r.rows, r.fuse_act, l.inter, r.sc, r.L) ||
      !moe_pass_mmq_takes(l.down, r.rows, false, l.inter, r.sc, r.L))
    return "a GEMM other than the prompt MMQ kernel's";
  if (!r.ring || !r.lane || !r.lane->stream()) return "no ring or pass lane";
  if (pass_gather_slots(pl, r.rows * K, r.ring_bytes) < 1) return "a ring too small for a copy";
  return nullptr;
}

namespace pass_gather_detail {
inline void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string("paged pass gather: ") + what + ": " + cudaGetErrorString(e));
}
}  // namespace pass_gather_detail

// The gathered slice, which the caller has checked paged_pass_gather_refusal takes (null).  The copies run in waves of
// S experts (pass_gather_slots) into the ring's halves in turn, the gate|up planes of every wave then the down planes:
// a walk of the lane (StageLane) whose items are those copies in the order the GEMMs read them, item c taking half
// c % 2 (its pair of events), so a wave's GEMM waits for its copies and the copy two items later for that GEMM (the
// half it overwrites).  The lane forks right after the plan, so
// the first copies run beside the GEMM of the experts on the device.  How many experts the router sent off the device
// comes back to the host (count_host) while that GEMM runs, and only the waves that hold copies are launched: a short
// prompt touches a few of a layer's experts off the device, and every wave launched past them would still run its
// copy, its task list and its GEMM over nothing.  The host waits there for the plan alone, never for a GEMM or a copy,
// and only where the slice could launch more than one wave: one wave copies whatever the plan counted.  Without the
// count, the waves the layer's experts off the device could fill, those past the plan's count copying and computing
// nothing.  Returns whether the host waited for the count; a stream being captured cannot be waited for, so a captured
// slice that would read it is refused.
inline bool run_paged_pass_gather(const PassGatherLayer& pl, const PassGatherSlice& r) {
  using namespace pass_gather_detail;
  const PagedGatherLayer& l = pl.layer;
  const int H = l.hidden, I = l.inter, E = l.n_experts, K = l.top_k, R = r.rows, M = R * K;
  const int S = pass_gather_slots(pl, M, r.ring_bytes);
  const int most = std::min({pl.cold_experts, E, M});  // the copies a slice makes, at most
  const cudaStream_t st = r.L.st;
  StageLane& lane = *r.lane;
  const bool read_count = r.count_host && r.counted && (most + S - 1) / S > 1;
  if (read_count) {
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    check(cudaStreamIsCapturing(st, &capture), "capture status");
    if (capture != cudaStreamCaptureStatusNone)
      throw std::logic_error("paged pass gather: a captured slice that waits for its count of copies");
  }
  uint8_t* at = r.ring;
  int* count = reinterpret_cast<int*>(at);
  at += checkpoint_align(sizeof(int));
  int* order = reinterpret_cast<int*>(at);
  at += checkpoint_align(size_mul(sizeof(int), size_t(E)));
  int* gids = reinterpret_cast<int*>(at);
  at += checkpoint_align(size_mul(sizeof(int), size_t(M)));
  const size_t half_bytes = (r.ring_bytes - pass_gather_header_bytes(E, M)) / 2;
  uint8_t* half[2] = {at, at + half_bytes};
  pass_gather_plan(r.ids, M, l.resident, E, most, gids, order, count, st);
  lane.fork(st);
  if (read_count) {
    check(cudaMemcpyAsync(r.count_host, count, sizeof(int), cudaMemcpyDeviceToHost, st), "count");
    check(cudaEventRecord(r.counted, st), "counted");
  }

  // A projection's copies in half h: the matrix of S experts its bank reads, and the planes the copy writes.
  auto copies = [&](const ExpertMat& tmpl, const PagedProjectionPlanes& p, int h, GroupedGatherPlanes* out) {
    GroupedGatherPlanes& planes = *out;
    planes = {};
    planes.group_experts = l.group_experts;
    const size_t scale_at = checkpoint_align(size_mul(p.data_stride, size_t(S)));
    const size_t gains_at = scale_at + checkpoint_align(size_mul(p.scales_stride, size_t(S)));
    auto add_plane = [&](auto& ptr, size_t g_off, size_t stride, size_t dst_off) {
      if (!ptr || !stride) return;
      const int blocks = int(std::min<size_t>(128, (stride + 2047) / 2048));
      planes.plane[planes.count++] = {l.group_bases, g_off, half[h] + dst_off, stride, blocks};
      planes.blocks += blocks;
      ptr = reinterpret_cast<std::remove_reference_t<decltype(ptr)>>(half[h] + dst_off);
    };
    ExpertMat c = tmpl;
    c.n_experts = S;
    if (c.blk.data) c.blk.rows = S * c.N;
    add_plane(c.blk.data, p.data_off, p.data_stride, 0);
    add_plane(c.blk.scales, p.scales_off, p.scales_stride, scale_at);
    if (l.has_rs) add_plane(c.rs, p.rs_off, sizeof(float), gains_at);
    return c;
  };
  GroupedGatherPlanes gu_planes[2], dn_planes[2];
  const ExpertMat gu_copies[2] = {copies(l.gate, l.gate_planes, 0, &gu_planes[0]),
                                  copies(l.gate, l.gate_planes, 1, &gu_planes[1])};
  const ExpertMat dn_copies[2] = {copies(l.down, l.down_planes, 0, &dn_planes[0]),
                                  copies(l.down, l.down_planes, 1, &dn_planes[1])};

  const ExpertGroupTable gt_gu = paged_gather_detail::table(l, l.gate, l.gate_planes),
                         gt_dn = paged_gather_detail::table(l, l.down, l.down_planes);
  const bool activated = r.fuse_act || r.act8;
  float* gu_out = activated ? r.act : r.gu;
  const int gu_ld = activated ? I : r.ld_gu;
  MoeStaged x_staged = MoeStaged::none, act_staged = MoeStaged::none;
  moe_bank_gate_up(r.x, H, l.gate, gids, R, K, I, H, l.act, activated, gu_out, gu_ld, r.sc, r.L,
                   /*q8_ready=*/false, nullptr, BankRange{0, E, &x_staged}, r.act8, nullptr, &gt_gu);
  int waves = (most + S - 1) / S;
  if (read_count) {
    check(cudaEventSynchronize(r.counted), "count wait");
    waves = (std::clamp(*r.count_host, 0, most) + S - 1) / S;
  }

  // Item c: the gate|up planes of wave c, then (c >= waves) the down planes of wave c - waves, into half c % 2.
  std::vector<StageLane::Item> items(size_t(2 * waves));
  for (size_t c = 0; c < items.size(); ++c) items[c] = {c & 1, calendar::staging_use(int(c & 1))};
  const StageLane::Copy copy = [&](size_t item) {
    const int c = int(item), h = c & 1;
    const bool down = c >= waves;
    if (r.probe && r.probe->before_copy) r.probe->before_copy(lane.stream(), half[h], half_bytes, r.probe->ctx);
    pass_gather_copy(down ? dn_planes[h] : gu_planes[h], order, count, (down ? c - waves : c) * S, S, lane.stream());
  };
  lane.walk(st, items, /*read_order=*/true, copy);
  // A wave's GEMM on the half its copies are in (item next() takes half next() % 2), the half given back after it.
  auto wave = [&](auto&& gemm) {
    lane.wait(st);
    if (r.probe && r.probe->before_gemm) r.probe->before_gemm(st, r.probe->ctx);
    gemm(int(lane.next()) & 1);
    lane.give_back(st, copy);
  };
  for (int w = 0; w < waves; ++w)
    wave([&](int h) {
      moe_bank_gate_up(r.x, H, gu_copies[h], gids, R, K, I, H, l.act, activated, gu_out, gu_ld, r.sc, r.L,
                       /*q8_ready=*/false, nullptr, BankRange{E + w * S, S, &x_staged}, r.act8);
    });
  if (!activated) moe_act_rows(r.gu, r.ld_gu, I, l.act, r.ids, r.act, I, M, st, r.exact_situ);
  moe_bank_down(r.act, I, l.down, gids, r.weights, R, K, H, I, r.out, H, false, r.sc, r.L, nullptr, 0,
                {BankRange{0, E, &act_staged}, true}, nullptr, /*q8_ready=*/false, &gt_dn, r.act8);
  for (int w = 0; w < waves; ++w)
    wave([&](int h) {
      moe_bank_down(r.act, I, dn_copies[h], gids, r.weights, R, K, H, I, r.out, H, false, r.sc, r.L, nullptr, 0,
                    {BankRange{E + w * S, S, &act_staged}, true}, nullptr, /*q8_ready=*/false, nullptr, r.act8);
    });
  check(lane.end(st), "join");
  if (!r.defer_reduce) moe_sum_slots(r.sc->down_buf, r.weights, R, K, H, r.out, r.accumulate, st, /*fast=*/true);
  return read_count;
}

}  // namespace flyx::cuda
