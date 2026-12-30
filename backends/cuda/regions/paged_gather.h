// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Gathered copies of a paged MoE layer's experts: a round's cold experts copied out of their groups' pinned host planes
// into the gather scratch beside the resident experts' GEMMs, for a layer whose gate|up is one matrix and for one whose
// gate and up are stored apart (Qwen4Exp's).  The layer (moe_layer), the load-time probe (gather_probe.cpp) and the
// tests run the functions here, so what is timed, priced, enabled, sized and executed is one thing:
//   paged_gather_refusal  the rounds that gather (null) and why the others do not;
//   run_paged_direct      the direct round they are compared with: moe_layer's as written (each projection's table-read
//                         GEMM reading the cold groups' host pages in place);
//   run_paged_gather      the gathered round, bit for bit the direct one.
// Bits: every pair is one dp4a sum of the same kernel configuration (moe_dp4a_cfg by the round's rows) over the same
// staged inputs, whether its expert is read through the group table (bank {0, E}) or from its copy (bank {E, M}); the
// down pairs are reduced once in moe_sum_slots, k_moe_weighted_sum's order, as the direct round's launch_weighted_sum.
// Only existing kernels run; nothing here launches a kernel of its own.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/runtime/checked_size.h"

namespace flyx::cuda {

// A MoE layer as its paged groups hold it (paged::paged_gather_layer).  gate, up, down: the whole-layer matrices (every
// expert, bind_paged_layer_mats: shape, dtype and which planes exist; the GEMMs read the groups through the tables);
// where gate and up are one matrix (a gateless layer's: its up), gate is it and up is empty.
struct PagedGatherLayer {
  ExpertMat gate, up, down;
  PagedProjectionPlanes gate_planes, up_planes, down_planes;
  const uint8_t* const* group_bases = nullptr;  // device [groups]: each group's current base (VRAM or host)
  const uint8_t* const* group_hosts = nullptr;  // device [groups]: each group's pinned host base (copy source)
  const uint8_t* resident = nullptr;            // device [E]: 1 where the expert's group is in VRAM
  int group_experts = 0;
  bool has_rs = false;
  int hidden = 0, inter = 0, n_experts = 0, top_k = 0;  // hidden: the experts' (MoeBlock::expert_in)
  MoeAct act{};
  bool down_bias = false, lora = false;
  bool separate() const { return up.n_experts > 0; }
};

// A round's buffers.  x [rows, H] (the normed rows), ids [rows, K] (the router's experts), weights [rows, K];
// gu [rows K, 2I] (gateless experts' [rows K, I]) and act [rows K, I] as moe_layer's moe_gu and moe_act; out
// [rows, H] (accumulate: moe_sum_adds).
// gather_ids, gather_slot [rows K] and gathered (at least paged_layer_gather_bytes of the round's copy slots): the
// gather's; unused by the direct round.  side, copied: the side stream the copies run on and the event the gate's and
// up's copies signal (side.join the down's).
struct PagedGatherRound {
  const float* x = nullptr;
  const int* ids = nullptr;
  const float* weights = nullptr;
  int rows = 0;
  float* gu = nullptr;
  float* act = nullptr;
  float* out = nullptr;
  bool accumulate = false;
  const MoeScratch* sc = nullptr;
  Launch L{};
  bool exact_situ = false;
  bool q8_ready = false;
  bool defer_reduce = false;
  int max_copies = 0;
  int* gather_ids = nullptr;
  int* gather_slot = nullptr;
  uint8_t* gathered = nullptr;
  size_t gathered_bytes = 0;
  SideStream side{};
  cudaEvent_t copied = nullptr;
};

namespace paged_gather_detail {
inline void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string("paged gather: ") + what + ": " +
                                                 cudaGetErrorString(e));
}
inline ExpertGroupTable table(const PagedGatherLayer& l, const ExpertMat& w, const PagedProjectionPlanes& p) {
  return expert_group_table(l.group_bases, l.group_experts, l.has_rs, w, p);
}
// moe_layer's sep_table: a separately stored projection whose rounds read their groups through the table on the
// packed 8-bit block kernels (and NVFP4 planes under moe_nvfp4_rounds=q8; bind_weights keeps such a layer's captured
// rounds across base swaps).
inline bool table_type(const ExpertMat& w, bool nvfp4_q8 = false) {
  if (nvfp4_q8 && !w.packed() && w.q && w.s) return true;
  return w.packed() && w.blk.q8 && !w.blk.mxfp8 && !w.blk.mxfp8_q8 && !w.blk.bf16 &&
         w.blk.dtype != FLYX_DT_GGML_MXFP4;
}
struct NoopDownWait {
  void operator()() const {}
};
}  // namespace paged_gather_detail

// Bytes for one projection's gathered cold copies of `pairs` slots (data, scales, optional gains).
inline size_t paged_projection_bytes(const PagedProjectionPlanes& p, bool has_rs, int pairs) {
  return checkpoint_align(size_mul(p.data_stride, size_t(pairs))) +
         checkpoint_align(size_mul(p.scales_stride, size_t(pairs))) +
         (has_rs ? size_mul(sizeof(float), size_t(pairs)) : 0);
}

// Whether gate and up share a single fused dp4a / q8out launch for `rows` rows.
inline bool paged_separate_can_fuse_gu(const PagedGatherLayer& l, int rows) {
  const bool same_q8_fmt = l.gate.packed() == l.up.packed() &&
                           (l.gate.packed() ? l.gate.blk.dtype == l.up.blk.dtype : (l.gate.q && l.up.q));
  return same_q8_fmt && l.gate.N == l.inter && l.up.N == l.inter && rows <= FLYX_MAX_ROWS && moe_act_base(l.act);
}

// How a round of l runs gate|up: `up` the up of a gate and up run in one launch (null: one matrix, or two launches);
// its output the activations in 8 bits (q8_out: moe_q8_out_in of r.act), else rows of `ld` at `out`, activated
// (fuse_act) or for moe_act_rows.
struct GateUp {
  const ExpertMat* up = nullptr;
  bool q8_out = false, fuse_act = false;
  float* out = nullptr;
  int ld = 0;
};
inline GateUp gate_up_of(const PagedGatherLayer& l, const PagedGatherRound& r, bool fuse) {
  const int I = l.inter;
  const bool gateless = l.act.kind == FLYX_MOE_RELU2;
  GateUp gu;
  if (l.separate()) {
    fuse = fuse && paged_separate_can_fuse_gu(l, r.rows);
    if (fuse) gu.up = &l.up;
  }
  gu.q8_out = fuse && r.act && (moe_act_base(l.act) || gateless) &&
              moe_dp4a_q8out_takes(l.gate, r.rows, l.top_k, I, l.hidden, r.sc, r.L, gu.up, l.act.kind);
  gu.fuse_act = gu.q8_out || (fuse && !gateless);
  gu.out = gu.fuse_act ? r.act : r.gu;
  gu.ld = gu.fuse_act || gateless ? I : 2 * I;
  return gu;
}

// The bytes a round of `pairs` routed pairs gathers into the scratch: when fuse=true, gate and up copies coexist in
// the scratch for one fused launch (or down alone, whichever is larger); when fuse=false, the largest single
// projection taken in turn.
inline size_t paged_layer_gather_bytes(const PagedGatherLayer& l, int pairs, bool fuse = false) {
  const size_t g = paged_projection_bytes(l.gate_planes, l.has_rs, pairs);
  const size_t u = paged_projection_bytes(l.up_planes, l.has_rs, pairs);
  const size_t d = paged_projection_bytes(l.down_planes, l.has_rs, pairs);
  if (fuse) return std::max(checkpoint_align(g) + u, d);
  return std::max({g, u, d});
}

// The layer's own refusals, whatever the round (the load-time flags read these; a round adds its rows and scratch).
// The types and widths of one gate|up matrix are the round's to check (its grouped dp4a kernels); those of a gate and
// up stored apart are checked here, NVFP4 ones admitted only when opt selects moe_nvfp4_rounds=q8 (not default mma or
// opt == nullptr).
inline const char* paged_gather_shape_refusal(const PagedGatherLayer& l, const KernelOptions* opt = nullptr) {
  using namespace paged_gather_detail;
  if (!l.group_bases || !l.group_hosts || !l.resident || l.group_experts <= 0) return "no group tables";
  if (l.act.bias || l.down_bias) return "expert biases";
  if (l.lora) return "expert adapters";
  if (!l.separate()) return nullptr;
  const bool nvfp4_q8 = opt && opt->moe_nvfp4_rounds == kNvfp4RoundsQ8;
  if (!table_type(l.gate, nvfp4_q8) || !table_type(l.up, nvfp4_q8))
    return "a gate or up type whose rounds read no group table (NVFP4 without q8 rounds, MXFP4, MXFP8 or bf16)";
  if (!table_type(l.down, nvfp4_q8))
    return "a down type without the grouped dp4a kernels";
  if (l.gate.N != l.inter || l.up.N != l.inter || l.down.N != l.hidden) return "projection widths";
  if (l.gate.n_experts != l.n_experts || l.up.n_experts != l.n_experts || l.down.n_experts != l.n_experts)
    return "projection expert counts";
  if (!l.gate_planes.data_stride || !l.up_planes.data_stride || !l.down_planes.data_stride) return "unsized planes";
  if ((!l.gate.packed() && !l.gate_planes.scales_stride) || (!l.up.packed() && !l.up_planes.scales_stride) ||
      (!l.down.packed() && !l.down_planes.scales_stride))
    return "unsized NVFP4 scale planes";
  if (l.has_rs != (l.gate.rs != nullptr) || l.has_rs != (l.up.rs != nullptr) || l.has_rs != (l.down.rs != nullptr))
    return "per-expert gains on some projections alone";
  return nullptr;
}

// Whether a round of `rows` rows gathers (null) or why not.  The same conditions as the direct round's kernels
// (moe_layer: GroupedMoe::dp4a for gate|up and down, sep_table for a gate and up stored apart), and the banks'
// (check_bank): a shape this refuses keeps the direct round, and is neither probed nor priced.
inline const char* paged_gather_refusal(const PagedGatherLayer& l, int rows, const MoeScratch* sc, const Launch& L) {
  if (const char* why = paged_gather_shape_refusal(l, L.opt)) return why;
  const int H = l.hidden, I = l.inter, E = l.n_experts, K = l.top_k;
  if (rows < 1 || K < 1) return "no rows";
  if (rows > std::numeric_limits<int>::max() / K) return "more routed pairs than experts";
  const int M = rows * K;
  if (M > E) return "more routed pairs than experts";
  if (M > kGatherPlanPairs) return "more routed pairs than gather_plan takes";
  if (!l.separate())
    return moe_grouped_dp4a_takes(l.gate, rows, K, H, sc, L) && moe_grouped_dp4a_takes(l.down, rows, K, I, sc, L)
               ? nullptr
               : "not grouped dp4a";
  if (!sc || !sc->tasks || !sc->pairs || !sc->n_tasks || !sc->q8_a || !sc->down_buf) return "MoE scratch";
  if (rows > std::max(sc->chunk_rows, sc->group_rows) || K > sc->max_top_k || E > sc->max_experts)
    return "MoE scratch rows, top_k or experts";
  if (H <= 0 || I <= 0) return "projection widths";
  // The staged inputs a gathered round writes whole, before any launch: gate and up the round's rows of H (their
  // q8_ready copied banks require moe_round_q8's whole rows), and the grouped down every pair's activations, M rows
  // of I, staged by moe_bank_down_grouped with no capacity check of its own - the q8_ready check in the copied down
  // bank that follows it comes too late. moe_grouped_dp4a_takes checks only rows by each projection's own width, so a
  // scratch holding one projection's rows still refuses here. Division, not multiplication: rows*K*I of int dimensions
  // need not fit, and a refusal must not overflow to learn that.
  const size_t capacity = sc->q8_capacity();
  if (size_t(rows) > capacity / size_t(H)) return "8-bit staging capacity";
  if (size_t(rows) > capacity / size_t(I) / size_t(K)) return "8-bit staging capacity for the down activations";
  if (!moe_separate_table_takes(l.gate, rows, K, H, sc, L) || !moe_separate_table_takes(l.up, rows, K, H, sc, L))
    return "gate or up without the table-read block kernels";
  if (!moe_grouped_dp4a_takes(l.gate, rows, K, H, sc, L) || !moe_grouped_dp4a_takes(l.up, rows, K, H, sc, L))
    return "gate or up without a staged 8-bit round";
  if (!moe_grouped_dp4a_takes(l.down, rows, K, I, sc, L)) return "down without a staged 8-bit round";
  return nullptr;
}

// The direct round the gathered one is compared with, as moe_layer runs it on the shapes paged_gather_refusal admits.
// fuse: with the layer's kernel fusion (gate and up stored apart then run in one launch where
// paged_separate_can_fuse_gu, else each writes its half of r.gu).
inline void run_paged_direct(const PagedGatherLayer& l, const PagedGatherRound& r, bool fuse = false) {
  using namespace paged_gather_detail;
  const int H = l.hidden, I = l.inter, K = l.top_k, R = r.rows;
  const GateUp gu = gate_up_of(l, r, fuse);
  const ExpertGroupTable gt_gate = table(l, l.gate, l.gate_planes), gt_up = table(l, l.up, l.up_planes),
                         gt_dn = table(l, l.down, l.down_planes);
  int grouped = 0;
  MoeScratch down_q8;
  const MoeScratch* down_sc = r.sc;
  if (gu.q8_out) {
    const MoeQ8Out act = moe_q8_out_in(r.act, R * K, I, moe_q8_mins(l.down));
    grouped = moe_bank_gate_up_q8out(r.x, H, l.gate, r.ids, R, K, I, H, l.act, act, r.sc, r.L, /*q8_ready=*/false,
                                     BankRange{}, gu.up, &gt_gate, gu.up ? &gt_up : nullptr);
    down_q8 = moe_down_scratch(*r.sc, act, R * K, I);
    down_sc = &down_q8;
  } else if (!l.separate()) {
    grouped = moe_bank_gate_up_grouped(r.x, H, l.gate, gt_gate, r.ids, R, K, I, H, l.act, gu.fuse_act, gu.out, gu.ld,
                                       r.sc, r.L);
  } else if (gu.up) {
    grouped = moe_bank_gate_up(r.x, H, l.gate, r.ids, R, K, I, H, l.act, true, r.act, I, r.sc, r.L,
                               /*q8_ready=*/false, nullptr, BankRange{}, nullptr, &l.up, &gt_gate, &gt_up);
  } else {
    MoeStaged x_staged = MoeStaged::none;
    grouped = moe_bank_gate_up(r.x, H, l.gate, r.ids, R, K, I, H, l.act, false, r.gu, 2 * I, r.sc, r.L,
                               /*q8_ready=*/false, nullptr, BankRange{-1, 0, &x_staged}, nullptr, nullptr, &gt_gate);
    grouped = moe_bank_gate_up(r.x, H, l.up, r.ids, R, K, I, H, l.act, false, r.gu + I, 2 * I, r.sc, r.L,
                               /*q8_ready=*/false, nullptr, BankRange{-1, 0, &x_staged}, nullptr, nullptr, &gt_up,
                               nullptr, grouped);
  }
  if (!gu.fuse_act) moe_act_rows(r.gu, gu.ld, I, l.act, r.ids, r.act, I, R * K, r.L.st, r.exact_situ);
  moe_bank_down_grouped(r.act, I, l.down, gt_dn, r.ids, r.weights, R, K, H, I, r.out, H, r.accumulate, down_sc, r.L,
                        nullptr, grouped, {BankRange{}, false}, /*q8_ready=*/gu.q8_out);
}

// The gathered round.  The caller has checked paged_gather_refusal (null) and that the scratch holds
// paged_layer_gather_bytes of the round's copy slots; both are checked again here, as refusals, not as a silent
// fallback.  With fuse=true, and for gate and up stored apart a scratch holding both their copies, gate|up runs fused:
// its activations straight in 8 bits where the kernel writes them so (GateUp::q8_out), the resident experts' down GEMM
// then beside the copies too, on the tasks the gate|up GEMM grouped.  on_down_wait runs on r.L.st while the cold down
// copies transfer (the shared expert).
template <class OnDownWait = paged_gather_detail::NoopDownWait>
inline void run_paged_gather(const PagedGatherLayer& l, const PagedGatherRound& r, OnDownWait on_down_wait = {},
                             bool fuse = false) {
  using namespace paged_gather_detail;
  if (const char* why = paged_gather_refusal(l, r.rows, r.sc, r.L))
    throw std::logic_error(std::string("paged gather: a round it refuses (") + why + ")");
  const int H = l.hidden, I = l.inter, E = l.n_experts, K = l.top_k, R = r.rows, M = R * K;
  if (r.max_copies < 0) throw std::logic_error("paged gather: negative max_copies");
  const int copy_slots = r.max_copies > 0 ? std::min(M, r.max_copies) : M;
  if (!r.gather_ids || !r.gather_slot || !r.gathered || !r.side.st || !r.side.fork || !r.side.join || !r.copied ||
      copy_slots < 1 || r.gathered_bytes < paged_layer_gather_bytes(l, copy_slots, false))
    throw std::logic_error("paged gather: gather scratch, side stream or events missing or too small");
  const cudaStream_t st = r.L.st;
  gather_plan(r.ids, M, l.resident, E, copy_slots, r.gather_ids, r.gather_slot, st);
  // Appends one projection's cold-expert copy planes into `out` at `base_off` inside r.gathered and returns the
  // ExpertMat of `copy_slots` experts reading from those planes.
  auto append_copies = [&](const ExpertMat& tmpl, const PagedProjectionPlanes& p, size_t base_off,
                           GroupedGatherPlanes* out) {
    GroupedGatherPlanes& pl = *out;
    pl.group_experts = l.group_experts;
    const size_t scale_at = base_off + checkpoint_align(size_mul(p.data_stride, size_t(copy_slots)));
    const size_t gains_at = scale_at + checkpoint_align(size_mul(p.scales_stride, size_t(copy_slots)));
    auto add_plane = [&](auto& ptr, size_t g_off, size_t stride, size_t dst_off) {
      if (!ptr || !stride) return;
      const int blocks = int(std::min<size_t>(128, (stride + 2047) / 2048));
      pl.plane[pl.count++] = {l.group_hosts, g_off, r.gathered + dst_off, stride, blocks};
      pl.blocks += blocks;
      ptr = reinterpret_cast<std::remove_reference_t<decltype(ptr)>>(r.gathered + dst_off);
    };
    ExpertMat c = tmpl;
    c.n_experts = copy_slots;
    if (c.blk.data) c.blk.rows = copy_slots * c.N;
    add_plane(c.q, p.data_off, p.data_stride, base_off);
    add_plane(c.blk.data, p.data_off, p.data_stride, base_off);
    add_plane(c.s, p.scales_off, p.scales_stride, scale_at);
    add_plane(c.blk.scales, p.scales_off, p.scales_stride, scale_at);
    if (l.has_rs) add_plane(c.rs, p.rs_off, sizeof(float), gains_at);
    return c;
  };
  // Each copy forks after the GEMM that last read the scratch (stream order on st), so projections share it cleanly.
  auto copy_beside = [&](const GroupedGatherPlanes& planes, cudaEvent_t done) {
    check(cudaEventRecord(r.side.fork, st), "fork");
    check(cudaStreamWaitEvent(r.side.st, r.side.fork, 0), "fork wait");
    gather_copy_grouped(planes, r.ids, r.gather_slot, M, r.side.st);
    check(cudaEventRecord(done, r.side.st), "copied");
  };
  const ExpertGroupTable gt_gate = table(l, l.gate, l.gate_planes), gt_up = table(l, l.up, l.up_planes),
                         gt_dn = table(l, l.down, l.down_planes);
  // Gate and up read the same normed rows: one record of what the stage buffer holds of them, restaged where up's form
  // (minima or not) differs from gate's.  Down its own (the activations).
  MoeStaged x_staged = r.q8_ready ? ((moe_q8_mins(l.gate) || moe_q8_mins(l.up)) ? MoeStaged::q8_mins : MoeStaged::q8)
                                  : MoeStaged::none;
  MoeStaged act_staged = MoeStaged::none;
  const BankRange in_place{0, E, &x_staged}, copied{E, copy_slots, &x_staged};
  // Down over the activations, the resident experts beside the cold ones' copies (`resident` once they are under way),
  // then the pairs' sum.
  auto down = [&](const MoeScratch* sc, int grouped_cold, MoeStaged* staged, auto&& resident) {
    GroupedGatherPlanes down_planes{};
    const ExpertMat down_copies = append_copies(l.down, l.down_planes, 0, &down_planes);
    copy_beside(down_planes, r.side.join);
    resident();
    on_down_wait();
    check(cudaStreamWaitEvent(st, r.side.join, 0), "join wait");
    moe_bank_down(r.act, I, down_copies, r.gather_ids, r.weights, R, K, H, I, r.out, H, false, sc, r.L, nullptr,
                  grouped_cold, {BankRange{E, copy_slots, staged}, true}, nullptr, /*q8_ready=*/true);
    if (!r.defer_reduce) moe_sum_slots(r.sc->down_buf, r.weights, R, K, H, r.out, r.accumulate, st);
  };
  auto resident_down = [&](const MoeScratch* sc, int grouped, MoeStaged* staged, bool q8_ready) {
    moe_bank_down_grouped(r.act, I, l.down, gt_dn, r.gather_ids, r.weights, R, K, H, I, r.out, H, false, sc, r.L,
                          nullptr, grouped, {BankRange{0, E, staged}, true}, q8_ready);
  };
  const GateUp gu =
      gate_up_of(l, r, fuse && (!l.separate() || r.gathered_bytes >= paged_layer_gather_bytes(l, copy_slots, true)));
  if (l.separate() && !gu.up) {
    auto half = [&](const ExpertMat& w, const PagedProjectionPlanes& p, const ExpertGroupTable& gt, int column) {
      GroupedGatherPlanes planes{};
      const ExpertMat w_copies = append_copies(w, p, 0, &planes);
      copy_beside(planes, r.copied);
      moe_bank_gate_up(r.x, H, w, r.gather_ids, R, K, I, H, l.act, false, r.gu + column, 2 * I, r.sc, r.L, r.q8_ready,
                       nullptr, in_place, nullptr, nullptr, &gt);
      check(cudaStreamWaitEvent(st, r.copied, 0), "copied wait");
      moe_bank_gate_up(r.x, H, w_copies, r.gather_ids, R, K, I, H, l.act, false, r.gu + column, 2 * I, r.sc, r.L,
                       /*q8_ready=*/true, nullptr, copied);
    };
    half(l.gate, l.gate_planes, gt_gate, 0);
    half(l.up, l.up_planes, gt_up, I);
  } else {
    GroupedGatherPlanes gu_planes{};
    const ExpertMat gate_copies = append_copies(l.gate, l.gate_planes, 0, &gu_planes);
    ExpertMat up_copies;
    if (gu.up)
      up_copies = append_copies(l.up, l.up_planes,
                                checkpoint_align(paged_projection_bytes(l.gate_planes, l.has_rs, copy_slots)),
                                &gu_planes);
    const ExpertGroupTable* up_table = gu.up ? &gt_up : nullptr;
    const ExpertMat* up_copy = gu.up ? &up_copies : nullptr;
    copy_beside(gu_planes, r.copied);
    if (gu.q8_out) {
      const MoeQ8Out act = moe_q8_out_in(r.act, M, I, moe_q8_mins(l.down));
      const MoeScratch down_q8 = moe_down_scratch(*r.sc, act, M, I);
      const int grouped = moe_bank_gate_up_q8out(r.x, H, l.gate, r.gather_ids, R, K, I, H, l.act, act, r.sc, r.L,
                                                 r.q8_ready, in_place, gu.up, &gt_gate, up_table);
      resident_down(&down_q8, grouped, nullptr, /*q8_ready=*/true);
      check(cudaStreamWaitEvent(st, r.copied, 0), "copied wait");
      const int grouped_cold = moe_bank_gate_up_q8out(r.x, H, gate_copies, r.gather_ids, R, K, I, H, l.act, act, r.sc,
                                                      r.L, /*q8_ready=*/true, copied, up_copy);
      down(&down_q8, grouped_cold, nullptr, [] {});
      return;
    }
    if (l.separate())
      moe_bank_gate_up(r.x, H, l.gate, r.gather_ids, R, K, I, H, l.act, gu.fuse_act, gu.out, gu.ld, r.sc, r.L,
                       r.q8_ready, nullptr, in_place, nullptr, gu.up, &gt_gate, up_table);
    else
      moe_bank_gate_up_grouped(r.x, H, l.gate, gt_gate, r.gather_ids, R, K, I, H, l.act, gu.fuse_act, gu.out, gu.ld,
                               r.sc, r.L, r.q8_ready, nullptr, in_place);
    check(cudaStreamWaitEvent(st, r.copied, 0), "copied wait");
    moe_bank_gate_up(r.x, H, gate_copies, r.gather_ids, R, K, I, H, l.act, gu.fuse_act, gu.out, gu.ld, r.sc, r.L,
                     /*q8_ready=*/true, nullptr, copied, nullptr, up_copy);
  }
  down(r.sc, 0, &act_staged, [&] {
    if (!gu.fuse_act) moe_act_rows(r.gu, gu.ld, I, l.act, r.gather_ids, r.act, I, M, st, r.exact_situ);
    resident_down(r.sc, 0, &act_staged, false);
  });
}

}  // namespace flyx::cuda
