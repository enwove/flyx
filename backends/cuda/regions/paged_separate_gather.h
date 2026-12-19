// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Gathered copies of a paged MoE layer whose gate, up and down are stored apart (Qwen4Exp's experts): the round's cold
// experts copied out of their groups' pinned host planes into the gather scratch beside the resident experts' GEMMs,
// as the gate|up layers' grouped gather does (layers.cpp use_grouped_dp4a) and as the mapped separate layers' did
// (gathered_experts).  The layer, the load-time probe (bind_weights.cpp measure_paged_gather) and the tests run the
// same three functions here, so what is timed, priced, enabled, sized and executed is one thing:
//   paged_separate_gather_refusal  the shapes that gather (null) and why the others do not;
//   run_paged_separate_direct      the direct round they are compared with: moe_layer's sep_table round as written
//                                  (each projection's table-read GEMM reading the cold groups' host pages in place);
//   run_paged_separate_gather      the gathered round, bit for bit the direct one.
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
#include "backends/cuda/runtime/checked_size.h"

namespace flyx::cuda {

// One projection's planes inside each group's object (PagedGroupLayout's offsets and strides).
struct PagedProjectionPlanes {
  size_t data_off = 0, scales_off = 0, rs_off = 0;
  size_t data_stride = 0, scales_stride = 0;
};

// A separately stored layer as its paged groups hold it.  gate, up, down: the whole-layer matrices (every expert,
// bind_paged_layer_mats: shape, dtype and which planes exist; the GEMMs read the groups through the tables).
struct PagedSeparateLayer {
  ExpertMat gate, up, down;
  PagedProjectionPlanes gate_planes, up_planes, down_planes;
  const uint8_t* const* group_bases = nullptr;  // device [groups]: each group's current base (VRAM or host)
  const uint8_t* const* group_hosts = nullptr;  // device [groups]: each group's pinned host base (copy source)
  const uint8_t* resident = nullptr;            // device [E]: 1 where the expert's group is in VRAM
  int group_experts = 0;
  bool has_rs = false;
  int hidden = 0, inter = 0, n_experts = 0, top_k = 0;
  MoeAct act{};
  bool down_bias = false, lora = false;
};

// A round's buffers.  x [rows, H] (the normed rows), ids [rows, K] (the router's experts), weights [rows, K];
// gu [rows K, 2I] and act [rows K, I] as moe_layer's moe_gu and moe_act; out [rows, H] (accumulate: moe_sum_adds).
// gather_ids, gather_slot [rows K] and gathered (gather_bytes of rows K pairs): the gather's; unused by the direct
// round.  side, copied: the side stream the copies run on and the event the gate's and up's copies signal (side.join
// the down's).
struct PagedSeparateRound {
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
  int* gather_ids = nullptr;
  int* gather_slot = nullptr;
  uint8_t* gathered = nullptr;
  size_t gathered_bytes = 0;
  SideStream side{};
  cudaEvent_t copied = nullptr;
};

namespace paged_separate_detail {
inline void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string("paged separate gather: ") + what + ": " +
                                                 cudaGetErrorString(e));
}
inline ExpertGroupTable table(const PagedSeparateLayer& l, const PagedProjectionPlanes& p) {
  return ExpertGroupTable{l.group_bases, p.data_off, p.scales_off, p.rs_off, l.group_experts, int(l.has_rs)};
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
}  // namespace paged_separate_detail

// The bytes a round of `pairs` routed pairs gathers into the scratch: the largest of its three projections' copies,
// which take the scratch in turn (data, scales and gains at gather's offsets).
inline size_t paged_separate_gather_bytes(const PagedSeparateLayer& l, int pairs) {
  auto one = [&](const PagedProjectionPlanes& p) {
    return checkpoint_align(size_mul(p.data_stride, size_t(pairs))) +
           checkpoint_align(size_mul(p.scales_stride, size_t(pairs))) +
           (l.has_rs ? size_mul(sizeof(float), size_t(pairs)) : 0);
  };
  return std::max({one(l.gate_planes), one(l.up_planes), one(l.down_planes)});
}

// The layer's own refusals, whatever the round (the load-time flags read these; a round adds its rows and scratch).
// NVFP4 layers are admitted only when opt selects moe_nvfp4_rounds=q8 (not default mma/vec or opt == nullptr).
inline const char* paged_separate_gather_shape_refusal(const PagedSeparateLayer& l,
                                                       const KernelOptions* opt = nullptr) {
  using namespace paged_separate_detail;
  if (!l.group_bases || !l.group_hosts || !l.resident || l.group_experts <= 0) return "no group tables";
  if (l.act.bias || l.down_bias) return "expert biases";
  if (l.lora) return "expert adapters";
  const bool nvfp4_q8 = opt && !opt->moe_vec && nvfp4_rounds_of(*opt) == kNvfp4RoundsQ8;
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

// Whether a round of `rows` rows gathers (null) or why not.  The same conditions as the direct round's kernels (moe
// layer's sep_table for gate and up, dn_dp4a for down), and the banks' (check_bank): a shape this refuses keeps the
// direct round, and is neither probed nor priced.
inline const char* paged_separate_gather_refusal(const PagedSeparateLayer& l, int rows, const MoeScratch* sc,
                                                 const Launch& L) {
  if (const char* why = paged_separate_gather_shape_refusal(l, L.opt)) return why;
  const int H = l.hidden, I = l.inter, E = l.n_experts, K = l.top_k;
  if (rows < 1 || K < 1) return "no rows";
  if (rows > std::numeric_limits<int>::max() / K) return "more routed pairs than experts";
  const int M = rows * K;
  if (M > E) return "more routed pairs than experts";
  if (M > kGatherPlanPairs) return "more routed pairs than gather_plan takes";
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
  auto gate_up_table_takes = [&](const ExpertMat& w) {
    return (!w.packed() && w.q) ? moe_grouped_dp4a_takes(w, rows, K, H, sc, L)
                                : moe_grouped_blocks_takes(w, rows, K, H, sc, L);
  };
  if (!gate_up_table_takes(l.gate) || !gate_up_table_takes(l.up))
    return "gate or up without the table-read block kernels";
  if (!moe_grouped_dp4a_takes(l.gate, rows, K, H, sc, L) || !moe_grouped_dp4a_takes(l.up, rows, K, H, sc, L))
    return "gate or up without a staged 8-bit round";
  if (!moe_grouped_dp4a_takes(l.down, rows, K, I, sc, L)) return "down without a staged 8-bit round";
  return nullptr;
}

// The direct round: moe_layer's paged round of a separately stored layer on the shapes paged_separate_gather_refusal
// admits (sep_table for gate and up, dn_dp4a for down).  With fuse=true (matching moe_layer's fused decode round),
// same-dtype gate and up run in one fused dp4a/q8out launch via gt_up; fuse=false keeps unfused gate/up writes into r.gu.
inline void run_paged_separate_direct(const PagedSeparateLayer& l, const PagedSeparateRound& r, bool fuse = false) {
  using namespace paged_separate_detail;
  const int H = l.hidden, I = l.inter, K = l.top_k, R = r.rows;
  const ExpertGroupTable gt_gate = table(l, l.gate_planes), gt_up = table(l, l.up_planes),
                         gt_dn = table(l, l.down_planes);
  const bool same_q8_fmt = l.gate.packed() == l.up.packed() &&
                           (l.gate.packed() ? l.gate.blk.dtype == l.up.blk.dtype : (l.gate.q && l.up.q));
  int grouped = 0;
  MoeScratch dn_q8_sc;
  const MoeScratch* dn_sc = r.sc;
  bool down_q8_ready = false;
  if (fuse && same_q8_fmt && l.gate.N == I && l.up.N == I && R <= FLYX_MAX_ROWS && moe_act_base(l.act)) {
    if (r.act && moe_dp4a_q8out_takes(l.gate, R, K, I, H, r.sc, r.L, &l.up)) {
      const MoeQ8Out q8_out = moe_q8_out_in(r.act, R * K, I, moe_q8_mins(l.down));
      grouped = moe_bank_gate_up_q8out(r.x, H, l.gate, r.ids, R, K, I, H, l.act, q8_out, r.sc, r.L,
                                       /*q8_ready=*/false, BankRange{}, &l.up, &gt_gate, &gt_up);
      dn_q8_sc = *r.sc;
      dn_q8_sc.q8_a = q8_out.q8_a;
      dn_q8_sc.q8_d = q8_out.q8_d;
      dn_q8_sc.q8_s = q8_out.q8_s;
      dn_q8_sc.stage_elems = size_t(R) * size_t(K) * size_t(I);
      dn_q8_sc.prompt_q8_elems = 0;
      dn_sc = &dn_q8_sc;
      down_q8_ready = true;
    } else {
      grouped = moe_bank_gate_up(r.x, H, l.gate, r.ids, R, K, I, H, l.act, true, r.act, I, r.sc, r.L,
                                 /*q8_ready=*/false, nullptr, BankRange{}, nullptr, &l.up, &gt_gate, &gt_up);
    }
  } else {
    MoeStaged x_staged = MoeStaged::none;
    grouped = moe_bank_gate_up(r.x, H, l.gate, r.ids, R, K, I, H, l.act, false, r.gu, 2 * I, r.sc, r.L,
                               /*q8_ready=*/false, nullptr, BankRange{-1, 0, &x_staged}, nullptr, nullptr, &gt_gate);
    grouped = moe_bank_gate_up(r.x, H, l.up, r.ids, R, K, I, H, l.act, false, r.gu + I, 2 * I, r.sc, r.L,
                               /*q8_ready=*/false, nullptr, BankRange{-1, 0, &x_staged}, nullptr, nullptr, &gt_up,
                               nullptr, grouped);
    moe_act_rows(r.gu, 2 * I, I, l.act, r.ids, r.act, I, R * K, r.L.st, r.exact_situ);
  }
  moe_bank_down_grouped(r.act, I, l.down, gt_dn, r.ids, r.weights, R, K, H, I, r.out, H, r.accumulate, dn_sc, r.L,
                        nullptr, grouped, {BankRange{}, false}, down_q8_ready);
}

// The gathered round.  The caller has checked paged_separate_gather_refusal (null) and that the scratch holds
// paged_separate_gather_bytes of rows K pairs; both are checked again here, as refusals, not as a silent fallback.
// Optional on_down_wait runs on r.L.st after resident down and before waiting on cold down copies (e.g. shared expert).
template <class OnDownWait = paged_separate_detail::NoopDownWait>
inline void run_paged_separate_gather(const PagedSeparateLayer& l, const PagedSeparateRound& r,
                                      OnDownWait on_down_wait = {}) {
  using namespace paged_separate_detail;
  if (const char* why = paged_separate_gather_refusal(l, r.rows, r.sc, r.L))
    throw std::logic_error(std::string("paged separate gather: a round it refuses (") + why + ")");
  const int H = l.hidden, I = l.inter, E = l.n_experts, K = l.top_k, R = r.rows, M = R * K;
  if (!r.gather_ids || !r.gather_slot || !r.gathered || !r.side.st || !r.side.fork || !r.side.join || !r.copied ||
      r.gathered_bytes < paged_separate_gather_bytes(l, M))
    throw std::logic_error("paged separate gather: gather scratch, side stream or events missing or too small");
  const cudaStream_t st = r.L.st;
  gather_plan(r.ids, M, l.resident, E, M, r.gather_ids, r.gather_slot, st);
  // A projection's copies of the round's cold experts: its planes into the scratch at gather's offsets (data, then
  // scales, then gains), and the matrix of M experts over them the copies bank reads.
  auto copies = [&](const ExpertMat& tmpl, const PagedProjectionPlanes& p, GroupedGatherPlanes* out) {
    GroupedGatherPlanes& pl = *out;
    pl = {};
    pl.group_experts = l.group_experts;
    const size_t scale_at = checkpoint_align(size_mul(p.data_stride, size_t(M)));
    const size_t gains_at = scale_at + checkpoint_align(size_mul(p.scales_stride, size_t(M)));
    auto add_plane = [&](auto& ptr, size_t g_off, size_t stride, size_t dst_off) {
      if (!ptr || !stride) return;
      const int blocks = int(std::min<size_t>(128, (stride + 2047) / 2048));
      pl.plane[pl.count++] = {l.group_hosts, g_off, r.gathered + dst_off, stride, blocks};
      pl.blocks += blocks;
      ptr = reinterpret_cast<std::remove_reference_t<decltype(ptr)>>(r.gathered + dst_off);
    };
    ExpertMat c = tmpl;
    c.n_experts = M;
    if (c.blk.data) c.blk.rows = M * c.N;
    add_plane(c.q, p.data_off, p.data_stride, 0);
    add_plane(c.blk.data, p.data_off, p.data_stride, 0);
    add_plane(c.s, p.scales_off, p.scales_stride, scale_at);
    add_plane(c.blk.scales, p.scales_off, p.scales_stride, scale_at);
    if (l.has_rs) add_plane(c.rs, p.rs_off, sizeof(float), gains_at);
    return c;
  };
  // Each copy forks after the GEMM that last read the scratch (stream order on st), so the three take it in turn.
  auto copy_beside = [&](const GroupedGatherPlanes& planes, cudaEvent_t done) {
    check(cudaEventRecord(r.side.fork, st), "fork");
    check(cudaStreamWaitEvent(r.side.st, r.side.fork, 0), "fork wait");
    gather_copy_grouped(planes, r.ids, r.gather_slot, M, r.side.st);
    check(cudaEventRecord(done, r.side.st), "copied");
  };
  const ExpertGroupTable gt_gate = table(l, l.gate_planes), gt_up = table(l, l.up_planes),
                         gt_dn = table(l, l.down_planes);
  const BankRange in_place{0, E}, copied{E, M};
  // Gate and up read the same normed rows: one record of what the stage buffer holds of them (moe_stage_once),
  // restaged where up's form (minima or not) differs from gate's.  Down its own (the activations).
  MoeStaged x_staged = MoeStaged::none, act_staged = MoeStaged::none;
  auto half = [&](const ExpertMat& w, const PagedProjectionPlanes& p, const ExpertGroupTable& gt, int column) {
    GroupedGatherPlanes planes;
    const ExpertMat w_copies = copies(w, p, &planes);
    copy_beside(planes, r.copied);
    moe_bank_gate_up(r.x, H, w, r.gather_ids, R, K, I, H, l.act, false, r.gu + column, 2 * I, r.sc, r.L,
                     /*q8_ready=*/false, nullptr, BankRange{in_place.first, in_place.count, &x_staged}, nullptr,
                     nullptr, &gt);
    check(cudaStreamWaitEvent(st, r.copied, 0), "copied wait");
    moe_bank_gate_up(r.x, H, w_copies, r.gather_ids, R, K, I, H, l.act, false, r.gu + column, 2 * I, r.sc, r.L,
                     /*q8_ready=*/true, nullptr, BankRange{copied.first, copied.count, &x_staged});
  };
  half(l.gate, l.gate_planes, gt_gate, 0);
  half(l.up, l.up_planes, gt_up, I);
  GroupedGatherPlanes down_planes;
  const ExpertMat down_copies = copies(l.down, l.down_planes, &down_planes);
  copy_beside(down_planes, r.side.join);
  moe_act_rows(r.gu, 2 * I, I, l.act, r.gather_ids, r.act, I, M, st, r.exact_situ);
  moe_bank_down_grouped(r.act, I, l.down, gt_dn, r.gather_ids, r.weights, R, K, H, I, r.out, H, false, r.sc, r.L,
                        nullptr, 0, {BankRange{in_place.first, in_place.count, &act_staged}, true}, false);
  on_down_wait();
  check(cudaStreamWaitEvent(st, r.side.join, 0), "join wait");
  moe_bank_down(r.act, I, down_copies, r.gather_ids, r.weights, R, K, H, I, r.out, H, false, r.sc, r.L, nullptr, 0,
                {BankRange{copied.first, copied.count, &act_staged}, true}, nullptr, /*q8_ready=*/true);
  moe_sum_slots(r.sc->down_buf, r.weights, R, K, H, r.out, r.accumulate, st);
}

}  // namespace flyx::cuda
