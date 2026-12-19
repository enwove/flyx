// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Overflow dense weights: a layer's dense_weights (its attention, MLP and norms, one object) a layout leaves off the
// device, and the three ways their reads reach the GPU's work.  Pure functions of rows, bytes and the measured rates:
// they know no phase, model or backend.  A decode round (rows 1, or 1 + draft_k) and a prompt pass (hundreds of rows)
// are priced by the same formulas at their own rows, so the crossover between paths moves with the rows alone.
//
//   host_read  pinned host copy, every GEMM reads it in place over the link (zero-copy, no device bytes):
//                T_host_read(R) = max(bytes / host_read_bw, T_gpu(R)); host_read_bw the backend's measured GEMV
//                rate where it gave one
//   streamed   pinned or pageable host copy, copied into a device arena a step ahead of its use (the walk's
//              pull_before_first and pull_for_next; a decode round's through the backend's decode dense ring) by async
//              DMA that overlaps the previous step's kernels; a pageable copy is first staged into the pinned ring:
//                T_streamed(R) = max(bytes / h2d_bw, bytes / stage_bw (pageable), T_gpu(R)) + the arena's cost
//   cpu        pinned host copy; the CPU runs the object's MLP (its gate|up, activation and down) in place from host
//              memory, the GPU the rest, the [R, H] rows handed over each way.  The rest is read in place, or, in a
//              step plan that streams dense objects, copied through their arena beside the kernels where its slots
//              hold it (the backend's decode dense ring takes it along) and read from device memory:
//                T_cpu(R) = max(mlp_bytes / cpu_bw, flops(R) / cpu_flops) + handoff(R) + wake + T_host_read(rest)
//                T_cpu_streamed(R) = the same with T_gpu(rest) for T_host_read(rest), rest / h2d_bw on the H2D lane
//   where T_gpu(R) = max(bytes / hbm_bw, flops(R) / gpu_flops(R)) on the measured GEMM curve.
// No row count is a threshold anywhere: which path wins at which R follows from the measured rates alone (a slow link
// and a wide CPU can keep the CPU ahead at 8 rows; a fast link and a slow CPU keep the GPU ahead at 1).
//
// Gate 4 (speculation never changes output): an automatic choice runs a dense MLP on the CPU only where its CPU
// arithmetic is the GPU kernel's bit for bit (DenseCpuFit::bit_exact and HardwareSpeeds::cpu_cold_bit_exact_with_gpu),
// so a round of 1 row computed on the CPU and a verify round of 1 + k rows on the GPU give the same tokens.  A forced
// choice (the user's: WorkBatch::force_host_compute) takes any executable CPU path.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "core/plan/hardware_speeds.h"

namespace flyx::plan {

enum class DensePath : uint8_t { host_read = 0, streamed = 1, cpu = 2 };

const char* dense_path_name(DensePath p);

// What the CPU can run of one physical layer's dense weights (its MLP), as the backend's bound weights state it.
struct DenseCpuFit {
  int physical_layer = -1;
  uint64_t mlp_bytes = 0;            // of the layer's dense object, the bytes its MLP reads (gate, up and down)
  double mlp_flops_per_row = 0.0;    // its MLP's FLOPs for one row (2 * hidden * 3 * inter for a gated MLP)
  int hidden = 0;                    // the MLP's input and output width (the rows handed over each way)
  bool executable = false;           // the CPU has a dot for every one of its matrices
  bool bit_exact = false;            // its CPU arithmetic is the GPU kernel's bit for bit (Gate 4 evidence)
};

// One overflow dense-class object of a layout.
struct DenseOffloadObject {
  int id = -1;                       // manifest object id
  uint64_t bytes = 0;                // the whole object
  int visits = 1;                    // steps of one step plan (a round, a pass) that read it whole
  double flops_per_row = 0.0;        // the GEMM FLOPs one row of its matrices costs (MLP and the rest together)
  bool pageable = false;             // its host copy sits in pageable memory (host_read and cpu are then refused)
  DenseCpuFit cpu;                   // physical_layer < 0 or !executable: no CPU path
};

// The rates the formulas read, resolved once from HardwareSpeeds (their fallbacks are HardwareSpeeds' own).
struct DenseRates {
  double h2d_bytes_per_ms = 0.0;        // pinned -> device DMA
  double mapped_bytes_per_ms = 0.0;     // a kernel's in-place read of pinned host memory
  double stage_bytes_per_ms = 0.0;      // pageable -> pinned ring copy (CPU thread)
  double hbm_bytes_per_ms = 0.0;
  static DenseRates of(const HardwareSpeeds& speeds);
};

// What one object costs a step plan of `rows` rows, path by path, over all its visits.  Serial-lane terms are time the
// round's kernels wait for (host_read, cpu, and a streamed object's own GPU work); lane terms run beside the kernels
// (dense_round_ms).  A path the object cannot take prices +inf.
struct DensePathPrice {
  double gpu_ms = 0.0;        // T_gpu(R): its GEMMs reading it from device memory (resident or streamed)
  double host_read_ms = 0.0;  // T_host_read(R), serial
  double cpu_ms = 0.0;        // T_cpu(R), serial: the MLP on the CPU and the rest read in place
  double cpu_streamed_ms = 0.0;  // T_cpu_streamed(R), serial: the MLP on the CPU and the rest from device memory
  double dma_ms = 0.0;        // streamed: bytes / h2d_bw, the H2D lane
  double stage_ms = 0.0;      // streamed from pageable memory: bytes / stage_bw, the CPU staging lane
  double streamed_ms() const { return std::max({dma_ms, stage_ms, gpu_ms}); }  // T_streamed(R), the arena aside
};
DensePathPrice price_dense_paths(const DenseOffloadObject& o, int rows, const HardwareSpeeds& speeds,
                                 const DenseRates& rates);

// Whether a CPU path may be chosen for `o`: forced (the user's opt-in: executable is enough) or automatic (bit exact,
// with the global Gate 4 evidence).
bool dense_cpu_allowed(const DenseOffloadObject& o, const HardwareSpeeds& speeds, bool allow_auto, bool force);

// A step plan's round as lanes: the serial lane (every step's GPU time, in-place reads and CPU branches) against the
// copy lanes (H2D, CPU staging) the streamed pieces put beside each step.  `serial_ms[s]` is step s's serial time,
// `dma_ms[s]` the H2D issued during step s for a later step, `stage_ms[s]` the staging copied during step s; the first
// step's pulls (`first_dma_ms`) stall it.  A step plan with no streamed piece (every dma and stage 0) prices exactly
// the sum of serial_ms, in its order.
struct DenseRoundLanes {
  std::vector<double> serial_ms;
  std::vector<double> dma_ms;
  std::vector<double> stage_ms;
  double first_dma_ms = 0.0;
};
double dense_round_ms(const DenseRoundLanes& lanes);
// The part of dense_round_ms past the serial lane's sum: what the copy lanes leave exposed.
double dense_round_exposed_ms(const DenseRoundLanes& lanes);

// The choice for a layout's overflow dense objects at `rows` rows.
struct DenseChoiceRequest {
  std::vector<DenseOffloadObject> objects;
  int rows = 1;
  // Concurrent decode sessions the scheduler may batch over a single host_read sweep.  When > 1 and every overflow
  // object fits in pinned host memory, eager streamed decode disables batching (paying S rounds and S weight copies
  // per batch) while batched host_read shares one PCIe weight read across S * R rows.
  int decode_sessions = 1;
  // The step plan's serial time without the objects' link costs (its GPU work, other in-place reads): what the copy
  // lanes of streamed objects can hide under.
  double base_serial_ms = 0.0;
  bool streaming_allowed = false;  // the backend runs such step plans with streamed weights
  bool arena_held = false;         // a streaming arena is already held (another object is streamed): no cost to add one
  // What holding the streaming arena costs a round (the residents it displaces, at their densities): charged once
  // when the choice streams anything and arena_held is false.
  double arena_cost_ms = 0.0;
  bool allow_auto_cpu = false;     // WorkBatch::allow_host_compute
  bool force_cpu = false;          // WorkBatch::force_host_compute
  bool force_streamed = false;     // every object not forced onto the CPU streamed (RuntimeStateSnapshot::decode_stream_all)
};

struct DenseChoice {
  std::vector<DensePath> path;     // per DenseChoiceRequest::objects entry
  double round_ms = 0.0;           // the priced step plan: base_serial_ms, the objects' serial costs, exposed lanes
  double host_read_round_ms = 0.0; // the same step plan with every object read in place (+inf where one is pageable)
  bool any_streamed = false;
  bool any_cpu = false;
};

// Chooses each object's path to minimize the priced round: a pageable object is streamed (no kernel reads pageable
// memory in place); every other one takes the cheaper of T_host_read(R) and an allowed T_cpu(R) on the serial lane.
// Ordered by serial saving per lane millisecond, every prefix of them moved to the copy lanes (their serial cost
// becoming T_gpu(R)) is priced, the arena's cost paid once, and the cheapest round taken (the shortest prefix among
// equals; force_streamed: all of them).  In a round that streams, a CPU object whose rest is no larger than the
// largest streamed object costs T_cpu_streamed(R); its link time is the rest's either way.  base_serial_ms is the step
// plan's serial time without the objects' own terms.
// Deterministic: ties keep the object order.  Without streaming_allowed a pageable object leaves the choice infeasible
// (round_ms +inf).
DenseChoice choose_dense_paths(const DenseChoiceRequest& req, const HardwareSpeeds& speeds);

}  // namespace flyx::plan
