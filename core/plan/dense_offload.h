// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Overflow dense weights: a layer's dense_weights (its attention, MLP and norms, one object) a decode layout leaves off
// the device, and the three ways their reads reach the GPU's work.  Pure functions of rows, bytes and the measured
// rates: they know no model or backend.  A round of 1 row and a verify round of 1 + draft_k rows are priced by the same
// formulas at their own rows, so the crossover between paths moves with the rows alone.
//
//   host_read  pinned host copy, every GEMM reads it in place over the link (zero-copy, no device bytes):
//                T_host_read(R) = max(bytes / host_read_bw, T_gpu(R)); host_read_bw the backend's measured GEMV
//                rate where it gave one
//   streamed   pinned or pageable host copy, copied into the backend's decode dense ring and read from device memory;
//              a pageable copy is staged through pinned memory on its way:
//                T_gpu(R), its copy max(bytes / h2d_bw, bytes / stage_bw (pageable))
//   cpu        pinned host copy; the CPU runs the object's MLP (its gate|up, activation and down) in place from host
//              memory, the GPU the rest (its attention and norms), the [R, H] rows handed over each way.  The ring
//              copies the rest as it copies a streamed object:
//                T_cpu(R) = max(mlp_bytes / cpu_bw, flops(R) / cpu_flops) + handoff(R) + wake + T_gpu(rest),
//                its copy rest / h2d_bw
//   where T_gpu(R) = max(bytes / hbm_bw, flops(R) / gpu_flops(R)) on the measured GEMM curve.
// The ring holds the room of one layer in two device slots (RingSlots): a layer's lead (its attention) is copied into
// the one, the rest (its MLP) into the other, each once what the slot held is read, and whatever runs until the layer
// starts hides the copies.  A round is priced as the ring runs it (dense_ring_round): a copy only shows where it
// outlasts what runs beside it, and the ring's slots take device room from the residents.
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
#include <unordered_map>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/resource_walk.h"

namespace flyx::plan {

enum class DensePath : uint8_t { host_read = 0, streamed = 1, cpu = 2 };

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
  uint64_t lead_bytes = 0;           // its first part (ResourceObject::lead_bytes)
  int visits = 1;                    // steps of one round that read it whole
  double flops_per_row = 0.0;        // the GEMM FLOPs one row of its matrices costs (MLP and the rest together)
  bool pageable = false;             // its host copy sits in pageable memory (host_read and cpu are then refused)
  DenseCpuFit cpu;                   // physical_layer < 0 or !executable: no CPU path
  // The round's other serial work (resident weights' steps, what the objects' own steps run besides their weights)
  // between the object before this one, or the round's start, and this one: the ring's copies run beside it.
  double serial_before_ms = 0.0;
};

// The rates the formulas read, resolved once from HardwareSpeeds (their fallbacks are HardwareSpeeds' own).
struct DenseRates {
  double h2d_bytes_per_ms = 0.0;        // pinned -> device DMA
  double mapped_bytes_per_ms = 0.0;     // a kernel's in-place read of pinned host memory
  double stage_bytes_per_ms = 0.0;      // pageable -> pinned ring copy (CPU thread)
  double hbm_bytes_per_ms = 0.0;
  static DenseRates of(const HardwareSpeeds& speeds);
};

// What one object costs a round of `rows` rows, path by path, over all its visits.  Serial terms are time the round
// waits for (host_read, cpu, and a streamed object's own GPU work); a copy runs beside the round (dense_ring_round_ms).
// A path the object cannot take prices +inf.
struct DensePathPrice {
  double gpu_ms = 0.0;        // T_gpu(R): its GEMMs reading it from device memory (resident or streamed)
  double host_read_ms = 0.0;  // T_host_read(R), serial
  double cpu_ms = 0.0;        // T_cpu(R), serial: the MLP on the CPU, the rest from the ring
  double cpu_mlp_ms = 0.0;    // ... of it, the MLP and its handoffs
  double dma_ms = 0.0;        // streamed: bytes / h2d_bw
  double stage_ms = 0.0;      // streamed from pageable memory: bytes / stage_bw, the staging the copy waits for
  double rest_dma_ms = 0.0;   // cpu: the rest's copy, rest / h2d_bw
  double streamed_copy_ms() const { return std::max(dma_ms, stage_ms); }  // what lands a streamed object in the ring
};
DensePathPrice price_dense_paths(const DenseOffloadObject& o, int rows, const HardwareSpeeds& speeds,
                                 const DenseRates& rates);

// Whether a CPU path may be chosen for `o`: forced (the user's opt-in: executable is enough) or automatic (bit exact,
// with the global Gate 4 evidence).
bool dense_cpu_allowed(const DenseOffloadObject& o, const HardwareSpeeds& speeds, bool allow_auto, bool force);

// The two device slots of the backend's decode dense ring (backends/cuda/runtime/paged/decode_dense_ring.cpp) and what
// it copies of each layer into them: its lead into slot 0, the rest into slot 1.  A layer of one part lies whole in the
// slot that the layer before it does not end in, so that the two are never copied into one another's place.
class RingSlots {
 public:
  struct Parts {
    uint64_t bytes[2] = {0, 0};  // by slot
    uint64_t total() const { return bytes[0] + bytes[1]; }
  };
  // The next layer the ring carries, in the layers' order: `carried` bytes, the first `lead` of them its lead.
  Parts take(uint64_t carried, uint64_t lead);
  // The room of both slots, each the largest part it takes, in 256-byte strides.
  uint64_t bytes() const;

 private:
  uint64_t largest_[2] = {0, 0};
  int last_ = 1;  // the slot the last layer ends in
};

// A decode round as that ring runs it: its serial pieces in order, some of them reading a part the ring carries.  Such
// a piece waits for the copy that lands its part.  A slot's first copy is queued on the link as the round starts, each
// later one once the slot's part before is read, and the link works through the queue beside the pieces, except those
// that read host memory in place over it.  With no copy the round is exactly the sum of the pieces' serial times, in
// their order.
struct DenseRingPiece {
  double serial_ms = 0.0;
  double copy_ms = -1.0;    // >= 0: it reads a part the ring carries, landed by a copy this long
  int slot = 0;             // that part's
  bool holds_link = false;  // it reads host memory in place over the link: no copy advances beside it
  bool on_cpu = false;      // an MLP the CPU computes: no launch of the GPU's
};
struct DenseRingRound {
  double ms = 0.0;
  int cuts = 0;  // the launches past the first the round's work parts into: where a part begins, where one ends whose
                 // slot takes a later part, and after an MLP on the CPU
};
DenseRingRound dense_ring_round(const std::vector<DenseRingPiece>& pieces);
// Appends the pieces of `serial_ms` of work that reads a layer the ring carries as `parts`, copied in copy_ms (0: the
// slots hold it still): the lead's, then the rest's, its time shared out by their bytes, or, with cpu_mlp_ms > 0 of it
// the CPU's, the GPU's time and then the CPU's.
void add_ring_layer(std::vector<DenseRingPiece>* pieces, const RingSlots::Parts& parts, double copy_ms,
                    double serial_ms, double cpu_mlp_ms, bool holds_link);

// What the ring carries of object `o` under decode walk plan `wp`: a streamed dense object whole, one whose MLP the CPU
// computes less the MLP's bytes (`fits`, its layer's: the packing's own split once placed), any other object nothing.
uint64_t decode_ring_carried_bytes(const interfaces::ResourceObject& o, const WalkPlan& wp,
                                   const std::vector<DenseCpuFit>& fits);
// The parts of every object the ring carries under `wp`, by its id.
std::unordered_map<int, RingSlots::Parts> decode_ring_parts(const interfaces::ResourceManifest& m, const WalkPlan& wp,
                                                            const std::vector<DenseCpuFit>& fits);
// The ring's room under `wp` (RingSlots::bytes), the bytes its stream arena spans.  0: the plan streams no dense object
// and runs no MLP on the CPU.
uint64_t decode_ring_bytes(const interfaces::ResourceManifest& m, const WalkPlan& wp,
                           const std::vector<DenseCpuFit>& fits);
// The device decode walk `r` of `wp` holds with the ring in place of its arena share: a decode plan streams no other
// class and keeps its workspace out of the arena, so the ring (in `granule`s, the walk's held granule) takes the arena
// share of the held peak (ceil_g(arena + packed residents) - ceil_g(packed residents), counted as the arena less a
// granule: never more than the walk held for it).  The walk's own held peak where the plan has no ring.  Every decode
// walk of a layout states this held peak, whoever walks it (the planner, the plan allocator's walk of its pass).
uint64_t decode_ring_held_bytes(const interfaces::ResourceManifest& m, const WalkPlan& wp, const WalkResult& r,
                                const std::vector<DenseCpuFit>& fits, uint64_t granule);

// The choice for a layout's overflow dense objects at `rows` rows.
struct DenseChoiceRequest {
  std::vector<DenseOffloadObject> objects;
  int rows = 1;
  // The sessions decoding together (RuntimeStateSnapshot::decode_sessions).  As many of them as a launch of
  // FLYX_MAX_ROWS rows holds at `rows` rows each share one host_read sweep; when that is more than one and every
  // overflow object fits in pinned host memory, eager streamed decode disables batching (paying a round and a weight
  // copy per session) while batched host_read shares one PCIe weight read across their rows.
  int decode_sessions = 1;
  // The round's serial time without the objects' own terms (its GPU work, other in-place reads): each object's
  // serial_before_ms of it lies before that object, the rest after the last.
  double base_serial_ms = 0.0;
  bool streaming_allowed = false;  // the backend runs decode rounds with streamed weights
  bool arena_held = false;         // the ring's room is already held: no cost to add it
  // What the ring's room costs a round (the residents it displaces, at their densities), charged once unless
  // arena_held: arena_cost_ms, the slots every object streamed takes, when the choice streams anything; else
  // rest_ring_cost_ms, those of the CPU objects' rests, when it runs an MLP on the CPU.
  double arena_cost_ms = 0.0;
  double rest_ring_cost_ms = 0.0;
  // Per-round graph launch overhead whenever a choice streams dense weights or runs dense MLPs on the CPU:
  // - graph_loss_ms: flat ungraphed launch penalty when round graphs are disabled (e.g., pageable expert staging
  //   active, or a backend without segmented round graphs); 0 when segmented round graphs are active or on CPU.
  // - segment_launch_ms: per-extra-segment launch overhead under segmented CUDA graphs (DenseRingRound::cuts).
  double graph_loss_ms = 0.0;
  double segment_launch_ms = 0.0;
  bool allow_auto_cpu = false;     // WorkBatch::allow_host_compute
  bool force_cpu = false;          // WorkBatch::force_host_compute
  bool force_streamed = false;     // every object not forced onto the CPU streamed (RuntimeStateSnapshot::decode_stream_all)
};

struct DenseChoice {
  std::vector<DensePath> path;     // per DenseChoiceRequest::objects entry
  double round_ms = 0.0;           // the priced round: base_serial_ms, the objects' serial costs, the ring's stalls
                                   // and room
  double host_read_round_ms = 0.0; // the same round with every object read in place (+inf where one is pageable)
  bool any_streamed = false;
  bool any_cpu = false;
};

// Chooses each object's path to minimize the priced round: a pageable object is streamed (no kernel reads pageable
// memory in place); every other one takes the cheaper of T_host_read(R) and an allowed T_cpu(R).  Ordered by serial
// saving per copy millisecond, every prefix of them streamed is priced as the ring runs it, the objects in their
// order, the streamed ones of the tie group at the cut spread evenly through it (a streamed object's copy runs beside
// the object before it), and the cheapest round taken (the shortest prefix among equals; force_streamed: all of
// them).  Deterministic: ties keep the object order.  Without streaming_allowed a pageable object leaves the choice
// infeasible (round_ms +inf).
DenseChoice choose_dense_paths(const DenseChoiceRequest& req, const HardwareSpeeds& speeds);

}  // namespace flyx::plan
