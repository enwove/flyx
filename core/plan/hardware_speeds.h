// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Measured hardware speeds for the unified 2D offload planner (core/plan/unified_planner.h).
//
// Pure C++ in core/plan: knows no model family, no backend internals, and no wall clock.
// Probe-lite (core/exec/probe_lite.h) seeds the hardware rates at load from a handful of fast anchor measurements,
// and SpeedFeedbackQueue ingests async per-pass / low-cadence decode ExecutionMetrics during runtime to refine
// predictions for subsequent plans without ever blocking the hot path or changing execution math.
#pragma once

#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "core/interfaces/hardware_metrics.h"
#include "core/interfaces/model_tree.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/residency_solver.h"
#include "core/plan/resource_walk.h"

namespace flyx::plan {

// Measured GPU compute throughput at one anchor row count (effective GEMM FLOPs/ms).
struct ComputeAnchor {
  int rows = 1;
  double flops_per_ms = 0.0;
};

// Per-step hardware work summary derived from a ModelTree leaf (or Model::layer_work fallback).
struct StepWorkEstimate {
  double compute_flops = 0.0;       // total GEMM + attention FLOPs executed on GPU
  double weight_read_bytes = 0.0;   // total GPU weight bytes read by this step
  double kv_read_bytes = 0.0;       // total KV cache bytes read by attention
  double act_bytes = 0.0;           // activation / norm / residual bandwidth bytes
  double attn_flops = 0.0;          // attention-specific FLOPs (subset of compute_flops, optional)
  double cold_weight_bytes = 0.0;   // host_compute CPU cold expert weight bytes read (optional)
  double cold_flops = 0.0;          // host_compute CPU cold expert FLOPs (rows * cold_routes * 6*H*I)
  double row_handoff_bytes = 0.0;   // GPU<->CPU activation handoff bytes when cold_weight_bytes > 0
  int launch_count = 1;             // approximate kernel launches inside the step
  // Exact MoE per-step geometry (0 when non-MoE) so cold-expert roofline splits hot/cold FLOPs & handoff cleanly.
  double moe_flops_per_route = 0.0;   // 6 * hidden * moe_inter
  double moe_expert_bytes_one = 0.0;  // single expert weight bytes (gate|up + down)
  int moe_hidden = 0;
  int moe_top_k = 0;
  int moe_n_experts = 0;
};

// Cold-expert execution strategies compared by the multi-row cold roofline (P5/P6).
enum class ColdStrategy : uint8_t {
  gpu_mapped = 0,   // B1: GPU zero-copy kernel reads cold weights directly over PCIe mapped host pages
  gpu_gather = 1,   // B2: Side-stream H2D gather into scratch buffer + resident-speed GPU GEMM
  cpu_overlap = 2,  // A: CPU runs cold experts post-router overlapped with GPU hot MoE
  hybrid_split = 3, // C: M4 concurrent CPU+GPU split priced against measured DDR contention curve
};

struct ColdMoeCost {
  ColdStrategy best = ColdStrategy::gpu_mapped;
  double best_ms = 0.0;
  double gpu_mapped_ms = 0.0;
  double gpu_gather_ms = 0.0;
  double cpu_overlap_ms = 0.0;
  double hybrid_split_ms = 0.0;
  double hybrid_cpu_share = 0.0;
};

// Single authoritative phase-transition byte summary (P9): shared by UnifiedPlanner, Eq 3 ranker & ResidencySolver.
struct TransitionBytes {
  uint64_t h2d_pinned_bytes = 0;    // weights (incl. drafter_weights) promoted from pinned RAM
  uint64_t h2d_pageable_bytes = 0;  // weights promoted from pageable RAM (CPU MT copy + H2D)
  uint64_t kv_reload_bytes = 0;     // KV / recurrent state reloaded to GPU
  uint64_t d2h_bytes = 0;           // single-copy weights/KV evicted back to host RAM
  uint64_t vmm_granules = 0;        // VMM map + unmap + access granules touched by transition
};

struct TransitionTiming {
  double decode_copy_back_ms = 0.0;  // h2d_pinned + h2d_pageable reload time
  double kv_reload_ms = 0.0;         // kv_reload_bytes / r_h2d
  double d2h_ms = 0.0;               // d2h_bytes / r_d2h
  double vmm_ms = 0.0;               // vmm_granules * (map + unmap + access)
  double total_ms = 0.0;             // max(decode_copy_back_ms + kv_reload_ms, d2h_ms) + vmm_ms
};

// Plain-data execution telemetry emitted asynchronously by the executor after a pass or sampled decode round.
struct ExecutionMetrics {
  int rows = 0;
  int64_t ctx_pos = 0;
  bool is_decode_round = false;
  int step_count = 0;
  double total_flops = 0.0;
  double total_weight_bytes = 0.0;
  double compute_ms = 0.0;
  uint64_t h2d_bytes = 0;
  double h2d_ms = 0.0;
  uint64_t d2h_bytes = 0;
  double d2h_ms = 0.0;
  uint64_t stage_bytes = 0;
  double stage_ms = 0.0;
};

// Measured hardware capabilities for one loaded device + host pair.
class HardwareSpeeds final : public interfaces::SpeedTableView {
 public:
  // Measured bus & memory transfer rates (bytes / ms).
  double pcie_h2d_bytes_per_ms = 0.0;       // pinned host -> device DMA rate
  double pcie_d2h_bytes_per_ms = 0.0;       // device -> pinned host DMA rate
  double stage_bytes_per_ms = 0.0;          // CPU pageable -> pinned staging rate (single/pipeline copy thread)
  double decode_copy_bytes_per_ms = 0.0;    // CPU multi-thread pageable -> pinned copy-back rate
  double host_read_bytes_per_ms = 0.0;      // GPU direct in-place read of pinned host memory (host_read)
  double pcie_mapped_bytes_per_ms = 0.0;    // GPU zero-copy kernel mapped-host read rate (link_mapped / host_read_measured)
  double cpu_cold_bytes_per_ms = 0.0;       // CPU cold-expert R=1 effective bandwidth for active rounds mode (bytes/ms)
  double cpu_cold_flops_per_ms = 0.0;       // CPU cold-expert multi-row compute ceiling for active rounds mode (FLOP/ms)
  double gather_overhead_ms = 0.0;          // Measured side-stream cold-expert gather fixed overhead (ms)
  double gather_save_per_cold_ms = 0.0;     // Measured side-stream gather saving per cold expert (ms)
  std::vector<interfaces::DdrContentionPoint> ddr_contention_curve;  // Shared host DDR contention envelope

  // Measured device compute & HBM rates.
  double gpu_hbm_bytes_per_ms = 0.0;        // effective device memory bandwidth (bytes/ms)
  double gpu_compute_flops_per_ms = 0.0;    // peak/large-row effective GEMM FLOPs/ms
  double gpu_attn_flops_per_ms = 0.0;       // effective attention FLOPs/ms (0 = reuse gpu_compute_flops_per_ms)
  double gpu_launch_overhead_ms = 0.015;    // fixed per-step kernel launch floor (ms)
  double strata_scan_overhead_ms = 0.05;    // Strata 2-bit indexer fixed scan+select overhead per global visit (ms)
  std::vector<ComputeAnchor> gemm_anchors;  // sorted ascending by rows; piecewise log-linear effective FLOP/s

  // Optional measured per-granule VMM costs (cuMemMap / cuMemUnmap / cuMemSetAccess).
  std::optional<VmmCostModel> vmm;

  // True when the device is a CPU-only reference backend (cpu_ref).
  bool is_cpu_backend = false;
  // Gate 4 contract: true iff the active CPU cold-expert kernel produces bit-identical results to the GPU kernel
  // (e.g., NVFP4 vec rounds or cpu_ref; false on NVFP4 q8 rounds where CPU uses ggml AVX sum order vs GPU dp4a warp
  // order, per docs/design/numerics.md). Auto host_compute selection requires this to hold so Plain == Speculative.
  bool cpu_cold_bit_exact_with_gpu = true;

  // Monotonic revision bumped when probe_lite seeds rates or online feedback drifts a rate by >= 15%.
  uint64_t version = 1;
  uint64_t online_samples = 0;
  uint64_t online_wide_samples = 0;

  // Anchored rates at the last `version` bump (hysteresis prevents cache thrashing on sub-percent EWMA noise).
  double version_anchor_h2d = 0.0;
  double version_anchor_d2h = 0.0;
  double version_anchor_stage = 0.0;
  double version_anchor_hbm = 0.0;
  double version_anchor_compute = 0.0;

  bool valid() const {
    return pcie_h2d_bytes_per_ms > 0.0 && gpu_hbm_bytes_per_ms > 0.0 && gpu_compute_flops_per_ms > 0.0;
  }

  // Single-source conservative fallback rates when no backend probe exists (e.g. pure-CPU synthetic tests).
  static HardwareSpeeds conservative_defaults();

  // Aggregate host DDR bandwidth ceiling (bytes/ms) derived from `ddr_contention_curve` (or 2x WC copy rate when
  // no contention curve was probed; 0 when host copy rates are unmeasured).
  double effective_host_ddr_bytes_per_ms() const;

  // Single-source lookup by declarative MetricId (returns 0.0 for non-scalar or unmeasured metrics).
  double query_metric(interfaces::MetricId id) const;

  // Effective GPU FLOP/ms at `rows` interpolated across measured gemm_anchors (monotonic in rows).
  double effective_flops_per_ms(int rows) const;

  // Price a single step's GPU compute time from its physical work (roofline + launch floor).
  double price_step_compute_ms(const StepWorkEstimate& work, int rows) const;

  // Price in-place PCIe host_read latency for `read_in_place_bytes`.
  double price_host_read_ms(uint64_t read_in_place_bytes) const;

  // Price parallel GPU + CPU host_compute split for a step with cold experts on CPU (BW + FLOP ceiling + handoff).
  double price_host_compute_ms(uint64_t cold_weight_bytes, uint64_t row_handoff_bytes, double cold_flops = 0.0) const;

  // Multi-strategy cold-expert roofline comparing B1 (GPU mapped), B2 (GPU gather), A (CPU overlap), and
  // C (M4 DDR-contention hybrid split) for a layer visit at batch width `rows`.
  ColdMoeCost price_cold_moe_ms(int rows, double hot_gpu_ms, double cold_distinct_bytes, double cold_flops,
                                double expected_cold_experts, uint64_t row_handoff_bytes, bool allow_cpu_compute,
                                bool force_cpu_compute = false) const;

  // Single authoritative full-duplex transition pricer (H2D pinned/pageable + KV reload || D2H + VMM granules).
  TransitionTiming price_transition_components(const TransitionBytes& tr) const;
  double price_transition_ms(const TransitionBytes& tr) const;

  // Online EWMA refinement from observed execution metrics (safe bounds, monotonic version bump).
  bool ingest(const ExecutionMetrics& m);

  // interfaces::SpeedTableView implementation (bridges ModelTree leaf compute_time_fn cleanly).
  interfaces::LeafComputeTime lookup_compute(const std::string& kernel, const interfaces::LayerDims& dims, int rows,
                                             int64_t context_pos, bool prefill) const override;
  interfaces::LeafComputeTime lookup_pcie_transfer(uint64_t bytes, bool host_to_device, bool pinned) const override;
};

// Bounded thread-safe queue decoupling hot execution paths from HardwareSpeeds updates.
class SpeedFeedbackQueue {
 public:
  explicit SpeedFeedbackQueue(size_t capacity = 1024) : capacity_(capacity > 0 ? capacity : 1) {}

  bool push(const ExecutionMetrics& m);
  size_t drain_into(HardwareSpeeds* speeds);
  size_t pending() const;
  uint64_t dropped() const { return dropped_.load(std::memory_order_relaxed); }

 private:
  size_t capacity_;
  mutable std::mutex mu_;
  std::deque<ExecutionMetrics> q_;
  std::atomic<uint64_t> dropped_{0};
};

// Derive generic StepWorkEstimate for a manifest step directly from its declared objects, ModelTree dims (if present),
// or Model::layer_work stages (when supplied). Always succeeds with a finite positive estimate — never refuses on an
// unmeasured kernel string name.
StepWorkEstimate estimate_manifest_step_work(const interfaces::ResourceManifest& manifest, int step_index,
                                             int64_t ctx_pos, const interfaces::LayerWork* optional_layer_work = nullptr);

// Callback allowing callers to attach optional LayerWork or ModelTree work metadata per step.
using StepWorkEstimateFn = std::function<StepWorkEstimate(int step_index, int rows, int64_t ctx_pos)>;

// Populates PrefillStepSpeeds for residency_solver directly from HardwareSpeeds (no Track-A SpeedTable required).
bool build_step_speeds_from_hardware(const interfaces::ResourceManifest& manifest, const HardwareSpeeds& speeds,
                                     const StepWorkEstimateFn& work_fn, PrefillStepSpeeds* out,
                                     std::string* err = nullptr);

}  // namespace flyx::plan
