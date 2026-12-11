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
  double row_handoff_bytes = 0.0;   // GPU<->CPU activation handoff bytes when cold_weight_bytes > 0
  int launch_count = 1;             // approximate kernel launches inside the step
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
  double cpu_cold_bytes_per_ms = 0.0;       // CPU cold-expert dot throughput in weight bytes/ms (host_compute)

  // Measured device compute & HBM rates.
  double gpu_hbm_bytes_per_ms = 0.0;        // effective device memory bandwidth (bytes/ms)
  double gpu_compute_flops_per_ms = 0.0;    // peak/large-row effective GEMM FLOPs/ms
  double gpu_attn_flops_per_ms = 0.0;       // effective attention FLOPs/ms (0 = reuse gpu_compute_flops_per_ms)
  double gpu_launch_overhead_ms = 0.015;    // fixed per-step kernel launch floor (ms)
  std::vector<ComputeAnchor> gemm_anchors;  // sorted ascending by rows; piecewise log-linear effective FLOP/s

  // Optional measured per-granule VMM costs (cuMemMap / cuMemUnmap / cuMemSetAccess).
  std::optional<VmmCostModel> vmm;

  // True when the device is a CPU-only reference backend (cpu_ref).
  bool is_cpu_backend = false;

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

  // Effective GPU FLOP/ms at `rows` interpolated across measured gemm_anchors (monotonic in rows).
  double effective_flops_per_ms(int rows) const;

  // Price a single step's GPU compute time from its physical work (roofline + launch floor).
  double price_step_compute_ms(const StepWorkEstimate& work, int rows) const;

  // Price in-place PCIe host_read latency for `read_in_place_bytes`.
  double price_host_read_ms(uint64_t read_in_place_bytes) const;

  // Price parallel GPU + CPU host_compute split for a step with cold experts on CPU.
  double price_host_compute_ms(uint64_t cold_weight_bytes, uint64_t row_handoff_bytes) const;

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
