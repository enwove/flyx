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
#include "flyx/backend_abi.h"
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
  // Optional: of weight_read_bytes and kv_read_bytes, what each of the step's manifest uses contributed, one entry per
  // ResourceStep::uses entry in order: the weight bytes counted for a dense / expert_group / embed / head / drafter use,
  // the K/V bytes for a kv_exact / kv_draft use, 0 for any other kind (activations and state are never credited).
  // Each kind's entries sum to at most its total.  Empty: the producer does not say, and a step whose objects a
  // candidate reads in place keeps them in its device-memory reads (build_step_speeds_from_hardware).
  std::vector<double> use_read_bytes;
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
  uint64_t d2h_bytes = 0;           // single-copy weights/KV evicted back to pinned host RAM
  uint64_t d2h_pageable_bytes = 0;  // single-copy weights/KV evicted back to pageable host RAM (D2H + CPU bounce)
  uint64_t vmm_granules = 0;        // VMM map + unmap + access granules touched by transition
  uint64_t stage_ring_alloc_bytes = 0;  // contiguous pinned stage ring allocated (and later freed) for the target
};

struct TransitionTiming {
  double decode_copy_back_ms = 0.0;  // h2d_pinned + h2d_pageable reload time
  double kv_reload_ms = 0.0;         // kv_reload_bytes / r_h2d
  double d2h_ms = 0.0;               // d2h_bytes / r_d2h + d2h_pageable_bytes / min(r_copy, r_d2h)
  double vmm_ms = 0.0;               // vmm_granules * (map + unmap + access)
  double stage_ring_alloc_ms = 0.0;  // stage_ring_alloc_bytes / host_pin_alloc_bytes_per_ms (0 when unmeasured)
  // max(decode_copy_back_ms + kv_reload_ms, d2h_ms, CPU bounce of both pageable directions) + vmm_ms +
  // stage_ring_alloc_ms.  PCIe runs H2D and D2H full duplex, but one CPU copy rate bounces every pageable byte.
  double total_ms = 0.0;
};

// Plain-data execution telemetry emitted asynchronously by the executor after a pass or sampled decode round.
// A rate is fitted only from a window that measured its resource alone; what a producer cannot vouch for stays
// 0/false, and HardwareSpeeds::ingest then leaves the rates it would feed untouched.
struct ExecutionMetrics {
  int rows = 0;  // kernel width: the rows one slice ran at (a layer-major pass: its sub-batch)
  int64_t ctx_pos = 0;
  bool is_decode_round = false;
  int step_count = 0;

  // Prefill compute window.  compute_ms feeds GPU rates only when it was timed by device events around the window's
  // kernels (never a host wall clock) and no kernel read host memory in place or waited on CPU cold experts.
  bool compute_events = false;
  bool host_in_kernels = false;  // also: mapped reads share the link with the window's H2D/D2H copies
  double total_flops = 0.0;      // the window's layer GEMM + attention FLOPs, from the formulas pricing uses
  double attn_flops = 0.0;       // attention's part of total_flops: held at the current attention rate, never fitted
  double held_hbm_bytes = 0.0;   // memory-bound work in the window (a pass's one-row head, its embedding gather)
  int tail_rows = 0;             // a narrower last slice's width (0: every slice ran at `rows`)
  double tail_flops = 0.0;       // that slice's GEMM FLOPs (part of total_flops - attn_flops)
  double compute_ms = 0.0;       // decode: the round's time

  // Decode: device-memory bytes the round reads (active weights + K/V), set only for a plain round whose weights and
  // K/V all sit on the device; with compute_ms it gives the effective decode bandwidth probe seeds.
  double total_weight_bytes = 0.0;

  // Copies.  H2D/D2H count only in a window with no staging beside them (DDR contention) and !host_in_kernels; the
  // staging rate only when stage_exclusive: stage_ms the staging pipeline's wall window with no DMA running beside it
  // (a sum of worker copy times is neither a wall window nor an exclusive one).
  uint64_t h2d_bytes = 0;
  double h2d_ms = 0.0;
  uint64_t d2h_bytes = 0;
  double d2h_ms = 0.0;
  uint64_t stage_bytes = 0;
  double stage_ms = 0.0;
  bool stage_exclusive = false;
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
  int cold_worker_threads = 0;
  double gather_overhead_ms = 0.0;          // Measured side-stream cold-expert gather fixed overhead (ms)
  double gather_save_per_cold_ms = 0.0;     // Measured side-stream gather saving per cold expert (ms)
  // Measured rate of allocating and releasing contiguous pinned host memory (host_alloc + host_free of one block,
  // bytes/ms): what a new pinned stage ring costs before its first copy.  0 = unmeasured: such allocations price 0.
  double host_pin_alloc_bytes_per_ms = 0.0;
  std::vector<interfaces::DdrContentionPoint> ddr_contention_curve;  // Shared host DDR contention envelope

  // Measured device compute & HBM rates.
  double gpu_hbm_bytes_per_ms = 0.0;        // effective device memory bandwidth (bytes/ms)
  double gpu_compute_flops_per_ms = 0.0;    // peak/large-row effective GEMM FLOPs/ms
  double gpu_attn_flops_per_ms = 0.0;       // effective attention FLOPs/ms (0 = reuse gpu_compute_flops_per_ms)
  double gpu_launch_overhead_ms = 0.015;    // fixed per-step kernel launch floor (ms)
  double kv_index_scan_overhead_ms = 0.05;  // KV indexer fixed scan+select overhead per global visit (ms)
  std::vector<ComputeAnchor> gemm_anchors;  // sorted ascending by rows; piecewise log-linear effective FLOP/s

  // Optional measured per-granule VMM costs (cuMemMap / cuMemUnmap / cuMemSetAccess).
  std::optional<VmmCostModel> vmm;

  // True when the device is a CPU-only reference backend (cpu_ref).
  bool is_cpu_backend = false;
  // Gate 4 contract: true iff the active CPU cold-expert kernel produces bit-identical results to the GPU kernel
  // (e.g., NVFP4 vec rounds or cpu_ref; false on NVFP4 q8 rounds where CPU uses ggml AVX sum order vs GPU dp4a warp
  // order, per docs/design/numerics.md). Defaults false (no evidence): auto host_compute selection requires this
  // to hold so Plain == Speculative, so only backend evidence setting it true may enable automatic CPU.
  bool cpu_cold_bit_exact_with_gpu = false;
  // ABI 112 (flyx_backend_api::cold_layer_caps), read at load before any probe or solve: the FLYX_COLD_CAP_* bits of
  // what the bound weights can execute for each physical layer's cold routed experts.  Structure and evidence, not
  // rates: calibration never changes them.  Empty (no hook, nothing bound yet, cpu_ref) or 0 at a layer: neither a
  // forced nor an automatic choice puts that layer's cold experts on the CPU.
  std::vector<uint32_t> cold_layer_caps;
  // A forced choice (the user's) may hand `physical_layer`'s cold experts to the CPU: the CPU can run them there.
  bool cold_cpu_executable(int physical_layer) const;
  // An automatic choice may: the CPU runs them as whole pairs (what cpu_overlap_ms prices), the layer's CPU arithmetic
  // is the GPU kernel's bit for bit, and the global Gate 4 evidence above holds.
  bool cold_cpu_auto_eligible(int physical_layer) const;

  // Two counters, kept apart.  price_revision: bumped by every online sample that changed a priced rate or anchor
  // (what prices are now).  version: the replanning signal, bumped when probe_lite seeds rates or when any rate or
  // gemm anchor has drifted >= 15% from its value at the last bump (hysteresis: noise must not churn plan caches).
  uint64_t version = 1;
  uint64_t price_revision = 0;
  uint64_t online_samples = 0;
  uint64_t online_wide_samples = 0;

  // Anchored rates at the last `version` bump (hysteresis prevents cache thrashing on sub-percent EWMA noise).
  double version_anchor_h2d = 0.0;
  double version_anchor_d2h = 0.0;
  double version_anchor_stage = 0.0;
  double version_anchor_hbm = 0.0;
  double version_anchor_compute = 0.0;
  std::vector<ComputeAnchor> version_anchor_gemm;  // each anchor's rate at the last bump (an inserted one: the price
                                                   // its width had before it)

  bool valid() const {
    return pcie_h2d_bytes_per_ms > 0.0 && gpu_hbm_bytes_per_ms > 0.0 && gpu_compute_flops_per_ms > 0.0;
  }

  // Single-source conservative fallback rates when no backend probe exists (e.g. pure-CPU synthetic tests).
  static HardwareSpeeds conservative_defaults();

  // Derived host DDR capacity estimate (bytes/ms), not an explicit cap: the maximum demonstrated by any one
  // finite-positive evidence window -- a contention-curve point's GPU+CPU reads summed within that point,
  // exclusive H2D/D2H DMA at x1, and WC stage/decode-copy payloads at x2 (read + write). Different windows
  // are never summed; negative, non-finite, and overflowing evidence is ignored, and no evidence yields 0.
  // Host-read/mapped rates are not evidence here (one kernel over the link, below the DDR it reads), and executor
  // lookahead stays outside the ring model pricing it.
  double effective_host_ddr_bytes_per_ms() const;

  // Single-source lookup by declarative MetricId (returns 0.0 for non-scalar or unmeasured metrics).
  double query_metric(interfaces::MetricId id) const;

  // Effective GPU FLOP/ms at `rows` interpolated across measured gemm_anchors (monotonic in rows).
  double effective_flops_per_ms(int rows) const;

  // Price a single step's GPU compute time from its physical work (roofline + launch floor).
  double price_step_compute_ms(const StepWorkEstimate& work, int rows) const;
  // The same price in its terms (price_step_compute_ms == step_compute_parts(...).priced_ms, bit for bit).
  PrefillStepSpeeds::StepParts step_compute_parts(const StepWorkEstimate& work, int rows) const;

  // The in-place (mapped) read rate the generic pricers use: pcie_mapped_bytes_per_ms, else host_read_bytes_per_ms,
  // else pcie_h2d_bytes_per_ms. Each is a single-path rate (one kernel reading mapped host memory, or the DMA link,
  // with nothing else running), never a joint bound of reads and copies together; a joint bound comes only from one
  // window that measured them at once (ddr_contention_curve). price_cold_moe_ms keeps its own MoE kernel order.
  double mapped_read_bytes_per_ms() const;

  // Price in-place PCIe host_read latency for `read_in_place_bytes` at mapped_read_bytes_per_ms.
  double price_host_read_ms(uint64_t read_in_place_bytes) const;

  // Price parallel GPU + CPU host_compute split for a step with cold experts on CPU (BW + FLOP ceiling + handoff).
  static double expected_split_ms(const flyx_cold_split& p, int rows, int top_k, double mean, double routes,
                                  double hot_ms);
  flyx_cold_split cold_split_costs(double expert_bytes, double route_flops, int hidden) const;
  double price_host_compute_ms(uint64_t cold_weight_bytes, uint64_t row_handoff_bytes, double cold_flops = 0.0) const;

  // Multi-strategy cold-expert roofline comparing B1 (GPU mapped), B2 (GPU gather), A (CPU overlap), and
  // C (M4 DDR-contention hybrid split) for a layer visit at batch width `rows`.
  ColdMoeCost price_cold_moe_ms(int rows, double hot_gpu_ms, double cold_distinct_bytes, double cold_flops,
                                double expected_cold_experts, uint64_t row_handoff_bytes, bool allow_cpu_compute,
                                bool force_cpu_compute = false) const;

  // Single authoritative full-duplex transition pricer (H2D pinned/pageable + KV reload || D2H + VMM granules).
  TransitionTiming price_transition_components(const TransitionBytes& tr) const;
  double price_transition_ms(const TransitionBytes& tr) const;

  // Online EWMA refinement from observed execution metrics: only the rates a clean window identifies (see
  // ExecutionMetrics), Huber-bounded steps; bumps price_revision on any change, version on >= 15% drift.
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

  // Claims one decode round's sample: true for at most one round in every `interval`, counted across every request
  // this queue serves (it lives as long as the engine, so a run of short requests is not each sampled anew at its
  // round 0).  An ineligible round (a request's first) still counts.  Lock-free: one atomic add per round.
  bool claim_decode_sample(uint64_t interval, bool eligible) {
    const uint64_t round = decode_rounds_.fetch_add(1, std::memory_order_relaxed);
    if (!eligible) return false;
    uint64_t next = next_decode_sample_.load(std::memory_order_relaxed);
    while (round >= next) {
      if (next_decode_sample_.compare_exchange_weak(next, round + (interval > 0 ? interval : 1),
                                                    std::memory_order_relaxed)) {
        return true;
      }
    }
    return false;
  }
  uint64_t decode_rounds() const { return decode_rounds_.load(std::memory_order_relaxed); }

 private:
  size_t capacity_;
  mutable std::mutex mu_;
  std::deque<ExecutionMetrics> q_;
  std::atomic<uint64_t> dropped_{0};
  std::atomic<uint64_t> decode_rounds_{0};
  std::atomic<uint64_t> next_decode_sample_{0};
};

// Derive generic StepWorkEstimate for a manifest step directly from its declared objects, ModelTree dims (if present),
// or Model::layer_work stages (when supplied). Always succeeds with a finite positive estimate — never refuses on an
// unmeasured kernel string name.
StepWorkEstimate estimate_manifest_step_work(const interfaces::ResourceManifest& manifest, int step_index,
                                             int64_t ctx_pos, const interfaces::LayerWork* optional_layer_work = nullptr);

// The context a step is priced from.  A prefill step whose position the manifest builder stated is priced at that
// absolute position (every visit of a slice alike; a continuation starts past the session's tokens).  Any other step
// keeps `fallback`: on decode the caller's live context (the manifest's own position follows its capacity), and on a
// manifest that states no position the caller's own estimate.
inline int64_t step_pricing_position(const interfaces::ResourceStep& st, int64_t fallback) {
  return st.stated_prefill() ? st.pos_begin : fallback;
}

// Whether a step's position-dependent work (attention context, logit rows) is priced as prefill: a stated prefill
// step always is, even a tail slice of <= FLYX_MAX_ROWS rows; otherwise more than FLYX_MAX_ROWS rows are.  Kernel-path
// quantities (routed-expert bytes, MoE efficiency) stay on rows, which is what the backend picks kernels by.
inline bool step_prices_as_prefill(const interfaces::ResourceStep& st, int rows) {
  return st.stated_prefill() || rows > FLYX_MAX_ROWS;
}

// Callback allowing callers to attach optional LayerWork or ModelTree work metadata per step.
using StepWorkEstimateFn = std::function<StepWorkEstimate(int step_index, int rows, int64_t ctx_pos)>;

// Populates PrefillStepSpeeds for residency_solver directly from HardwareSpeeds (no Track-A SpeedTable required).
// Besides step_compute_ms it keeps each step's roofline terms and, where the step's estimate states use_read_bytes,
// each object's in-place credit (PrefillStepSpeeds::step_parts / hbm_credits), so price_walk_pass can price a
// candidate's Keep::host_read objects on the link without also reading them from device memory.  Fails on a stated
// use_read_bytes that does not match the step's uses, credits an activation or other kind, or exceeds its total.
bool build_step_speeds_from_hardware(const interfaces::ResourceManifest& manifest, const HardwareSpeeds& speeds,
                                     const StepWorkEstimateFn& work_fn, PrefillStepSpeeds* out,
                                     std::string* err = nullptr);

}  // namespace flyx::plan
