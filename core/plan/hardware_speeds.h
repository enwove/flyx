// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Measured hardware speeds for the unified 2D offload planner (core/plan/unified_planner.h).
//
// Pure C++ in core/plan: knows no model family, no backend internals, and no wall clock.
// probe_hardware seeds rates at load from a few measurements (core/exec/hardware_probe_registry.h),
// and SpeedFeedbackQueue ingests async per-pass / low-cadence decode ExecutionMetrics during runtime to refine
// predictions for subsequent plans without ever blocking the hot path or changing execution math.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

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

// Per-step hardware work summary derived from a ModelTree leaf or manifest objects.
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
  // kernels (never a host wall clock), no kernel waited on CPU cold experts, and what the kernels read in place from
  // host memory is known (host_read_bytes), a small part of the window and alone on the link (no copy or staging).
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

  // Copies.  H2D/D2H count only in a window with no staging beside them (DDR contention) and !host_in_kernels;
  // stage_bytes > 0 marks DDR contention beside copies (staging bandwidth itself is measured by probe_hardware, never
  // fitted from summed worker copy times).
  uint64_t h2d_bytes = 0;
  double h2d_ms = 0.0;
  uint64_t d2h_bytes = 0;
  double d2h_ms = 0.0;
  uint64_t stage_bytes = 0;
  double stage_ms = 0.0;

  // In-place reads inside a prefill compute window (host_in_kernels): the bytes its kernels read from host memory over
  // the link, set only where the producer knows them for this very pass (0 beside host_in_kernels: not known).  With no
  // CPU work in the window (!cpu_in_kernels), a window the reads dominate fits host_read_bytes_per_ms the way a GEMM
  // window fits the curve, and one they are a small part of (an embedding table in host memory) fits the curve.
  bool cpu_in_kernels = false;  // CPU cold experts ran inside the compute window
  double host_read_bytes = 0.0;

  // Decode round features (decode_features): what the round read, by where it read it, from the step work model over
  // the active decode placement.  They feed HardwareSpeeds' round regression (DecodeRoundRegression), never a rate
  // directly: hbm_bytes from device memory (weights and K/V), host_read_bytes in place from host memory (mapped
  // weights and host K/V), cpu_cold_bytes the cold expert weights the CPU read.  compute_ms is the round's time.
  bool decode_features = false;
  double hbm_bytes = 0.0;
  double cpu_cold_bytes = 0.0;

  // A prompt's pass after its first that published its own bind: the host time of that publish (the GPU waits
  // through it) and the K/V granules (HardwareSpeeds::publish_granule_bytes) the plan priced it as mapping.  They move
  // HardwareSpeeds::prefill_publish_ms; 0 publish_ms: no such publish (a first pass, a shared bind, a decode round).
  double publish_ms = 0.0;
  uint64_t publish_granules = 0;
};

// Where a rate's current value came from.  A prior is a built-in default or a heuristic seed, a probe a measurement
// taken for it (at load, or the cached one of an earlier load), an observation the online calibration's.
enum class ParamProvenance : uint8_t { kPrior = 0, kProbe = 1, kObserved = 2 };

// The calibrated rates, each one HardwareSpeeds field:
//   hbm gpu_hbm_bytes_per_ms, pcie_h2d / pcie_d2h the DMA rates, host_read host_read_bytes_per_ms (a kernel's in-place
//   read of host memory), stage stage_bytes_per_ms, cpu_cold cpu_cold_bytes_per_ms, gpu_compute
//   gpu_compute_flops_per_ms (the GEMM curve's peak; a narrow anchor's refinement counts as its observation).
enum class SpeedParam : uint8_t { hbm = 0, pcie_h2d, pcie_d2h, host_read, stage, cpu_cold, gpu_compute, count };
inline constexpr size_t kSpeedParamCount = size_t(SpeedParam::count);

// Online ridge regression of a sampled decode round's time on what it read:
//   t_ms = a * hbm_GB + b * host_read_GB + c * cpu_cold_GB + d
// over exponentially forgotten normal equations (kWindow samples' memory).  A small ridge pulls each coefficient to its
// prior (1e9 / the rate it was probed or seeded at; d to 0) with kRidgeWeight samples of its feature's mean square:
// enough to keep a one-regime system solvable, too little to bias an identified rate (what a rate learns from a round
// is its feature's variance, not its mean square: at kMinPartialCv a round's information is 1/400 of the mean square,
// so a ridge of a whole sample's would outweigh hundreds of rounds).  Unidentified rates are protected by the
// identification test below, not by the ridge.  A sample far
// from the current fit is Huber-downweighted on its relative residual.  A rate is identified only once kMinSamples
// rounds were seen and its feature varies on its own: the standardized partial variance of its feature given the
// others and the constant (its share of the Fisher information) is at least kMinPartialCv^2.  A feature that never
// appeared, or stayed constant (one placement, one width), or moved only in step with another identifies nothing.
class DecodeRoundRegression {
 public:
  static constexpr int kRates = 3;  // hbm, host_read, cpu_cold
  static constexpr int kTerms = kRates + 1;
  static constexpr double kWindow = 256.0;
  static constexpr double kRidgeWeight = 1.0e-3;
  static constexpr double kMinSamples = 8.0;
  static constexpr double kMinPartialCv = 0.05;
  static constexpr double kHuberRel = 0.5;

  struct Fit {
    std::array<double, kRates> rate_bytes_per_ms{};  // 1e9 / coefficient, where that coefficient is positive
    std::array<bool, kRates> identified{};
    std::array<double, kRates> partial_cv{};
    double intercept_ms = 0.0;
    double n_eff = 0.0;
  };

  // Adds one round (bytes by where they were read, its time) against priors (bytes/ms, each > 0) and returns the
  // fit after it.  A sample that is not finite and non-negative, or has no time, is refused: the fit is unchanged.
  Fit observe(const std::array<double, kRates>& bytes, double ms, const std::array<double, kRates>& prior_rates);
  Fit fit(const std::array<double, kRates>& prior_rates) const;
  double n_eff() const { return n_eff_; }
  void reset() { *this = DecodeRoundRegression{}; }

 private:
  // Sums over x = (hbm_GB, host_read_GB, cpu_cold_GB, 1): sxx_ = sum w x x^T, sxy_ = sum w x t, n_eff_ = sum w.
  std::array<std::array<double, kTerms>, kTerms> sxx_{};
  std::array<double, kTerms> sxy_{};
  double n_eff_ = 0.0;
};

// What the GPU's in-place reads and the CPU's cold-expert reads each get of the host's DDR while both run.
struct DdrContentionPoint {
  int cpu_threads = 0;
  double gpu_read_bytes_per_ms = 0.0;
  double cpu_read_bytes_per_ms = 0.0;
};

// The bytes of weights a CPU kernel reads per ms with `rows` rows.
struct CpuWidthRate {
  int rows = 0;
  double bytes_per_ms = 0.0;
  bool operator==(const CpuWidthRate&) const = default;
};
// flyx_plan_facts' dense_cpu_rows / dense_cpu_read: its widths with a rate, rows ascending from one; empty where it has
// none that start at one row and ascend.
std::vector<CpuWidthRate> dense_cpu_widths_of(const flyx_plan_facts& pf);

// Measured hardware capabilities for one loaded device + host pair.
// A pass's publish price (HardwareSpeeds::pass_publish_price, the width ranking's and the quote's): its `granules` at
// ms_per_granule, and fixed_ms unless it binds nothing of its own (`shares_bind`: it shares its prompt's bind, or it is
// the first pass, bound by the plan's own allocation).
struct PassPublishPrice {
  double fixed_ms = 0.0;
  double ms_per_granule = 0.0;
  double ms(uint64_t granules, bool shares_bind) const {
    return (shares_bind ? 0.0 : fixed_ms) + ms_per_granule * double(granules);
  }
};

class HardwareSpeeds final {
 public:
  // Measured bus & memory transfer rates (bytes / ms).
  double pcie_h2d_bytes_per_ms = 0.0;       // pinned host -> device DMA rate
  double pcie_d2h_bytes_per_ms = 0.0;       // device -> pinned host DMA rate
  double stage_bytes_per_ms = 0.0;          // CPU pageable -> pinned staging rate (single/pipeline copy thread)
  double decode_copy_bytes_per_ms = 0.0;    // CPU multi-thread pageable -> pinned copy-back rate
  double host_read_bytes_per_ms = 0.0;      // GPU direct in-place read of pinned host memory (host_read)
  double pcie_mapped_bytes_per_ms = 0.0;    // GPU zero-copy kernel mapped-host read rate (link_mapped)
  // A round's GEMV reading a dense layer in place where its weights lie in host memory (host_read_measured), which
  // can be well below a coalesced stream's rate; 0: unmeasured, mapped_read_bytes_per_ms prices dense reads too.
  double dense_host_read_bytes_per_ms = 0.0;
  double cpu_cold_bytes_per_ms = 0.0;       // CPU cold-expert R=1 effective bandwidth for active rounds mode (bytes/ms)
  double cpu_cold_flops_per_ms = 0.0;       // CPU cold-expert multi-row compute ceiling for active rounds mode (FLOP/ms)
  // The dense MLP kernel the CPU runs, by round width (dense_cpu_widths_of); empty: unmeasured.
  std::vector<CpuWidthRate> dense_cpu_widths;
  // The bytes of an MLP's weights laid out for that kernel per ms when a layout puts it on the CPU
  // (flyx_plan_facts::dense_cpu_repack); 0: none to lay out, or unmeasured.
  double dense_cpu_repack_bytes_per_ms = 0.0;
  int cold_worker_threads = 0;
  double gather_overhead_ms = 0.0;          // Measured side-stream cold-expert gather fixed overhead (ms)
  double gather_save_per_cold_ms = 0.0;     // Measured side-stream gather saving per cold expert (ms)
  // Measured rate of allocating and releasing contiguous pinned host memory (host_alloc + host_free of one block,
  // bytes/ms): what a new pinned stage ring costs before its first copy.  0 = unmeasured: such allocations price 0.
  double host_pin_alloc_bytes_per_ms = 0.0;
  std::vector<DdrContentionPoint> ddr_contention_curve;  // Shared host DDR contention envelope

  // Measured device compute & HBM rates.
  double gpu_hbm_bytes_per_ms = 0.0;        // effective device memory bandwidth (bytes/ms)
  double gpu_compute_flops_per_ms = 0.0;    // peak/large-row effective GEMM FLOPs/ms
  double gpu_attn_flops_per_ms = 0.0;       // effective attention FLOPs/ms (0 = reuse gpu_compute_flops_per_ms)
  double gpu_launch_overhead_ms = 0.015;    // fixed per-step kernel launch floor (ms)
  double kv_index_scan_overhead_ms = 0.05;  // KV indexer fixed scan+select overhead per global visit (ms)

  // A prompt's pass after its first publishes its own bind before its first step (the runtime maps the K/V granules
  // its rows add and binds its walk) and the GPU waits through it: prefill_publish_ms + prefill_publish_ms_per_granule
  // x the granules of publish_granule_bytes it maps (pass_publish_price).  A pass that shares its prompt's bind
  // publishes nothing: its K/V granules are mapped by the bind it shares, at the same cost a granule; so are the first
  // pass's, by the plan's own allocation.  The cost a granule is the backend's VMM probe, its map and access of a
  // granule (seed_publish_granule_cost); prefill_publish_ms is the running mean of what the engine measures beyond the
  // granules (ingest).  The values below are priors: the fixed part's until a publish is measured, the cost a
  // granule's where the backend reports no VMM costs.
  double prefill_publish_ms = 17.2;
  double prefill_publish_ms_per_granule = 0.091;
  uint64_t prefill_publish_samples = 0;
  static constexpr uint64_t publish_granule_bytes = 2ull << 20;
  // The cost a granule from the backend's measured VMM costs: map and access a granule (as residency_solver's
  // publish_vmm_ms prices a publish), scaled to publish_granule_bytes.  A model that is not valid() keeps the prior.
  void seed_publish_granule_cost(const VmmCostModel& v) {
    if (v.valid())
      prefill_publish_ms_per_granule =
          (v.map_ms_per_granule + v.access_ms_per_granule) * double(publish_granule_bytes) / double(v.granule_bytes);
  }
  PassPublishPrice pass_publish_price() const { return {prefill_publish_ms, prefill_publish_ms_per_granule}; }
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
  // The rate of a prompt pass's expert GEMM reading cold experts in place (flyx_plan_facts::pass_read_measured), where
  // the layer's passes do not copy them to the device (no FLYX_COLD_CAP_PASS_GATHER); 0: unmeasured, and such reads
  // are priced at mapped_read_bytes_per_ms as the copies of a pass that does.
  double pass_host_read_bytes_per_ms = 0.0;
  // The rate step `st` reads the expert groups it leaves in host memory in place, where it is not the mapped one: a
  // layer step of more than FLYX_MAX_ROWS rows whose layer reads them inside its expert GEMM (its cold_layer_caps
  // known, FLYX_COLD_CAP_PASS_GATHER not among them) reads them at pass_host_read_bytes_per_ms, when that is measured
  // and below mapped_read_bytes_per_ms.  0: at mapped_read_bytes_per_ms, as every other in-place read.
  double pass_expert_read_bytes_per_ms(const interfaces::ResourceStep& st) const;
  // A forced choice (the user's) may hand `physical_layer`'s cold experts to the CPU: the CPU can run them there.
  bool cold_cpu_executable(int physical_layer) const;
  // An automatic choice may: the CPU runs them as whole pairs (what cpu_overlap_ms prices), the layer's CPU arithmetic
  // is the GPU kernel's bit for bit, and the global Gate 4 evidence above holds.
  bool cold_cpu_auto_eligible(int physical_layer) const;

  // Two counters, kept apart.  price_revision: bumped by every online sample that changed a priced rate or anchor
  // (what prices are now).  version: the replanning signal, bumped when probe_hardware seeds rates or when any rate or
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

  // Online estimates of the rates the decode layout cache key reads at their live value (host_read_bytes_per_ms,
  // cpu_cold_bytes_per_ms): the decode round regression moves these, and the live rates take them only at a version
  // bump (one of them >= 15% from its live rate, or any other drift), so steady decode never re-solves on calibration
  // noise.  0: no estimate yet.
  double fitted_host_read_bytes_per_ms = 0.0;
  double fitted_cpu_cold_bytes_per_ms = 0.0;

  // Provenance of each SpeedParam.  anchor: the value the last prior or probe stamp gave it, the centre online fits are
  // pulled to and held within [kObservedFloor, kObservedCeil] of.
  struct ParamStamp {
    ParamProvenance source = ParamProvenance::kPrior;
    double anchor = 0.0;
  };
  static constexpr double kObservedFloor = 0.25;
  static constexpr double kObservedCeil = 4.0;
  std::array<ParamStamp, kSpeedParamCount> param_stamps{};

  // The live value of `p` (its HardwareSpeeds field).
  double param_value(SpeedParam p) const;
  // The centre of p's online fits: its anchor, else (never stamped) its live value.
  double param_anchor(SpeedParam p) const;
  // A probe measured p (its value is already in the field): kProbe, anchored there.
  void stamp_probe(SpeedParam p);
  // A prior (default or heuristic seed) set p: kPrior, anchored there.
  void stamp_prior(SpeedParam p);
  // An online observation moved p: kObserved.
  void stamp_observed(SpeedParam p);

  // The sampled decode rounds' regression (ExecutionMetrics::decode_features).
  DecodeRoundRegression decode_regression;
  uint64_t decode_regression_samples = 0;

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

  // Effective GPU FLOP/ms at `rows` interpolated across measured gemm_anchors (monotonic in rows).
  double effective_flops_per_ms(int rows) const;

  // Price a single step's GPU compute time from its physical work (roofline + launch floor).
  double price_step_compute_ms(const StepWorkEstimate& work, int rows) const;
  // The same price in its terms (price_step_compute_ms == step_compute_parts(...).priced_ms, bit for bit).
  PrefillStepSpeeds::StepParts step_compute_parts(const StepWorkEstimate& work, int rows) const;

  // Canonical in-place (mapped) read rate shared by HardwareSpeeds pricers and the decode placement search:
  // host_read_bytes_per_ms, else pcie_mapped_bytes_per_ms, else 0.95 * pcie_h2d_bytes_per_ms (unmeasured fallback).
  // Each is a single-path rate (one kernel reading mapped host memory with nothing else running), never a joint bound
  // of reads and copies together; a joint bound comes only from one window that measured them at once
  // (ddr_contention_curve / effective_host_ddr_bytes_per_ms).
  double mapped_read_bytes_per_ms() const;

  // Price in-place PCIe host_read latency for `read_in_place_bytes` at mapped_read_bytes_per_ms.
  double price_host_read_ms(uint64_t read_in_place_bytes) const;

  // Price parallel GPU + CPU host_compute split for a step with cold experts on CPU (BW + FLOP ceiling + handoff).
  static double expected_split_ms(const flyx_cold_split& p, int rows, int top_k, double mean, double routes,
                                  double hot_ms);
  flyx_cold_split cold_split_costs(double expert_bytes, double route_flops, int hidden) const;
  double price_host_compute_ms(uint64_t cold_weight_bytes, uint64_t row_handoff_bytes, double cold_flops = 0.0) const;
  // The CPU's time for `rows` rows through a dense MLP of `bytes` weights holding `flops_per_row` FLOPs a row, the
  // rows' handoff and wake included: cpu_cold_bytes_per_ms's one-row time for its bytes, as many times longer as the
  // kernel took at that width than at one row (dense_cpu_widths: linear in rows between two widths measured and past
  // the widest along the last two), else price_host_compute_ms's roofline.
  double price_dense_cpu_mlp_ms(uint64_t bytes, uint64_t row_handoff_bytes, int rows, double flops_per_row) const;

  // Multi-strategy cold-expert roofline comparing B1 (GPU mapped), B2 (GPU gather), A (CPU overlap), and
  // C (M4 DDR-contention hybrid split) for a layer visit at batch width `rows`.
  ColdMoeCost price_cold_moe_ms(int rows, double hot_gpu_ms, double cold_distinct_bytes, double cold_flops,
                                double expected_cold_experts, uint64_t row_handoff_bytes, bool allow_cpu_compute,
                                bool force_cpu_compute = false) const;

  // Single authoritative full-duplex transition pricer (H2D pinned/pageable + KV reload || D2H + VMM granules).
  TransitionTiming price_transition_components(const TransitionBytes& tr) const;
  double price_transition_ms(const TransitionBytes& tr) const;
  double pcie_transfer_ms(uint64_t bytes, bool host_to_device, bool pinned) const;

  // Online EWMA refinement from observed execution metrics: only the rates a clean window identifies (see
  // ExecutionMetrics), Huber-bounded steps; bumps price_revision on any change, version on >= 15% drift.  With
  // allow_version_bump false (a drain during steady decode) the drift is left for a later commit: the live rates the
  // decode layout key reads at their value, and the version, stay as they are, so no steady decode home re-solves.
  bool ingest(const ExecutionMetrics& m, bool allow_version_bump = true);
  // The version bump ingest deferred (or any drift since the last one): commits the fitted rates waiting for one and
  // re-anchors.  True when the version moved.
  bool commit_version_if_drifted();
};

// Bounded thread-safe queue decoupling hot execution paths from HardwareSpeeds updates.
class SpeedFeedbackQueue {
 public:
  explicit SpeedFeedbackQueue(size_t capacity = 1024) : capacity_(capacity > 0 ? capacity : 1) {}

  bool push(const ExecutionMetrics& m);
  // Ingests up to max_items queued samples, oldest first (the rest stay queued).  allow_version_bump: as
  // HardwareSpeeds::ingest's; when true, a bump an earlier held drain deferred is committed here too.
  size_t drain_into(HardwareSpeeds* speeds, size_t max_items = SIZE_MAX, bool allow_version_bump = true);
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

// Derive generic StepWorkEstimate for a manifest step directly from its declared objects.
// Always succeeds with a finite positive estimate — never refuses on an unmeasured kernel string name.
StepWorkEstimate estimate_manifest_step_work(const interfaces::ResourceManifest& manifest, int step_index,
                                             int64_t ctx_pos);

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

// Callback allowing callers to attach optional ModelTree work metadata per step.
using StepWorkEstimateFn = std::function<StepWorkEstimate(int step_index, int rows, int64_t ctx_pos)>;

// Populates PrefillStepSpeeds for residency_solver directly from HardwareSpeeds.
// Besides step_compute_ms it keeps each step's roofline terms and, where the step's estimate states use_read_bytes,
// each object's in-place credit (PrefillStepSpeeds::step_parts / hbm_credits), so price_walk_pass can price a
// candidate's Keep::host_read objects on the link without also reading them from device memory, and each step's
// pass_expert_read_bytes_per_ms, the rate its expert groups read in place run at.  Fails on a stated
// use_read_bytes that does not match the step's uses, credits an activation or other kind, or exceeds its total.
bool build_step_speeds_from_hardware(const interfaces::ResourceManifest& manifest, const HardwareSpeeds& speeds,
                                     const StepWorkEstimateFn& work_fn, PrefillStepSpeeds* out,
                                     std::string* err = nullptr);

// The bytes a read at mapped_read_bytes_per_ms moves in the time `walk`'s in-place reads of `manifest` take, each
// step's expert groups at its pass_expert_read_bytes_per_ms: the reads a prompt pass's speed sample fits that rate
// from.
double mapped_equivalent_host_read_bytes(const interfaces::ResourceManifest& manifest, const WalkResult& walk,
                                         const HardwareSpeeds& speeds);

}  // namespace flyx::plan
