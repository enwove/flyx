// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Startup measurement & persistence (2D offload Step 4): measures every
// KernelScope used by candidate LayerWork stages across rows {1, 2, 4, ...,
// w_max} and context points for context-dependent stages, the PCIe transfer
// series at real transfer sizes (single expert, single layer, max batch),
// residency_change_ms at two sizes (small & large shrink and grow via
// flyx_residency_cost), graph_capture_ms, and event timing overhead.
//
// Persists startup measurements keyed by GPU + driver + build (and the
// fill-as-run (round_width, accepted_tokens) distribution keyed by GPU + driver
// + build + model + drafter), reloading on subsequent runs and measuring only
// missing scopes. Strictly refuses (naming exact missing scopes or
// contradictions) when FLYX_USE_NEW_PLANNER is ON — zero fallback!
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "core/interfaces/layer_work.h"
#include "core/plan/baked_state.h"
#include "core/plan/offload_plan.h"
#include "core/plan/pass_pricer.h"
#include "core/plan/series_bound.h"
#include "core/plan/speed_table.h"
#include "flyx/backend_abi.h"

namespace flyx::exec {

// Deduplicated startup measurement plan derived from candidate LayerWork stages,
// transfer sizes, and residency change sizes.
struct HardwareCacheInfo {
  uint64_t gpu_l2_bytes = 0;
  uint64_t cpu_l3_bytes = 0;
  // Section 11b Rule 10: backend-reported graph widths and stage kernel range endpoints.
  std::vector<int> reported_rows;
  bool backend_ladder_only = false;
};

struct BranchPoint {
  std::string scope;            // affected scope or kernel pair (e.g. "moe_router / moe_gpu", "qsa_attn_gpu", "cpu_moe")
  std::string kind;             // "kernel_switch", "qsa_token_budget", "cache_l2", "cache_l3"
  std::string axis;             // "rows" or "ctx"
  int threshold = 0;            // rows or ctx boundary where switch / cache crossing occurs
  uint64_t capacity_bytes = 0;  // L2/L3 capacity when kind is cache_*
  uint64_t lo_bytes = 0;        // active working set below threshold
  uint64_t hi_bytes = 0;        // active working set at/above threshold
  bool scope_split = false;     // true when both sides have >= 2 grid points and were split cleanly
  bool operator==(const BranchPoint&) const = default;
};

struct ScopesToMeasure {
  bool backend_ladder_only = false;
  struct KernelEntry {
    struct PointWork {
      int rows = 0;
      int context_pos = 0;
      double work = 0.0;
      bool operator==(const PointWork&) const = default;
    };
    struct Alias {
      interfaces::LayerDims dims;
      std::vector<PointWork> point_works;  // exact stage_work(r, ctx) for this LayerDims variant
      double work_for(int rows_val, int context_pos) const {
        return max_work_for(rows_val, context_pos);
      }
      double max_work_for(int rows_val, int context_pos) const {
        double best = 0.0;
        for (const auto& pw : point_works) {
          if (pw.rows == rows_val && pw.context_pos == context_pos && pw.work > best) best = pw.work;
        }
        return best;
      }
      double min_work_for(int rows_val, int context_pos) const {
        double best = 0.0;
        for (const auto& pw : point_works) {
          if (pw.rows == rows_val && pw.context_pos == context_pos && pw.work > 0.0) {
            best = (best <= 0.0) ? pw.work : std::min(best, pw.work);
          }
        }
        return best;
      }
      double min_work_all() const {
        double best = 0.0;
        for (const auto& pw : point_works) {
          if (pw.work > 0.0) best = (best <= 0.0) ? pw.work : std::min(best, pw.work);
        }
        return best;
      }
      double max_work_all() const {
        double best = 0.0;
        for (const auto& pw : point_works) {
          if (pw.work > best) best = pw.work;
        }
        return best;
      }
      bool operator==(const Alias&) const = default;
    };
    plan::KernelScope scope;
    std::string stage_id;
    bool depends_on_context = false;
    std::vector<int> rows;               // subset of outer rows where this KernelScope runs (Rule 6; empty => outer rows)
    std::vector<int> context_points;     // subset of outer context_points where this KernelScope runs (empty => all)
    std::vector<PointWork> point_works;  // exact stage_work(r, ctx) captured during collection
    std::vector<Alias> aliases;          // distinct LayerDims byte variants sharing this structural probe scope
    double work_for(int rows_val, int context_pos) const {
      return max_work_for(rows_val, context_pos);
    }
    double max_work_for(int rows_val, int context_pos) const {
      double best = 0.0;
      for (const auto& pw : point_works) {
        if (pw.rows == rows_val && pw.context_pos == context_pos && pw.work > best) best = pw.work;
      }
      return best;
    }
    double min_work_for(int rows_val, int context_pos) const {
      double best = 0.0;
      for (const auto& pw : point_works) {
        if (pw.rows == rows_val && pw.context_pos == context_pos && pw.work > 0.0) {
          best = (best <= 0.0) ? pw.work : std::min(best, pw.work);
        }
      }
      return best;
    }
    double min_work_all() const {
      double best = 0.0;
      for (const auto& pw : point_works) {
        if (pw.work > 0.0) best = (best <= 0.0) ? pw.work : std::min(best, pw.work);
      }
      return best;
    }
    double max_work_all() const {
      double best = 0.0;
      for (const auto& pw : point_works) {
        if (pw.work > best) best = pw.work;
      }
      return best;
    }
    bool operator==(const KernelEntry& o) const {
      return scope == o.scope && depends_on_context == o.depends_on_context && rows == o.rows &&
             context_points == o.context_points;
    }
  };
  std::vector<KernelEntry> kernels;     // deduplicated by structural KernelScope (aliases keep exact LayerDims)
  struct PassLayerPoint {
    int mode = 0, block = -1, rows = 0;
    bool round = false;
    int context_pos = -1;  // >= 0 for a context-dependent round wall
    struct Stage {
      plan::KernelScope scope;
      std::string stage_id;
      double work = 0;
      bool operator==(const Stage&) const = default;
    };
    std::vector<Stage> stages;
    bool operator==(const PassLayerPoint&) const = default;
  };
  std::vector<PassLayerPoint> pass_layers;
  std::vector<int> rows;                // {1, 2, 4, ..., w_max}
  std::vector<int> context_points;      // required context lengths for depends_on_context stages
  std::vector<BranchPoint> branch_points;      // Section 5 switch / token_budget / L2-L3 cache edges
  std::vector<plan::TransferScope> transfers;  // PCIe h2d/d2h x pinned/pageable
  std::vector<double> transfer_bytes;   // real transfer sizes: single expert, single layer, max batch
  double pageable_transfer_minimum = 0;  // sub-activation probes belong to the lane that actually uses them
  std::vector<double> residency_shrink_bytes;
  std::vector<double> residency_grow_bytes;
  bool measure_graph_capture = false;
  bool measure_event_overhead = true;
  bool measure_concurrent_ram = false;
  uint64_t concurrent_ram_probe_bytes = 0;
  int concurrent_ram_cpu_threads = 1;
  int w_max = 1;
  bool operator==(const ScopesToMeasure&) const = default;
};

struct TransferProbeSizes {
  double single_expert_bytes = 0;
  double single_layer_bytes = 0;
  double max_batch_bytes = 0;
  double tiny_activation_bytes = 0;  // tiny activation message (e.g. 4 KiB) for alpha + B/beta intercept
  std::vector<double> routed_expert_bytes;
};

struct ResidencyProbeSizes {
  double small_shrink_bytes = 0;
  double large_shrink_bytes = 0;
  double small_grow_bytes = 0;
  double large_grow_bytes = 0;
  int subdivisions = 1;
};

// Collects and deduplicates every KernelScope used by candidate LayerWork
// stages across the supplied candidate plans, plus transfer and residency sizes.
ScopesToMeasure collect_scopes_to_measure(const plan::BakedState& baked,
                                          const std::vector<plan::OffloadPlan>& candidates,
                                          const plan::LayerWorkFn& layer_work, int w_max, int ctx_max,
                                          plan::PassDtypes dtypes, const TransferProbeSizes& transfer_sizes,
                                          const ResidencyProbeSizes& residency_sizes,
                                          bool measure_graph_capture = true, int moe_prefill_min_rows = 0,
                                          int gdn_round_max_rows = 0, HardwareCacheInfo hw_cache = {});

// Result of probing a single hardware measurement point (over >= 3 repeats).
struct ProbePointResult {
  bool ok = false;
  bool vram_skipped = false;
  double min_ms = 0;
  double max_ms = 0;
  double measured_bytes = 0;     // actual hardware bytes moved (e.g. from flyx_residency_cost)
  uint32_t measured_pages = 0;   // actual VMM pages moved (from flyx_residency_cost)
  bool host_mirror_present = false;
  int graph_invalidations = 0;
  int sample_count = 0;
  std::string error;
};

// Result of probing all stages of one representative block execution via device events (Rules 1 & 5).
struct BlockStageSample {
  struct Stage {
    std::string stage_id;
    double min_ms = 0;
    double max_ms = 0;
    int sample_count = 0;
    std::string executed_kernel;  // Section 11b Rule 10: kernel/graph that actually ran (empty if unreported)
  };
  bool ok = false;
  bool vram_skipped = false;
  bool crossed_kv_boundary = false;
  double block_min_ms = 0;
  double block_max_ms = 0;
  double sum_min_ms = 0;
  double sum_max_ms = 0;
  double max_sum_diff_ms = 0;
  double event_overhead_ms = 0;
  int sample_count = 0;
  std::vector<Stage> stages;
  std::string error;
  int sm_clock_mhz = -1;
  int mem_clock_mhz = -1;
};

struct StartupClockObservation {
  std::string scope;
  flyx_startup_stage_req request{};
  flyx_startup_clock_report report{};
  std::vector<flyx_startup_clock_sample> samples;
};

struct StartupWorkContradiction {
  std::string scope;
  plan::SeriesContradiction samples;
};

struct StartupWidthRoom {
  int width = 0;
  uint64_t required_bytes = 0;
  uint64_t available_bytes = 0;
  uint64_t shortfall_bytes() const { return required_bytes - std::min(required_bytes, available_bytes); }
};

struct StartupMidpoint {
  std::string scope;
  int lo = 0, hi = 0, midpoint = 0, sm_clock_mhz = -1;
};

// Validates Rule 1 (no duplicate stage_id; stage times add up to block event time within event overhead)
// and Rule 5 (attention KV series never crosses device/host KV boundary).
bool validate_block_stage_sample(const BlockStageSample& sample, int min_repeats, double measured_event_overhead_ms,
                                 std::string* refusal_reason);

// Plain-data probe callbacks supplied by core/exec (never inside core/plan).
struct StartupProbeOps {
  std::function<std::vector<StartupClockObservation>()> take_clock_observations;
  std::function<BlockStageSample(int mode, int block, int rows, int context_pos, int repeats)> measure_pass_work;
  std::function<std::optional<StartupWidthRoom>(int width)> query_width_room;
  std::function<ProbePointResult(const plan::KernelScope& scope, int rows, int context_pos, int repeats,
                                   uint64_t free_vram_bytes)>
      measure_kernel;
  // Optional batch per-block GPU stage probe (returns all stage_id timings + block total for Rule 1 sum check).
  std::function<BlockStageSample(const plan::KernelScope& lead_scope, const std::vector<std::string>& stage_ids,
                                   int rows, int context_pos, int repeats, uint64_t free_vram_bytes)>
      measure_block_stages;
  // Optional fused_decode batch per-block GPU stage probe (force_round=2 multi-sequence launch when R>=2).
  std::function<BlockStageSample(const plan::KernelScope& lead_scope, const std::vector<std::string>& stage_ids,
                                   int rows, int context_pos, int repeats, uint64_t free_vram_bytes)>
      measure_fused_block_stages;
  std::function<ProbePointResult(interfaces::WorkStage::Device direction, plan::HostMemoryClass memory_class,
                                   double bytes, int repeats)>
      measure_pcie;
  std::function<ProbePointResult(plan::ResidencySeries::Direction direction, double bytes, int repeats)>
      measure_residency;
  std::function<std::vector<ProbePointResult>(plan::ResidencySeries::Direction direction, double smallest, int repeats)>
      measure_residency_ladder;
  std::function<ProbePointResult(int repeats)> measure_graph_capture;
  std::function<ProbePointResult(int repeats)> measure_event_overhead;
  // Optional ABI 91 concurrent host RAM contention probe (Section 5 item e):
  // measures CPU-only, DMA-only, concurrent CPU+DMA, and concurrent H2D+D2H.
  std::function<std::optional<plan::ConcurrentRamProfile>(plan::HostMemoryClass memory_class, uint64_t bytes,
                                                          int cpu_threads, int repeats)>
      measure_concurrent_ram;
  std::function<uint64_t()> query_free_vram;
  // Optional injected clock in ms (defaults to os::now_ms()).
  std::function<double()> now_ms;
};

// Builds StartupProbeOps wired directly to ABI >= 90 flyx_backend_api entry points
// (startup_measure_pcie, startup_measure_event_overhead, startup_measure_graph_capture,
// startup_measure_cpu_moe, startup_measure_stages, set_expert_residency). Refuses
// explicitly if unavailable (never fabricates).
// The load's experts layer by layer (an exact load places each layer apart): the residency probes give up whole layers'
// experts, a layer or more at a time, and return them. Empty: one count for every layer (experts_home).
struct ResidencyHomeLayers {
  std::vector<int> counts;   // each layer's count at the load
  std::vector<int> experts;  // each layer's expert count (0: none)
  std::vector<int> group;    // layers sharing one expert table (a looped model's visits) share a group >= 0; -1: alone
  std::vector<uint64_t> unit_bytes;  // device bytes of one move unit of each layer (empty: not told)
  std::vector<int> quantum;  // experts per move unit of each layer (empty: no unit smaller than a layer is probed)
  std::vector<bool> movable;  // empty: legacy backends only lend partially resident layers
  std::function<int(const std::vector<int>&, flyx_residency_cost*)> apply;  // the backend's per-layer change
};

StartupProbeOps make_backend_startup_probe_ops(const flyx_backend_api* api, flyx_bmodel* bm_for_residency = nullptr,
                                               int experts_home = -1,
                                               const flyx_model_desc* probe_model_desc = nullptr,
                                               const flyx_open_options* probe_open_opts = nullptr,
                                               std::function<int(const plan::KernelScope&)> find_rep_block = nullptr,
                                               int probe_max_ctx = 0, ResidencyHomeLayers home_layers = {});

// Persisted fill-as-run (round_width, accepted_tokens) distribution for
// Section 9 load residency, keyed by GPU + driver + build + model + drafter.
struct RoundDistributionEntry {
  int round_width = 1;  // verify rows (1 + drafts)
  uint64_t rounds = 0;
  uint64_t accepted_tokens = 0;  // total tokens committed (rounds * 1 + accepted_drafts)
  bool operator==(const RoundDistributionEntry&) const = default;
};

struct RoundDistribution {
  std::vector<RoundDistributionEntry> entries;
  void record(int round_width, int accepted_tokens) {
    if (round_width <= 0 || accepted_tokens < 0) return;
    for (auto& e : entries) {
      if (e.round_width == round_width) {
        ++e.rounds;
        e.accepted_tokens += static_cast<uint64_t>(accepted_tokens);
        return;
      }
    }
    entries.push_back(RoundDistributionEntry{round_width, 1, static_cast<uint64_t>(accepted_tokens)});
  }
  bool empty() const { return entries.empty(); }
  bool operator==(const RoundDistribution&) const = default;
};

struct StartupCacheIdentity {
  std::string gpu_name;
  uint64_t mem_total = 0;
  int sm_major = 0;
  int sm_minor = 0;
  int sm_count = 0;
  std::string driver_version;
  std::string backend_name;
  std::string backend_build;
  std::string backend_options;  // selectors that change the measured execution path
  std::optional<int> decode_path;  // effective cold expert path, once the model is open
  std::string model_id;    // used for RoundDistribution key
  std::string drafter_id;  // used for RoundDistribution key
};

std::string startup_cache_key(const StartupCacheIdentity& id);
std::string model_startup_cache_key(const StartupCacheIdentity& id);
std::string round_distribution_cache_key(const StartupCacheIdentity& id);

bool save_startup_measurements(const std::string& cache_dir, const std::string& key,
                               const plan::SpeedTable& speed, double event_overhead_ms,
                               std::string* err = nullptr);
bool load_startup_measurements(const std::string& cache_dir, const std::string& key,
                               plan::SpeedTable* speed, double* event_overhead_ms_out = nullptr,
                               std::string* err = nullptr);

bool save_model_startup_measurements(const std::string& cache_dir, const std::string& model_key,
                                     const plan::SpeedTable& speed, std::string* err = nullptr);
bool load_model_startup_measurements(const std::string& cache_dir, const std::string& model_key,
                                     plan::SpeedTable* speed, std::string* err = nullptr);

bool save_round_distribution(const std::string& cache_dir, const std::string& key,
                             const RoundDistribution& dist, std::string* err = nullptr);
bool load_round_distribution(const std::string& cache_dir, const std::string& key,
                             RoundDistribution* dist, std::string* err = nullptr);

struct StartupMeasurementOptions {
  int repeats = 3;                 // >= 3 repeats per point (clamped to >= 3)
  double budget_ms = 5000.0;       // startup probe budget (clamped <= 60000 ms)
  std::string cache_dir;           // empty = persistence disabled
  StartupCacheIdentity cache_id;
  bool persist_on_success = true;
  bool measure_fused_decode = false;
  bool allow_vram_skip_wide = false;  // record wide-row VRAM skips in scopes_skipped_for_vram without failing load
  bool scopes_optional = false;  // nothing in the run consumes these scopes (e.g. a hand plan drives placement):
                                 // missing/refused samples are reported (with machine load) but never refuse the
                                 // load, and a partial table is never persisted. Where a scope IS consumed, the
                                 // sanity checks stay strict — an unused planner path must not block a run.
  std::vector<int> legal_widths;
  uint64_t committed_sequence_device_bytes = 0;
  std::optional<uint64_t> residency_cache_cover_bytes;
};

struct StageSumCheckRecord {
  std::string scope_summary;
  int rows = 0;
  int context_pos = 0;
  int n_stages = 0;
  double block_min_ms = 0.0;
  double block_max_ms = 0.0;
  double sum_min_ms = 0.0;
  double sum_max_ms = 0.0;
  double max_sum_diff_ms = 0.0;
  double allowed_tol_ms = 0.0;
};

struct CopyLinearityCheck {
  interfaces::WorkStage::Device direction = interfaces::WorkStage::Device::pcie_h2d;
  plan::HostMemoryClass memory_class = plan::HostMemoryClass::pinned;
  double lo_bytes = 0.0;
  double mid_bytes = 0.0;
  double hi_bytes = 0.0;
  double alpha_ms = 0.0;
  double beta_gbps = 0.0;
  double mid_measured_ms = 0.0;
  double mid_predicted_ms = 0.0;
  double rel_error_pct = 0.0;
};

struct ResidencyDeltaRecord {
  plan::ResidencySeries::Direction direction = plan::ResidencySeries::Direction::shrink;
  double bytes = 0.0;
  uint32_t pages = 0;
  bool host_mirror_present = false;
  double min_ms = 0.0;
  double max_ms = 0.0;
  double remap_and_pub_est_ms = 0.0;
  int graph_invalidations = 0;
  int sample_count = 0;
};

struct StartupMeasurementReport {
  std::vector<StartupClockObservation> clock_observations;
  std::vector<StartupWorkContradiction> remeasured_contradictions;
  bool ok = false;
  std::string refusal_reason;
  std::vector<std::string> missing_scopes;
  std::vector<std::string> scopes_skipped_for_vram;
  std::vector<StartupWidthRoom> width_shortfalls;
  std::vector<StartupMidpoint> midpoints;
  std::vector<plan::SeriesContradiction> contradictions;
  std::vector<plan::MeasuredTimeDiff> measured_time_diffs;
  std::vector<StageSumCheckRecord> stage_sum_checks;
  std::vector<BranchPoint> branch_points;
  std::vector<std::string> signature_classes;
  std::vector<CopyLinearityCheck> copy_linearity_checks;
  std::vector<ResidencyDeltaRecord> residency_deltas;
  std::vector<plan::ConcurrentRamProfile> concurrent_ram_profiles;
  double startup_measurement_ms = 0.0;
  double event_overhead_ms = 0.0;
  int scopes_measured = 0;
  int scopes_reused_from_cache = 0;
  bool loaded_from_cache = false;
  bool saved_to_cache = false;
  bool budget_exhausted = false;
};

// Runs startup measurement (or incremental load + missing-only measurement) and
// validates that every required scope in `scopes` is present with >= 3 samples
// and free of disqualifying physical contradictions. Returns false and populates
// report.refusal_reason / report.missing_scopes on any missing scope or
// contradiction — NEVER falls back to guessed numbers.
bool run_startup_measurement(const ScopesToMeasure& scopes, const StartupProbeOps& ops,
                             const StartupMeasurementOptions& opts, plan::SpeedTable* speed,
                             StartupMeasurementReport* report);

// One serving row-buffer lifecycle point to measure over the opened weights.
struct ServingRowBufferProbe {
  int rows = 0;
  uint64_t workspace_bytes = 0;
};

// The widths whose own row buffers the planner may price over the opened weights: every width of the backend's
// ladder (below the quoted widths too: the narrowest width past the shared buffers is the one a bound needs most,
// because a series prices no byte count under its smallest point). `workspace_bytes_for_rows` is the backend's
// workspace for a width (nullopt: it does not fit). A width that needs no more than the shared buffers, a
// width the live admission refused (`width_shortfalls`), and one past `max_rows` or off `align` take none.
// One probe per distinct byte count, in rising bytes (the widest probe that does not fit ends the series).
std::vector<ServingRowBufferProbe> serving_row_buffer_probe_ladder(
    const std::vector<int>& ladder_widths, int max_rows, int align, uint64_t shared_row_buffer_bytes,
    const std::vector<StartupWidthRoom>& width_shortfalls,
    const std::function<std::optional<uint64_t>(int rows)>& workspace_bytes_for_rows);

// Formats a canonical human-readable KernelScope name for diagnostics/refusals.
std::string format_kernel_scope(const plan::KernelScope& scope, int rows = -1, int context_pos = -1);

}  // namespace flyx::exec
