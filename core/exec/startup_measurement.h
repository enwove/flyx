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
struct ScopesToMeasure {
  struct KernelEntry {
    struct PointWork {
      int rows = 0;
      int context_pos = 0;
      double work = 0.0;
    };
    struct Alias {
      interfaces::LayerDims dims;
      std::vector<PointWork> point_works;  // exact stage_work(r, ctx) for this LayerDims variant
      double work_for(int rows, int context_pos) const {
        for (const auto& pw : point_works) {
          if (pw.rows == rows && pw.context_pos == context_pos && pw.work > 0) return pw.work;
        }
        return 0.0;
      }
      bool operator==(const Alias&) const = default;
    };
    plan::KernelScope scope;
    bool depends_on_context = false;
    std::vector<PointWork> point_works;  // exact stage_work(r, ctx) captured during collection
    std::vector<Alias> aliases;          // distinct LayerDims byte variants sharing this structural probe scope
    double work_for(int rows, int context_pos) const {
      for (const auto& pw : point_works) {
        if (pw.rows == rows && pw.context_pos == context_pos && pw.work > 0) return pw.work;
      }
      return 0.0;
    }
    bool operator==(const KernelEntry& o) const {
      return scope == o.scope && depends_on_context == o.depends_on_context;
    }
  };
  std::vector<KernelEntry> kernels;     // deduplicated by structural KernelScope (aliases keep exact LayerDims)
  std::vector<int> rows;                // {1, 2, 4, ..., w_max}
  std::vector<int> context_points;      // required context lengths for depends_on_context stages
  std::vector<plan::TransferScope> transfers;  // PCIe h2d/d2h x pinned/pageable
  std::vector<double> transfer_bytes;   // real transfer sizes: single expert, single layer, max batch
  std::vector<double> residency_shrink_bytes;  // two sizes: small and large shrink
  std::vector<double> residency_grow_bytes;    // two sizes: small and large grow
  bool measure_graph_capture = false;
  bool measure_event_overhead = true;
  int w_max = 1;
  bool operator==(const ScopesToMeasure&) const = default;
};

struct TransferProbeSizes {
  double single_expert_bytes = 0;
  double single_layer_bytes = 0;
  double max_batch_bytes = 0;
};

struct ResidencyProbeSizes {
  double small_shrink_bytes = 0;
  double large_shrink_bytes = 0;
  double small_grow_bytes = 0;
  double large_grow_bytes = 0;
};

// Collects and deduplicates every KernelScope used by candidate LayerWork
// stages across the supplied candidate plans, plus transfer and residency sizes.
ScopesToMeasure collect_scopes_to_measure(const plan::BakedState& baked,
                                          const std::vector<plan::OffloadPlan>& candidates,
                                          const plan::LayerWorkFn& layer_work, int w_max, int ctx_max,
                                          plan::PassDtypes dtypes, const TransferProbeSizes& transfer_sizes,
                                          const ResidencyProbeSizes& residency_sizes,
                                          bool measure_graph_capture = true);

// Result of probing a single hardware measurement point (over >= 3 repeats).
struct ProbePointResult {
  bool ok = false;
  bool vram_skipped = false;
  double min_ms = 0;
  double max_ms = 0;
  int sample_count = 0;
  std::string error;
};

// Plain-data probe callbacks supplied by core/exec (never inside core/plan).
struct StartupProbeOps {
  std::function<ProbePointResult(const plan::KernelScope& scope, int rows, int context_pos, int repeats,
                                   uint64_t free_vram_bytes)>
      measure_kernel;
  std::function<ProbePointResult(interfaces::WorkStage::Device direction, plan::HostMemoryClass memory_class,
                                   double bytes, int repeats)>
      measure_pcie;
  std::function<ProbePointResult(plan::ResidencySeries::Direction direction, double bytes, int repeats)>
      measure_residency;
  std::function<ProbePointResult(int repeats)> measure_graph_capture;
  std::function<ProbePointResult(int repeats)> measure_event_overhead;
  std::function<uint64_t()> query_free_vram;
  // Optional injected clock in ms (defaults to os::now_ms()).
  std::function<double()> now_ms;
};

// Builds StartupProbeOps wired to flyx_backend_api (uses link_rate,
// host_copy_rate, set_expert_residency via flyx_residency_cost, and small RAII
// probe sequences/models without loading full model weights).
StartupProbeOps make_backend_startup_probe_ops(const flyx_backend_api* api, flyx_bmodel* bm_for_residency = nullptr,
                                               int experts_home = -1,
                                               const flyx_model_desc* probe_model_desc = nullptr,
                                               const flyx_open_options* probe_open_opts = nullptr);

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
  std::string model_id;    // used for RoundDistribution key
  std::string drafter_id;  // used for RoundDistribution key
};

std::string startup_cache_key(const StartupCacheIdentity& id);
std::string round_distribution_cache_key(const StartupCacheIdentity& id);

bool save_startup_measurements(const std::string& cache_dir, const std::string& key,
                               const plan::SpeedTable& speed, double event_overhead_ms,
                               std::string* err = nullptr);
bool load_startup_measurements(const std::string& cache_dir, const std::string& key,
                               plan::SpeedTable* speed, double* event_overhead_ms_out = nullptr,
                               std::string* err = nullptr);

bool save_round_distribution(const std::string& cache_dir, const std::string& key,
                             const RoundDistribution& dist, std::string* err = nullptr);
bool load_round_distribution(const std::string& cache_dir, const std::string& key,
                             RoundDistribution* dist, std::string* err = nullptr);

struct StartupMeasurementOptions {
  int repeats = 3;                 // >= 3 repeats per point (clamped to >= 3)
  double budget_ms = 5000.0;       // single-digit-second startup probe budget (clamped <= 9000 ms)
  std::string cache_dir;           // empty = persistence disabled
  StartupCacheIdentity cache_id;
  bool persist_on_success = true;
};

struct StartupMeasurementReport {
  bool ok = false;
  std::string refusal_reason;
  std::vector<std::string> missing_scopes;
  std::vector<std::string> scopes_skipped_for_vram;
  std::vector<plan::SeriesContradiction> contradictions;
  std::vector<plan::MeasuredTimeDiff> measured_time_diffs;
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

// Formats a canonical human-readable KernelScope name for diagnostics/refusals.
std::string format_kernel_scope(const plan::KernelScope& scope, int rows = -1, int context_pos = -1);

}  // namespace flyx::exec
