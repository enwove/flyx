// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Step 4 execution runtime components (2D offload Sections 5, 7, 8, 13):
//   - LoweredPlanCache: caches lowered flyx_plan* keyed by distinct OffloadPlan
//     so steady decode never lowers a new plan.
//   - AdmissionKvLedger: reserves committed context KV at session open/close
//     through choose_residency / resplit; per-token growth NEVER bumps
//     MemoryTable version or triggers PlanTable rebuilds; KV never enters
//     prefill residency round trips.
//   - PlanTableManager: debounced background PlanTable rebuild on BakedState
//     changes with atomic shared_ptr swap for lock-free zero-alloc lookups.
//   - PlanExecutor seam (Section 13): plain-data interface + DefaultPlanExecutor
//     mapping OffloadPlan -> backend calls (set_expert_residency, cached passes,
//     return to R0, refusal without fallback).
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/exec/measurement_sink.h"
#include "core/plan/baked_state.h"
#include "core/plan/offload_plan.h"
#include "core/plan/plan_table.h"
#include "core/plan/residency.h"
#include "core/plan/speed_table.h"
#include "flyx/backend_abi.h"

namespace flyx::exec {

// Caches lowered backend plans (flyx_plan*) keyed by distinct OffloadPlan.
// Steady decode never lowers a new plan.
class LoweredPlanCache {
 public:
  using LowerFn = std::function<flyx_plan*(const plan::OffloadPlan&, std::string* err)>;
  using FreeFn = std::function<void(flyx_plan*)>;

  LoweredPlanCache() = default;
  LoweredPlanCache(LowerFn lower_fn, FreeFn free_fn)
      : lower_fn_(std::move(lower_fn)), free_fn_(std::move(free_fn)) {}
  ~LoweredPlanCache() { clear(); }

  LoweredPlanCache(const LoweredPlanCache&) = delete;
  LoweredPlanCache& operator=(const LoweredPlanCache&) = delete;

  void configure(LowerFn lower_fn, FreeFn free_fn);
  flyx_plan* get_or_lower(const plan::OffloadPlan& plan, std::string* err = nullptr);
  bool contains(const plan::OffloadPlan& plan) const;
  void clear();

  size_t size() const;
  uint64_t hits() const { return hits_.load(std::memory_order_relaxed); }
  uint64_t misses() const { return misses_.load(std::memory_order_relaxed); }

 private:
  LowerFn lower_fn_;
  FreeFn free_fn_;
  mutable std::mutex mu_;
  std::vector<std::pair<plan::OffloadPlan, flyx_plan*>> entries_;
  std::atomic<uint64_t> hits_{0};
  std::atomic<uint64_t> misses_{0};
};

// Tracks admitted sessions' committed KV reservations and per-layer boundaries.
// Only session open and close mutate session_kv_layouts / memory_table_version;
// per-token growth never bumps MemoryTable version or triggers PlanTable rebuilds.
class AdmissionKvLedger {
 public:
  struct SessionEntry {
    uint64_t session_id = 0;
    int committed_ctx = 0;
    int current_pos = 0;
    std::vector<int> kv_device_positions;  // per layer
    uint64_t reserved_vram_bytes = 0;
    uint64_t reserved_host_bytes = 0;
  };

  AdmissionKvLedger() = default;

  // Reserves committed context KV for a new session using choose_residency
  // (admission_kv_only = true). Returns true on success and bumps version.
  bool open_session(uint64_t session_id, int committed_ctx, const plan::ResidencyPolicyRequest& base_req,
                    const plan::SpeedTable& speed, plan::ResidencyPolicyReport* report = nullptr);

  // Releases a session's committed reservation and bumps version.
  bool close_session(uint64_t session_id);

  // Records per-token position advancement for diagnostics ONLY.
  // NEVER bumps memory_table_version or modifies session_kv_layouts.
  void note_token_progress(uint64_t session_id, int new_pos);

  // Queries resplit seam (v1 no-op; Session::relayout is the second impl).
  plan::ResplitResult try_resplit(uint64_t session_id, uint64_t free_vram_bytes,
                                  uint64_t free_host_snapshot_bytes, int committed_remaining_tokens,
                                  const plan::SpeedTable& speed) const;

  uint64_t memory_table_version() const { return memory_table_version_; }
  uint64_t total_reserved_vram_bytes() const;
  uint64_t total_reserved_host_bytes() const;
  std::vector<std::vector<int>> session_kv_layouts() const;
  size_t open_session_count() const;

 private:
  uint64_t memory_table_version_ = 1;
  std::vector<SessionEntry> sessions_;
};

// Debounced background PlanTable rebuild manager with atomic snapshot swap.
// Lookups keep reading the current immutable table atomically (zero lock
// contention, zero allocation, zero rank-on-miss).
class PlanTableManager {
 public:
  struct Snapshot {
    std::shared_ptr<const plan::PlanTable> single;
    std::shared_ptr<const plan::PlanTable> fused;
    uint64_t build_generation = 0;
    double last_build_ms = 0.0;
    std::string build_reason;
  };

  struct BuildResult {
    bool ok = false;
    std::shared_ptr<const plan::PlanTable> single;
    std::shared_ptr<const plan::PlanTable> fused;
    std::string refusal_reason;
    double build_ms = 0.0;
    double t_price_ms = 0.0;
    int max_survivors_k = 0;
    std::vector<size_t> survivor_histogram;
  };

  using BuildFn = std::function<BuildResult(const plan::BakedState&, const plan::SpeedTable&,
                                            const std::string& reason)>;

  struct Metrics {
    uint64_t build_count = 0;
    uint64_t refusal_count = 0;
    size_t cell_count = 0;
    int max_survivors_k = 0;
    std::vector<size_t> survivor_histogram;  // index = candidate/survivor count per cell
    std::vector<std::pair<int, size_t>> k_histogram;
    size_t k_1_slow_pricer_cells = 0;
    std::vector<plan::TPricePoint> t_price_ladder;
    double fused_t_price_ms = 0.0;
    double t_price_ms = 0.0;
    double last_build_ms = 0.0;
    double last_lookup_ns = 0.0;
    double lookup_p50_ns = 0.0;
    double lookup_p99_ns = 0.0;
    std::string last_refusal;
  };

  struct LookupResult {
    std::shared_ptr<const Snapshot> snapshot;
    const plan::PlanCell* cell = nullptr;
    double lookup_ns = 0.0;
  };

  struct PickUnitResult {
    std::shared_ptr<const Snapshot> snapshot;
    const plan::PlanTable* table = nullptr;
    plan::PickedPlan picked;
    double lookup_ns = 0.0;
  };

  PlanTableManager() = default;
  ~PlanTableManager();

  PlanTableManager(const PlanTableManager&) = delete;
  PlanTableManager& operator=(const PlanTableManager&) = delete;

  // Starts the background rebuild worker (called ONLY when FLYX_USE_NEW_PLANNER is ON).
  void start(BuildFn build_fn, int debounce_ms = 25);
  void stop();
  bool running() const { return started_.load(std::memory_order_acquire); }

  // Updates baked state and/or SpeedTable; triggers a debounced rebuild iff
  // BakedState actually changed.
  void notify_state_changed(const plan::BakedState& baked, const plan::SpeedTable& speed,
                            const std::string& reason);

  // Synchronous rebuild (e.g. startup initial build or deterministic tests).
  bool rebuild_now(const plan::BakedState& baked, const plan::SpeedTable& speed, const std::string& reason);

  // Lock-free atomic snapshot read for live lookups.
  std::shared_ptr<const Snapshot> snapshot() const;
  std::shared_ptr<const plan::PlanTable> current_table(plan::BatchKind kind) const;

  // Zero-alloc lookup on current immutable table via pick_offload_plan(table, key, scratch),
  // holding snapshot alive and returning explicit NoPlanReason on refusal (zero clamping, zero fallback).
  PickUnitResult lookup_unit(const plan::WorkKey& key, plan::PickScratch& scratch) const noexcept;
  // Zero-alloc lookup on current immutable table, recording lookup_ns and holding snapshot alive.
  LookupResult lookup_snapshot(plan::BatchKind kind, const plan::WorkKey& key) const noexcept;
  const plan::PlanCell* lookup_cell(plan::BatchKind kind, const plan::WorkKey& key,
                                    double* lookup_ns_out = nullptr) const noexcept;

  // Shared helper building both single and fused_decode PlanTables via CandidateSource + PlanTable::build
  // with explicit start_residency = end_residency = r0_residency.
  static BuildResult build_tables_from_memory(const plan::BakedState& baked, const plan::MemoryTable& memory_table,
                                              const plan::PassPricer& pricer, const plan::MoveCost& moves,
                                              const plan::PlanDomain& single_domain,
                                              const plan::PlanDomain& fused_domain,
                                              std::span<const plan::LayerResidency> r0_residency,
                                              const std::string& reason,
                                              const plan::PassPricer* fused_pricer = nullptr,
                                              const plan::MoveCost* fused_moves = nullptr);

  Metrics metrics() const;

 private:
  void worker_loop();
  void record_build_metrics_locked(const BuildResult& res, double elapsed_ms);
  void record_lookup_sample(double ns) const noexcept;
  bool run_build_locked(const plan::BakedState& baked, const plan::SpeedTable& speed, const std::string& reason);

  static constexpr size_t kLookupRingSize = 256;
  BuildFn build_fn_;
  int debounce_ms_ = 25;
  std::atomic<bool> started_{false};

  mutable std::mutex mu_;
  std::condition_variable cv_;
  bool stop_ = false;
  bool dirty_ = false;
  uint64_t requested_gen_ = 0;
  plan::BakedState pending_baked_;
  plan::SpeedTable pending_speed_;
  std::string pending_reason_;
  bool has_last_built_state_ = false;
  plan::BakedState last_built_baked_;

  std::atomic<std::shared_ptr<const Snapshot>> snapshot_;
  mutable std::atomic<double> last_lookup_ns_{0.0};
  mutable std::atomic<uint64_t> lookup_count_{0};
  mutable std::atomic<double> lookup_ring_[kLookupRingSize]{};
  Metrics metrics_;
  std::thread worker_;
};

// Section 13 seam: Executor mapping (core/exec).
// Plain-data unit execution request & result; zero cross-seam internal reach-ins.
struct ExecutorPassRequest {
  int context_pos = 0;
  int rows = 0;
  int width = 0;
  interfaces::ColdExpertPath cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
  interfaces::PrefillOrder order = interfaces::PrefillOrder::pass_by_pass;
  double priced_ms = 0.0;
};

struct ExecutorResidencyCall {
  int target_experts = 0;
  uint64_t bytes = 0;
  uint32_t pages = 0;
  double ms = 0.0;
  int rc = 0;
};

struct ExecutorPassOutcome {
  int context_pos = 0;
  int rows = 0;
  int width = 0;
  interfaces::ColdExpertPath cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
  interfaces::PrefillOrder order = interfaces::PrefillOrder::pass_by_pass;
  std::string backend_call;
  double actual_ms = 0.0;
  double priced_ms = 0.0;
};

struct ExecutorUnitRequest {
  plan::BatchKind kind = plan::BatchKind::single;
  int r0_experts = 0;
  plan::OffloadPlan plan;
  double priced_move_out_ms = 0.0;
  double priced_move_back_ms = 0.0;
  std::vector<ExecutorPassRequest> passes;
};

struct ExecutorUnitResult {
  bool ok = false;
  bool needs_rebuild = false;
  std::string refusal_reason;
  std::vector<ExecutorResidencyCall> residency_calls;
  std::vector<ExecutorPassOutcome> pass_outcomes;
  double actual_move_out_ms = 0.0;
  double actual_move_back_ms = 0.0;
  std::vector<RouterRowCounts> router_counts;
};

class PlanExecutor {
 public:
  virtual ~PlanExecutor() = default;
  virtual const char* implementation_name() const = 0;
  virtual ExecutorUnitResult run(const ExecutorUnitRequest& req, LoweredPlanCache& plan_cache,
                                 MeasurementSink* sink) = 0;
};

// Backend execution callbacks (plain C ABI boundary wrapper in core/exec).
struct ExecutorBackendOps {
  std::function<int(int experts_per_layer, flyx_residency_cost* out)> set_expert_residency;
  std::function<int(flyx_plan* plan, const ExecutorPassRequest& pass, double* elapsed_ms_out,
                    std::vector<RouterRowCounts>* router_out, std::string* call_name_out)>
      run_pass;
  std::function<double()> now_ms;
};

class DefaultPlanExecutor final : public PlanExecutor {
 public:
  static const char* static_implementation_name() { return "cached_plan_with_residency_roundtrip"; }
  explicit DefaultPlanExecutor(ExecutorBackendOps ops) : ops_(std::move(ops)) {}

  const char* implementation_name() const override { return static_implementation_name(); }
  ExecutorUnitResult run(const ExecutorUnitRequest& req, LoweredPlanCache& plan_cache,
                         MeasurementSink* sink) override;

 private:
  ExecutorBackendOps ops_;
};

}  // namespace flyx::exec
