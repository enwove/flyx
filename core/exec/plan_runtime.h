// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Step 4 execution runtime components (2D offload Sections 5, 7, 8, 13):
//   - LoweredPlanCache: caches lowered flyx_plan* keyed by distinct OffloadPlan
//     so steady decode never lowers a new plan.
//   - AdmissionKvLedger: reserves committed context KV at session open/close
//     through decode_layout / resplit; per-token growth NEVER bumps
//     MemoryTable version or triggers PlanPrices rebuilds; KV never enters
//     prefill residency round trips.
//   - PlanPricesManager: debounced background PlanPrices rebuild on BakedState
//     changes with atomic shared_ptr swap for lock-free zero-alloc lookups.
//   - PlanExecutor seam (Section 13): plain-data interface + DefaultPlanExecutor
//     mapping OffloadPlan -> L2-quoted apply_candidate/settle_return residency
//     round trip, cached lowered passes, and refusal without fallback.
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

#include "core/exec/apply_candidate.h"
#include "core/exec/measurement_sink.h"
#include "core/plan/baked_state.h"
#include "core/plan/layout_generator.h"
#include "core/plan/offload_plan.h"
#include "core/plan/plan_facts.h"
#include "core/plan/plan_prices.h"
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

  // Reserves committed context KV for a new session using decode_layout
  // (weights fixed via base_facts.memory.fixed_scratch_bytes).
  bool open_session(uint64_t session_id, int committed_ctx, const plan::PlanFacts& base_facts,
                    plan::DecodeLayoutReport* report = nullptr);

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

// Debounced background PlanPrices rebuild manager with atomic snapshot swap.
// Lookups keep reading the current immutable PlanPrices atomically (zero lock
// contention, zero allocation, with version & epoch checks).
class PlanPricesManager {
 public:
  struct Snapshot {
    std::shared_ptr<const plan::PlanPrices> single;
    std::shared_ptr<const plan::PlanPrices> fused;
    uint64_t build_generation = 0;
    double last_build_ms = 0.0;
    std::string build_reason;
  };

  struct BuildResult {
    bool ok = false;
    std::shared_ptr<const plan::PlanPrices> single;
    std::shared_ptr<const plan::PlanPrices> fused;
    std::string refusal_reason;
    double build_ms = 0.0;
  };

  using BuildFn = std::function<BuildResult(const plan::BakedState&, const plan::SpeedTable&,
                                            const std::string& reason)>;

  struct Metrics {
    uint64_t build_count = 0;
    uint64_t refusal_count = 0;
    size_t merged_candidates = 0;
    size_t program_count = 0;
    size_t memory_bytes = 0;
    double last_build_ms = 0.0;
    double last_lookup_ns = 0.0;
    double lookup_p50_ns = 0.0;
    double lookup_p99_ns = 0.0;
    double lookup_worst_ns = 0.0;
    std::string last_refusal;
  };

  struct PickUnitResult {
    std::shared_ptr<const Snapshot> snapshot;
    std::shared_ptr<const plan::PlanPrices> request_prices;
    const plan::PlanPrices* prices = nullptr;
    plan::PickedPlan picked;
    double lookup_ns = 0.0;
  };

  PlanPricesManager() = default;
  ~PlanPricesManager();

  PlanPricesManager(const PlanPricesManager&) = delete;
  PlanPricesManager& operator=(const PlanPricesManager&) = delete;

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

  // Atomically publishes an already-built initial PlanPrices snapshot without rebuilding.
  void publish_initial(const plan::BakedState& baked, std::shared_ptr<const plan::PlanPrices> single,
                       std::shared_ptr<const plan::PlanPrices> fused, const std::string& reason,
                       double build_ms = 0.0);

  // Lock-free atomic snapshot read for live lookups.
  std::shared_ptr<const Snapshot> snapshot() const;
  std::shared_ptr<const plan::PlanPrices> current_prices(plan::BatchKind kind) const;

  // Zero-alloc lookup on current immutable PlanPrices via pick_offload_plan,
  // holding snapshot alive and returning explicit NoPlanReason on refusal.
  PickUnitResult lookup_unit(const plan::WorkKey& key, const plan::SplitInput& split_input,
                             plan::PickScratch& scratch, plan::SessionKvState session_kv = {},
                             const plan::PlanFacts* loan_facts = nullptr,
                             const plan::OffloadPlan* opened = nullptr,
                             bool can_change_residency = false) const;
  PickUnitResult lookup_unit(const plan::WorkKey& key, plan::PickScratch& scratch,
                             bool decode_round = false, bool plain_decode_graph = false,
                             plan::SessionKvState session_kv = {}) const noexcept;

  // Shared helper building both single and fused_decode PlanPrices from generated layouts/plans
  // with explicit start_residency = end_residency = r0_residency.
  static BuildResult build_prices_from_plans(const plan::BakedState& baked,
                                             const std::vector<plan::OffloadPlan>& plans,
                                             const plan::PassPricer& pricer, const plan::MoveCost& moves,
                                             const plan::PlanDomain& single_domain,
                                             const plan::PlanDomain& fused_domain,
                                             std::span<const plan::LayerResidency> r0_residency,
                                             const std::string& reason,
                                             const plan::PassPricer* fused_pricer = nullptr,
                                             const plan::MoveCost* fused_moves = nullptr,
                                             const std::vector<plan::PlanTrafficOverlay>* overlays = nullptr);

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
  mutable std::atomic<double> worst_lookup_ns_{0.0};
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
  std::string quote_id;
  plan::ApplyStatus status = plan::ApplyStatus::applied;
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

struct ExecutorMoveOutcome {
  bool valid = false;
  plan::ApplyStatus status = plan::ApplyStatus::rejected;
  std::string quote_id;
  std::string candidate_id;
  uint64_t quote_version = 0;
  uint64_t return_fence_bytes = 0;
  uint64_t moved_bytes = 0;
  uint32_t moved_pages = 0;
  double ms = 0.0;
  std::string reason;
};

struct ExecutedMoveRecord {
  plan::MoveStep step;
  bool is_after = false;
  ExecutorMoveOutcome outcome;
};

struct ExecutorUnitRequest {
  plan::BatchKind kind = plan::BatchKind::single;
  plan::OffloadPlan plan;
  uint64_t return_fence_bytes = 0;
  double priced_move_out_ms = 0.0;
  double priced_move_back_ms = 0.0;
  std::vector<ExecutorPassRequest> passes;
};

struct ExecutorUnitResult {
  bool ok = false;
  bool needs_rebuild = false;
  std::string refusal_reason;
  std::vector<ExecutedMoveRecord> executed_moves;
  std::vector<ExecutorResidencyCall> residency_calls;
  std::vector<ExecutorPassOutcome> pass_outcomes;
  double actual_move_out_ms = 0.0;
  double actual_move_back_ms = 0.0;
  std::vector<RouterRowCounts> router_counts;
  // Updated device state S matching what executed (zero executor choice).
  std::vector<plan::LayerResidency> final_residency;
};

class PlanExecutor {
 public:
  virtual ~PlanExecutor() = default;
  virtual const char* implementation_name() const = 0;
  virtual ExecutorUnitResult run(const ExecutorUnitRequest& req, LoweredPlanCache& plan_cache,
                                 MeasurementSink* sink) = 0;
};

// Backend execution callbacks (plain C ABI boundary wrapper in core/exec).
// Executor never compares plans to R0 and never decides moves: it strictly runs
// req.plan.moves_before, then passes, then req.plan.moves_after.
struct ExecutorBackendOps {
  std::function<ExecutorMoveOutcome(const plan::MoveStep& step, const plan::OffloadPlan& plan, bool is_after)>
      execute_move_step;
  std::function<ExecutorMoveOutcome(const plan::OffloadPlan& target, uint64_t return_fence_bytes)>
      apply_move_out;
  std::function<ExecutorMoveOutcome(const std::string& out_quote_id)> settle_move_back;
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
