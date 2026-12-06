// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/plan_runtime.h"

#include <algorithm>
#include <chrono>

#include "core/os/os.h"

namespace flyx::exec {

void LoweredPlanCache::configure(LowerFn lower_fn, FreeFn free_fn) {
  clear();
  std::lock_guard<std::mutex> lock(mu_);
  lower_fn_ = std::move(lower_fn);
  free_fn_ = std::move(free_fn);
}

flyx_plan* LoweredPlanCache::get_or_lower(const plan::OffloadPlan& plan, std::string* err) {
  std::lock_guard<std::mutex> lock(mu_);
  for (const auto& [k, v] : entries_) {
    if (k == plan) {
      hits_.fetch_add(1, std::memory_order_relaxed);
      return v;
    }
  }
  misses_.fetch_add(1, std::memory_order_relaxed);
  if (!lower_fn_) {
    if (err) *err = "LoweredPlanCache has no lower callback configured";
    return nullptr;
  }
  flyx_plan* lowered = lower_fn_(plan, err);
  if (!lowered) return nullptr;
  entries_.emplace_back(plan, lowered);
  return lowered;
}

bool LoweredPlanCache::contains(const plan::OffloadPlan& plan) const {
  std::lock_guard<std::mutex> lock(mu_);
  for (const auto& [k, _] : entries_) {
    if (k == plan) return true;
  }
  return false;
}

void LoweredPlanCache::clear() {
  std::vector<std::pair<plan::OffloadPlan, flyx_plan*>> old;
  FreeFn free_fn;
  {
    std::lock_guard<std::mutex> lock(mu_);
    old.swap(entries_);
    free_fn = free_fn_;
  }
  if (free_fn) {
    for (auto& [_, p] : old) {
      if (p) free_fn(p);
    }
  }
}

size_t LoweredPlanCache::size() const {
  std::lock_guard<std::mutex> lock(mu_);
  return entries_.size();
}

bool AdmissionKvLedger::open_session(uint64_t session_id, int committed_ctx,
                                     const plan::ResidencyPolicyRequest& base_req, const plan::SpeedTable& speed,
                                     plan::ResidencyPolicyReport* report) {
  for (const auto& s : sessions_) {
    if (s.session_id == session_id) {
      if (report) {
        report->ok = false;
        report->refusal_reason = "session id already open";
      }
      return false;
    }
  }
  plan::ResidencyPolicyRequest req = base_req;
  req.max_ctx = committed_ctx;
  req.admission_kv_only = true;
  const uint64_t already_vram = total_reserved_vram_bytes();
  if (already_vram >= req.free_vram_bytes) {
    if (report) {
      report->ok = false;
      report->refusal_reason = "insufficient VRAM beside open sessions";
    }
    return false;
  }
  req.free_vram_bytes -= already_vram;
  plan::ResidencyPolicyReport local_report;
  const auto res = plan::choose_residency(req, speed, &local_report);
  if (report) *report = local_report;
  if (!local_report.ok) return false;

  SessionEntry entry;
  entry.session_id = session_id;
  entry.committed_ctx = committed_ctx;
  entry.current_pos = 0;
  entry.reserved_vram_bytes = local_report.kv_device_bytes + req.fixed_state_bytes;
  entry.reserved_host_bytes = local_report.kv_host_bytes;
  entry.kv_device_positions.reserve(res.size());
  for (const auto& lr : res) entry.kv_device_positions.push_back(lr.kv_device_positions);
  sessions_.push_back(std::move(entry));
  ++memory_table_version_;
  return true;
}

bool AdmissionKvLedger::close_session(uint64_t session_id) {
  for (size_t i = 0; i < sessions_.size(); ++i) {
    if (sessions_[i].session_id == session_id) {
      sessions_.erase(sessions_.begin() + static_cast<std::ptrdiff_t>(i));
      ++memory_table_version_;
      return true;
    }
  }
  return false;
}

void AdmissionKvLedger::note_token_progress(uint64_t session_id, int new_pos) {
  // Per-token growth NEVER bumps memory_table_version_ or changes
  // session_kv_layouts (committed context KV was reserved at admission).
  for (auto& s : sessions_) {
    if (s.session_id == session_id) {
      s.current_pos = std::clamp(new_pos, 0, s.committed_ctx);
      return;
    }
  }
}

plan::ResplitResult AdmissionKvLedger::try_resplit(uint64_t session_id, uint64_t free_vram_bytes,
                                                   uint64_t free_host_snapshot_bytes,
                                                   int committed_remaining_tokens,
                                                   const plan::SpeedTable& speed) const {
  plan::ResplitRequest req;
  for (const auto& s : sessions_) {
    if (s.session_id == session_id) {
      for (int pos : s.kv_device_positions) {
        req.current.push_back(plan::LayerResidency{false, 0, pos});
      }
      break;
    }
  }
  req.free_vram_bytes = free_vram_bytes;
  req.free_host_snapshot_bytes = free_host_snapshot_bytes;
  req.committed_remaining_tokens = committed_remaining_tokens;
  return plan::resplit(req, speed);
}

uint64_t AdmissionKvLedger::total_reserved_vram_bytes() const {
  uint64_t sum = 0;
  for (const auto& s : sessions_) sum += s.reserved_vram_bytes;
  return sum;
}

uint64_t AdmissionKvLedger::total_reserved_host_bytes() const {
  uint64_t sum = 0;
  for (const auto& s : sessions_) sum += s.reserved_host_bytes;
  return sum;
}

std::vector<std::vector<int>> AdmissionKvLedger::session_kv_layouts() const {
  std::vector<std::vector<int>> out;
  out.reserve(sessions_.size());
  for (const auto& s : sessions_) out.push_back(s.kv_device_positions);
  return out;
}

size_t AdmissionKvLedger::open_session_count() const { return sessions_.size(); }

PlanTableManager::~PlanTableManager() { stop(); }

void PlanTableManager::start(BuildFn build_fn, int debounce_ms) {
  stop();
  {
    std::lock_guard<std::mutex> lock(mu_);
    build_fn_ = std::move(build_fn);
    debounce_ms_ = std::max(0, debounce_ms);
    stop_ = false;
    dirty_ = false;
  }
  started_.store(true, std::memory_order_release);
  worker_ = std::thread([this] { worker_loop(); });
}

void PlanTableManager::stop() {
  if (!started_.exchange(false, std::memory_order_acq_rel)) return;
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  if (worker_.joinable()) worker_.join();
}

void PlanTableManager::notify_state_changed(const plan::BakedState& baked, const plan::SpeedTable& speed,
                                            const std::string& reason) {
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (has_last_built_state_ && baked == last_built_baked_ && !dirty_) return;
    if (dirty_ && baked == pending_baked_) return;
    pending_baked_ = baked;
    pending_speed_ = speed;
    pending_reason_ = reason;
    dirty_ = true;
    ++requested_gen_;
  }
  cv_.notify_all();
}

bool PlanTableManager::rebuild_now(const plan::BakedState& baked, const plan::SpeedTable& speed,
                                   const std::string& reason) {
  std::lock_guard<std::mutex> lock(mu_);
  return run_build_locked(baked, speed, reason);
}

void PlanTableManager::record_build_metrics_locked(const BuildResult& res, double elapsed_ms) {
  metrics_.last_build_ms = elapsed_ms;
  metrics_.t_price_ms = res.t_price_ms;
  size_t cells = 0;
  size_t max_surv = 0;
  std::vector<size_t> hist;
  auto accum = [&](const std::shared_ptr<const plan::PlanTable>& t) {
    if (!t) return;
    for (const auto& n : t->nodes) {
      if (!n.leaf || n.cell.unreachable) continue;
      ++cells;
      const size_t s = std::max<size_t>(1, n.cell.survivors.size());
      if (s > max_surv) max_surv = s;
      if (s >= hist.size()) hist.resize(s + 1, 0);
      ++hist[s];
    }
  };
  accum(res.single);
  accum(res.fused);
  metrics_.cell_count = cells;
  const int k_tables = std::max(res.single ? res.single->k_survivors : 0, res.fused ? res.fused->k_survivors : 0);
  metrics_.max_survivors_k = res.max_survivors_k > 0 ? res.max_survivors_k
                                                     : (k_tables > 0 ? k_tables : static_cast<int>(max_surv));
  metrics_.survivor_histogram = !res.survivor_histogram.empty() ? res.survivor_histogram : std::move(hist);
  if (res.single) {
    metrics_.k_histogram = res.single->k_histogram;
    metrics_.k_1_slow_pricer_cells = res.single->k_1_slow_pricer_cells;
    metrics_.t_price_ladder = res.single->domain.t_price_ladder;
    metrics_.fused_t_price_ms = res.single->domain.fused_t_price_ms;
  } else {
    metrics_.k_histogram.clear();
    metrics_.k_1_slow_pricer_cells = 0;
    metrics_.t_price_ladder.clear();
    metrics_.fused_t_price_ms = 0.0;
  }
  if (res.fused && res.fused->domain.fused_t_price_ms > 0.0) {
    metrics_.fused_t_price_ms = res.fused->domain.fused_t_price_ms;
  }
}

void PlanTableManager::record_lookup_sample(double ns) const noexcept {
  last_lookup_ns_.store(ns, std::memory_order_relaxed);
  const uint64_t idx = lookup_count_.fetch_add(1, std::memory_order_relaxed);
  lookup_ring_[idx % kLookupRingSize].store(ns, std::memory_order_relaxed);
}

bool PlanTableManager::run_build_locked(const plan::BakedState& baked, const plan::SpeedTable& speed,
                                        const std::string& reason) {
  if (!build_fn_) {
    ++metrics_.refusal_count;
    metrics_.last_refusal = "PlanTableManager has no build callback";
    return false;
  }
  const double t0 = os::now_ms();
  const BuildResult res = build_fn_(baked, speed, reason);
  const double elapsed = res.build_ms > 0.0 ? res.build_ms : std::max(0.0, os::now_ms() - t0);
  metrics_.last_build_ms = elapsed;
  if (!res.ok) {
    ++metrics_.refusal_count;
    metrics_.last_refusal = res.refusal_reason;
    return false;
  }
  record_build_metrics_locked(res, elapsed);
  auto next = std::make_shared<Snapshot>();
  next->single = res.single;
  next->fused = res.fused;
  next->build_generation = ++metrics_.build_count;
  next->last_build_ms = elapsed;
  next->build_reason = reason;
  snapshot_.store(std::shared_ptr<const Snapshot>(std::move(next)), std::memory_order_release);
  last_built_baked_ = baked;
  has_last_built_state_ = true;
  return true;
}

void PlanTableManager::worker_loop() {
  std::unique_lock<std::mutex> lock(mu_);
  while (!stop_) {
    cv_.wait(lock, [this] { return stop_ || dirty_; });
    if (stop_) break;
    // Debounce burst updates so rapid sample/session events coalesce.
    while (!stop_ && debounce_ms_ > 0) {
      const uint64_t seen_gen = requested_gen_;
      cv_.wait_for(lock, std::chrono::milliseconds(debounce_ms_),
                   [this, seen_gen] { return stop_ || requested_gen_ != seen_gen; });
      if (stop_ || requested_gen_ == seen_gen) break;
    }
    if (stop_) break;
    const plan::BakedState baked = pending_baked_;
    const plan::SpeedTable speed = pending_speed_;
    const std::string reason = pending_reason_;
    dirty_ = false;
    BuildFn fn = build_fn_;
    lock.unlock();

    if (fn) {
      const double t0 = os::now_ms();
      const BuildResult res = fn(baked, speed, reason);
      const double elapsed = res.build_ms > 0.0 ? res.build_ms : std::max(0.0, os::now_ms() - t0);
      lock.lock();
      metrics_.last_build_ms = elapsed;
      if (res.ok) {
        record_build_metrics_locked(res, elapsed);
        auto next = std::make_shared<Snapshot>();
        next->single = res.single;
        next->fused = res.fused;
        next->build_generation = ++metrics_.build_count;
        next->last_build_ms = elapsed;
        next->build_reason = reason;
        snapshot_.store(std::shared_ptr<const Snapshot>(std::move(next)), std::memory_order_release);
        last_built_baked_ = baked;
        has_last_built_state_ = true;
      } else {
        ++metrics_.refusal_count;
        metrics_.last_refusal = res.refusal_reason;
      }
    } else {
      lock.lock();
    }
  }
}

std::shared_ptr<const PlanTableManager::Snapshot> PlanTableManager::snapshot() const {
  return snapshot_.load(std::memory_order_acquire);
}

std::shared_ptr<const plan::PlanTable> PlanTableManager::current_table(plan::BatchKind kind) const {
  auto snap = snapshot_.load(std::memory_order_acquire);
  if (!snap) return nullptr;
  return (kind == plan::BatchKind::single) ? snap->single : snap->fused;
}

PlanTableManager::PickUnitResult PlanTableManager::lookup_unit(const plan::WorkKey& key,
                                                                 plan::PickScratch& scratch) const noexcept {
  const auto t0 = std::chrono::steady_clock::now();
  PickUnitResult out;
  out.snapshot = snapshot_.load(std::memory_order_acquire);
  out.table = out.snapshot
                  ? ((key.kind == plan::BatchKind::single) ? out.snapshot->single.get() : out.snapshot->fused.get())
                  : nullptr;
  if (!out.table || !out.table->valid) {
    out.picked = plan::PickedPlan{nullptr, plan::NoPlanReason::no_table};
  } else {
    out.picked = plan::pick_offload_plan(*out.table, key, scratch);
  }
  const auto t1 = std::chrono::steady_clock::now();
  out.lookup_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
  record_lookup_sample(out.lookup_ns);
  return out;
}

PlanTableManager::LookupResult PlanTableManager::lookup_snapshot(plan::BatchKind kind,
                                                                   const plan::WorkKey& key) const noexcept {
  const auto t0 = std::chrono::steady_clock::now();
  LookupResult out;
  out.snapshot = snapshot_.load(std::memory_order_acquire);
  const plan::PlanTable* tbl =
      out.snapshot ? ((kind == plan::BatchKind::single) ? out.snapshot->single.get() : out.snapshot->fused.get())
                   : nullptr;
  out.cell = tbl ? plan::find_cell(*tbl, key) : nullptr;
  const auto t1 = std::chrono::steady_clock::now();
  out.lookup_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
  record_lookup_sample(out.lookup_ns);
  return out;
}

const plan::PlanCell* PlanTableManager::lookup_cell(plan::BatchKind kind, const plan::WorkKey& key,
                                                    double* lookup_ns_out) const noexcept {
  const auto t0 = std::chrono::steady_clock::now();
  const auto snap = snapshot_.load(std::memory_order_acquire);
  const plan::PlanTable* tbl = snap ? ((kind == plan::BatchKind::single) ? snap->single.get() : snap->fused.get()) : nullptr;
  const plan::PlanCell* cell = tbl ? plan::find_cell(*tbl, key) : nullptr;
  const auto t1 = std::chrono::steady_clock::now();
  const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
  record_lookup_sample(ns);
  if (lookup_ns_out) *lookup_ns_out = ns;
  return cell;
}

PlanTableManager::Metrics PlanTableManager::metrics() const {
  std::lock_guard<std::mutex> lock(mu_);
  Metrics m = metrics_;
  m.last_lookup_ns = last_lookup_ns_.load(std::memory_order_relaxed);
  const uint64_t total = lookup_count_.load(std::memory_order_relaxed);
  const size_t n = static_cast<size_t>(std::min<uint64_t>(total, kLookupRingSize));
  if (n > 0) {
    std::vector<double> vals;
    vals.reserve(n);
    for (size_t i = 0; i < n; ++i) vals.push_back(lookup_ring_[i].load(std::memory_order_relaxed));
    std::sort(vals.begin(), vals.end());
    m.lookup_p50_ns = vals[n / 2];
    m.lookup_p99_ns = vals[std::min(n - 1, (n * 99) / 100)];
  }
  return m;
}

PlanTableManager::BuildResult PlanTableManager::build_tables_from_memory(
    const plan::BakedState& baked, const plan::MemoryTable& memory_table, const plan::PassPricer& pricer,
    const plan::MoveCost& moves, const plan::PlanDomain& single_domain, const plan::PlanDomain& fused_domain,
    std::span<const plan::LayerResidency> r0_residency, const std::string& reason,
    const plan::PassPricer* fused_pricer, const plan::MoveCost* fused_moves) {
  (void)baked;
  BuildResult out;
  const double t0 = os::now_ms();
  std::string missing_single;
  auto single_opt = plan::PlanTable::build(single_domain, memory_table, pricer, moves, plan::choose, &missing_single,
                                           reason, nullptr, r0_residency, r0_residency);
  if (!single_opt) {
    out.ok = false;
    out.refusal_reason = missing_single.empty() ? "single PlanTable::build refused" : missing_single;
    out.build_ms = std::max(0.0, os::now_ms() - t0);
    return out;
  }
  const plan::PassPricer& f_pricer = fused_pricer ? *fused_pricer : pricer;
  const plan::MoveCost& f_moves = fused_moves ? *fused_moves : moves;
  std::string missing_fused;
  auto fused_opt = plan::PlanTable::build(fused_domain, memory_table, f_pricer, f_moves, plan::choose, &missing_fused,
                                          reason, nullptr, r0_residency, r0_residency);
  if (!fused_opt) {
    out.ok = false;
    out.refusal_reason = missing_fused.empty() ? "fused PlanTable::build refused" : missing_fused;
    out.build_ms = std::max(0.0, os::now_ms() - t0);
    return out;
  }
  out.single = std::make_shared<const plan::PlanTable>(std::move(*single_opt));
  out.fused = std::make_shared<const plan::PlanTable>(std::move(*fused_opt));
  out.build_ms = std::max(0.0, os::now_ms() - t0);
  out.t_price_ms = std::max(out.single->domain.t_price_ms, out.fused->domain.t_price_ms);
  out.max_survivors_k = std::max(out.single->k_survivors, out.fused->k_survivors);
  out.ok = true;
  return out;
}

ExecutorUnitResult DefaultPlanExecutor::run(const ExecutorUnitRequest& req, LoweredPlanCache& plan_cache,
                                            MeasurementSink* sink) {
  ExecutorUnitResult res;
  const auto now_fn = ops_.now_ms ? ops_.now_ms : []() { return os::now_ms(); };
  std::string err;
  flyx_plan* lowered = plan_cache.get_or_lower(req.plan, &err);
  if (!lowered) {
    res.ok = false;
    res.needs_rebuild = true;
    res.refusal_reason = err.empty() ? "failed to lower plan" : err;
    return res;
  }

  const bool need_move = req.plan.experts_per_layer != req.r0_experts;
  bool moved = false;
  if (need_move) {
    if (!ops_.set_expert_residency) {
      res.ok = false;
      res.needs_rebuild = true;
      res.refusal_reason = "executor refused move: set_expert_residency unavailable";
      return res;
    }
    flyx_residency_cost cost{};
    const double t0 = now_fn();
    const int rc = ops_.set_expert_residency(req.plan.experts_per_layer, &cost);
    const double wall = std::max(0.0, now_fn() - t0);
    const double ms = cost.ms > 0.0 ? cost.ms : wall;
    res.residency_calls.push_back(ExecutorResidencyCall{req.plan.experts_per_layer, cost.bytes, cost.pages, ms, rc});
    if (rc != 0) {
      res.ok = false;
      res.needs_rebuild = true;
      res.refusal_reason = "executor refused residency move out (rc=" + std::to_string(rc) + ")";
      return res;
    }
    moved = true;
    res.actual_move_out_ms = ms;
    if (sink && cost.bytes > 0 && ms > 0.0) {
      LiveSample ls;
      ls.kind = LiveSample::Kind::residency_change;
      ls.residency_direction = (req.plan.experts_per_layer < req.r0_experts)
                                   ? plan::ResidencySeries::Direction::shrink
                                   : plan::ResidencySeries::Direction::grow;
      ls.bytes = double(cost.bytes);
      ls.min_ms = ms;
      ls.max_ms = ms;
      ls.sample_count = 1;
      sink->record_live_sample(std::move(ls));
    }
  }

  for (const auto& pass : req.passes) {
    if (!ops_.run_pass) {
      res.ok = false;
      res.needs_rebuild = true;
      res.refusal_reason = "executor has no run_pass callback";
      return res;
    }
    double pass_ms = 0.0;
    std::vector<RouterRowCounts> pass_router;
    std::string call_name;
    const int rc = ops_.run_pass(lowered, pass, &pass_ms, &pass_router, &call_name);
    if (rc != 0) {
      res.ok = false;
      res.needs_rebuild = true;
      res.refusal_reason = "executor pass failed (rc=" + std::to_string(rc) + ")";
      // Attempt best-effort return before reporting failure if we moved.
      if (moved && ops_.set_expert_residency) {
        flyx_residency_cost back{};
        (void)ops_.set_expert_residency(req.r0_experts, &back);
      }
      return res;
    }
    res.pass_outcomes.push_back(ExecutorPassOutcome{
        pass.context_pos, pass.rows, pass.width, pass.cold_path, pass.order,
        call_name.empty() ? "pass" : call_name, pass_ms, pass.priced_ms});
    for (const auto& rc_item : pass_router) {
      res.router_counts.push_back(rc_item);
      if (sink) {
        LiveSample ls;
        ls.kind = LiveSample::Kind::router_counts;
        ls.router_row_counts = rc_item;
        sink->record_live_sample(std::move(ls));
      }
    }
  }

  if (moved) {
    flyx_residency_cost back{};
    const double t0 = now_fn();
    const int rc = ops_.set_expert_residency(req.r0_experts, &back);
    const double wall = std::max(0.0, now_fn() - t0);
    const double ms = back.ms > 0.0 ? back.ms : wall;
    res.residency_calls.push_back(ExecutorResidencyCall{req.r0_experts, back.bytes, back.pages, ms, rc});
    if (rc != 0) {
      res.ok = false;
      res.needs_rebuild = true;
      res.refusal_reason = "executor refused residency return to R0 (rc=" + std::to_string(rc) + ")";
      return res;
    }
    res.actual_move_back_ms = ms;
    if (sink && back.bytes > 0 && ms > 0.0) {
      LiveSample ls;
      ls.kind = LiveSample::Kind::residency_change;
      ls.residency_direction = (req.r0_experts < req.plan.experts_per_layer)
                                   ? plan::ResidencySeries::Direction::shrink
                                   : plan::ResidencySeries::Direction::grow;
      ls.bytes = double(back.bytes);
      ls.min_ms = ms;
      ls.max_ms = ms;
      ls.sample_count = 1;
      sink->record_live_sample(std::move(ls));
    }
  }

  res.ok = true;
  return res;
}

}  // namespace flyx::exec
