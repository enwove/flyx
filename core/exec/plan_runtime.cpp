// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/plan_runtime.h"

#include <algorithm>
#include <chrono>

#include "core/os/os.h"
#include "core/plan/offload_planner.h"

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
                                     const plan::PlanFacts& base_facts,
                                     plan::DecodeLayoutReport* report) {
  for (const auto& s : sessions_) {
    if (s.session_id == session_id) {
      if (report) {
        report->ok = false;
        report->refusal_reason = "session id already open";
      }
      return false;
    }
  }
  plan::PlanFacts facts = base_facts;
  facts.memory.max_ctx = committed_ctx;
  // At admission, weights remain fixed: zero weight candidates so decode_layout
  // fills remaining VRAM after existing sessions' KV with this session's per-layer KV.
  for (auto& lm : facts.memory.layers) {
    lm.dense_bytes = 0;
    lm.experts = 0;
    lm.one_expert_bytes = 0;
  }
  const uint64_t already_vram = total_reserved_vram_bytes();
  if (already_vram >= facts.memory.vram_budget_bytes) {
    if (report) {
      report->ok = false;
      report->refusal_reason = "insufficient VRAM beside open sessions";
    }
    return false;
  }
  facts.memory.vram_budget_bytes -= already_vram;
  plan::DecodeLayoutReport local_report;
  const auto res = plan::decode_layout(facts, &local_report);
  if (report) *report = local_report;
  if (!local_report.ok) return false;

  SessionEntry entry;
  entry.session_id = session_id;
  entry.committed_ctx = committed_ctx;
  entry.current_pos = 0;
  entry.reserved_vram_bytes = local_report.resident_kv_bytes + facts.memory.committed_state_bytes;
  uint64_t host_b = 0;
  entry.kv_device_positions.reserve(res.size());
  for (size_t l = 0; l < res.size() && l < base_facts.memory.layers.size(); ++l) {
    const int dev_pos = res[l].kv_device_positions;
    entry.kv_device_positions.push_back(dev_pos);
    const int host_pos = std::max(0, committed_ctx - dev_pos);
    host_b += uint64_t(host_pos) * base_facts.memory.layers[l].kv_bytes_per_pos;
  }
  entry.reserved_host_bytes = host_b;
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

PlanPricesManager::~PlanPricesManager() { stop(); }

void PlanPricesManager::start(BuildFn build_fn, int debounce_ms) {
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

void PlanPricesManager::stop() {
  if (!started_.exchange(false, std::memory_order_acq_rel)) return;
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  if (worker_.joinable()) worker_.join();
}

void PlanPricesManager::notify_state_changed(const plan::BakedState& baked, const plan::SpeedTable& speed,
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

bool PlanPricesManager::rebuild_now(const plan::BakedState& baked, const plan::SpeedTable& speed,
                                    const std::string& reason) {
  std::lock_guard<std::mutex> lock(mu_);
  return run_build_locked(baked, speed, reason);
}

void PlanPricesManager::record_build_metrics_locked(const BuildResult& res, double elapsed_ms) {
  metrics_.last_build_ms = elapsed_ms;
  metrics_.merged_candidates =
      (res.single ? res.single->merged_candidates.size() : 0) + (res.fused ? res.fused->candidates.size() : 0);
  metrics_.program_count =
      (res.single ? res.single->programs.size() : 0) + (res.fused ? res.fused->programs.size() : 0);
  metrics_.memory_bytes =
      (res.single ? res.single->memory_bytes() : 0) + (res.fused ? res.fused->memory_bytes() : 0);
}

void PlanPricesManager::record_lookup_sample(double ns) const noexcept {
  last_lookup_ns_.store(ns, std::memory_order_relaxed);
  double prev_worst = worst_lookup_ns_.load(std::memory_order_relaxed);
  while (ns > prev_worst && !worst_lookup_ns_.compare_exchange_weak(prev_worst, ns, std::memory_order_relaxed)) {
  }
  const uint64_t idx = lookup_count_.fetch_add(1, std::memory_order_relaxed);
  lookup_ring_[idx % kLookupRingSize].store(ns, std::memory_order_relaxed);
}

bool PlanPricesManager::run_build_locked(const plan::BakedState& baked, const plan::SpeedTable& speed,
                                         const std::string& reason) {
  if (!build_fn_) {
    ++metrics_.refusal_count;
    metrics_.last_refusal = "PlanPricesManager has no build callback";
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

void PlanPricesManager::publish_initial(const plan::BakedState& baked, std::shared_ptr<const plan::PlanPrices> single,
                                        std::shared_ptr<const plan::PlanPrices> fused, const std::string& reason,
                                        double build_ms) {
  std::lock_guard<std::mutex> lock(mu_);
  BuildResult res;
  res.ok = (single != nullptr);
  res.single = single;
  res.fused = fused;
  res.build_ms = build_ms;
  record_build_metrics_locked(res, build_ms);
  auto next = std::make_shared<Snapshot>();
  next->single = std::move(single);
  next->fused = std::move(fused);
  next->build_generation = ++metrics_.build_count;
  next->last_build_ms = build_ms;
  next->build_reason = reason;
  snapshot_.store(std::shared_ptr<const Snapshot>(std::move(next)), std::memory_order_release);
  last_built_baked_ = baked;
  has_last_built_state_ = true;
}

void PlanPricesManager::worker_loop() {
  std::unique_lock<std::mutex> lock(mu_);
  while (!stop_) {
    cv_.wait(lock, [this] { return stop_ || dirty_; });
    if (stop_) break;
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

std::shared_ptr<const PlanPricesManager::Snapshot> PlanPricesManager::snapshot() const {
  return snapshot_.load(std::memory_order_acquire);
}

std::shared_ptr<const plan::PlanPrices> PlanPricesManager::current_prices(plan::BatchKind kind) const {
  auto snap = snapshot_.load(std::memory_order_acquire);
  if (!snap) return nullptr;
  return (kind == plan::BatchKind::single) ? snap->single : snap->fused;
}

PlanPricesManager::PickUnitResult PlanPricesManager::lookup_unit(const plan::WorkKey& key,
                                                                 const plan::SplitInput& split_input,
                                                                 plan::PickScratch& scratch, plan::SessionKvState session_kv,
                                                                 const plan::PlanFacts* loan_facts,
                                                                 const plan::OffloadPlan* opened,
                                                                 bool can_change_residency) const {
  const auto t0 = std::chrono::steady_clock::now();
  PickUnitResult out;
  out.snapshot = snapshot_.load(std::memory_order_acquire);
  out.prices = out.snapshot
                   ? ((key.kind == plan::BatchKind::single) ? out.snapshot->single.get() : out.snapshot->fused.get())
                   : nullptr;
  if (!out.prices || !out.prices->valid) {
    out.picked = plan::PickedPlan{nullptr, plan::NoPlanReason::no_table};
  } else {
    const size_t load_candidates = split_input.uniform_decode_experts ? 0 : out.prices->candidates.size();
    scratch.generated_layouts.clear();
    if (can_change_residency && loan_facts && opened && scratch.own_row_room_bytes) {
      auto prices = plan::build_request_prefill_prices(*out.prices, *loan_facts, *opened, *scratch.own_row_room_bytes,
                                                     key, split_input, session_kv);
      if (prices) {
        out.request_prices = std::make_shared<plan::PlanPrices>(std::move(*prices));
        out.prices = out.request_prices.get();
      }
    }
    out.picked = plan::pick_offload_plan(*out.prices, key, split_input, scratch, session_kv);
    if (out.request_prices && out.prices->domain.collect_trace) {
      for (const auto& ev : scratch.evaluated) {
        if (!ev.plan || ev.candidate_index < 0 || size_t(ev.candidate_index) < load_candidates) continue;
        auto& layout = scratch.generated_layouts.emplace_back();
        layout.request_layout = *ev.plan;
        layout.width = ev.plan->rows_per_pass;
        layout.order = ev.plan->order;
        layout.resident_dense_layers = plan::plan_dense_layer_count(*ev.plan);
        for (const auto& layer : ev.plan->layers) layout.resident_experts_total += layer.resident_experts;
        layout.total_ms = ev.total_ms;
        layout.move_out_ms = ev.move_out_ms;
        layout.pass_ms = ev.pass_ms;
        layout.move_back_ms = ev.move_back_ms;
        layout.priced_ok = ev.ok;
        layout.missing = ev.missing;
      }
    }
    if (loan_facts && opened && scratch.own_row_room_bytes && out.prices->domain.collect_trace) {
      plan::trace_optimal_prefill_loans(*out.prices, *loan_facts, *opened, *scratch.own_row_room_bytes,
                                       key, split_input, session_kv, scratch);
    }
  }
  const auto t1 = std::chrono::steady_clock::now();
  out.lookup_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
  record_lookup_sample(out.lookup_ns);
  return out;
}

PlanPricesManager::PickUnitResult PlanPricesManager::lookup_unit(const plan::WorkKey& key,
                                                                 plan::PickScratch& scratch,
                                                                 bool decode_round,
                                                                 bool plain_decode_graph, plan::SessionKvState session_kv) const noexcept {
  const auto t0 = std::chrono::steady_clock::now();
  scratch.generated_layouts.clear();
  PickUnitResult out;
  out.snapshot = snapshot_.load(std::memory_order_acquire);
  out.prices = out.snapshot
                   ? ((key.kind == plan::BatchKind::single) ? out.snapshot->single.get() : out.snapshot->fused.get())
                   : nullptr;
  if (!out.prices || !out.prices->valid) {
    out.picked = plan::PickedPlan{nullptr, plan::NoPlanReason::no_table};
  } else {
    if (decode_round) {
      plan::SplitInput input;
      input.rules = out.prices->baked.split_rules;
      input.decode_round = true;
      input.plain_decode_graph = plain_decode_graph;
      out.picked = plan::pick_offload_plan(*out.prices, key, input, scratch, session_kv);
    } else {
      out.picked = plan::pick_offload_plan(*out.prices, key, scratch, session_kv);
    }
  }
  const auto t1 = std::chrono::steady_clock::now();
  out.lookup_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
  record_lookup_sample(out.lookup_ns);
  return out;
}

PlanPricesManager::Metrics PlanPricesManager::metrics() const {
  std::lock_guard<std::mutex> lock(mu_);
  Metrics m = metrics_;
  m.last_lookup_ns = last_lookup_ns_.load(std::memory_order_relaxed);
  m.lookup_worst_ns = worst_lookup_ns_.load(std::memory_order_relaxed);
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

PlanPricesManager::BuildResult PlanPricesManager::build_prices_from_plans(
    const plan::BakedState& baked, const std::vector<plan::OffloadPlan>& plans, const plan::PassPricer& pricer,
    const plan::MoveCost& moves, const plan::PlanDomain& single_domain, const plan::PlanDomain& fused_domain,
    std::span<const plan::LayerResidency> r0_residency, const std::string& reason,
    const plan::PassPricer* fused_pricer, const plan::MoveCost* fused_moves,
    const std::vector<plan::PlanTrafficOverlay>* overlays) {
  (void)baked;
  BuildResult out;
  const double t0 = os::now_ms();
  static const std::vector<plan::PlanTrafficOverlay> empty_ov;
  const auto& ov = overlays ? *overlays : empty_ov;
  std::string missing_single;
  auto single_opt = plan::PlanPrices::build(single_domain, plans, ov, pricer, moves, plan::choose, &missing_single,
                                            reason, nullptr, r0_residency, r0_residency);
  if (!single_opt) {
    out.ok = false;
    out.refusal_reason = missing_single.empty() ? "single PlanPrices::build refused" : missing_single;
    out.build_ms = std::max(0.0, os::now_ms() - t0);
    return out;
  }
  const plan::PassPricer& f_pricer = fused_pricer ? *fused_pricer : pricer;
  const plan::MoveCost& f_moves = fused_moves ? *fused_moves : moves;
  std::string missing_fused;
  auto fused_opt = plan::PlanPrices::build(fused_domain, plans, ov, f_pricer, f_moves, plan::choose, &missing_fused,
                                           reason, nullptr, r0_residency, r0_residency);
  if (!fused_opt) {
    out.ok = false;
    out.refusal_reason = missing_fused.empty() ? "fused PlanPrices::build refused" : missing_fused;
    out.build_ms = std::max(0.0, os::now_ms() - t0);
    return out;
  }
  out.single = std::make_shared<const plan::PlanPrices>(std::move(*single_opt));
  out.fused = std::make_shared<const plan::PlanPrices>(std::move(*fused_opt));
  out.build_ms = std::max(0.0, os::now_ms() - t0);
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

  auto apply_step_to_residency = [&](const plan::MoveStep& step) {
    if (step.layer < 0) return;
    if (size_t(step.layer) >= res.final_residency.size()) {
      res.final_residency.resize(size_t(step.layer) + 1);
    }
    auto& lr = res.final_residency[size_t(step.layer)];
    switch (step.action) {
      case plan::MoveStep::Action::drop_dense_layer: lr.dense_on_device = false; break;
      case plan::MoveStep::Action::bring_in_dense_layer: lr.dense_on_device = true; break;
      case plan::MoveStep::Action::drop_experts:
      case plan::MoveStep::Action::bring_in_experts: lr.resident_experts = step.to_experts; break;
      case plan::MoveStep::Action::alloc_row_buffers:
      case plan::MoveStep::Action::free_row_buffers: break;
    }
  };
  res.final_residency.resize(req.plan.layers.size());
  for (size_t l = 0; l < req.plan.layers.size(); ++l) {
    res.final_residency[l].dense_on_device = req.plan.layers[l].dense_on_device;
    res.final_residency[l].resident_experts = req.plan.layers[l].resident_experts;
  }

  bool moved_legacy = false;
  std::string out_quote_id;

  // 1. Run plan.moves_before strictly in order (no comparison to R0).
  if (ops_.execute_move_step) {
    for (const auto& step : req.plan.moves_before.steps) {
      const double t0 = now_fn();
      const ExecutorMoveOutcome mv = ops_.execute_move_step(step, req.plan, /*is_after=*/false);
      const double wall = std::max(0.0, now_fn() - t0);
      const double ms = mv.ms > 0.0 ? mv.ms : wall;
      res.executed_moves.push_back(ExecutedMoveRecord{step, false, mv});
      res.residency_calls.push_back(ExecutorResidencyCall{
          step.to_experts, mv.moved_bytes, mv.moved_pages, ms,
          (mv.valid && mv.status == plan::ApplyStatus::applied) ? 0 : 1, mv.quote_id, mv.status});
      if (!mv.valid || mv.status != plan::ApplyStatus::applied) {
        res.ok = false;
        res.needs_rebuild = true;
        res.refusal_reason =
            mv.reason.empty() ? "executor refused moves_before step" : ("executor refused moves_before step: " + mv.reason);
        return res;
      }
      apply_step_to_residency(step);
      res.actual_move_out_ms += ms;
      if (sink && mv.moved_bytes > 0 && ms > 0.0 &&
          (step.action == plan::MoveStep::Action::drop_experts ||
           step.action == plan::MoveStep::Action::bring_in_experts)) {
        LiveSample ls;
        ls.kind = LiveSample::Kind::residency_change;
        ls.residency_direction = (step.action == plan::MoveStep::Action::drop_experts)
                                     ? plan::ResidencySeries::Direction::shrink
                                     : plan::ResidencySeries::Direction::grow;
        ls.bytes = double(mv.moved_bytes);
        ls.min_ms = ms;
        ls.max_ms = ms;
        ls.sample_count = 1;
        sink->record_live_sample(std::move(ls));
      }
    }
  } else if (!req.plan.moves_before.steps.empty()) {
    if (!ops_.apply_move_out) {
      res.ok = false;
      res.needs_rebuild = true;
      res.refusal_reason = "executor refused move: L2-quoted apply_candidate unavailable";
      return res;
    }
    const double t0 = now_fn();
    const ExecutorMoveOutcome mv = ops_.apply_move_out(req.plan, req.return_fence_bytes);
    const double wall = std::max(0.0, now_fn() - t0);
    const double ms = mv.ms > 0.0 ? mv.ms : wall;
    const int tgt_exp = plan::plan_min_resident_experts(req.plan);
    res.residency_calls.push_back(ExecutorResidencyCall{
        tgt_exp, mv.moved_bytes, mv.moved_pages, ms,
        (mv.valid && mv.status == plan::ApplyStatus::applied) ? 0 : 1, mv.quote_id, mv.status});
    if (!mv.valid || mv.quote_id.empty() || mv.status != plan::ApplyStatus::applied) {
      res.ok = false;
      res.needs_rebuild = true;
      res.refusal_reason =
          mv.reason.empty() ? "executor refused residency move out: missing L2 quote or apply_candidate rejected"
                            : "executor refused residency move out: " + mv.reason;
      return res;
    }
    moved_legacy = true;
    out_quote_id = mv.quote_id;
    res.actual_move_out_ms = ms;
    if (sink && mv.moved_bytes > 0 && ms > 0.0) {
      LiveSample ls;
      ls.kind = LiveSample::Kind::residency_change;
      const bool has_drop = std::any_of(req.plan.moves_before.steps.begin(), req.plan.moves_before.steps.end(),
                                        [](const plan::MoveStep& s) {
                                          return s.action == plan::MoveStep::Action::drop_experts;
                                        });
      ls.residency_direction =
          has_drop ? plan::ResidencySeries::Direction::shrink : plan::ResidencySeries::Direction::grow;
      ls.bytes = double(mv.moved_bytes);
      ls.min_ms = ms;
      ls.max_ms = ms;
      ls.sample_count = 1;
      sink->record_live_sample(std::move(ls));
    }
  }

  // 2. Run passes as split.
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
      if (ops_.execute_move_step) {
        for (const auto& step : req.plan.moves_after.steps) {
          (void)ops_.execute_move_step(step, req.plan, /*is_after=*/true);
        }
      } else if (moved_legacy && ops_.settle_move_back) {
        (void)ops_.settle_move_back(out_quote_id);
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

  // 3. Run plan.moves_after strictly in order.
  if (ops_.execute_move_step) {
    for (const auto& step : req.plan.moves_after.steps) {
      const double t0 = now_fn();
      const ExecutorMoveOutcome back = ops_.execute_move_step(step, req.plan, /*is_after=*/true);
      const double wall = std::max(0.0, now_fn() - t0);
      const double ms = back.ms > 0.0 ? back.ms : wall;
      res.executed_moves.push_back(ExecutedMoveRecord{step, true, back});
      res.residency_calls.push_back(ExecutorResidencyCall{
          step.to_experts, back.moved_bytes, back.moved_pages, ms,
          (back.valid && back.status == plan::ApplyStatus::applied) ? 0 : 1, back.quote_id, back.status});
      if (!back.valid || back.status != plan::ApplyStatus::applied) {
        res.ok = false;
        res.needs_rebuild = true;
        res.refusal_reason =
            back.reason.empty() ? "executor refused moves_after step"
                                : "executor refused moves_after step: " + back.reason;
        return res;
      }
      apply_step_to_residency(step);
      res.actual_move_back_ms += ms;
      if (sink && back.moved_bytes > 0 && ms > 0.0 &&
          (step.action == plan::MoveStep::Action::drop_experts ||
           step.action == plan::MoveStep::Action::bring_in_experts)) {
        LiveSample ls;
        ls.kind = LiveSample::Kind::residency_change;
        ls.residency_direction = (step.action == plan::MoveStep::Action::drop_experts)
                                     ? plan::ResidencySeries::Direction::shrink
                                     : plan::ResidencySeries::Direction::grow;
        ls.bytes = double(back.moved_bytes);
        ls.min_ms = ms;
        ls.max_ms = ms;
        ls.sample_count = 1;
        sink->record_live_sample(std::move(ls));
      }
    }
  } else if (!req.plan.moves_after.steps.empty()) {
    if (!ops_.settle_move_back) {
      res.ok = false;
      res.needs_rebuild = true;
      res.refusal_reason = "executor refused return move: settle_return unavailable";
      return res;
    }
    const double t0 = now_fn();
    const ExecutorMoveOutcome back = ops_.settle_move_back(out_quote_id);
    const double wall = std::max(0.0, now_fn() - t0);
    const double ms = back.ms > 0.0 ? back.ms : wall;
    const int ret_exp = !req.plan.moves_after.steps.empty() ? req.plan.moves_after.steps.back().to_experts : 0;
    res.residency_calls.push_back(ExecutorResidencyCall{
        ret_exp, back.moved_bytes, back.moved_pages, ms,
        (back.valid && back.status == plan::ApplyStatus::applied) ? 0 : 1, back.quote_id, back.status});
    if (!back.valid || back.quote_id.empty() || back.status != plan::ApplyStatus::applied) {
      res.ok = false;
      res.needs_rebuild = true;
      res.refusal_reason =
          back.reason.empty() ? "executor refused residency return: missing L2 quote or settle_return rejected"
                              : "executor refused residency return: " + back.reason;
      return res;
    }
    res.actual_move_back_ms = ms;
    if (sink && back.moved_bytes > 0 && ms > 0.0) {
      LiveSample ls;
      ls.kind = LiveSample::Kind::residency_change;
      const bool has_drop = std::any_of(req.plan.moves_after.steps.begin(), req.plan.moves_after.steps.end(),
                                        [](const plan::MoveStep& s) {
                                          return s.action == plan::MoveStep::Action::drop_experts;
                                        });
      ls.residency_direction =
          has_drop ? plan::ResidencySeries::Direction::shrink : plan::ResidencySeries::Direction::grow;
      ls.bytes = double(back.moved_bytes);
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
