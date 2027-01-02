// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The decode layout a reply's rounds run on: solved or found bound, and moved where the routes say it pays.
#include "core/exec/generation.h"

#include <algorithm>
#include <mutex>
#include <utility>

#include "core/exec/unified_session_capacity.h"
#include "core/os/log.h"

namespace flyx {

bool Generation::require_decode_home(const char* fallback_err, std::optional<plan::PromptTransfers> prompt) {
  std::string dec_err;
  bool dec_oom = false;
  if (ensure_decode_home(&dec_err, &dec_oom, prompt)) return true;
  if (dec_err.empty() && fallback_err) dec_err = fallback_err;
  return fail(std::move(dec_err), false, dec_oom);
}

plan::WorkBatch Generation::unified_work_batch(int rows, int64_t pos_begin, bool is_decode_round) const {
  // The bound geometry is the loop's (sync_session never replaces it), so the gate is the binding's own; the capacity
  // is the session's actual layout, read from the session (no backend ask).
  return unified_session_work_batch(
      e_->make_unified_work_batch(rows, pos_begin, is_decode_round, s_->plan_session_id()),
      unified_loop_.bound_model().session.kv_geometry.get(), s_->capacity());
}

interfaces::SessionBinding unified_session_binding(Engine& e, const Session& s, int pos_begin) {
  interfaces::SessionBinding sb;
  sb.session_id = s.plan_session_id();
  sb.pos_begin = pos_begin;
  sb.kv_format = e.options().kv_format();
  sb.kv_draft = e.uses_kv_indexer();
  sb.speculation = e.has_drafter();
  sb.expert_group_size = e.default_expert_group_size();
  // The geometry the session's sequence was made with, frozen there (null: the static sizing); never asked again
  // here.  Bound only on the unified manifest load, whose manifests are sized from it: any other load keeps the
  // static sizing (its sessions carry no geometry), even where the unified loop runs on it.
  sb.kv_geometry = e.unified_manifest_load() ? s.kv_geometry() : nullptr;
  // A bound geometry sizes every manifest from the session's own layout, so the binding asks for that layout's
  // capacity (Session::capacity()), not the engine's; no geometry keeps the engine's (the static sizing).
  sb.context_cap = unified_session_context_cap(sb.kv_geometry.get(), s.capacity(), e.options().max_ctx);
  return sb;
}

void Generation::unified_bind_session(int pos_begin) {
  unified_loop_.bind(e_->make_unified_loop_context(s_->plan_session_id(), n_),
                     unified_session_binding(*e_, *s_, pos_begin));
  unified_active_ = true;
  unified_prefill_pass_shape_ = {};
  prefill_schedule_.clear();
  timed_pass_.reset();
  solved_pass_.reset();
  unified_decode_replan_at_ = -1;
  unified_decode_bucket_pos_ = 0;
  unified_replan_due_ = rehome_for_move_ = false;
  bound_prompt_.reset();
  heat_ledger_.routes = {};
  heat_ledger_.pending_transfer_ms.reset();
}

bool Generation::ensure_batch_decode_home(std::string* err, bool* oom) {
  if (oom) *oom = false;
  if (!unified_active_) return true;
  std::lock_guard<std::recursive_mutex> rlock(e_->resource_plan_mu());
  const int64_t live_pos =
      std::max<int64_t>({int64_t(pos_), int64_t(s_->state_pos()), int64_t(s_->tokens().size()), 1});
  if (unified_decode_bucket_pos_ > 0 && !unified_replan_due_ && !heat_ledger_.pending_transfer_ms &&
      unified_decode_replan_at_ > 0 && live_pos < unified_decode_replan_at_ &&
      e_->plan_allocator().active_phase() == 1 &&
      e_->plan_allocator().has_active_decode_session(s_->plan_session_id())) {
    if (const auto prep = unified_loop_.try_steady_decode_launch(
            unified_work_batch(1, unified_decode_bucket_pos_, true));
        prep && prep->ok && prep->already_active) {
      e_->note_resource_phase(prep->phase);
      return true;
    }
  }
  return ensure_decode_home(err, oom);
}

void Generation::forget_round_times() {
  can_time_round_ = false;
  if (e_->generations() > 1 || result_.usage.rounds == 0) return;
  e_->round_costs().layout_changed();
  e_->lookup_costs().layout_changed();
  s_->rounds().layout_changed();
}

plan::DecodeHome Generation::decode_home(int64_t live_pos) {
  return {.beside = std::max(0, e_->generations() - 1),
          .move_waits = move_waits_,
          .ended = ended(),
          .budget = req_.shows_output() ? std::max(0, max_new_ - emitted_) : 0,
          .request = [this, live_pos] {
            decide_anew();  // exclude layout solves from the host turn, but keep ordinary memory polls
            return unified_loop_.plan_request(unified_work_batch(1, live_pos, true));
          },
          .objective = objective_,
          .first_output_shown = shown(),
          .given = emitted_};
}

bool Generation::ensure_decode_home(std::string* err, bool* oom, std::optional<plan::PromptTransfers> prompt) {
  if (oom) *oom = false;
  if (!unified_active_) return true;  // no resource plans to publish: rounds run under the load's plan
  std::lock_guard<std::recursive_mutex> rlock(e_->resource_plan_mu());
  const int64_t live_pos =
      std::max<int64_t>({int64_t(pos_), int64_t(s_->state_pos()), int64_t(s_->tokens().size()), 1});
  if (prompt && prefill_schedule_.epoch != e_->plan_allocator().epoch()) prompt.emplace();
  // Decoding may move to another decode layout (UnifiedPlanner::weigh_decode_layouts: the one for the sessions decoding
  // together, the one another kind of round is fastest in); the work below is then solved for it, never taken from the
  // bound layout's, which the bound launch knows by its rounds' width alone.
  auto home = decode_home(live_pos);
  home.prompt = prompt;
  const plan::MoveTiming timing = e_->weigh_decode_layouts(std::move(home), &preparation_);
  move_waits_ = timing == plan::MoveTiming::once_shown;
  const bool moved = timing == plan::MoveTiming::now;
  const plan::WorkBatch dec_work = unified_work_batch(1, live_pos, true);
  if (std::exchange(bound_prompt_, std::nullopt) && !moved && !e_->device_budget_moved()) {
    if (const auto kept = unified_loop_.try_bound_decode_launch(dec_work); kept && kept->ok && kept->already_active) {
      e_->note_resource_phase(kept->phase);
      unified_decode_bucket_pos_ = live_pos;
      unified_decode_replan_at_ = dec_work.decode_replan_at();
      unified_replan_due_ = rehome_for_move_ = false;
      return true;
    }
  }
  if (e_->generations() <= 1) e_->release_unified_prefill_plan();
  // A home already active is the allocator's fast path (no publish).
  const exec::PreparedStep prep = unified_loop_.prepare_step(dec_work);
  if (!prep.ok) {
    if (err) *err = prep.error;
    if (oom) *oom = exec::is_backend_oom(prep.failure);
    return false;
  }
  e_->note_resource_phase(prep.allocated.phase);
  memory_moved_ = memory_moved_ || e_->device_budget_moved();
  e_->decode_home_solved();
  unified_decode_bucket_pos_ = live_pos;
  unified_decode_replan_at_ = dec_work.decode_replan_at();
  unified_replan_due_ = rehome_for_move_ = false;
  if (heat_ledger_.pending_transfer_ms) {
    unified_loop_.observe_rebalance(*heat_ledger_.pending_transfer_ms, prep);
    heat_ledger_.pending_transfer_ms.reset();
  }
  if (!prep.allocated.already_active) {
    // A real layout publish (e.g. mid-decode expert rebalance) stalled the stream and invalidated CUDA graphs; never
    // bill the next round across it, and drop stale pre-rebalance observations so every width re-measures cleanly,
    // each keeping the context growth its rounds measured (RoundCosts::layout_changed): a tree read slow at a long
    // context is not priced at its short-context load again.
    forget_round_times();
  }
  if (e_->options().verbose && !prep.allocated.already_active) {
    int min_exp = INT32_MAX, max_exp = 0, dense_gpu = 0, n_layers = 0, cpu_cold_layers = 0;
    for (size_t li = 1; li + 1 < prep.plan.layers.size(); ++li) {
      ++n_layers;
      if (prep.plan.layers[li].dense_on_device) ++dense_gpu;
      if (prep.plan.layers[li].cold_on_cpu) ++cpu_cold_layers;
      min_exp = std::min(min_exp, prep.plan.layers[li].resident_experts);
      max_exp = std::max(max_exp, prep.plan.layers[li].resident_experts);
    }
    if (min_exp == INT32_MAX) min_exp = 0;
    const auto& lays = prep.plan.layers;
    log::info("flyx: unified decode layout (pos=%lld, kv=%s, cold=%s): %d/%d dense, embed %s, head %s, "
              "experts/layer %d..%d, held=%.1f MiB (sessions' graph room %.1f MiB of it), plan=%.1f ms, alloc=%.1f ms",
              (long long)live_pos,
              unified_decode_kv_label(prep.plan.kv_indexed,
                                      unified_loop_.bound_model().session.kv_geometry.get()),
              cpu_cold_layers > 0 ? "cpu" : "gpu_host_read", dense_gpu, n_layers,
              lays.size() > 1 && lays.front().dense_on_device ? "GPU" : "host",
              lays.size() > 1 && lays.back().dense_on_device ? "GPU" : "host", min_exp, max_exp,
              double(prep.plan.held_peak_bytes) / double(1ull << 20),
              double(prep.plan.lent_graph_bytes) / double(1ull << 20), prep.plan_ms, prep.allocate_ms);
  }
  return true;
}

bool Generation::settle_next_home() {
  decide_anew();
  std::lock_guard<std::recursive_mutex> lock(e_->resource_plan_mu());
  if (heat_ledger_.pending_transfer_ms) {
    // Refit on all completed routes only after the policy has paid for itself out of sample.
    if (heat_ledger_.routes.generation_epoch == e_->generation_epoch() &&
        heat_ledger_.routes.layout_epoch == e_->plan_allocator().epoch())
      (void)e_->ingest_router_hits(/*is_decode=*/true, /*mid_decode=*/true);
    else
      heat_ledger_.pending_transfer_ms.reset();
  }
  // A home for a waiting move alone keeps the routes the next heat check compares with: they stay true where the
  // layout stays, and where it moves its epoch tells them apart (DecodeRoutes::since).
  if (!rehome_for_move_) heat_ledger_.routes = {};
  return require_decode_home();
}

void Generation::check_home() {
  const int64_t live_pos = std::max<int64_t>(int64_t(s_->state_pos()), int64_t(s_->tokens().size()));
  if (unified_decode_replan_at_ > 0 && live_pos >= unified_decode_replan_at_) {
    unified_replan_due_ = true;
    rehome_for_move_ = false;
  } else if (e_->poll_decode_memory([&] { return decode_home(std::max<int64_t>({live_pos, pos_, 1})); },
                                   preparation_, shown_noted_)) {
    memory_moved_ = unified_replan_due_ = true;
    rehome_for_move_ = false;
  } else if (e_->unified_planner().heat_check_due(&heat_ledger_, {.emitted = emitted_,
                                                                  .max_new = max_new_,
                                                                  .rounds = result_.usage.rounds,
                                                                  .batched = batched_,
                                                                  .replan_due = unified_replan_due_})) {
    check_heat_rebalance();
    decide_anew();
  }
}

void Generation::check_heat_rebalance() {
  std::lock_guard<std::recursive_mutex> lock(e_->resource_plan_mu());
  const plan::HeatCheckAt at{.emitted = emitted_, .max_new = max_new_, .rounds = result_.usage.rounds};
  const int64_t live_pos =
      std::max<int64_t>({int64_t(pos_), int64_t(s_->state_pos()), int64_t(s_->tokens().size()), 1});
  const plan::HeatCheckChoice check =
      e_->check_heat_rebalance(&heat_ledger_, at, unified_loop_, unified_work_batch(1, live_pos, true));
  const plan::RebalanceEval& ev = check.eval;
  if (ev.worth_swapping) unified_replan_due_ = true;
  if (e_->options().verbose && ev.added_experts >= plan::kRebalanceLeastExperts) {
    log::info("flyx: ski-rental mid-decode %s at tok=%d (round=%d, +%d/-%d experts, %.1f MiB, "
              "hit %.2f%%->%.2f%%, save=%.2f ms/round vs swap=%.1f ms, elapsed=%.0f r, rem<=%.0f r, validated=%.1f ms)",
              ev.worth_swapping ? "rebalance triggered" : "check skipped", at.emitted, at.rounds,
              ev.added_experts, ev.evicted_experts, double(ev.added_bytes) / double(1ull << 20),
              100.0 * ev.cur_hit_rate, 100.0 * ev.new_hit_rate, ev.saving_per_round_ms,
              ev.swap_cost_ms, check.elapsed_rounds, check.rounds_left, ev.validated_ms);
  }
}

}  // namespace flyx
