// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The room every session keeps for prompt passes on the bound decode layout: how wide a pass is worth it
// (Engine::priced_bound_pass_rows).  The rules are core/plan/bound_pass_stage.h's; here the layouts they compare are
// solved and priced for the model loaded.
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/plans.h"
#include "core/os/log.h"
#include "core/os/os.h"
#include "core/plan/bound_pass_stage.h"
#include "core/plan/resource_walk.h"

namespace flyx {

class Engine::BoundPassPricer {
 public:
  BoundPassPricer(Engine& engine, const plan::UnifiedPlan& decode, const interfaces::BoundModelTree* bound_model,
                  int64_t post_ctx)
      : e_(engine),
        decode_(decode),
        bound_model_(bound_model),
        post_ctx_(post_ctx),
        budgets_(*engine.steady_decode_budgets_),
        loop_(engine.make_unified_loop_context()),
        full_ctx_(std::max(engine.opt_.max_ctx, 1)),
        full_rows_(std::min(full_ctx_, kFullRows)) {}

  int settle() {
    without_ = e_.full_session_.layout;
    without_.bound_pass_rows = 0;
    if (e_.api_->seq_size(e_.bm_, &without_, &size_) != 0) return 0;
    promise_ = session_promise();
    rate_rounds();
    if (e_.publish_overhead_.observed_swaps == 0) own_planner_.emplace();
    const plan::DecodedTokenPrice base = token_price(decode_, kStart);
    // No pass is wider than an explicit prefill_chunk, one on the bound layout neither.
    const int widest = std::min(
        e_.opt_.prefill_chunk > 0 ? e_.prefill_chunk_ : INT_MAX,
        prefill_pass_rows_cap(std::min(e_.backend_max_prefill_rows(), full_ctx_), e_.load_kv_geometry_.get().get()));
    // Widths from two rounds' rows, doubling.
    for (int rows = 2 * FLYX_MAX_ROWS; rows <= widest && quote(rows); rows *= 2) {}
    const int rows = plan::settle_bound_pass_rows(
        quotes_, base.ms, kTokens, [this](size_t i) { return full_token_extra_ms(i); },
        [this](size_t i) { return narrows_full_prompt(i); });
    if (e_.opt_.verbose) report(rows, base);
    return rows;
  }

 private:
  static constexpr int kTokens = plan::DecodeLayoutAmortization{}.bound_pass_tokens;
  static constexpr int kStart = 64;  // the context a layout solved at the start of a session is priced at
  // Of a prompt that fills the served context the last kFullRows rows are solved, where the K/V is largest, and each
  // solve is bounded: a longer prompt has a manifest and a walk more for every pass, and where the host's RAM holds it
  // at no width, the search goes on to ever narrower passes.  A prompt unsolved within the bound counts as one that
  // fits at no width.
  static constexpr int kFullRows = 262144;
  static constexpr size_t kFullWalks = 1024, kFullStayPasses = 256;

  // What a width's quote was made from.
  struct Quoted {
    plan::PlanRequest round;     // the decode layout's, solved with the width's room kept
    uint64_t session_bytes = 0;  // that room, a session
    double publish_ms = 0.0;
    plan::OwnLayoutExtras own;  // what the prompt's own layout costs beside its publishes
  };

  // Every session keeps the room, and it never takes what the full-context sessions the load holds without it need:
  // priced for those sessions or the ones the decode layouts are solved for, the more.
  plan::BoundPassSessionPromise session_promise() const {
    const int limit = e_.sessions_.limit();
    plan::BoundPassSessionPromise p;
    p.decode_budget = budgets_.device_bytes;
    p.held_bytes = decode_.held_peak_bytes;
    p.holds_every_weight = plan::holds_every_weight(decode_);
    p.session_bytes = size_.device;
    p.bill_bytes = plan::session_device_bill(size_, true);
    p.committed_sessions = std::max(1, e_.sessions_.committed());
    p.decode_sessions = limit == 0 ? 2 : std::max(1, limit);
    p.ceiling = limit > 0 ? limit : kDefaultSessions;
    return p;
  }
  uint64_t sessions() const { return uint64_t(std::max(promise_.full_sessions(), promise_.decode_sessions)); }

  // The tokens the sessions' acceptance expects of each round plan (a tree rated as none); empty: none drafts.
  void rate_rounds() {
    const auto& plans = e_.plans_;
    if (std::none_of(plans.drafters.begin(), plans.drafters.end(), [](int d) { return d >= 0; })) return;
    for (size_t i = 0; i < plans.widths.size(); ++i)
      round_tokens_.push_back(plans.drafter_trees[i] ? 0.0
                                                     : SpecController::layout_tokens(e_.prices_.tokens,
                                                                                     plans.drafters[i],
                                                                                     plans.widths[i]));
  }

  // What a decoded token costs on a layout.  Where no round plan drafts, the round the solve prices.  A drafter's
  // rounds run at the width the speculation chooser picks and give more than a token each, where the solve prices one
  // round at the expected width (WorkBatch::round_width's verify rows and draft steps): the layout's round plans
  // priced as the chooser starts from them (price_layout_rounds: each plan's verify rows and draft steps, the
  // drafters' reads where the layout keeps them), at round_tokens_, the round giving the most tokens a millisecond.  On
  // its residents, without the expert cache: a cache layer without heat is priced blind to how many experts it holds
  // (cache_serves), and what the room costs is the residents it takes.
  plan::DecodedTokenPrice token_price(const plan::UnifiedPlan& layout, int context) const {
    plan::DecodedTokenPrice p;
    if (!round_tokens_.empty() && layout.manifest)
      p = plan::decoded_token_price(e_.price_layout_rounds(layout, *layout.manifest, context, /*cache_layers=*/{}).ms,
                                    round_tokens_);
    if (p.round < 0) p.ms = layout.exec_ms;
    return p;
  }

  // The width's quote; false: neither this width nor a wider one can be kept.
  bool quote(int rows) {
    flyx_seq_layout with = without_;
    with.bound_pass_rows = rows;
    flyx_seq_size size{};
    if (e_.api_->seq_size(e_.bm_, &with, &size) != 0) return false;
    const uint64_t bill = plan::session_device_bill(size, true);
    // Nothing more: the backend keeps no room for such passes (no paged runtime, or no such passes at all).
    if (bill <= promise_.bill_bytes) return false;
    Quoted q;
    q.session_bytes = bill - promise_.bill_bytes;
    const std::optional<uint64_t> room_budget = promise_.budget_with_room(q.session_bytes);
    if (!room_budget) return false;
    plan::PrefillBudgets budgets = budgets_;
    budgets.device_bytes = *room_budget;
    // The rounds' pageable expert stage covers such a pass's routed groups (WorkBatch::bound_pass_rows).
    plan::WorkBatch work = e_.make_unified_work_batch(1, 0, true);
    work.bound_pass_rows = rows;
    q.round = request(work, budgets);
    const plan::UnifiedPlan kept = e_.unified_planner_.solve_decode_layout(q.round, post_ctx_, /*use_cache=*/false);
    if (!kept.ok) return false;
    plan::PlanRequest pass = q.round;
    pass.work = e_.make_unified_work_batch(rows, 0, false);
    pass.work.bound_pass_rows = rows;
    if (own_planner_) time_own_layout(&pass, &q.own);
    q.publish_ms = pass.publish_overhead_ms;

    plan::BoundPassWidthQuote quote;
    quote.rows = rows;
    quote.device_bytes = q.session_bytes * sessions();
    quote.token_ms = token_price(kept, kStart).ms;
    if (const auto saved = plan::bound_pass_saving_ms(kept, pass, rows)) quote.saved_ms = *saved + q.own.ms();
    quotes_.push_back(quote);
    quoted_.push_back(std::move(q));
    return true;
  }

  plan::PlanRequest request(const plan::WorkBatch& work, const plan::PrefillBudgets& budgets) const {
    plan::PlanRequest req = exec::make_plan_request(loop_, bound_model_, work);
    req.state = exec::snapshot_runtime_state(loop_, work);
    req.state.budgets = req.state.decode_budgets.emplace(budgets);
    return req;
  }

  // Before any publish has run, what one costs past its copies (exec::PublishOverhead) is timed here: solving a
  // prompt's own layout, with the decode layout it returns to, is what the two publishes solve.  Each width's is the
  // median of three solves from nothing (the solved layouts dropped, the manifests kept), so that the same load keeps
  // the same width.  On a planner of its own, its manifests built first by a narrower pass, so that the engine's caches
  // keep only what its rounds solve; the prompt's own layout solved as without the room (the whole budget, no bound
  // layout borrowed).  A publish timed so leaves out its mapping: what the prompt's own layout maps past the decode
  // layout is priced beside it (plan::own_layout_vmm_ms); one observed has it in.  Its move back to the decode layout
  // is the planner's price of that layout.
  void time_own_layout(plan::PlanRequest* pass, plan::OwnLayoutExtras* extras) {
    plan::PlanRequest own = *pass;
    own.work.bound_pass_rows = 0;
    own.state.active_phase = 0;
    own.state.budgets = own.state.decode_budgets.emplace(budgets_);
    if (quotes_.empty()) {
      plan::PlanRequest first = own;
      first.work = e_.make_unified_work_batch(FLYX_MAX_ROWS, 0, false);
      (void)own_planner_->plan(first);
    }
    std::vector<double> solves_ms;
    plan::UnifiedPlan layout;
    for (int i = 0; i < 3; ++i) {
      own_planner_->clear_cache();
      const double t0 = os::now_ms();
      layout = own_planner_->plan(own);
      if (!layout.ok) return;
      solves_ms.push_back(os::now_ms() - t0);
    }
    pass->publish_overhead_ms = plan::publish_from_solves_ms(std::move(solves_ms));
    if (const auto& vmm = e_.resource_vmm_cost_; vmm && vmm->granule_bytes > 0)
      extras->maps_ms = plan::own_layout_vmm_ms(
          plan::walk_device_need(layout.walk_result), plan::walk_device_need(decode_.walk_result), vmm->granule_bytes,
          vmm->map_ms_per_granule + vmm->access_ms_per_granule + vmm->unmap_ms_per_granule);
    extras->move_back_ms = layout.move_to_decode_ms;
  }

  // ---- the end of the served context ----
  // With a width's room and without any: a decoded token on the decode layout there, and the passes of a prompt that
  // fills it.  The K/V a session maps outside the manifest as it grows (the MTP layer's, `demand_device`) comes off the
  // budgets too: at the start of a session it is empty, and no session is open here to report it.
  static plan::PrefillBudgets less(plan::PrefillBudgets b, uint64_t bytes) {
    if (b.device_bytes > 0) b.device_bytes = b.device_bytes > bytes ? b.device_bytes - bytes : 1;  // 0: unbounded
    return b;
  }

  double full_token_ms(plan::PlanRequest round) {
    round.state.budgets = less(round.state.budgets, size_.demand_device);
    round.state.decode_budgets = round.state.budgets;
    const plan::UnifiedPlan layout = e_.unified_planner_.solve_decode_layout(round, full_ctx_, /*use_cache=*/false);
    return layout.ok ? token_price(layout, full_ctx_).ms : std::numeric_limits<double>::infinity();
  }
  double full_token_extra_ms(size_t i) {
    if (!bare_token_ms_) {
      plan::PlanRequest bare = quoted_[i].round;
      bare.work.bound_pass_rows = 0;
      bare.state.budgets = budgets_;
      bare_token_ms_ = full_token_ms(std::move(bare));
    }
    return std::isfinite(*bare_token_ms_) ? full_token_ms(quoted_[i].round) - *bare_token_ms_ : 0.0;
  }

  // The passes of a prompt that fills the context, `room` device bytes kept for passes of `rows` rows, solved as the
  // loop solves one, on a planner of its own (the engine's caches keep only what its rounds solve).
  std::optional<plan::HandPlanShape> full_prompt(int rows, uint64_t room, const plan::PrefillBudgets& decode_budgets) {
    const int chunk = e_.opt_.prefill_chunk > 0 ? e_.prefill_chunk_ : 0;  // explicit: no sub-batch is wider
    plan::WorkBatch work = e_.make_unified_work_batch(full_rows_, full_ctx_ - full_rows_, false);
    work.bound_pass_rows = rows;
    plan::PlanRequest req = exec::make_plan_request(loop_, bound_model_, work);
    req.state = exec::snapshot_runtime_state(loop_, work);
    req.state.active_phase = 0;
    req.prefill_policy.max_walks = kFullWalks;
    req.prefill_policy.max_stay_passes = kFullStayPasses;
    if (chunk > 0) req.state.max_prefill_rows = std::min(req.state.max_prefill_rows, chunk);
    const uint64_t taken = room + size_.demand_device;
    req.state.budgets = less(req.state.budgets, taken);
    req.state.decode_budgets = less(decode_budgets, size_.demand_device);
    req.budget_for_shape = [live = req.budget_for_shape,
                            taken](const plan::HandPlanShape& shape) -> std::optional<plan::PrefillBudgets> {
      const auto b = live(shape);
      return b ? std::optional(less(*b, taken)) : std::nullopt;
    };
    const plan::UnifiedPlan prompt = full_planner_.plan(req);
    if (!prompt.ok) return std::nullopt;
    plan::HandPlanShape shape = prompt.shape;
    if (chunk > 0) shape.pass_rows = std::min(shape.pass_rows > 0 ? shape.pass_rows : full_rows_, chunk);
    return shape;
  }
  bool narrows_full_prompt(size_t i) {
    if (!bare_prompt_) bare_prompt_ = full_prompt(0, 0, budgets_);
    if (!bare_prompt_) return false;
    const auto prompt = full_prompt(quotes_[i].rows,
                                    quoted_[i].session_bytes * uint64_t(promise_.committed_sessions),
                                    quoted_[i].round.state.budgets);
    return !prompt || plan::narrower_prompt_passes(*prompt, *bare_prompt_, full_rows_);
  }

  void report(int rows, const plan::DecodedTokenPrice& base) const {
    std::string table;
    for (size_t i = 0; i < quotes_.size(); ++i) {
      const auto& q = quotes_[i];
      char one[280];
      std::snprintf(one, sizeof one,
                    "%s%d rows: %.1f MiB, a token %.3f ms, saves %s (a publish %.1f ms, maps %.1f ms, the move back "
                    "%.1f ms)%s",
                    table.empty() ? "" : "; ", q.rows, double(q.device_bytes) / 1048576.0, q.token_ms,
                    q.saved_ms ? (std::to_string(int(*q.saved_ms + 0.5)) + " ms").c_str() : "(not on the layout)",
                    quoted_[i].publish_ms, quoted_[i].own.maps_ms, quoted_[i].own.move_back_ms,
                    q.narrows_prompt ? ", narrows a full context's prompt" : "");
      table += one;
    }
    char by[96] = "the solve's round";
    if (base.round >= 0)
      std::snprintf(by, sizeof by, "round %s: %.2f tokens", e_.round_name(size_t(base.round)).c_str(),
                    round_tokens_[size_t(base.round)]);
    log::info("flyx: prompt passes on the bound decode layout: room for %d rows in each of %llu sessions (%d at full "
              "context without it; a token %.3f ms without it (%s), weighed over %d tokens): %s",
              rows, static_cast<unsigned long long>(sessions()), promise_.full_sessions(), base.ms, by, kTokens,
              table.empty() ? "no width priced" : table.c_str());
  }

  Engine& e_;
  const plan::UnifiedPlan& decode_;  // the load's decode layout, solved with no room kept
  const interfaces::BoundModelTree* const bound_model_;
  const int64_t post_ctx_;
  const plan::PrefillBudgets budgets_;
  const exec::LoopContext loop_;
  const int full_ctx_, full_rows_;
  flyx_seq_layout without_{};  // a session that keeps no room, and its size
  flyx_seq_size size_{};
  plan::BoundPassSessionPromise promise_;
  std::vector<double> round_tokens_;
  std::optional<plan::UnifiedPlanner> own_planner_;  // time_own_layout's; none where a publish has been observed
  std::vector<plan::BoundPassWidthQuote> quotes_;
  std::vector<Quoted> quoted_;  // of each quote
  plan::UnifiedPlanner full_planner_;
  std::optional<double> bare_token_ms_;  // full_token_ms and full_prompt without the room
  std::optional<plan::HandPlanShape> bare_prompt_;
};

int Engine::priced_bound_pass_rows(const plan::UnifiedPlan& decode, const interfaces::BoundModelTree* bound_model,
                                   int64_t post_ctx) {
  if (!api_->seq_size || !decode.ok || !steady_decode_budgets_ || !model_) return 0;
  std::lock_guard<std::recursive_mutex> lock(resource_plan_mu());
  return BoundPassPricer(*this, decode, bound_model, post_ctx).settle();
}

bool Engine::keep_bound_pass_rows(int rows, std::string* err) {
  if (rows > 0) {
    // None where the backend's sessions keep no room for such passes: a session's bill the same with it (seq_size).
    std::lock_guard lock(session_mu_);
    const auto bill = [&](int room) {
      flyx_seq_layout layout = full_session_.layout;
      layout.bound_pass_rows = room;
      flyx_seq_size size{};
      return api_->seq_size(bm_, &layout, &size) == 0 ? plan::session_device_bill(size, true) : 0;
    };
    if (bill(rows) <= bill(0)) rows = 0;
  }
  if (rows > prefill_chunk_ && !plans_.bound &&
      plan::lower_bound_prefill(api_, bm_, *model_, rows, &plans_.bound) != 0) {
    const char* detail = api_->last_error ? api_->last_error() : nullptr;
    plans_.bound = nullptr;
    return *err = std::string("bound prefill plan: ") + (detail && *detail ? detail : "refused"), false;
  }
  std::lock_guard lock(session_mu_);
  if (full_session_.layout.bound_pass_rows != rows) {
    const int was = std::exchange(bound_pass_rows_, rows);
    if (!take_context(opt_.max_ctx, err)) return bound_pass_rows_ = was, false;
  }
  return true;
}

}  // namespace flyx
