// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The room every session keeps for prompt passes on the bound decode layout. The engine supplies the session bills,
// plan requests and solve times to UnifiedPlanner::bound_pass_room and applies the width it chooses.
#include <algorithm>
#include <climits>
#include <cstdio>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <utility>

#include "core/exec/engine.h"
#include "core/exec/plans.h"
#include "core/os/log.h"
#include "core/os/os.h"
#include "core/plan/budget.h"
#include "core/plan/unified_planner.h"

namespace flyx {

int Engine::priced_bound_pass_rows(const plan::UnifiedPlan& decode, const interfaces::BoundModelTree* bound_model,
                                   int64_t post_ctx) {
  if (!api_->seq_size || !decode.ok || !steady_decode_budgets_ || !model_) return 0;
  std::lock_guard<std::recursive_mutex> lock(resource_plan_mu());
  const exec::LoopContext loop = make_unified_loop_context();
  const plan::BoundPassFacts facts{
      .decode_budgets = *steady_decode_budgets_,
      .committed_sessions = sessions_.committed(),
      .session_limit = sessions_.limit(),
      .default_sessions = kDefaultSessions,
      // No pass is wider than an explicit prefill_chunk, one on the bound layout neither.
      .widest_rows = std::min(opt_.prefill_chunk > 0 ? prefill_chunk_ : INT_MAX,
                              prefill_pass_rows_cap(std::min(backend_max_prefill_rows(), std::max(opt_.max_ctx, 1)),
                                                    load_kv_geometry_.get().get())),
      .max_ctx = opt_.max_ctx,
      .prefill_chunk = opt_.prefill_chunk > 0 ? prefill_chunk_ : 0,
      .vmm = resource_vmm_cost_,
      .publish_observed = publish_overhead_.observed_swaps != 0};
  const plan::BoundPassBuilders build{
      .session_bytes = [this](int rows) -> std::optional<plan::SessionBytes> {
        flyx_seq_layout layout = full_session_.layout;
        layout.bound_pass_rows = rows;
        flyx_seq_size size{};
        if (api_->seq_size(bm_, &layout, &size) != 0) return std::nullopt;
        return plan::SessionBytes{size.device, plan::session_device_bill(size, /*manifest_ready=*/true),
                                  size.demand_device};
      },
      .work = [this](int rows, int64_t pos, bool is_decode) { return make_unified_work_batch(rows, pos, is_decode); },
      .request =
          [&loop, bound_model](const plan::WorkBatch& work) {
            plan::PlanRequest req = exec::make_plan_request(loop, bound_model, work);
            req.state = exec::snapshot_runtime_state(loop, work);
            return req;
          },
      .time_ms =
          [](const std::function<void()>& run) {
            const double t0 = os::now_ms();
            run();
            return os::now_ms() - t0;
          }};
  const plan::BoundPassRoom room = unified_planner_.bound_pass_room(decode, post_ctx, layout_rounds(), facts, build);
  if (room.priced && opt_.verbose) log_bound_pass_room(room);
  return room.rows;
}

void Engine::log_bound_pass_room(const plan::BoundPassRoom& room) const {
  std::string table;
  for (const plan::BoundPassWidthQuote& q : room.quotes) {
    char one[280];
    std::snprintf(one, sizeof one,
                  "%s%d rows: %.1f MiB, a token %.3f ms, saves %s (a publish %.1f ms, maps %.1f ms, the move back "
                  "%.1f ms)%s",
                  table.empty() ? "" : "; ", q.rows, double(q.device_bytes) / 1048576.0, q.token_ms,
                  q.saved_ms ? (std::to_string(int(*q.saved_ms + 0.5)) + " ms").c_str() : "(not on the layout)",
                  q.publish_ms, q.extras.maps_ms, q.extras.move_back_ms,
                  q.narrows_prompt ? ", narrows a full context's prompt" : "");
    table += one;
  }
  char by[96] = "the solve's round";
  if (room.base.round >= 0)
    std::snprintf(by, sizeof by, "round %s: %.2f tokens", round_name(size_t(room.base.round)).c_str(),
                  room.round_tokens[size_t(room.base.round)]);
  log::info("flyx: prompt passes on the bound decode layout: room for %d rows in each of %llu sessions (%d at full "
            "context without it; a token %.3f ms without it (%s), weighed over %d tokens, a millisecond before a "
            "prompting reply's first token weighing %.4g): %s",
            room.rows, static_cast<unsigned long long>(room.sessions), room.full_sessions, room.base.ms, by,
            room.tokens, 1.0 + room.first_output_weight, table.empty() ? "no width priced" : table.c_str());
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
    plans_.bound = nullptr;
    return *err = "bound prefill plan: " + exec::backend_message(api_, "refused"), false;
  }
  std::lock_guard lock(session_mu_);
  if (full_session_.layout.bound_pass_rows != rows) {
    const int was = std::exchange(bound_pass_rows_, rows);
    if (!take_context(opt_.max_ctx, err)) return bound_pass_rows_ = was, false;
  }
  return true;
}

}  // namespace flyx
