// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// One prompt pass published the way a request's unified prefill pass is, for tests that drive the backend's prefill
// directly (api->prefill on a session) yet must run it under the engine's resource plan.
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "core/exec/engine.h"
#include "core/exec/execution_loop.h"
#include "core/exec/generation.h"
#include "core/exec/unified_session_capacity.h"
#include "core/plan/prefill_passes.h"
#include "core/session/session.h"

namespace flyx::test {

// One prompt pass of exactly `n` rows from `at`, published the way a request's unified prefill pass is
// (Generation::unified_bind_session, next_prefill_pass): the session's own binding (its K/V geometry and
// capacity) at `at`, the engine's work batch for those rows with their pass inputs, the planner's solve (a
// --resource-plan-file's rules where the engine has one) and the allocator's publish, then the prefill plan lowered for
// the shape bound.  The backend runs a pass under the published plan only where its rows match it
// (PagedPassScope::decide), so the pass must be the whole work batch: a split into more passes, or a bound shape of any
// other width, is refused here (std::runtime_error naming `where`), never run.  The caller holds
// engine.resource_plan_mu() from this call through the pass's submission, as Generation::prefill does.  `chunk`: the
// pass width a request asks for (GenerateRequest::prefill_chunk_override), -1 the engine's
// --prefill-chunk: a pass wider than the session's own passes (and so than the rings its rows_cap sized) that way.
// `published`: where given, the step the planner solved and the allocator published (its plan's placement and the
// shape bound).
inline flyx_plan* publish_unified_pass(Engine& engine, Session& s, int at, int n, const std::string& where,
                                       int chunk = -1, exec::PreparedStep* published = nullptr) {
  const std::string pass = where + ", pass of " + std::to_string(n) + " rows at " + std::to_string(at);
  auto require = [&](bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(pass + ": " + what);
  };
  require(engine.unified_loop_available(),
          "the session's prompt passes run through the unified loop (Engine::unified_loop_available)");
  exec::UnifiedExecutionLoop loop;
  loop.bind(engine.make_unified_loop_context(s.plan_session_id(), int64_t(at) + n),
            unified_session_binding(engine, s, at));
  plan::WorkBatch work = unified_session_work_batch(
      engine.make_unified_work_batch(n, at, /*is_decode_round=*/false, s.plan_session_id()),
      loop.bound_model().session.kv_geometry.get(), s.capacity());
  plan::PrefillPassInputs in;  // Generation::prefill_pass_inputs, for a prompt that ends with this pass
  in.begin = at;
  in.end = int64_t(at) + n;
  in.align = std::max(engine.prefill_align(), 1);
  in.explicit_chunk = chunk >= 0 ? chunk : engine.options().prefill_chunk;
  in.base_chunk = engine.prefill_base();
  in.prefill_snapshot = engine.api()->prefill_snapshot != nullptr;
  work.prefill_passes = in;
  const plan::PrefillPassLimitsReader read_limits = [&engine, &s] {
    const flyx_seq_limits lim = engine.pass_limits(s);
    return plan::PrefillPassLimits{lim.max_rows, lim.max_snap_lag};
  };
  const exec::PreparedStep prep = loop.prepare_step(work, read_limits);
  require(prep.ok, "the unified loop's prefill publish: " + prep.error);
  require(prep.passes && prep.passes->passes() == 1 && prep.passes->first().pos == at &&
              prep.passes->first().rows == n && !prep.passes->first().narrowed,
          "the solve's split is this one whole pass (" + std::to_string(prep.passes ? prep.passes->passes() : 0) +
              " passes, the first " + std::to_string(prep.passes ? prep.passes->first().rows : 0) + " rows)");
  const plan::HandPlanShape& shape = prep.bound_shape;
  require(shape.rows == n && (shape.pass_rows <= 0 || shape.pass_rows >= n) && prep.allocated.shape.rows == n,
          "the plan bound and published is this pass's (" + std::to_string(shape.rows) + " rows, pass " +
              std::to_string(shape.pass_rows) + ", published " + std::to_string(prep.allocated.shape.rows) + ")");
  engine.note_resource_phase(prep.allocated.phase);
  std::string err;
  flyx_plan* lowered = engine.acquire_unified_prefill_plan(shape, &err);
  require(lowered != nullptr, "the prefill plan for the bound shape: " + err);
  if (published) *published = prep;
  return lowered;
}

}  // namespace flyx::test
