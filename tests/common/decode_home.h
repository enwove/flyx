// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The decode resource plan that rounds launched through the backend ABI (flyx_backend_api::launch, launch_batch) run
// under, for tests that launch their own outside generate() and the Scheduler: published as a Generation publishes its
// own before each of its rounds.  The caller holds Engine::resource_plan_mu() from the publication through the launch.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>

#include "core/exec/engine.h"
#include "core/exec/execution_loop.h"
#include "core/exec/generation.h"
#include "core/exec/unified_session_capacity.h"
#include "core/session/session.h"

namespace flyx::test {

// `s`'s own decode home: bound to its geometry and capacity at its live position, through the engine's planner and
// allocator as Generation::ensure_decode_home does (a home already active publishes nothing); nothing where the engine
// runs no unified loop (Engine::unified_loop_available: the rounds run under the load's plan).  False: nothing to
// launch under, *err says why.
inline bool publish_session_decode_home(Session& s, std::string* err) {
  Engine& e = *s.engine();
  if (!s.seq()) {
    if (err) *err = "decode home: the session has no sequence";
    return false;
  }
  if (!e.unified_loop_available()) return true;
  std::lock_guard<std::recursive_mutex> hold(e.resource_plan_mu());
  const int64_t live_pos = std::max<int64_t>({int64_t(s.state_pos()), int64_t(s.tokens().size()), 1});
  exec::UnifiedExecutionLoop loop;
  loop.bind(e.make_unified_loop_context(s.plan_session_id()), unified_session_binding(e, s, int(live_pos)));
  const plan::WorkBatch work = unified_session_work_batch(
      e.make_unified_work_batch(1, live_pos, /*is_decode_round=*/true, s.plan_session_id()),
      loop.bound_model().session.kv_geometry.get(), s.capacity());
  if (e.generations() <= 1) e.release_unified_prefill_plans();
  const exec::PreparedStep prep = loop.prepare_step(work);
  if (!prep.ok) {
    if (err) *err = prep.error.empty() ? "decode home: unified decode resource plan failed" : prep.error;
    return false;
  }
  e.note_resource_phase(prep.allocated.phase);
  return true;
}

// The decode homes of a batch's members, all of one engine, in order: each publication maps only its member's new
// ranges, and the earlier members keep their pages.
inline bool publish_batch_decode_home(Session* const* sessions, size_t n, std::string* err) {
  for (size_t i = 0; i < n; ++i)
    if (!publish_session_decode_home(*sessions[i], err)) return false;
  return true;
}

}  // namespace flyx::test
