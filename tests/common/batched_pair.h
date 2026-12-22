// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/exec/generation.h"
#include "core/session/session.h"

namespace flyx::test {

// Drive two real generations without a scheduler thread, each round of each its chooser's own pick whether or not the
// scheduler would run the two together. Count only rounds in which both were submitted.
inline int run_batched_pair(Engine& engine, Generation& a, Generation& b) {
  a.set_batched(true);
  b.set_batched(true);
  int paired = 0;
  std::vector<RoundCandidate> cands;
  while (!a.done() || !b.done()) {
    if (!a.done()) a.advance(false);
    if (!b.done()) b.advance(false);
    Generation* ready[2];
    Generation::NextRound rounds[2];
    flyx_plan* plans[2];
    flyx_seq* seqs[2];
    const flyx_gen_params* gens[2];
    int32_t n = 0;
    for (Generation* g : {&a, &b}) {
      if (g->done() || !g->round_candidates(&cands)) continue;
      RoundChoice pick = cands.front().choice;
      for (const RoundCandidate& c : cands)
        if (c.preferred) {
          pick = c.choice;
          break;
        }
      g->commit_round(pick, &rounds[n], RoundChooser::kAnyRoom);
      ready[n] = g;
      plans[n] = rounds[n].plan;
      seqs[n] = g->session()->seq();
      gens[n] = &rounds[n].g;
      ++n;
    }
    if (!n) {
      if (!a.done()) a.advance(true);
      if (!b.done()) b.advance(true);
      continue;
    }
    {
      // An OFF session may have prefilled last, and the second member's publication may have evicted the first's: every
      // member's decode home is active before the launch, under one lock, as in Scheduler::launch_rounds.
      std::lock_guard<std::recursive_mutex> hold(engine.resource_plan_mu());
      std::string err;
      for (int32_t i = 0; i < n; ++i)
        if (!ready[i]->ensure_batch_decode_home(&err)) throw std::runtime_error("batch publish: " + err);
      if (n == 2 && ready[0]->unified_active() &&
          !engine.plan_allocator().has_active_decode_session(ready[0]->session()->plan_session_id()) &&
          !ready[0]->ensure_decode_home(&err))
        throw std::runtime_error("batch publish: " + err);
      if (engine.api()->launch_batch(plans, seqs, gens, n) != 0)
        throw std::runtime_error(std::string("launch_batch: ") + engine.api()->last_error());
    }
    for (int32_t i = 0; i < n; ++i) ready[i]->launched(rounds[i]);
    if (n == 2) ++paired;
  }
  if (a.failed() || b.failed()) throw std::runtime_error("batched generation: " + (a.failed() ? a.error() : b.error()));
  return paired;
}

}  // namespace flyx::test
