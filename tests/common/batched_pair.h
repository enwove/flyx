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

// A host's turn of `ms` between launches, as a scheduler that timed one holds it.
inline plan::HostTurn host_turn(double ms) {
  plan::HostTurn turn;
  turn.read(1.0);
  turn.launched(1.0 + ms, /*alone=*/true, /*longest_ms=*/2.0 * ms);
  return turn;
}

// Drive two real generations without a scheduler thread, each round of each its chooser's own pick whether or not the
// scheduler would run the two together, `turn` the host's between their launches. Count only rounds in which both were
// submitted; *behind: those of them that went out behind another round of each.
inline int run_batched_pair(Engine& engine, Generation& a, Generation& b, int* behind = nullptr,
                            const plan::HostTurn& turn = host_turn(4.0)) {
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
    std::vector<Generation*> in_step;
    for (Generation* g : {&a, &b})
      if (!g->done() && g->in_rounds()) in_step.push_back(g);
    weigh_in_step(in_step, turn);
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
    if (n == 2) {
      ++paired;
      if (behind) *behind += ready[0]->in_flight() > 0 && ready[1]->in_flight() > 0;
    }
    const double now = os::now_ms();
    const exec::DeviceClock::Job job = engine.device_clock().launched(now, now);
    for (int32_t i = 0; i < n; ++i) ready[i]->launched(rounds[i], job, 0.0);
  }
  if (a.failed() || b.failed()) throw std::runtime_error("batched generation: " + (a.failed() ? a.error() : b.error()));
  return paired;
}

}  // namespace flyx::test
