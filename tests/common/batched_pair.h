// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>

#include "core/exec/generation.h"
#include "core/session/session.h"

namespace flyx::test {

// Drive two real generations without a scheduler thread. Count only rounds in which both were submitted.
inline int run_batched_pair(Engine& engine, Generation& a, Generation& b) {
  a.set_batched(true);
  b.set_batched(true);
  int paired = 0;
  while (!a.done() || !b.done()) {
    if (!a.done()) a.advance(false);
    if (!b.done()) b.advance(false);
    Generation* ready[2];
    Generation::NextRound rounds[2];
    Session* members[2];
    flyx_plan* plans[2];
    flyx_seq* seqs[2];
    const flyx_gen_params* gens[2];
    int32_t n = 0;
    for (Generation* g : {&a, &b}) {
      if (g->done() || !g->next_round(&rounds[n])) continue;
      ready[n] = g;
      members[n] = g->session();
      plans[n] = rounds[n].plan;
      seqs[n] = members[n]->seq();
      gens[n] = &rounds[n].g;
      ++n;
    }
    if (!n) {
      if (!a.done()) a.advance(true);
      if (!b.done()) b.advance(true);
      continue;
    }
    {
      // An OFF session may have prefilled last. Publish the batch owner's layout under the scheduler's lock.
      std::lock_guard<std::recursive_mutex> hold(engine.resource_plan_mu());
      std::string err;
      if (!publish_batch_decode_home(members, n, &err)) throw std::runtime_error("batch publish: " + err);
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
