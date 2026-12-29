// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Whether a deeper prefetch ring than a solved plan's is worth solving for.
#pragma once

#include <optional>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/pass_timing.h"
#include "core/plan/resource_walk.h"

namespace flyx::plan {

// A deeper ring than a solved candidate's own (pull_ahead, stage_ahead) worth one more joint solve: a heuristic, never
// a proof, and never a price (the caller re-solves residency at the proposed depth and prices every pass as usual).
// `manifest` is the manifest `walk` was made over (only its objects' sizes are read, for the publish map below).
// Read from `walk`, the candidate's walk under `plan`, and `speeds` of the same manifest: per use step u, its pull
// (h2d bytes / pcie_h2d_bytes_per_ms; a pull issued at step s is used at s + plan.pull_ahead, the before-first ones
// kept whole in the startup pull), its stage (pageable bytes / stage_bytes_per_ms) and each step's write-back
// (d2h bytes / pcie_d2h_bytes_per_ms, on the same copy FIFO as the pulls). Step 0's VMM is reduced by exactly the
// publish map price_walk_pass subtracts (each resident object rounded to granules on its own, plus the streaming
// arena), so a startup pull is never hidden behind publish time the pricer does not count.
//
// For a copy of t ms due at step u, use the shortest preceding compute interval covering t.
// Take the maximum across deadlines, accounting for earlier write-backs and the startup mapping.
// Replay that pull depth once, then apply the same equation to staging before each pull.
// Replays omit the host DDR cap and write-back clamps. Only a fully priced plan may replace the source.
// nullopt: nothing deeper replays faster, no transfer to hide, or inputs it cannot read (no steps, speeds of
// another length -- hosted_read_bytes included --, a non-finite or negative step time, no H2D rate, a pull past the
// last step).
struct DeeperDepthProposal {
  int pull_ahead = 1;
  int stage_ahead = 0;          // the source's raw stage_ahead when nothing is pageable (0 = pull_ahead)
  double replay_ms = 0.0;       // the replay at the proposal (heuristic, never compared with a quote)
  double source_replay_ms = 0.0;  // the replay at the source depths
};
std::optional<DeeperDepthProposal> propose_deeper_prefill_depth(const interfaces::ResourceManifest& manifest,
                                                                 const WalkPlan& plan, const WalkResult& walk,
                                                                const PrefillStepSpeeds& speeds, int pull_limit);

}  // namespace flyx::plan
