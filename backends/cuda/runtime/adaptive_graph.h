// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <utility>

#include "backends/cuda/backend.h"

namespace flyx::cuda {

// A round of plan p on s as launch() runs it (runner.cpp round_pass): its pass (its parameters uploaded, the copies
// where it reads them), its graph's key (the plan and what its head does), and the positions its graph's fixed-size
// copies take.
struct RoundPass {
  Pass ps;
  std::pair<const flyx_plan*, int> key;
  int prefix;
  const flyx_stop_policy* policy = nullptr;  // an adaptive round's, as uploaded (set_stop_policy)
  // An adaptive round whose stopping the device decides (its conditional graph: adaptive_graph::can_stop).  An
  // adaptive round that does not runs whole, its widest checkpoint drafted and verified: the core launches fixed widths
  // in its place (seq_stops_on_device), so only a round launched as the answer changed (a capture the driver refused)
  // runs so.
  bool device_stops = false;

  // Set the head flags before shape_round builds the graph key, for every branch of this capture.
  void set_head(const flyx_gen_params* g);
};

// An adaptive round plan's conditional graph: the round drafts, the device decides where it stops (stop_decide.cu),
// and the one verify branch it names runs, with no host sync between.  The drafting by the plan's stop mode:
//   FLYX_STOP_BLOCK: the whole block drafted once, then stop_decide_block names a checkpoint (0: the anchor's row
//     alone, verified as a plain round's);
//   FLYX_STOP_STEP / FLYX_STOP_STEP_EARLIER: the first checkpoint's steps drafted, then stop_decide_step drafts on to
//     the next (a conditional draft branch) or stops, verifying the checkpoint it is at or, EARLIER, the one up to it
//     that pays.
namespace adaptive_graph {

// Whether an adaptive round of plan p stops on the device on s: its conditional graph needs graphs, and its bodies may
// hold no host calls: no pageable K/V's gathers.  Where it does not, the core chooses fixed widths
// (seq_stops_on_device).
bool can_stop(const flyx_seq* s, const flyx_plan* p);

#if CUDART_VERSION >= 12040
// Round r of adaptive plan p on s as its conditional graph (not instantiated), with its size; false where a part of it
// could not be captured.  Zero CPU sync; full FLYX_MAX_IN_FLIGHT pipelining; each launch's first decision writes every
// conditional handle (StopCondHandles).
bool capture(flyx_plan* p, flyx_seq* s, const RoundPass& r, cudaGraph_t* out, GraphSize* size_out);
#endif

}  // namespace adaptive_graph
}  // namespace flyx::cuda
