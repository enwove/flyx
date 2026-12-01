// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The cost table the speculation controller chooses from: what one round of
// each kind costs on this device, measured at load.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/plan/plans.h"
#include "flyx/backend_abi.h"

namespace flyx::spec {

struct CalibAccept {
  double accepted = 0;
  double trials = 0;
};

struct TimedGroup {
  const std::vector<flyx_plan*>* rounds;
  const std::vector<std::string>* labels;
  const char* what;
  std::vector<double>* out;
  // Each round timed this many times, the fastest kept: where a cost per token of context is the difference of two
  // timings, on a GPU other programs share, their work lands in one of them now and then.
  int repeats = 1;
  // Where given: which rounds were timed (a round whose timing failed, or that the group's failure skipped, keeps
  // out's 1.0, a stand-in no device measured).
  std::vector<bool>* timed = nullptr;
  // Where both are given: round draft widths and per-round calibration acceptance from rep 0's timed rounds.
  const std::vector<int>* widths = nullptr;
  std::vector<CalibAccept>* accept = nullptr;
};

// Milliseconds per round for each group of rounds (named by `labels`, e.g. "mtp 3") on one shared scratch sequence
// at the end of `prompt` (prefilled once in passes of `chunk` tokens, checkpointed, and restored between rounds):
// three rounds of each timed after an untimed one (graphs captured, modules loaded), the group's `repeats` times, with
// two rounds in flight as in real use.  Before the first timed round, runs a brief untimed burst so GPUs ramping from
// idle P-states reach steady-state clocks before width 0 is measured.  A round whose timing fails keeps 1.0.
// Verbose: printed as "<what> cost".  Returns 0, or the backend's status where the scratch sequence, the prompt's
// prefill or the first group's round `plain` (plain decoding's: a device that cannot run it cannot serve) failed (-1
// where the failing call gave no status); another round's failure leaves it 0, as one that never ran.  keep_free: the
// device memory the scratch sequence must leave free (the memory plan's reserve; 0: unchecked), else FLYX_ERR_OOM
// before any kernel runs, *short_by (where given) the bytes it lacks.
// times (where given): what the scratch sequence times at the end for the request plans (ScratchTimes).
struct ScratchTimes;
int time_rounds(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
                const std::vector<int32_t>& prompt, const std::vector<TimedGroup>& groups, int verbose,
                size_t plain = SIZE_MAX, uint64_t keep_free = 0, uint64_t* short_by = nullptr,
                ScratchTimes* times = nullptr);

// Whether costs of the same rounds timed at two contexts (`at_short`, `at_long`: ms a round, one each) are what a
// device takes, not what another program's work on the machine made them: plain decoding's round (`plain`: one row,
// nothing else) the cheapest at each context, and no round cheaper after the longer one (a round's attention reads
// every key), each within `tolerance` of the other round's cost for the timings' own spread.
bool costs_plausible(const std::vector<double>& at_short, const std::vector<double>& at_long, size_t plain,
                     double tolerance = 0.02);

// Extra cold-expert bytes read per single-token decode round at `resident_now` experts/layer relative to a plain
// load with `resident_plain` experts/layer, walking `plain_nodes` (so looped models count each visit) and using
// flyx_moe_block::expert_prior when present (sorted descending, matching placement) else uniform routing.
double cold_expert_bytes_delta(const flyx_model_desc& desc, const std::vector<flyx_node>& plain_nodes,
                               int resident_now, int resident_plain);

// Measured comparison of drafted rounds against estimated plain decoding while offloading weights.
struct OffloadDrafterEval {
  bool valid = false;
  double plain_ms = 0;         // estimated plain ms/tok without drafter
  double best_draft_ms = 0;    // best drafted expected ms/tok among timed drafted rounds
  double accept_rate = 0;      // pooled right-censored geometric MLE from calibration rounds
  int best_width = 0;          // width achieving best_draft_ms
  int widest_beneficial = 0;   // widest drafted width with expected ms/tok < plain_ms (0 = none)
  std::vector<bool> keep;      // per round index: true if plain/width-0 or beneficial drafted width
};

OffloadDrafterEval evaluate_offload_drafter(const std::vector<int>& widths, const std::vector<int>& drafters,
                                            const std::vector<bool>& drafter_trees, const std::vector<double>& round_ms,
                                            const std::vector<bool>& timed, const std::vector<CalibAccept>& accept,
                                            size_t plain_idx, double plain_ms_est);

// Each of `rounds` once on a scratch sequence that first prefills `prompt` (in passes of `chunk` tokens, the prefill
// plan's rows), untimed: a kernel's first launch loads its module (CUDA loads them as first used), which would
// otherwise wait in a request's first rounds.  Returns 0, or the backend's status where the scratch sequence, the
// prompt's prefill or round `plain` (plain decoding's) failed (-1 where the failing call gave no status); another
// round's failure, 0.  keep_free and short_by as time_rounds'.
int warm_rounds(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
                const std::vector<flyx_plan*>& rounds, const std::vector<int32_t>& prompt, size_t plain = SIZE_MAX,
                uint64_t keep_free = 0, uint64_t* short_by = nullptr, ScratchTimes* times = nullptr);

// What the scratch sequence times at the end for the request plans (Engine::setup_request_plans); 0: not timed.
struct ScratchTimes {
  uint64_t state_bytes = 0;  // the prompt's state, a checkpoint's snapshot ...
  double state_ms = 0;       // ... to host memory and back (pieces allocated, saved, loaded): a relayout's state
};

}  // namespace flyx::spec
