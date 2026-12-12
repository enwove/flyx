// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The cost table the speculation controller chooses from: what one round of
// each kind costs on this device, measured at load.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "core/plan/plans.h"
#include "flyx/backend_abi.h"

namespace flyx::spec {

// A load may place weights before creating the timing sequence. Use exactly its first
// pass and private K/V layout, even when the serving session has a much larger capacity.
struct CalibrationStart {
  flyx_seq_layout layout;
  int rows;
};
CalibrationStart calibration_start(int prompt_rows, int chunk, const flyx_seq_layout* layout = nullptr);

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
};

// What a caller publishes on the scratch sequence's device before it runs (every entry may be empty: none, as with no
// bindings at all).  prefill: before each prompt pass (start()'s and the timed prefill's), called with the very layout
// the scratch sequence was built with (seq_new_in's: FLYX_PAGED_KV_OFF, max_ctx the prompt's and the room's), the
// pass's first position and its rows; returns the plan that pass runs (in place of the `prefill` argument), nullptr
// where it could not publish one: the pass and the backend call are skipped and the timing fails (-1; the binding
// keeps its own account of why).  decode: after the prompt's prefill and its read, before any round runs on it; false
// refuses the rounds the same way.  A start restored from the prompt's checkpoint publishes nothing again (what the
// last start published stays), and the timed prefill at the end runs no round after it (nothing switched back to
// decode).  Publishing is never timed: the timed prefill's milliseconds leave the bindings' calls out.
struct CalibrationBindings {
  std::function<flyx_plan*(const flyx_seq_layout&, int at, int rows)> prefill;
  std::function<bool()> decode;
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
// prefill_ms (where given): the prompt's prefill once more at the end, its modules loaded and clocks up, timed (0: not
// timed); a prompt pass's cost beside the rows' (the request plans' price of a prefill pass, Engine::plan_seed_link).
// layout (where given): the scratch sequence's placement and read method (seq_new_in; its max_ctx set to the prompt's
// and the rounds' room): the rounds timed reading their keys as it says (the cost fit times plain decoding's round
// exactly and through the low-bit copy).  The scratch sequence is a temporary: it never takes the model's paged K/V
// slots (FLYX_PAGED_KV_OFF, whatever layout asks), and where a build is refused for memory the reserve it lacks is
// quoted from that same layout.  No layout: seq_new's layout with OFF; no seq_new_in: seq_new, as before.
// times (where given): what the scratch sequence times at the end for the request plans (ScratchTimes).
// bindings (where given): CalibrationBindings.  A binding's failure is the timing's failure (-1, as a failed call
// with no status), in the timed prefill at the end too (where the backend's own failure there leaves only prefill_ms
// 0); without bindings everything is as before.
struct ScratchTimes;
int time_rounds(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
                const std::vector<int32_t>& prompt, const std::vector<TimedGroup>& groups, int verbose,
                size_t plain = SIZE_MAX, uint64_t keep_free = 0, uint64_t* short_by = nullptr,
                double* prefill_ms = nullptr, const flyx_seq_layout* layout = nullptr,
                ScratchTimes* times = nullptr, const CalibrationBindings* bindings = nullptr);

// Whether costs of the same rounds timed at two contexts (`at_short`, `at_long`: ms a round, one each) are what a
// device takes, not what another program's work on the machine made them: plain decoding's round (`plain`: one row,
// nothing else) the cheapest at each context, and no round cheaper after the longer one (a round's attention reads
// every key), each within `tolerance` of the other round's cost for the timings' own spread.
bool costs_plausible(const std::vector<double>& at_short, const std::vector<double>& at_long, size_t plain,
                     double tolerance = 0.02);

// Prefill passes of these lengths on a scratch sequence, untimed: a kernel's first launch loads its module (CUDA's
// lazy loading), which a process's first prompt of that length would otherwise wait for, where a server that warmed
// up at start (vLLM's and SGLang's profile runs) does not.  They cost a load what they cost a prompt (Qwen3.8-27B
// UD-IQ3_XXS's, 256 to 8192 rows on an RTX PRO 6000: 3.6 s), which Engine::load pays for the passes the backend names
// alone (flyx_backend_api::warm_prefill_rows).  The tokens: `prompt` over and over.  What failed, or "" (a warm-up
// only: a request that fails the same way says so).  Its sequence is a temporary as time_rounds' (layout, where
// given, kept but for max_ctx and the forced OFF).
std::string warm_prefill(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill,
                         const std::vector<int>& lengths, const std::vector<int32_t>& prompt,
                         const flyx_seq_layout* layout = nullptr);
// Each of `rounds` once on a scratch sequence that first prefills `prompt` (in passes of `chunk` tokens, the prefill
// plan's rows), untimed: a kernel's first launch loads its module (CUDA loads them as first used), which would
// otherwise wait in a request's first rounds.  Returns 0, or the backend's status where the scratch sequence, the
// prompt's prefill or round `plain` (plain decoding's) failed (-1 where the failing call gave no status); another
// round's failure, 0.  keep_free and short_by as time_rounds'.  Its sequence is a temporary as time_rounds'
// (layout, where given, as there).  bindings (where given): as time_rounds' (a binding's failure: -1).
int warm_rounds(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
                const std::vector<flyx_plan*>& rounds, const std::vector<int32_t>& prompt, size_t plain = SIZE_MAX,
                uint64_t keep_free = 0, uint64_t* short_by = nullptr, double* prefill_ms = nullptr,
                ScratchTimes* times = nullptr, const flyx_seq_layout* layout = nullptr,
                const CalibrationBindings* bindings = nullptr);

// What the scratch sequence times at the end for the request plans (Engine::setup_request_plans); 0: not timed.
struct ScratchTimes {
  uint64_t state_bytes = 0;  // the prompt's state, a checkpoint's snapshot ...
  double state_ms = 0;       // ... to host memory and back (pieces allocated, saved, loaded): a relayout's state
};

}  // namespace flyx::spec
