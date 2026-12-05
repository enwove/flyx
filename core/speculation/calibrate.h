// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The cost table the speculation controller chooses from: what one round of
// each kind costs on this device, measured at load.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/plan/plans.h"
#include "flyx/backend_abi.h"

namespace flyx::spec {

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
// exactly and through the low-bit copy).
// times (where given): what the scratch sequence times at the end for the request plans (ScratchTimes).
struct ScratchTimes;
int time_rounds(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
                const std::vector<int32_t>& prompt, const std::vector<TimedGroup>& groups, int verbose,
                size_t plain = SIZE_MAX, uint64_t keep_free = 0, uint64_t* short_by = nullptr,
                double* prefill_ms = nullptr, const flyx_seq_layout* layout = nullptr,
                ScratchTimes* times = nullptr);

// Whether costs of the same rounds timed at two contexts (`at_short`, `at_long`: ms a round, one each) are what a
// device takes, not what another program's work on the machine made them: plain decoding's round (`plain`: one row,
// nothing else) the cheapest at each context, and no round cheaper after the longer one (a round's attention reads
// every key), each within `tolerance` of the other round's cost for the timings' own spread.
bool costs_plausible(const std::vector<double>& at_short, const std::vector<double>& at_long, size_t plain,
                     double tolerance = 0.02);

// Rounds of several sessions timed on `n` scratch sequences at the end of `prompt` (as time_rounds' sequence), made
// once (prefilled and checkpointed there), each leaving the device `keep_free` (time_rounds'), and restored to the
// prompt's end before each timing.
class BatchTimer {
 public:
  BatchTimer(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
             const std::vector<int32_t>& prompt, int n, uint64_t keep_free = 0);
  ~BatchTimer();
  BatchTimer(const BatchTimer&) = delete;
  BatchTimer& operator=(const BatchTimer&) = delete;
  // The sequences made: `n`, or as many as the device made before one failed (none without launch_batch).
  int size() const;
  // Milliseconds per round of plans[i] on sequence i together (launch_batch; plans.size() sequences, at most size()):
  // from the prompt's end, three timed after two untimed ones (the batch's graph captured), two in flight.  0 where the
  // backend refuses the batch or a read fails, every round it can read read back first; a sequence a failed read
  // leaves with a round in flight stops the timer: 0 from then on, nothing more run on its sequences (and a call that
  // finds the device's context failed, at once: context_failed).
  double time(const std::vector<flyx_plan*>& plans);
  // Whether one of the timer's calls returned FLYX_ERR_DEVICE (the device's context failed): a scratch sequence's
  // allocation, its prompt's prefill or that pass's read, a batch's launch or a round's read.  That call stops the
  // timer at once: time() 0 from then on, nothing more run on the device.
  bool context_failed() const { return context_failed_; }

 private:
  struct Seqs;
  const flyx_backend_api* api_;
  std::unique_ptr<Seqs> seqs_;
  bool stopped_ = false, context_failed_ = false;
  // A call's status: FLYX_ERR_DEVICE stops the timer (context_failed).  Whether the timer is so stopped.
  bool lost(int rc);
};

// Each of `rounds` once on a scratch sequence that first prefills `prompt` (in passes of `chunk` tokens, the prefill
// plan's rows), untimed: a kernel's first launch loads its module (CUDA loads them as first used), which would
// otherwise wait in a request's first rounds.  Returns 0, or the backend's status where the scratch sequence, the
// prompt's prefill or round `plain` (plain decoding's) failed (-1 where the failing call gave no status); another
// round's failure, 0.  keep_free and short_by as time_rounds'.
int warm_rounds(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
                const std::vector<flyx_plan*>& rounds, const std::vector<int32_t>& prompt, size_t plain = SIZE_MAX,
                uint64_t keep_free = 0, uint64_t* short_by = nullptr, double* prefill_ms = nullptr,
                ScratchTimes* times = nullptr);

// What the scratch sequence times at the end for the request plans (Engine::setup_request_plans); 0: not timed.
struct ScratchTimes {
  uint64_t state_bytes = 0;  // the prompt's state, a checkpoint's snapshot ...
  double state_ms = 0;       // ... to host memory and back (pieces allocated, saved, loaded): a relayout's state
};

}  // namespace flyx::spec
