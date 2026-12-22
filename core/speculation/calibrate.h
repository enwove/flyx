// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The cost table the speculation controller chooses from: what one round of
// each kind costs on this device, measured at load.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "flyx/backend_abi.h"

namespace flyx::spec {

struct TimedGroup {
  const std::vector<flyx_plan*>* rounds;
  const std::vector<std::string>* labels;
  const char* what;
  std::vector<double>* out;
  // Where given: which rounds were timed (a round whose timing failed, or that the group's failure skipped, keeps
  // out's 1.0, a stand-in no device measured).
  std::vector<bool>* timed = nullptr;
};

// Milliseconds per round for each group of rounds (named by `labels`, e.g. "mtp 3") on one shared scratch sequence
// at the end of `prompt` (prefilled once in passes of `chunk` tokens, checkpointed, and restored between rounds):
// three rounds of each timed after an untimed one (graphs captured, modules loaded), with two rounds in flight as in
// real use.  A round whose timing fails keeps 1.0.  Verbose: printed as "<what> cost".  Returns 0, or the backend's
// status where the scratch sequence, the prompt's prefill or the first group's round `plain` (plain decoding's: a
// device that cannot run it cannot serve) failed (-1 where the failing call gave no status); another round's failure
// leaves it 0, as one that never ran.  keep_free: the device memory the scratch sequence must leave free (the memory
// plan's reserve; 0: unchecked), else FLYX_ERR_OOM before any kernel runs, *short_by (where given) the bytes it lacks.
// The scratch sequence is a temporary: every position on the device, read exactly, and never the model's paged K/V
// slots (FLYX_PAGED_KV_OFF); no seq_new_in: seq_new.
int time_rounds(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
                const std::vector<int32_t>& prompt, const std::vector<TimedGroup>& groups, int verbose,
                size_t plain = SIZE_MAX, uint64_t keep_free = 0, uint64_t* short_by = nullptr);

// Each of `rounds` once on a scratch sequence that first prefills `prompt` (in passes of `chunk` tokens, the prefill
// plan's rows), untimed: a kernel's first launch loads its module (CUDA loads them as first used), which would
// otherwise wait in a request's first rounds.  Returns 0, or the backend's status where the scratch sequence, the
// prompt's prefill or round `plain` (plain decoding's) failed (-1 where the failing call gave no status); another
// round's failure, 0.  keep_free, short_by and the scratch sequence as time_rounds'.
int warm_rounds(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
                const std::vector<flyx_plan*>& rounds, const std::vector<int32_t>& prompt, size_t plain = SIZE_MAX,
                uint64_t keep_free = 0, uint64_t* short_by = nullptr);

}  // namespace flyx::spec
