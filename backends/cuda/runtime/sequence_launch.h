// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What every launch of a sequence does around its work, whichever it is: a round, a prompt pass, a head replay.
#pragma once

#include "backends/cuda/backend.h"

#include <exception>
#include <utility>

namespace flyx::cuda {

// `fn`'s code; an exception's, with its message, where it throws.
template <class Fn>
int guarded(Fn&& fn) {
  if (device_lost()) return fail_device_lost();  // lost earlier: nothing more runs on the device
  try {
    return fn();
  } catch (const std::exception& e) {
    const int rc = fail_exception(e);
    return rc == -1 && dynamic_cast<const OutOfHostMemory*>(&e) ? FLYX_ERR_HOST_OOM : rc;
  }
}

// --- before the launch ---

// A sequence whose state past the host's position is unknown (flyx_seq::unread_dropped: a round of several sequences
// that failed with work of it out, or rounds a failed call left unread): no round, prompt pass or head replay runs
// on it and no row of its logits is read before a rewind, a restore or a snapshot load recovers it.  The refusal
// names the failure where the sequence's read has yet to report it (flyx_seq::failed_launch).
int refuse_unknown_state(flyx_seq* s, const char* what);
// Throws where a read of the sequence's PLE rows failed.
void check_ple_io(flyx_seq* s);
// Nothing of the sequence is on the device or unread.  recover (rewind, restore, a whole snapshot's load): what a
// failed call left behind is dropped.
void check_idle(flyx_seq* s, bool recover = false);
// Ahead of a launch of the sequence's own, which may write its logits (the head's, or what shares their memory): they
// no longer hold the rows of the last round of several sequences it led (read_logits).
void leave_lead(flyx_seq* s);
// The copies due ahead of a launch of `rows` rows of a sequence: a round's, or a prompt pass's from its position.
void late_before(flyx_seq* s, int rows, bool round);
// The request's generation parameters, sent where they changed (rounds read them on the device).
void set_gen(flyx_seq* s, const flyx_gen_params* g);
bool penalized(const flyx_gen_params* g);

// --- after it ---

// Positions [from, to) of a sliding-window DFlash2 context ring written (s->dring): what they overwrote is gone.
void ring_wrote(flyx_seq* s, int from, int to);
// The ring entry of a launch of the sequence's own, queued on its stream.
void own_entry(flyx_seq* s, char kind, int rows, bool want_logprobs = false);

}  // namespace flyx::cuda
