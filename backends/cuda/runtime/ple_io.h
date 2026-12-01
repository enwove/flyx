// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>

namespace flyx::cuda {

// A failed graph can be followed by more graphs using the same staging slots.
// Retire the entire stream before returning those slots or resetting the latch.
template <class Sequence, class Sync>
bool drain_failed_ple(Sequence* s, Sync sync) {
  if (!s->ple_failed.load(std::memory_order_acquire)) return false;
  sync(s);
  s->pending.clear();
  s->read_no.store(s->seq_no, std::memory_order_release);  // after the wait, as read_result's
  return true;
}

// The scheduler retries a rejected batch one sequence at a time, so a batch fails only before any member's round went
// out. Validate every member before submitting the first, including when each round will use its own stream; a member
// whose submission fails after another's went out fails alone: keep(i) leaves its error for its read, and the members
// after it are submitted as they would be alone.
template <class Validate, class Submit, class Keep>
int launch_serial_batch(int n, Validate validate, Submit submit, Keep keep) {
  for (int i = 0; i < n; ++i)
    if (const int rc = validate(i)) return rc;
  for (int i = 0; i < n; ++i)
    if (const int rc = submit(i)) {
      if (i == 0) return rc;
      keep(i);
    }
  return 0;
}

}  // namespace flyx::cuda
