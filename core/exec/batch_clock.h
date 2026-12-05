// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The scheduler's clock for rounds of several sessions (Scheduler::advance_all, Scheduler::wait_for_device): what the
// device's batches take, so that where the batch on the device is the last (nothing launched behind it, no prompt's
// pass) the scheduler's thread is looking when it ends instead of asleep, the device idle until the next batch is out.
#pragma once

#include <deque>

namespace flyx {

class BatchClock {
 public:
  // The batches whose times it holds: 16, measured as the same as 8 or 32 (docs/design/architecture.md, multiple
  // active requests, gives the measurement of this and of the window's quarter and two sleeps).
  static constexpr int kBatches = 16;

  // Nothing on the device that it times (a session runs alone, its rounds its own).
  void reset();
  // `rounds` rounds went out together at `at` (Scheduler::launch_rounds), `in_flight` launched and not read before
  // them: onto an idle device (`idle`: it has run every round before them and has no prompt's pass), or behind what is
  // on it (`prompt`: a prompt's pass among it, or about to go).
  void launched(int rounds, int in_flight, bool idle, bool prompt, double at);
  // A pass that began at `at` read `rounds` results, `in_flight` launched and not read before it.  A batch's first
  // result read is its end (the device ends its rounds together; a pass reads each as it turns to it), and the batch
  // behind it began then, unless a prompt's pass (`prompt`) may have run between.
  void read(int rounds, int in_flight, bool prompt, double at);
  // The scheduler's thread slept `ms`.
  void slept(double ms);
  // The batch on the device is the last one launched, and when it began is known: from window() on, the thread looks
  // again at once instead of sleeping.
  bool last() const;
  // Shortly before the last batch is due: when it began, plus the fifth shortest time held (with kBatches held, a
  // quarter of them took less; while fewer than five are held, the longest; none held: 0), less two of the longest
  // sleep the thread took while they and it ran: one for a sleep begun before the window, the other for a batch that
  // ends before the quarter's time.  Measured against half of them and an eighth, and against one sleep and three
  // (kBatches).
  double window() const;

 private:
  struct Flight {
    int unread = 0;      // its rounds not yet read
    bool ended = false;  // its first result read, or the device idle behind it: it has run
  };
  // The rounds in flight put out before the clock knew of them (the oldest), the clock knowing nothing first where it
  // counts rounds the generations no longer have (dropped unread at a failure).
  int unknown(int in_flight);
  void record(double ms);
  std::deque<Flight> flights_;  // what went out together, oldest first
  double began_ = 0;            // when the oldest batch that has not ended began on the device (0: not known)
  double ms_[kBatches] = {}, slept_[kBatches] = {};  // the last batches' times and the longest sleep while each ran
  int held_ = 0, next_ = 0;
  double sleep_ = 0;  // the longest sleep while the batch timed now runs
};

}  // namespace flyx
