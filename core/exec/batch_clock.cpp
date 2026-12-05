// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/batch_clock.h"

#include <algorithm>

namespace flyx {

void BatchClock::reset() {
  flights_.clear();
  began_ = 0;
}

int BatchClock::unknown(int in_flight) {
  int held = 0;
  for (const Flight& f : flights_) held += f.unread;
  if (held > in_flight) {
    reset();
    held = 0;
  }
  return in_flight - held;
}

void BatchClock::launched(int rounds, int in_flight, bool idle, bool prompt, double at) {
  const int before = unknown(in_flight);
  if (rounds <= 0) return;
  bool ahead = false;  // a batch that has not ended goes before them
  for (Flight& f : flights_) {
    if (idle) f.ended = true;  // the device has run it, its end unseen
    ahead = ahead || !f.ended;
  }
  // Behind batches that have ended only (the rest of one read in part, ending with it) they run from now; behind a
  // prompt's pass or rounds the clock does not know, from a time it does not know.
  if (idle || (!ahead && !prompt && before == 0)) began_ = at;
  else if (!ahead) began_ = 0;
  flights_.push_back({rounds, false});
}

void BatchClock::read(int rounds, int in_flight, bool prompt, double at) {
  rounds -= std::min(rounds, unknown(in_flight));  // the oldest are read first
  int ended = 0;
  while (rounds > 0 && !flights_.empty()) {
    Flight& f = flights_.front();
    const int n = std::min(rounds, f.unread);
    rounds -= n;
    f.unread -= n;
    if (!f.ended) {
      f.ended = true;
      // One that ended behind another in this pass ran between this pass and the one before, unseen.
      if (++ended == 1 && began_ > 0) record(at - began_);
    }
    if (f.unread == 0) flights_.pop_front();
  }
  if (ended == 0) return;
  bool behind = false;
  for (const Flight& f : flights_) behind = behind || !f.ended;
  began_ = behind && ended == 1 && !prompt ? at : 0;
}

void BatchClock::slept(double ms) { sleep_ = std::max(sleep_, ms); }

bool BatchClock::last() const {
  int running = 0;
  for (const Flight& f : flights_) running += !f.ended;
  return began_ > 0 && running == 1;
}

double BatchClock::window() const {
  double times[kBatches], longest = sleep_;
  std::copy(ms_, ms_ + held_, times);
  for (int i = 0; i < held_; ++i) longest = std::max(longest, slept_[i]);
  // a quarter of them shorter: one that began after a batch read late counts short
  const int at = std::min(held_ - 1, kBatches / 4);
  if (at >= 0) std::nth_element(times, times + at, times + held_);
  return began_ + (at >= 0 ? times[at] : 0) - 2 * longest;
}

void BatchClock::record(double ms) {
  ms_[next_] = ms;
  slept_[next_] = sleep_;
  sleep_ = 0;
  next_ = (next_ + 1) % kBatches;
  held_ = std::min(held_ + 1, kBatches);
}

}  // namespace flyx
