// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// BatchClock (core/exec/batch_clock.h), the scheduler's clock for batches of several sessions: a batch's time from its
// start to its first result read; a batch read in part counted once, the rest of its results not the end of the batch
// out after it; a batch behind another starting at that one's end, unless a prompt's pass may have run between or it
// ran unseen; and when the thread looks without sleeping: from the start of the last batch on the device plus the time
// a quarter of the last 16 took less than, less two of the longest sleep while they ran.  No model.
#include <cmath>
#include <cstdio>
#include <string>

#include "core/exec/batch_clock.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

bool near(double got, double want) { return std::fabs(got - want) < 1e-9; }
std::string ms(double v) {
  char b[32];
  std::snprintf(b, sizeof b, "%.2f ms", v);
  return b;
}

// Batches of eight rounds, one after another, each out onto the idle device as the one before is read: their times.
void run(BatchClock* c, double* at, const std::initializer_list<double>& times) {
  for (double t : times) {
    c->launched(8, 0, true, false, *at);
    *at += t;
    c->read(8, 8, false, *at);
  }
}

// The clock with kBatches batches of 42 ms held.
void fill(BatchClock* c, double* at) {
  for (int i = 0; i < BatchClock::kBatches; ++i) run(c, at, {42});
}

void the_window() {
  BatchClock c;
  double at = 1000;
  c.launched(8, 0, true, false, at);
  check(c.last() && near(c.window(), at), "no batch timed yet: the thread looks from the batch's start (" +
                                              ms(c.window() - at) + " past it)");
  // Sixteen batches of 40 to 55 ms, sleeps of 1.06 and 1.5 ms while the first two run.
  c.slept(1.06);
  at += 40;
  c.read(8, 8, false, at);
  c.launched(8, 0, true, false, at);
  c.slept(1.5);
  at += 41;
  c.read(8, 8, false, at);
  run(&c, &at, {55, 54, 53, 52, 51, 50, 49, 48, 47, 46, 45, 44, 43, 42});
  c.launched(8, 0, true, false, at);
  check(c.last() && near(c.window(), at + 44 - 2 * 1.5),
        "16 batches of 40 to 55 ms, sleeps of 1.06 and 1.5 ms: the thread looks from the fifth shortest's time (44 ms, "
        "a quarter of them shorter) less two sleeps of 1.5 ms (" + ms(c.window() - at) + ")");
  c.slept(2);
  check(near(c.window(), at + 44 - 2 * 2), "  a longer sleep while it runs: less two of that one (" +
                                                ms(c.window() - at) + ")");
}

void the_batches_held() {
  BatchClock c;
  double at = 1000;
  run(&c, &at, {30, 31, 32, 33, 34});
  for (int i = 0; i < BatchClock::kBatches - 5; ++i) run(&c, &at, {40});
  c.launched(8, 0, true, false, at);
  check(near(c.window(), at + 34), "batches of 30 to 34 ms among the last " + std::to_string(BatchClock::kBatches) +
                                       ", the rest 40: the fifth shortest (" + ms(c.window() - at) + ")");
  c.read(8, 8, false, at + 40);
  at += 40;
  c.launched(8, 0, true, false, at);
  check(near(c.window(), at + 40), "  one more held: the 30 ms batch forgotten (" + ms(c.window() - at) + ")");
}

void a_batch_read_in_part() {
  BatchClock c;
  double at = 1000;
  fill(&c, &at);
  // Six of a batch's eight results read as it ends, the next batch out onto the device it has left idle, the other
  // two read in the pass after: not that batch's end.
  c.launched(8, 0, true, false, at);
  c.read(6, 8, false, at + 42);
  c.launched(8, 2, true, false, at + 42.1);
  c.read(2, 10, false, at + 44.5);
  check(c.last() && near(c.window(), at + 42.1 + 42),
        "a batch read in part: the rest of its results are not the end of the batch out after it, which runs from its "
        "launch (the thread looks from " + ms(c.window() - at - 42.1) + " past it)");
  // Six read, the next batch out while the other two still run (the device not idle): it runs from then.
  at += 85.9;
  c.read(8, 8, false, at);
  c.launched(8, 0, true, false, at);
  c.read(6, 8, false, at + 43);
  c.launched(8, 2, false, false, at + 43.1);
  c.read(2, 10, false, at + 43.3);
  check(c.last() && near(c.window(), at + 43.1 + 42),
        "  out behind the rest of a batch read in part: from its launch (" + ms(c.window() - at - 43.1) + ")");
}

void a_batch_behind() {
  BatchClock c;
  double at = 1000;
  fill(&c, &at);
  c.launched(8, 0, true, false, at);
  c.launched(8, 8, false, false, at + 1);
  check(!c.last(), "a batch behind the one on the device: that one is not the last");
  c.read(8, 16, false, at + 41);
  check(c.last() && near(c.window(), at + 41 + 42), "the one before read: the batch behind runs from then (" +
                                                        ms(c.window() - at - 41) + ")");
  // A prompt's pass on the device as the batch before is read: the one behind may run after it.
  at += 83;
  c.read(8, 8, false, at);
  c.launched(8, 0, true, false, at);
  c.launched(8, 8, false, false, at + 1);
  c.read(8, 16, true, at + 41);
  check(!c.last(), "  a prompt's pass on the device as the one before is read: when the one behind began is not known");
}

void batches_unseen() {
  BatchClock c;
  double at = 1000;
  run(&c, &at, {30, 31, 32, 33});
  // Three out at once, the first two ending before one pass that reads both.
  c.launched(8, 0, true, false, at);
  c.launched(8, 8, false, false, at);
  c.launched(8, 16, false, false, at);
  c.read(16, 24, false, at + 90);
  check(!c.last(), "two batches read in one pass: the one behind them runs from a time not known");
  c.read(8, 8, false, at + 130);
  c.launched(8, 0, true, false, at + 130);
  check(near(c.window(), at + 130 + 90), "  the second of the two not timed (held 30 to 33 ms and the first's 90: " +
                                             ms(c.window() - at - 130) + ")");
}

void rounds_it_does_not_know() {
  BatchClock c;
  double at = 1000;
  // A session's own two rounds in flight (it ran alone) as the first batch goes out behind them.
  c.launched(8, 2, false, false, at);
  check(!c.last(), "a batch behind rounds put out before the clock: when it began is not known");
  c.read(1, 10, false, at + 20);
  c.read(1, 9, false, at + 40);
  check(!c.last(), "  those rounds read: not the batch's end");
  c.read(8, 8, false, at + 80);
  c.launched(8, 0, true, false, at + 80);
  check(c.last() && near(c.window(), at + 80), "  nor its time (none held: " + ms(c.window() - at - 80) + ")");
  // Rounds dropped unread (a generation's failure): what is on the device is not known.
  c.launched(8, 8, false, false, at + 81);
  c.read(0, 4, false, at + 82);
  check(!c.last(), "rounds dropped unread: the clock knows nothing on the device");
  c.reset();
  check(!c.last(), "reset: nothing on the device");
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  the_window();
  the_batches_held();
  a_batch_read_in_part();
  a_batch_behind();
  batches_unseen();
  rounds_it_does_not_know();
  return flyx::test::finish("batch_clock_test");
}
