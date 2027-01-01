// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The time each round took on the device (core/exec/device_clock.h), told from when the host launched it and found it
// done: on an idle device, behind another, beside a prompt's pass, several launched together, and from several threads,
// whose rounds' times never add up to more than the wall time; and none where the host cannot know it.
#include "core/exec/device_clock.h"

#include <cmath>
#include <numeric>
#include <optional>
#include <thread>
#include <vector>

#include "core/os/os.h"
#include "tests/common/check.h"

using flyx::exec::DeviceClock;
using flyx::test::check;

namespace {

using Job = DeviceClock::Job;
using Pass = DeviceClock::Pass;

// `job` found done at `now` by a host that waited for it from `asked` on.
bool took(DeviceClock& clock, const Job& job, double asked, double now, double ms) {
  const std::optional<double> told = clock.found_done(job, asked, now);
  return told && std::abs(*told - ms) < 1e-9;
}
bool untold(DeviceClock& clock, const Job& job, double asked, double now) {
  return !clock.found_done(job, asked, now).has_value();
}

void test_one_after_another() {
  DeviceClock clock;
  const Job first = clock.launched(100.0, 100.5);
  check(took(clock, first, 100.5, 105.0, 5.0), "an idle device: from the launch");
  const Job second = clock.launched(105.5, 106.0), behind = clock.launched(107.0, 107.5);
  check(took(clock, second, 107.0, 112.0, 6.5) && took(clock, behind, 112.5, 118.0, 6.0),
        "launched behind another: from that one's end");
  check(took(clock, clock.launched(130.0, 130.5), 130.5, 136.0, 6.0), "the device idle in between: from the launch");
}

void test_beside_a_pass() {
  DeviceClock clock;
  Pass pass;
  clock.begin_pass(&pass, 0.0);
  Job round = clock.launched(2.0, 2.5);
  pass.watched_ms = 99.5;  // looked at every 0.5 ms
  clock.found_done(pass, 100.0, 100.0);
  round.watched_ms = 103.5;
  check(took(clock, round, 104.0, 104.0, 4.0), "behind a prompt's pass: from the pass's end");
  // Its pass is looked at only after the round behind it is read.
  clock.begin_pass(&pass, 110.0);
  pass.watched_ms = 111.0;
  round = clock.launched(112.0, 112.5);
  const Job next = clock.launched(113.0, 113.5);
  round.watched_ms = 213.5;
  check(untold(clock, round, 214.0, 214.0), "behind a pass not found done: not known");
  check(!clock.found_done(pass, 214.5, 214.5) && untold(clock, next, 215.0, 218.0),
        "the next round still shares part of its interval with the pass found done out of order");
  // Over at 230, found done at 240 and once more as its token is read; the round behind it takes 20.
  clock.begin_pass(&pass, 220.0);
  pass.watched_ms = 220.5;
  round = clock.launched(220.5, 221.0);
  check(!clock.found_done(pass, 240.0, 240.0) && !clock.found_done(pass, 240.1, 240.1) &&
            untold(clock, round, 240.2, 250.0),
        "behind a pass found done late, then again: not known");
}

void test_pass_runs_concurrently() {
  DeviceClock clock;
  const Job first = clock.launched(0.0, 1.0), second = clock.launched(2.0, 3.0);
  Pass pass;
  clock.begin_pass(&pass, 4.0);
  // Earlier rounds can slow down while a prompt runs on another session, even inside the launch itself.
  check(untold(clock, first, 1.0, 35.0), "a pass launched behind a round can still share its time");
  pass.watched_ms = 36.0;
  const Job third = clock.launched(36.0, 37.0);
  check(untold(clock, second, 37.0, 110.0), "both rounds ahead of the pass share its time");
  const Job fourth = clock.launched(110.0, 111.0);
  check(untold(clock, third, 111.0, 185.0) && untold(clock, fourth, 185.0, 265.0),
        "a round overtaking a pass does not end it for following rounds");
  clock.found_done(pass, 270.0, 270.0);
  check(took(clock, clock.launched(271.0, 271.5), 271.5, 275.0, 4.0), "timing resumes after the pass");

  Pass other;
  clock.begin_pass(&pass, 280.0);
  clock.begin_pass(&other, 281.0);
  clock.begin_pass(&other, 282.0);  // no poll between these two passes on one session
  clock.found_done(other, 283.0, 283.0);
  clock.found_done(other, 283.0, 283.0);  // its token read too
  check(untold(clock, clock.launched(284.0, 284.5), 284.5, 288.0), "the other session's pass is still running");
  clock.abandon(&pass, 289.0);
  check(took(clock, clock.launched(290.0, 290.5), 290.5, 294.0, 4.0), "no unread pass holds up later timing");
}

void test_host_held_up() {
  DeviceClock clock;
  clock.found_done(clock.launched(0.0, 0.5), 9.0, 10.0);
  // Launched at 10, over at 14; the host admits a request till 510.  The one behind it is over by then too.
  const Job late = clock.launched(10.0, 10.5), behind = clock.launched(10.5, 11.0);
  check(untold(clock, late, 510.0, 510.0) && untold(clock, behind, 510.1, 510.1),
        "found done late, and behind one found late: not known");
  Job seen = clock.launched(511.0, 511.5), after = clock.launched(512.0, 512.5);
  seen.watched_ms = 514.5;
  check(took(clock, seen, 515.0, 515.0, 4.0) && took(clock, after, 516.0, 519.0, 4.0),
        "launched since, and found done as they ended: known again");
  // Held up, and at the device again before the round is over.
  Job held = clock.launched(520.0, 520.5);
  held.watched_ms = 720.0;
  check(took(clock, held, 720.5, 820.0, 300.0), "a round longer than what held the host up: known");
}

void test_launch_keeps_pace() {
  // Each round of 4 ms is read, and the next but one launched right then, in 2 ms: no other look at the device.
  DeviceClock clock;
  Job ahead = clock.launched(0.0, 2.0), behind = clock.launched(2.0, 4.0);
  ahead.watched_ms = 4.0;
  bool known = took(clock, ahead, 4.0, 4.0, 4.0);
  for (double now = 4.0; known && now < 40.0; now += 4.0) {
    ahead = behind;
    behind = clock.launched(now, now + 2.0);
    clock.kept_pace(&ahead, behind, 2.0);
    known = took(clock, ahead, now + 2.1, now + 4.0, 4.0);
  }
  check(known, "a launch of half a round behind each: known");

  ahead = clock.launched(40.0, 40.0);
  behind = clock.launched(41.0, 42.0);
  ahead.watched_ms = 43.0;  // a look after the launch found the device still at work
  clock.kept_pace(&ahead, behind, 1.0);
  check(ahead.watched_ms == 43.0, "the launch cannot move a later observation back");
  clock.found_done(ahead, 43.0, 44.0);
  clock.found_done(behind, 44.0, 48.0);

  // The host launches a pass between this session's rounds. Its second launch waits for both jobs.
  ahead = clock.launched(50.0, 50.5);
  const Job pass = clock.launched(51.0, 52.0);
  behind = clock.launched(62.0, 62.0);
  clock.kept_pace(&ahead, behind, 10.0);
  check(untold(clock, ahead, 62.0, 62.0) && untold(clock, pass, 62.1, 62.1),
        "a launch behind a pass cannot credit its wait to the round before the pass");
  behind.watched_ms = 65.9;
  check(took(clock, behind, 66.0, 66.0, 3.9), "a later observation can time the following round");
}

void test_launched_together() {
  DeviceClock clock;
  Job batch = clock.launched(0.0, 0.5);
  batch.watched_ms = 19.5;
  check(took(clock, batch, 20.0, 20.0, 20.0) && took(clock, batch, 20.25, 20.25, 0.25) &&
            took(clock, batch, 20.5, 20.5, 0.25),
        "a batch found done together: the first has its time");
  batch = clock.launched(21.0, 21.5);
  check(untold(clock, batch, 300.0, 300.0) && untold(clock, batch, 300.1, 300.1),
        "a batch found done late: known of none of its rounds");
  // Over at 304 and found done at 307 by both of its sessions; the batch behind it is over at 308.
  batch = clock.launched(300.0, 300.5);
  const Job behind = clock.launched(300.5, 301.0);
  check(untold(clock, batch, 307.0, 307.0) && untold(clock, batch, 307.1, 307.1) &&
            untold(clock, behind, 307.2, 308.0),
        "behind a batch found done late twice: not known");
  batch = clock.launched(310.0, 318.0);
  batch.captured = true;
  const Job next = clock.launched(318.0, 318.5);
  check(untold(clock, batch, 318.5, 320.0) && untold(clock, batch, 320.0, 320.0) &&
            took(clock, next, 320.0, 324.0, 4.0),
        "capture hides the duration of the entire batch but its end still times the next round");
}

void test_threads() {
  DeviceClock clock;
  constexpr int kThreads = 4;
  std::vector<double> took(kThreads, 0.0);
  std::vector<std::thread> threads;
  const double began = flyx::os::now_ms();
  for (double& sum : took)
    threads.emplace_back([&] {
      for (int n = 0; n < 20000; ++n) {
        const double launched = flyx::os::now_ms();
        const Job job = clock.launched(launched, launched);
        sum += clock.found_done(job, launched, flyx::os::now_ms()).value_or(0.0);
      }
    });
  for (std::thread& t : threads) t.join();
  const double all = std::accumulate(took.begin(), took.end(), 0.0), wall = flyx::os::now_ms() - began;
  check(all > 0.0 && all <= wall * (1.0 + 1e-9),
        "threads: " + std::to_string(all) + " ms of rounds in " + std::to_string(wall) + " ms");
}

}  // namespace

int main() {
  test_one_after_another();
  test_beside_a_pass();
  test_pass_runs_concurrently();
  test_host_held_up();
  test_launch_keeps_pace();
  test_launched_together();
  test_threads();
  return flyx::test::finish("device_clock_test");
}
