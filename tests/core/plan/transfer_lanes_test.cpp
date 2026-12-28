// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Tests for the transfer lanes of a walked pass (core/plan/transfer_lanes.h): the cases whose times are known by hand,
// and random jobs against a model that finds each instant's rates by raising one level until a limit stops it.
#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "core/plan/transfer_lanes.h"
#include "tests/common/check.h"

using flyx::plan::TransferLanes;
using flyx::test::check;

namespace {

using Rng = std::mt19937;
int pick(Rng& rng, int lo, int hi) { return lo + int(rng() % uint32_t(hi - lo + 1)); }

struct Transfer {
  int lane = 0;
  double bytes = 0.0;
  double rate = 0.0;
  double ready = 0.0;
  bool on_link = false;
  std::vector<int> after;  // jobs it waits for
  double start = -1.0;
  double end = -1.0;
};

double ddr_per_byte(int lane) { return lane == TransferLanes::kStage ? 2.0 : 1.0; }

// Each running job's payload rate: DDR demand rises at one level for all, a job stops at its own rate, all stop when
// the DDR cap is used up and those on the link when the link is.
std::vector<double> rates_at(const std::vector<Transfer>& jobs, const std::vector<int>& running, double ddr_cap,
                             double link_cap) {
  std::vector<double> ddr(running.size(), 0.0);
  std::vector<bool> stopped(running.size(), false);
  const double cap = ddr_cap > 0.0 ? ddr_cap : 1e18;
  double level = 0.0;
  while (std::find(stopped.begin(), stopped.end(), false) != stopped.end()) {
    // How far the level may rise before the next limit.
    double used = 0.0, link = 0.0, rising = 0.0, rising_link = 0.0, own = 1e18;
    for (size_t i = 0; i < running.size(); ++i) {
      const Transfer& j = jobs[size_t(running[i])];
      used += ddr[i];
      if (j.on_link) link += ddr[i];
      if (stopped[i]) continue;
      rising += 1.0;
      if (j.on_link) rising_link += 1.0;
      own = std::min(own, j.rate * ddr_per_byte(j.lane) - level);
    }
    const double to_cap = (cap - used) / rising;
    const double to_link = rising_link > 0.0 ? (link_cap - link) / rising_link : 1e18;
    const double rise = std::min({own, to_cap, to_link});
    level += rise;
    for (size_t i = 0; i < running.size(); ++i) {
      if (stopped[i]) continue;
      const Transfer& j = jobs[size_t(running[i])];
      ddr[i] = level;
      const double tiny = 1e-9 * (1.0 + level);
      stopped[i] = j.rate * ddr_per_byte(j.lane) - level <= tiny || to_cap - rise <= tiny ||
                   (j.on_link && to_link - rise <= tiny);
    }
  }
  std::vector<double> out;
  for (size_t i = 0; i < running.size(); ++i) out.push_back(ddr[i] / ddr_per_byte(jobs[size_t(running[i])].lane));
  return out;
}

void simulate(std::vector<Transfer>* jobs, double ddr_cap, double link_cap) {
  std::vector<double> left;
  for (const Transfer& j : *jobs) left.push_back(j.bytes);
  double t = 0.0;
  for (;;) {
    std::vector<int> running;
    double next = 1e18;
    bool all_done = true;
    for (int lane = 0; lane < 3; ++lane) {
      for (size_t i = 0; i < jobs->size(); ++i) {
        Transfer& j = (*jobs)[i];
        if (j.lane != lane || j.end >= 0.0) continue;
        all_done = false;
        double ready = j.ready;
        for (const int p : j.after) {
          const double end = (*jobs)[size_t(p)].end;
          ready = std::max(ready, end < 0.0 ? 1e18 : end);
        }
        if (ready <= t) {
          if (j.start < 0.0) j.start = t;
          running.push_back(int(i));
        } else {
          next = std::min(next, ready);
        }
        break;  // a lane runs its jobs one at a time, in order
      }
    }
    if (all_done) return;
    const std::vector<double> rate = rates_at(*jobs, running, ddr_cap, link_cap);
    double finish = 1e18;
    for (size_t i = 0; i < running.size(); ++i) finish = std::min(finish, t + left[size_t(running[i])] / rate[i]);
    const double until = std::min(next, finish);
    for (size_t i = 0; i < running.size(); ++i) {
      const size_t id = size_t(running[i]);
      const double end = t + left[id] / rate[i];
      left[id] -= rate[i] * (until - t);
      if (end <= until * (1.0 + 1e-13)) {
        left[id] = 0.0;
        (*jobs)[id].end = until;
      }
    }
    t = until;
  }
}

void test_random_jobs_match_the_model() {
  Rng rng(3);
  int wrong = 0, contended = 0;
  for (int round = 0; round < 4000; ++round) {
    const double ddr_cap = pick(rng, 0, 2) == 0 ? 0.0 : double(pick(rng, 5, 60));
    const double link_cap = double(pick(rng, 20, 40));
    const bool in_place = pick(rng, 0, 1) == 1;
    std::vector<Transfer> jobs;
    TransferLanes lanes(ddr_cap, link_cap, 8, 8, 8);
    double at = 0.0;
    for (int i = pick(rng, 1, 14); i > 0; --i) {
      Transfer j;
      j.lane = pick(rng, 0, in_place ? 2 : 1);
      j.bytes = double(pick(rng, 1, 400));
      j.on_link = j.lane == TransferLanes::kMapped || (j.lane == TransferLanes::kCopy && pick(rng, 0, 2) > 0);
      // No flow on the link is faster than the link alone.
      j.rate = double(pick(rng, 1, j.on_link ? int(link_cap) : 40));
      at += 0.5 * pick(rng, 0, 9);
      j.ready = at;
      const int id = lanes.add(j.lane, uint64_t(j.bytes), j.rate, j.ready, j.on_link);
      if (id > 0 && pick(rng, 0, 2) == 0) {
        const int p = pick(rng, 0, id - 1);
        j.after.push_back(p);
        lanes.wait_for(id, p);
      }
      jobs.push_back(j);
    }
    std::string err;
    if (!lanes.run_all(&err)) ++wrong;
    simulate(&jobs, ddr_cap, link_cap);
    for (size_t i = 0; i < jobs.size(); ++i) {
      const TransferLanes::Job& got = lanes.job(int(i));
      const double tolerance = 1e-6 * (1.0 + jobs[i].end);
      wrong += std::abs(got.start - jobs[i].start) > tolerance || std::abs(got.end - jobs[i].end) > tolerance;
      contended += !got.solo;
    }
  }
  check(wrong == 0, "every job starts and ends when the model says");
  check(contended > 1000, "many jobs shared a limit");
}

void test_jobs_alone_keep_their_own_time() {
  TransferLanes lanes(0.0, 10.0, 2, 2, 0);
  const int stage = lanes.add(TransferLanes::kStage, 30, 3.0, 1.0);
  const int pull = lanes.add(TransferLanes::kCopy, 100, 10.0, 0.0, true);
  lanes.wait_for(pull, stage);
  const int fence = lanes.add(TransferLanes::kCopy, 0, 10.0, 5.0);
  std::string err;
  check(lanes.run_until(stage, &err) && lanes.job(stage).end == 1.0 + 30 / 3.0, "a job ends at start + bytes / rate");
  check(lanes.run_all(&err) && lanes.job(pull).start == 11.0 && lanes.job(pull).end == 21.0,
        "a pull starts when its staging copy has landed");
  check(lanes.job(fence).start == 21.0 && lanes.job(fence).end == 21.0,
        "a fence waits behind the pull and takes no time");
  check(lanes.free_at(TransferLanes::kCopy) == 21.0 && lanes.job(pull).solo, "the lane is free at its last job's end");
}

void test_a_cap_is_shared_and_given_back() {
  // Stage 10 B/ms = 20 DDR, copy 10: under a cap of 20 each gets 10 DDR, so 5 and 10 payload bytes/ms.
  TransferLanes lanes(20.0, 10.0, 1, 1, 0);
  const int stage = lanes.add(TransferLanes::kStage, 100, 10.0, 0.0);
  const int copy = lanes.add(TransferLanes::kCopy, 100, 10.0, 0.0, true);
  std::string err;
  check(lanes.run_all(&err) && std::abs(lanes.job(copy).end - 10.0) < 1e-12, "the copy keeps its rate");
  check(std::abs(lanes.job(stage).end - 15.0) < 1e-12, "the stage takes the whole cap once the copy is done");
  check(!lanes.job(stage).solo && lanes.job(stage).busy_ms == lanes.job(stage).end, "its busy time is its span");
}

void test_in_place_reads_share_the_link() {
  // No DDR cap: a pull at 10 and a read at 8 on a link of 10 get 5 each; a write-back runs the other way, unhindered.
  for (const bool pull : {true, false}) {
    TransferLanes lanes(0.0, 10.0, 0, 1, 1);
    const int copy = lanes.add(TransferLanes::kCopy, 50, 10.0, 0.0, pull);
    const int read = lanes.add(TransferLanes::kMapped, 40, 8.0, 0.0, true);
    std::string err;
    check(lanes.run_all(&err), "the lanes drain");
    check(std::abs(lanes.job(read).end - (pull ? 8.0 : 5.0)) < 1e-12, "the read's end");
    check(std::abs(lanes.job(copy).end - (pull ? 9.0 : 5.0)) < 1e-12, "the copy's end");
  }
}

void test_staged_bytes_cost_two_ddr_bytes() {
  check(flyx::plan::host_ddr_cap(-1.0) == 0.0 && flyx::plan::host_ddr_cap(INFINITY) == 0.0 &&
            flyx::plan::host_ddr_cap(7.0) == 7.0,
        "only a finite positive cap is one");
  check(flyx::plan::staged_byte_ms(4.0, 0.0) == 0.25, "without a cap a staged byte takes its lane's time");
  check(flyx::plan::staged_byte_ms(4.0, 4.0) == 0.5, "under a cap of its own rate, twice that");
}

}  // namespace

int main() {
  test_jobs_alone_keep_their_own_time();
  test_a_cap_is_shared_and_given_back();
  test_in_place_reads_share_the_link();
  test_staged_bytes_cost_two_ddr_bytes();
  test_random_jobs_match_the_model();
  return flyx::test::finish("transfer_lanes_test");
}
