// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Time: when a pass of steps finishes, given what each step computes and what it must copy, on one machine's links.
//
// Five channels, each running one operation at a time in step order:
//   kGpu    the step's page mapping, then its kernels;
//   kDisk   file -> pageable host memory (may start at the step's offer, before the pass: a prefetch begun during
//           the plan's solve);
//   kStage  pageable -> pinned staging (a CPU copy into a ring of staging_ring_bytes: a stage waits while the ring is
//           too full, and its bytes leave the ring when its pull is done);
//   kH2D    pinned -> device (the step's pull);
//   kD2H    device -> pinned (the step's write-back, after the step).
// Copies running at once share their links and buses (allocate_bandwidth); a copy pays its link's fixed overhead
// before its bytes move.  Step i starts when step i-1 is done and pull i is; pull k is issued when step k - d starts
// (d = prefetch_depth; the first d at the start), its stage stage_lead steps earlier.  With merge_initial_pulls the
// first d steps wait for all of the first d pulls (one barrier) instead of each its own.
//
// After a step, release_bytes it unlocks are copied back to the device (tail restore) in the H2D channel's idle time
// from that step's end on, never earlier: the backlog after step i is q_{i+1} = max(0, q_i + b_i - a_i), a_i the
// return capacity between the ends of steps i and i+1 (a_last = 0), and what is left after the last step is exposed.
//
// Times in milliseconds from the pass's start (0); the solve before it may run disk prefetches (negative offers).
#pragma once

#include <cstdint>
#include <limits>
#include <vector>

#include "core/plan/formula/topology.h"

namespace flyx::plan::formula {

enum class Channel : uint8_t { kGpu = 0, kDisk, kStage, kH2D, kD2H };
inline constexpr int kChannels = 5;

struct TimelineStep {
  double compute_ms = 0.0;  // the step's kernels
  double map_ms = 0.0;      // its page mapping on the GPU queue, before the kernels
  uint64_t disk_bytes = 0;
  uint64_t stage_bytes = 0;
  uint64_t pull_bytes = 0;
  uint64_t writeback_bytes = 0;
  uint64_t release_bytes = 0;  // copied back to the device after the step (tail restore)
  double offer_ready_ms = std::numeric_limits<double>::quiet_NaN();  // when its disk read may start; NaN: with its stage
};

struct TimelineLinks {
  LinkId disk = SingleGpuIds::kDiskRead;
  LinkId stage = SingleGpuIds::kStage;
  LinkId h2d = SingleGpuIds::kH2D;
  LinkId d2h = SingleGpuIds::kD2H;
  LinkId restore = SingleGpuIds::kH2D;  // tail-restore copies (run in the H2D channel's idle time)
};

struct TimelineConfig {
  int prefetch_depth = 1;       // d: pull k is issued when step k - d starts (0: when step k - 1 ends)
  int stage_lead = 0;           // stages are issued this many steps before their pulls
  bool merge_initial_pulls = false;
  uint64_t staging_ring_bytes = 0;  // 0: no limit; a stage larger than the ring runs alone in it
  TimelineLinks links;
};

struct TimelineResult {
  bool finishes = true;              // false: some copy never moves (a link of rate 0 carrying bytes); times are +inf
  double total_ms = 0.0;             // the last step, write-back and tail restore done
  double compute_ms = 0.0;           // sum of map + compute
  double exposed_stall_ms = 0.0;     // GPU idle before steps (sum of step_stall_ms)
  double exposed_return_ms = 0.0;    // tail restore after the GPU's last step
  double lower_bound_ms = 0.0;       // max(compute_ms, every channel's bytes at its uncontended rate) <= total_ms
  double return_backlog_bytes = 0.0;  // q_n
  std::vector<double> step_stall_ms;
  std::vector<double> step_start_ms;  // when each step's mapping starts
  std::vector<double> step_end_ms;
  double channel_busy_ms[kChannels] = {};
};

TimelineResult evaluate_timeline(const HardwareTopology& topo, const std::vector<TimelineStep>& steps,
                                 const TimelineConfig& config);

// The tail-restore backlog: q_{i+1} = max(0, q_i + unlocked[i] - capacity[i]) from q_0 = 0, returning q_n.  The
// capacity of a window serves only bytes unlocked by then (no borrowing of idle time before a release).
double return_backlog_bytes(const std::vector<double>& unlocked, const std::vector<double>& capacity);

}  // namespace flyx::plan::formula
