// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A request's plan (unified planner RFC, section 3.8): at a request's boundary, the expert residency and the session
// placement its expected length runs fastest on, and whether moving there pays for the move.
//
// The load's joint fit (core/plan/joint_fit.h) picks one split for the whole context.  A server at a long context
// serves short requests too, which run best on the most experts with the session's low-bit copies in host memory
// (nothing reads them below the AUTO switch), while a long document's rounds scan every hosted copy whole and read
// exact positions past the device's part over the link.  This file prices one request on a plan, as the link bytes
// its prefill passes and its decode rounds move (the joint fit's terms, at the request's own positions):
//   prefill pass   moe_visits x (E - N) x (1 - (1 - topk / E)^rows) x expert bytes   (a pass's rows: nearly every
//                  cold expert), plus the exact positions past the device's part before the pass's end
//   decode round   as joint_bytes at the round's position
// and converts bytes to time at the link's rate (LinkModel, measured where it can be).  A switch moves the expert pages
// whose backing changes and the session's written state twice (out to host memory and back).  It goes ahead where
// this request gains at least SwitchPolicy::min_gain of its time and its gain plus what the requests after it are
// expected to gain (the recent requests' gains on the two plans, an EWMA: expected_gain) over the policy's horizon is
// at least cost_factor times the switch's time, a switch back soon after another needing twice that.  So a short
// request after a long document goes back to the most experts where the recent requests say short ones follow, and a
// document's follow-ups stay where they are.  SwitchPolicy::ttft_guard can also bound the move by the request's
// predicted prefill.  Expert residency and the copies' placement change no token on
// the mapped path (the same bits wherever an expert's page is), so a plan never changes the output.
#pragma once

#include <cstdint>
#include <string>

#include "core/plan/joint_fit.h"

namespace flyx::plan {

// What a request runs on: resident experts a layer and the session's placement.
struct PlanPoint {
  int experts = 0;           // resident experts a layer
  int device_positions = 0;  // exact positions on the device
  int hosted = 0;            // low-bit copies in host memory
  int strata_from = 0;       // AUTO's switch (the context or past it: every position exact)
};

// A request as expected at its boundary.
struct RequestSpan {
  int reused = 0;   // positions already in the session's state
  int begin = 0;    // the prompt's end: its first decode position
  int end = 0;      // the expected last position (begin + the expected output)
  int chunk = 1024;  // a prefill pass's rows
  int rows = 1;     // a decode round's rows (1 + drafts)
  double tokens_per_round = 1;
};

// The link's rates; 0 where not known (kDefaultLinkBytesPerMs stands in).
struct LinkModel {
  double bytes_per_ms = 0;         // a round's and a pass's reads over the link
  double switch_bytes_per_ms = 0;  // a switch's copies (pages moved, snapshots): measured at the last switch
  double switch_fixed_ms = 0;      // a switch's time beyond its bytes (remaps, sequences created)
  // A decode round's cold reads against uniform routing's: the backend keeps the experts the routes favour, so a
  // round reads fewer cold experts than uniform routing touches (learned from the rounds; 1: uniform).  A prefill
  // pass's rows touch nearly every expert either way.
  double cold_share = 1;
};
constexpr double kDefaultLinkBytesPerMs = 16e6;  // 16 GB/s: a PCIe 4.0 x16 link's copies, or 5.0 x8

struct SwitchPolicy {
  double min_gain = 0.02;   // of the request's predicted time
  double cost_factor = 3;   // the gain over the horizon at least this many times the switch's time
  int horizon = 4;          // requests the gain counts over: this one and the next horizon - 1 (expected_gain's)
  double ewma = 0.5;        // a past request's weight is (1 - ewma)^age, the newest's 1
  double ttft_guard = 0;    // > 0: no switch longer than this share of the request's predicted prefill
  int dwell = 2;            // a switch back within this many requests of the last needs twice the margin
};

// A round's link bytes at decode position `at` (joint_bytes' terms at one length), its cold experts' by cold_share.
double round_link_bytes(const JointShape& shape, int rows, const PlanPoint& p, int at, double cold_share = 1);
// Of those, the cold experts' alone (uniform routing).
double round_cold_bytes(const JointShape& shape, int rows, int experts);
// The link bytes of prefilling positions [from, to) in passes of `chunk` rows.
double prefill_link_bytes(const JointShape& shape, int chunk, const PlanPoint& p, int from, int to);

struct RequestCost {
  double prefill_ms = 0, decode_ms = 0;
  double total() const { return prefill_ms + decode_ms; }
};
// The request's link time on plan `p`: its prefill passes and its decode rounds.
RequestCost request_cost(const JointShape& shape, const PlanPoint& p, const RequestSpan& span, const LinkModel& link);

// What a request like the recent ones gains on `next` against `now`: their gains weighed (1 - ewma)^age, `recent`
// the newest first, each loss at most `back_ms` (such a request moves back at its own boundary, for a switch's time).
// 0 where there are none.
double expected_gain(const JointShape& shape, const PlanPoint& now, const PlanPoint& next, const RequestSpan* recent,
                     int n, const LinkModel& link, double ewma, double back_ms = 1e300);

struct SwitchVerdict {
  bool go = false;
  double gain_ms = 0;     // this request's time saved on the new plan
  double later_ms = 0;    // what each later request is expected to gain (expected_gain)
  double cost_ms = 0;     // the switch's predicted time
  double request_ms = 0;  // this request's predicted link time on the current plan
  std::string why;
};
// Whether moving from `now` to `next` for this request pays: `switch_bytes` the bytes the move copies, `later_ms` what
// each of the requests after it is expected to gain (expected_gain), `reverses` whether it undoes a switch made within
// the policy's dwell.
SwitchVerdict judge_switch(const JointShape& shape, const PlanPoint& now, const PlanPoint& next,
                           const RequestSpan& span, uint64_t switch_bytes, double later_ms, const LinkModel& link,
                           const SwitchPolicy& policy, bool reverses);

// The switch's predicted time from its bytes.
double switch_ms(uint64_t bytes, const LinkModel& link);

}  // namespace flyx::plan
