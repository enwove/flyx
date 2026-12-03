// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Prefill passes against resident experts: an elastic load that fits its split at the least passes (the shortest a
// load shortens them to) can take wider ones for a few experts fewer, where the split leaves mapped experts in host
// memory.  A pass reads nearly every cold expert over the link once (its rows route to almost all of them), so a
// prompt in half the passes reads half as many; a decode round reads the cold experts its token routes to, so each
// expert fewer costs every round a little.  The load prices both on the reference requests (reference_spans) at the link's rate
// (request_cost), and takes the cheapest.  The candidates' sessions take the same room (each fills what the device
// leaves with its weights and passes). QSA reads depend on which candidates host QSA. Expert residency and pass width
// change no token on the mapped path (numerics.md: K for the passes).
#pragma once

#include <span>
#include <vector>

#include "core/plan/joint_fit.h"
#include "core/plan/request_plan.h"

namespace flyx::plan {

// Whole base passes at the backend's alignment, doubling to the largest aligned multiple the caller can use.
// Include measured widths that can run on the same grid. The caller supplies its actual context, backend and policy caps.
std::vector<int> pass_width_candidates(int base, int align, int limit, std::span<const int> measured = {});

// The requests a load prices its prefill passes on: a turn as the request plans expect one before any was seen, a
// reply of kReplyGuess tokens (request_plan.h) after a prompt computed fresh, ending at each of the joint fit's three lengths
// (joint_lengths: the start of a conversation, the middle and the end of the context), the fresh prompt the first's
// (4,096 positions, the context where it is shorter, less the reply: 3,584 tokens) and the rest of the context before
// it a prefix the cache holds.  Not a prompt filling the context: a long prompt is mostly a prefix the cache already
// holds, and pricing every request as one would trade the usual request's rounds for passes it never runs; a long
// fresh prompt is the request plans' to price at its boundary, by its own length.  The rounds still read the K/V of
// the whole conversation before them.
void reference_spans(int ctx, int chunk, RequestSpan out[3]);
// Measured compute time of one prefill pass of `rows` tokens on this model, device and kernel mode (wall time less
// link time), as sorted (rows, ms) points.  Empty: no compute measurement (0 ms, preserving link-only prices).
struct PassCompute {
  struct Point {
    int rows = 0;
    double ms = 0;
  };
  std::vector<Point> points;  // sorted by rows ascending, unique rows > 0, ms >= 0
  bool empty() const { return points.empty(); }
  void set(int rows, double ms);
  bool has(int rows) const;
  double at(int rows) const;
};

// The reference requests' mean time on `p` in passes of `chunk` rows (request_cost), plus `pass_bytes` more a pass
// (what every pass reads besides: the layers left in host memory, streamed whole) and each pass's measured compute
// time (where given; nullptr or empty keeps link-only prices).
double reference_cost(const JointShape& shape, const PlanPoint& p, int ctx, int chunk, double pass_bytes = 0,
                      const LinkModel& link = {}, const PassCompute* compute = nullptr);

// A split and the prefill passes it holds beside a session.
struct PassWidth {
  int experts = 0;         // resident experts a layer
  int rows = 0;            // a prefill pass's rows
  bool qsa_stage = false;  // stage QSA layers' host K/V on the device during wide prefill passes
  bool qsa_hosted = false; // QSA layers' K/V live in host memory
  int qsa_device_positions = 0;  // device position budget for the hosted QSA caches
};

// The reference requests' cost on `w` (reference_cost: its passes' cold expert reads, QSA host K/V prefill reads when
// qsa_hosted is set, compute, and its rounds'), every other position exact on the device.
double pass_width_cost(const JointShape& shape, const PassWidth& w, int ctx, const LinkModel& link = {},
                       const PassCompute* compute = nullptr);

// Of the candidates (the most experts first), the index of the cheapest by pass_width_cost, the earliest within
// kJointTie of it (a model's margin: more experts).  Their costs in *costs where given.  -1 where there are none.
int cheapest_width(const JointShape& shape, const std::vector<PassWidth>& candidates, int ctx,
                   std::vector<double>* costs = nullptr, const LinkModel& link = {},
                   const PassCompute* compute = nullptr);

}  // namespace flyx::plan
