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
// and converts bytes to time at the link's rate (LinkModel, measured where it can be).  A pass also costs its rows'
// own compute, measured at load (LinkModel::compute): a measured pass time holds its fixed work, so fewer, wider
// passes save the cold reads this way, not the rows' work.  A switch moves the expert pages
// whose backing changes and the session's written state twice (out to host memory and back).  It goes ahead where
// this request's gain repays the switch's own time, and that gain plus what the requests after it are
// expected to gain (the recent requests' gains on the two plans, an EWMA: expected_gain) over the policy's horizon is
// at least cost_factor times the switch's time, and it is at least SwitchPolicy::min_gain of the request's time; a
// switch back soon after another needs twice the horizon margin.  So a short
// request after a long document goes back to the most experts where the recent requests say short ones follow, and a
// document's follow-ups stay where they are.  SwitchPolicy::ttft_guard can also bound the move by the request's
// predicted prefill.  Expert residency and the copies' placement change no token on
// the mapped path (the same bits wherever an expert's page is), so a plan never changes the output.
#pragma once

#include <cstdint>
#include <functional>
#include <string>

#include "core/plan/joint_fit.h"

namespace flyx::plan {

// What a request runs on: resident experts a layer, the session's placement and the rows a prefill pass takes.
struct PlanPoint {
  int experts = 0;           // resident experts a layer
  int device_positions = 0;  // exact positions on the device
  int hosted = 0;            // low-bit copies in host memory
  int strata_from = 0;       // AUTO's switch (the context or past it: every position exact)
  int rows = 0;              // a prefill pass's rows at most (0: the request's span.chunk)
  double qsa_round = 0;      // a round's reads into the QSA layers' device caches (flyx_seq_size::qsa_round_bytes)
  double qsa_prompt = 0;     // a prompt row's (flyx_seq_size::qsa_prompt_bytes)
  int max_ctx = 0;           // the sequence's allocation capacity, for resolving automatic QSA hosting
};

// Pre-request reply length prior (tokens) before any request finishes: shared by load-time pass-width pricing
// (pass_width.cpp) and per-request plan estimation (request_plans.cpp), replaced on the first completed request by the
// online reply-length EWMA (dyn_.output_ewma) or an explicit max_tokens.
inline constexpr int kReplyGuess = 512;

// A request as expected at its boundary.
struct RequestSpan {
  int reused = 0;   // positions already in the session's state
  int begin = 0;    // the prompt's end: its first decode position
  int end = 0;      // the expected last position (begin + the expected output)
  int chunk = 1024;  // a prefill pass's rows
  int rows = 1;     // a decode round's rows (1 + drafts)
  double tokens_per_round = 1;
};

// Which way a residency change moves expert pages: the device gives them to host memory (shrink: fewer experts
// resident, a prefill loan's lend) or takes them back (grow: more, a loan's return).  The two are timed apart: the
// device's allocation and remap work differs by direction (on Windows, WDDM places a grown piece by its size).
enum class PageWay { shrink, grow };
inline PageWay page_way(int from_experts, int to_experts) {
  return to_experts > from_experts ? PageWay::grow : PageWay::shrink;
}

// One way's measured price of a residency change's pages: the backend's own time for them (flyx_residency_cost::ms)
// against the bytes, and the call's time beyond that (remaps, publication).  0: unmeasured (the link's rate, no fixed).
struct PageRate {
  double bytes_per_ms = 0;
  double fixed_ms = 0;
};

// The measured compute time of one prefill pass by its rows (pass_width.h's PassCompute), where the load measured it:
// a pass's own time beside the link's reads is the rows' compute (at that pass's own row count) plus a fixed part.
struct PassCompute;

// The link's rates; 0 where the backend provides no measurement (kDefaultLinkBytesPerMs is the fallback).
struct LinkModel {
  double bytes_per_ms = 0;  // measured host-to-device pinned staging rate (flyx_backend_api::link_rate)
  // A residency change's pages each way: the load's seed (a step down and back past one device piece in every expert
  // plane: Engine::setup_request_plans) times each leg apart.  Request plans' moves and prefill loans price by them.
  PageRate shrink, grow;
  const PageRate& pages(PageWay way) const { return way == PageWay::grow ? grow : shrink; }
  // A prompt pass's unstaged QSA fetch from host memory, as the backend measured it (flyx_backend_api::qsa_fetch_rate;
  // 0: not measured, priced at bytes_per_ms).
  double qsa_fetch_bytes_per_ms = 0;
  // What residency changes took against that price (the backend's own time for one over the price of the pages it
  // planned), the recent ones' lower median: 1 until changes took longer.  Only changes that planned pages count: a
  // move of the session's placement alone has none to price, its time is relayout_ms's.
  double switch_scale = 1;
  // What moves took beside their residency change and their state's legs (the session's sequences freed and made
  // again, their graphs captured), the recent ones' lower median.  0 until a move was measured.
  double relayout_ms = 0;
  // A session's state through host memory and back (the snapshot's bytes each way, both counted, a millisecond): its
  // pieces allocated, saved, loaded, as a move takes it; the calibration's scratch state at load, then the recent
  // moves' lower median.  0: priced as pages.
  double state_bytes_per_ms = 0;
  // A change of the prefill passes' width: its plan lowered (twice where narrower) and the shared buffers resized; the
  // most measured (one lowering timed at load, then every move's).
  double width_ms = 0;
  // A prefill pass's own time beside its rows' and its link reads (its experts' GEMMs launched however few rows each
  // takes: 6,000 a pass on Inkling-2): what fewer, wider passes save beside the cold reads.  Measured at load.  Used
  // where `compute` has no curve: there, it prices every pass (the calibration pass less its cold reads, its few rows'
  // compute in it).  A measured curve's point is a whole pass less its cold reads and already holds that width's
  // fixed work, so pass_ms is not added beside it.
  double pass_ms = 0;
  // The rows' own compute measured at load: request_cost prices each prefill pass by compute->at(rows) at the pass's
  // own row count, in place of pass_ms.  Between measured points, linear in the rows; past a curve's ends, on the end
  // segment's slope (PassCompute::at).  A width the probe missed therefore costs what the measured points around it
  // say.  nullptr or empty: every pass costs pass_ms and the link's reads (link-only prices).
  const PassCompute* compute = nullptr;
  // A decode round's parts against their bytes at the link's rate (fit_rounds, from the measured rounds; 1: as priced).
  // cold_cost, its cold experts' (uniform routing's bytes): below 1 where the backend keeps the experts the routes
  // favour, above 1 where scattered cold reads run under the link's rate (a few experts resident: about 6).
  // other_cost, its hosted copies' scans and exact host reads (whole streams: near 1 against the measured link rate,
  // or the ratio to the fallback when the backend provides no link_rate).  A prefill pass's rows touch nearly every
  // expert and read at the link's rate.
  double cold_cost = 1, other_cost = 1;
};
constexpr double kColdLeast = 0.02, kColdMost = 50;  // the cold cost's bounds
constexpr double kOtherLeast = 0.1, kOtherMost = 10;  // the other reads' cost's bounds

// One request's decode as measured: its mean round time, and the round's parts at the link's rate as priced: its uniform
// cold reads and its other reads (hosted copies scanned, exact positions in host memory).
struct RoundSample {
  double round_ms = 0, cold_ms = 0, other_ms = 0;
};
// What the samples give: round_ms = compute_ms + cold x cold_ms + other x other_ms, by least squares beside a ridge
// towards the prices themselves (cold 1, other 1) of one weight for both (0.3 of a sample at the larger part's size,
// and 0.3 toward zero compute), so that a residual goes mostly to the part that dominates the rounds: rounds at a short
// position teach the cold cost, rounds past the switch with copies hosted the other.  A compute below 0 is refitted at
// 0, the costs within their bounds.  Samples that all read the same priced bytes (one split and row count) cannot
// separate their reads from their compute: the reads keep their prices and the remainder is compute, where it is not
// below 0.
struct RoundFit {
  double cold = 1, other = 1, compute_ms = 0;
};
RoundFit fit_rounds(const RoundSample* samples, int n);
// Fallback host-to-device rate used ONLY when the backend does not provide flyx_backend_api::link_rate (e.g. cpu_ref)
// or its measurement fails; not a tuned constant for GPU links.
constexpr double kDefaultLinkBytesPerMs = 16e6;

struct SwitchPolicy {
  double min_gain = 0.02;   // of the request's predicted time
  double cost_factor = 3;   // the gain over the horizon at least this many times the switch's time
  int horizon = 4;          // requests the gain counts over: this one and the next horizon - 1 (expected_gain's)
  double ewma = 0.5;        // a past request's weight is (1 - ewma)^age, the newest's 1
  double ttft_guard = 0;    // > 0: no switch longer than this share of the request's predicted prefill
  int dwell = 2;            // a switch back within this many requests of the last needs twice the margin
};

// A round's link bytes at decode position `at` (joint_bytes' terms at one length), its cold experts' by cold_cost and
// its other reads' by other_cost.
double round_link_bytes(const JointShape& shape, int rows, const PlanPoint& p, int at, double cold_cost = 1,
                        double other_cost = 1);
// Whether plan `p`'s decode rounds of `rows` rows read no more than `now`'s at every position of [begin, end]: a
// reply of unknown length's (unbounded: whatever its length, no round of it on `p` slower).  A round's bytes are
// linear in the position between either plan's switch, device part and QSA start, so the ends and each side of those
// decide.
bool decode_no_slower(const JointShape& shape, int rows, const PlanPoint& now, const PlanPoint& p, int begin, int end,
                      double cold_cost = 1, double other_cost = 1);
// Of those, the cold experts' alone (the backend's routing profile where it reports one, else uniform routing).
double round_cold_bytes(const JointShape& shape, int rows, int experts);
// The link bytes of prefilling positions [from, to) in passes of `chunk` rows.
double prefill_link_bytes(const JointShape& shape, int chunk, const PlanPoint& p, int from, int to);

struct RequestCost {
  double prefill_ms = 0, decode_ms = 0;
  double total() const { return prefill_ms + decode_ms; }
};
// The request's time on plan `p`: its prefill passes (of p.rows, else span.chunk, rows each: their link bytes, and
// their rows' measured compute where LinkModel::compute is measured, else their fixed pass_ms) and its decode rounds.
RequestCost request_cost(const JointShape& shape, const PlanPoint& p, const RequestSpan& span, const LinkModel& link);

// What a request like the recent ones gains on `next` against `now`: their gains weighed (1 - ewma)^age, `recent`
// the newest first, each loss at most `back_ms` (such a request moves back at its own boundary, for a switch's time).
// 0 where there are none.
double expected_gain(const JointShape& shape, const PlanPoint& now, const PlanPoint& next, const RequestSpan* recent,
                     int n, const LinkModel& link, double ewma, double back_ms = 1e300);
// The same with each request's gain priced by `gain(span)` (the prompt passes timed where they were: plan_estimate).
double expected_gain(const RequestSpan* recent, int n, double ewma, double back_ms,
                     const std::function<double(const RequestSpan&)>& gain);

struct SwitchVerdict {
  bool go = false;
  double gain_ms = 0;     // this request's time saved on the new plan
  double later_ms = 0;    // what each later request is expected to gain (expected_gain)
  double cost_ms = 0;     // the switch's predicted time
  double request_ms = 0;  // this request's predicted link time on the current plan
  std::string why;
};
SwitchVerdict judge_switch(RequestCost current, RequestCost candidate, uint64_t switch_bytes, PageWay way,
                           double later_ms, const LinkModel& link, const SwitchPolicy& policy, bool reverses,
                           uint64_t state_bytes = 0);
// Whether moving from `now` to `next` for this request pays: `switch_bytes` the bytes the move copies (the way from
// now's experts to next's), `later_ms` what each of the requests after it is expected to gain (expected_gain),
// `reverses` whether it undoes a switch made within the policy's dwell.  This request's gain must be at least
// SwitchPolicy::min_gain of its time and at least the switch's own time before the later requests' gains count.
SwitchVerdict judge_switch(const JointShape& shape, const PlanPoint& now, const PlanPoint& next,
                           const RequestSpan& span, uint64_t switch_bytes, double later_ms, const LinkModel& link,
                           const SwitchPolicy& policy, bool reverses, uint64_t state_bytes = 0);

// A residency change's price: `bytes` of pages moved `way` at that way's rate and fixed time (unscaled).
double pages_ms(uint64_t bytes, const LinkModel& link, PageWay way);
// A switch's predicted time: its pages' price scaled by what residency changes took against it (switch_scale), the
// session's `state_bytes` out and back at the state's own rate, and the rest of a move (relayout_ms).
double switch_ms(uint64_t bytes, const LinkModel& link, PageWay way, uint64_t state_bytes = 0);

}  // namespace flyx::plan
