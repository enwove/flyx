// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A request's link time on a plan (unified planner RFC, section 3.8): the expert residency, the session placement and
// the prefill pass width it runs on, priced by the link bytes its prefill passes and its decode rounds move (the joint
// fit's terms, core/plan/joint_fit.h, at the request's own positions):
//   prefill pass   moe_visits x (E - N) x (1 - (1 - topk / E)^rows) x expert bytes   (a pass's rows: nearly every
//                  cold expert), plus the exact positions past the device's part before the pass's end
//   decode round   as joint_bytes at the round's position
// converted to time at the link's rate (LinkModel, measured where it can be).  The load's pass-width choice
// (core/plan/pass_width.h) compares widths by it.  Expert residency and the copies' placement change no token on the
// mapped path (the same bits wherever an expert's page is), so a plan never changes the output.
#pragma once

#include <cstdint>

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

// Reply length prior (tokens) of the load-time pass-width pricing (pass_width.cpp).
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

// The link's rates; 0 where the backend provides no measurement (kDefaultLinkBytesPerMs is the fallback).
struct LinkModel {
  double bytes_per_ms = 0;  // measured host-to-device pinned staging rate (flyx_backend_api::link_rate)
  // A prompt pass's unstaged QSA fetch from host memory, as the backend measured it (flyx_backend_api::qsa_fetch_rate;
  // 0: not measured, priced at bytes_per_ms).
  double qsa_fetch_bytes_per_ms = 0;
  // A prefill pass's own time beside its rows' and its link reads (its experts' GEMMs launched however few rows each
  // takes: 6,000 a pass on Inkling-2): what fewer, wider passes save beside the cold reads.  Measured at load.
  double pass_ms = 0;
  // A decode round's parts against their bytes at the link's rate (1: as priced).
  // cold_cost, its cold experts' (uniform routing's bytes): below 1 where the backend keeps the experts the routes
  // favour, above 1 where scattered cold reads run under the link's rate (a few experts resident: about 6).
  // other_cost, its hosted copies' scans and exact host reads (whole streams: near 1 against the measured link rate,
  // or the ratio to the fallback when the backend provides no link_rate).  A prefill pass's rows touch nearly every
  // expert and read at the link's rate.
  double cold_cost = 1, other_cost = 1;
};
// Fallback host-to-device rate used ONLY when the backend does not provide flyx_backend_api::link_rate (e.g. cpu_ref)
// or its measurement fails; not a tuned constant for GPU links.
constexpr double kDefaultLinkBytesPerMs = 16e6;

// A round's link bytes at decode position `at` (joint_bytes' terms at one length), its cold experts' by cold_cost and
// its other reads' by other_cost.
double round_link_bytes(const MemorySizeCalculator& shape, int rows, const PlanPoint& p, int at, double cold_cost = 1,
                        double other_cost = 1);
// Of those, the cold experts' alone (the backend's routing profile where it reports one, else uniform routing).
double round_cold_bytes(const MemorySizeCalculator& shape, int rows, int experts);
// The link bytes of prefilling positions [from, to) in passes of `chunk` rows.
double prefill_link_bytes(const MemorySizeCalculator& shape, int chunk, const PlanPoint& p, int from, int to);

struct RequestCost {
  double prefill_ms = 0, decode_ms = 0;
  double total() const { return prefill_ms + decode_ms; }
};
// The request's link time on plan `p`: its prefill passes (of p.rows, else span.chunk, rows each) and its decode
// rounds.
RequestCost request_cost(const MemorySizeCalculator& shape, const PlanPoint& p, const RequestSpan& span, const LinkModel& link);

}  // namespace flyx::plan
