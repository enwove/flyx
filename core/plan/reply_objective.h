// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a reply's time is worth to whoever reads it, and what a load takes its replies to be until it measures them.
#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string_view>

namespace flyx::plan {

// What a reply's time is worth to whoever reads it, as one cost (docs/design/weight-offload.md, "The objective"): a
// reply costs its whole time, and the time until its first output once more for each unit of first_output_weight; a
// wait in the queue before its prompt runs counts there where queue_counts.
struct ReplyObjective {
  double first_output_weight = 0.0;
  bool queue_counts = true;
  // What `until_first_ms` before the reply's first output and `after_ms` after it cost.
  double cost_ms(double until_first_ms, double after_ms) const {
    return (1.0 + first_output_weight) * until_first_ms + after_ms;
  }
  // What a millisecond of the reply's time costs now.
  double ms_weight(bool first_output_shown) const { return first_output_shown ? 1.0 : 1.0 + first_output_weight; }
  bool operator==(const ReplyObjective&) const = default;
};

// What a millisecond of a queued request's wait costs: it comes before the request's first output, and counts where the
// queue's wait does.
inline double queued_weight(const ReplyObjective& o) { return o.queue_counts ? 1.0 + o.first_output_weight : 0.0; }

// Who reads the replies (`--workload`, a request's "workload"):
//   chat       a person reading the stream: the wait for its first output is what they feel, the stream outruns their
//              reading after it (kChatFirstOutputWeight);
//   agent      a program that takes the whole reply (a coding agent's step, a tool call): its whole time alone;
//   batch      work run for its throughput: a reply's whole time, and no wait in the queue counted;
//   automatic  as each request is read: a streamed reply as chat, one returned whole as agent.
enum class WorkloadKind : uint8_t { automatic, chat, agent, batch };
// Finite, so that no choice trades whole time for the first output without bound: a stream slowed below its reader's
// pace makes them wait again.
inline constexpr double kChatFirstOutputWeight = 10.0;
bool parse_workload_kind(std::string_view text, WorkloadKind* out);
const char* workload_kind_name(WorkloadKind kind);
// What a "workload" parse_workload_kind does not read is told, by the server and the C API alike.
inline constexpr const char* kWorkloadKindRefusal = "workload must be auto, chat, agent or batch";

// A choice of objective, the load's (EngineOptions::workload) or a request's (GenerateRequest::workload): its kind, and
// a weight in place of the kind's (valid_first_output_weight).
struct WorkloadChoice {
  std::optional<WorkloadKind> kind;
  std::optional<double> first_output_weight;
};
// The kind in force for a request: its own, else the load's, else automatic.
inline WorkloadKind workload_in_force(const WorkloadChoice& load, const WorkloadChoice& request) {
  return request.kind.value_or(load.kind.value_or(WorkloadKind::automatic));
}
// A request's objective: its own weight, else its own kind's, else the load's weight, else the load's kind's (automatic
// read by `streams`: whether the reply is streamed to its reader); 0 where the request `shows_output` none (a prompt
// only prepared, scored or captured), whatever was chosen.  The queue counts unless the kind in force
// (workload_in_force) is batch.
ReplyObjective reply_objective(const WorkloadChoice& load, const WorkloadChoice& request, bool streams,
                               bool shows_output);
// The load's objective as a report gives it (`flyx bench --json`, the telemetry's model): the kind in force for a
// request with no choice of its own, and what that request's first output weighs when its reply is streamed.
struct ReportedObjective {
  WorkloadKind kind = WorkloadKind::automatic;
  double first_output_weight = 0.0;
  bool operator==(const ReportedObjective&) const = default;
};
ReportedObjective reported_objective(const WorkloadChoice& load);
// The most a weight may be: there a millisecond before the first output already outweighs a quarter hour of reply, and
// a cost stays far inside a double's exact range.
inline constexpr double kMaxFirstOutputWeight = 1e6;
// A weight a request or a flag may give: a number from 0 to kMaxFirstOutputWeight.
inline bool valid_first_output_weight(double w) { return w >= 0.0 && w <= kMaxFirstOutputWeight; }
// What a "first_output_weight" that valid_first_output_weight refuses is told, by the server and the C API alike.
inline constexpr const char* kFirstOutputWeightRefusal = "first_output_weight must be a number from 0 to 1e6";

// What the run-time choices assume of a load's replies until it measures them (reply_estimates), whoever reads them.
// No solve reads these.
inline constexpr double kPriorDecodeRounds = 64.0;     // the decode rounds a reply takes
inline constexpr double kPriorTokensUntilShown = 1.0;  // a reply's first output comes with its first token
// The tokens decoded for each prompt pass wider than a round: a conversation's first prompt is the wide one, its later
// prompts read the replies back, and four replies of 256 tokens follow it.  The room for such passes is chosen at load,
// before any reply is measured (UnifiedPlanner::bound_pass_room).
inline constexpr int kPriorPassTokens = 1024;
// What the run-time choices read of a load's replies: what the load measured, the prior where it measured none.
struct ReplyEstimates {
  double reply_tokens = 0.0;                           // the tokens a reply decodes (0: none measured)
  double decode_rounds = kPriorDecodeRounds;           // the decode rounds it takes
  double tokens_until_shown = kPriorTokensUntilShown;  // the tokens it has given when its first output is shown
  double first_output_weight = 0.0;                    // its replies' mean (ReplyObjective's)
  double queued = 0.0;                                 // the requests queued now, queued_weight each
  bool operator==(const ReplyEstimates&) const = default;
};
// The tokens a generation still decodes: a reply's (ReplyEstimates::reply_tokens) within `budget` (none below 0).
inline double tokens_ahead(const ReplyEstimates& e, int budget) {
  return std::min(e.reply_tokens, double(std::max(budget, 0)));
}

}  // namespace flyx::plan
