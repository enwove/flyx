// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The decode layouts a load prepares, and which of them decoding is in (UnifiedPlanner::weigh_decode_layouts).
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <vector>

#include "core/plan/layout_prices.h"
#include "core/plan/layout_times.h"
#include "core/plan/plan_request.h"

namespace flyx::plan {

// The transfers a layout leaves on the prompt's critical path. Keep the return separate:
// the first token can already have reached the reader when the decode weights come back.
struct PromptTransfers {
  int rows = 0;
  double pass_ms = 0.0, return_ms = 0.0;
};
using LayoutPromptCosts = std::array<double, kReplyClasses>;

// Recent prompts on this set of placements. A width never seen on one side gives no evidence
// about their difference. Replacing the placements drops their prompt costs.
class LayoutPrompts {
 public:
  void note(size_t entered, size_t layouts, PromptTransfers prompt, ReplyObjective objective, bool shown);
  const LayoutPromptCosts& costs() const { return costs_; }

 private:
  struct Sample {
    int rows;
    double weight, return_weight;
  };
  struct Width {
    std::array<std::optional<PromptTransfers>, kReplyClasses> quote;
    double weight = 0.0, return_weight = 0.0;
  };
  std::map<int, Width> widths_;
  std::vector<Sample> recent_;
  size_t next_ = 0;
  LayoutPromptCosts costs_{};
};
// The class of a load's replies where nothing says otherwise: drafted where it drafts.
inline ReplyClass expected_class(bool drafts) { return drafts ? ReplyClass::drafted : ReplyClass::plain; }

// What a load's replies are made of: what a decode layout is solved for.  The load states it (workload_prior), and the
// sessions follow those that decode together once the layouts for them pay their move
// (UnifiedPlanner::weigh_decode_layouts).
struct Workload {
  // The drafts a round of each class verifies (WorkBatch::round_width): plain decoding's 0, the lookups' 0 where none
  // are looked up.
  std::array<int, kReplyClasses> round_width{};
  int sessions = 1;  // decoding together (RuntimeStateSnapshot::decode_sessions)
  // The replies' ReplyObjective::first_output_weight as the load states it, which the room every session keeps for
  // prompt passes is weighed at (UnifiedPlanner::bound_pass_room).  No measurement replaces it.
  double first_output_weight = 0.0;
  bool operator==(const Workload&) const = default;
};
// The workload a load starts from, whoever reads its replies (every WorkloadKind): one session; where it drafts, the
// drafted round the one the load expects (`expected_width`: Engine::compute_unified_decode_round_width); a lookup of
// the most drafts a launch of FLYX_MAX_ROWS rows holds (`lookup_widths`: Plans::given_widths; none below FLYX_MAX_ROWS:
// 0); `first_output_weight` its replies'.
Workload workload_prior(bool drafts, int expected_width, const std::vector<int>& lookup_widths,
                        double first_output_weight);

// What a decode layout is solved for: its class, the drafts its round verifies, the sessions decoding together.  Eight
// bytes: the planner keeps the one decoding is in in one lock-free atomic (UnifiedPlanner::decode_round).
struct DecodeLayoutRound {
  int32_t sessions = 1;
  int8_t round_width = 0;  // a round holds at most FLYX_MAX_ROWS rows
  ReplyClass cls = ReplyClass::drafted;
  double draft_share() const { return cls == ReplyClass::drafted ? 1.0 : 0.0; }
  void stamp(WorkBatch* work) const {
    work->round_width = round_width;
    work->draft_share = draft_share();
  }
  void stamp(PlanRequest* req) const {
    stamp(&req->work);
    req->state.decode_sessions = sessions;
  }
  bool operator==(const DecodeLayoutRound&) const = default;
};
static_assert(sizeof(DecodeLayoutRound) == 8 && std::is_trivially_copyable_v<DecodeLayoutRound>);
// The round the layout of `cls` is solved for under `workload`.
DecodeLayoutRound class_round(const Workload& workload, ReplyClass cls);

// A decode layout the planner prepared (UnifiedPlanner::prepare_decode_layouts).
struct PreparedLayout {
  DecodeLayoutRound round;      // what it is solved for
  UnifiedPlan plan;             // as solved (its owner drops it once the layout is priced and placed)
  LayoutRoundPrices prices;     // a session's rounds: what the chooser's costs start from in it (empty: not priced)
  LayoutRoundPrices together;   // the rounds of round.sessions decoding together: what its rate is weighed by
  std::vector<double> move_ms;  // publishing each layout of its set in its place (layout_move_ms), by index; itself 0
  // Kept past publication, when the solved plans themselves are dropped.
  struct GraphUse {
    RuntimeStateSnapshot::GraphRoom room;
    uint64_t borrowed = 0;
    uint32_t captures = 0;
  } graphs{};
  uint64_t device_need = 0;  // the walk's device bytes, including the part borrowed from graphs
};
// `layout`'s prices of decode layout `plan` at a context of `context` tokens on `cache_layers` (price_layout_rounds):
// a session's (`one` where priced already), and those of layout->round.sessions decoding together.
void price_prepared_layout(PreparedLayout* layout, const LayoutRounds& rounds, const UnifiedPlan& plan,
                           const interfaces::ResourceManifest& manifest, int context,
                           const std::vector<int>& cache_layers, const LayoutRoundPrices* one = nullptr);
// The round prices `fresh` of one layout in the terms of another's `kept`, which were priced earlier and are `now` if
// priced again: each round of `fresh` times kept / now of that round.  Prices taken at different times differ by the
// experts' heat and the cached layers of the time; in one set of terms two layouts differ by their placements alone,
// and the costs the chooser learned in the one stay true in the other.
LayoutRoundPrices in_terms_of(const LayoutRoundPrices& kept, const LayoutRoundPrices& now, LayoutRoundPrices fresh);
// The tokens a millisecond each of `layouts` decodes `mix` at by its prices: layout_rate of its `together` for its
// sessions.
std::vector<double> prepared_rates(const std::vector<PreparedLayout>& layouts, const LayoutRounds& rounds,
                                   const DecodedMix& mix);
// The tokens a millisecond each layout decodes `mix` at, its prices corrected by the rounds timed in it (known[i]).
// Compare like rounds with the reference, then put the rates on the clock of layout `here`, so the time saved can be
// compared with the time a move costs.
std::vector<double> rates_by_times(const std::vector<PreparedLayout>& layouts, int here, const LayoutRounds& rounds,
                                   const MixByKind& mix, const std::vector<LayoutTimes::Known>& known);
// The layout rated highest, the first of equals, `but` left out; -1 where none is left.
int fastest_layout(const std::vector<double>& rates, int but = -1);
// The context, in tokens, at which decode layouts' round prices are stated where layouts are compared or a load's round
// prices seeded: a short one, where the weights a round reads (what layouts differ by) outweigh its K/V.  A prior: the
// rounds read measure a round's growth with the context (RoundCosts) and what else the prices
// miss (LayoutTimes).
inline constexpr int kLayoutPriceContext = 64;

// What a weighing of the decode layouts goes by, measured since the last one.
struct DecodeWeighing {
  MixByKind mix;         // what was decoded
  RoundsTimed timed;     // of it, the rounds timed
  MixByKind recent;      // what the layouts are rated for: about the last kTimesRounds rounds, `mix` among them
  double ahead = 0.0;    // tokens_ahead
  double reply_tokens = 0.0;  // a whole reply: learning a layout can take more than the current one's remainder
  int together = 0;      // the sessions that decoded together over about the last kSessionsRounds (0: none measured)
  MoveWaiters who = {};  // who a move made now holds up
  LayoutPromptCosts prompt_ms{};  // extra transfer cost per reply, by prepared layout
};

// A rental's weighing of the layout decoding is in against another (LayoutRental::leave), with what its log line
// prints: `from` and `to` are prepared layouts (weigh_prepared_layouts) or counts of sessions (weigh_session_layouts).
struct LayoutChoice {
  MoveTiming timing = MoveTiming::stay;
  int from = 0, to = 0;
  ReplyClass from_class = ReplyClass::drafted, to_class = ReplyClass::drafted;  // of prepared layouts
  double rate = 0.0, other = 0.0;           // tokens a millisecond in `from` and in `to`
  double priced = 0.0, other_priced = 0.0;  // what each would be by the prices alone
  bool trial = false;                       // a move to learn what rounds take in `to`, not for its rate
  double move_ms = 0.0;                     // the move, its solve in it; a trial's whole cost
  double lost_ms = 0.0;                     // LayoutRental::lost_ms; the move's cost where it moves now
  double ahead = 0.0;                       // DecodeWeighing::ahead
};
struct LayoutRates {
  std::vector<double> priced, timed;  // before and after correcting for measured round times
};
// The rounds `w` timed in prepared layout `here`, noted into `times`. Outside a trial their time can pay for one:
// the move there, the move back, a solve and a cold start each, and what the rounds until it has told would lose
// there: at the rate it is known to give, or, where nothing was timed there, at its prices (as far off as `here`'s
// where that runs faster than priced; where it runs slower, that the other does too is not known).  A trial that ended
// here has paid only the rental for returning home. Two layouts or more.
LayoutRates note_layout_times(const std::vector<PreparedLayout>& layouts, int here, double solve_ms,
                              const DecodeWeighing& w, const LayoutRounds& rounds, LayoutTimes* times,
                              std::vector<LayoutRental>* rentals);
// Prepared layout `here` against the others, the layouts rated at their prices for the sessions they are solved for,
// corrected by what rounds took (LayoutTimes), once `w` is noted (note_layout_times).  First the trials: of those paid
// that are to be made, now or once the first output is shown, the cheapest is the choice (LayoutTimes::try_out).  Then
// each other's rental, (*rentals)[i], where no trial holds the move (LayoutTimes::holds_move), at here's move there plus
// `solve_ms` and at the other's rate less kUntriedLead of it: of those whose move pays, the choice is the one that gains
// most: what was lost against it and what the tokens ahead would lose, less its move.
// Else decoding stays and the choice names the fastest other.  A move made now forgets every rental's loss, which was
// the layout's it leaves. A trial also spends the other layouts' credit (LayoutTimes::enter).
LayoutChoice weigh_prepared_layouts(const std::vector<PreparedLayout>& layouts, int here, double solve_ms,
                                    const DecodeWeighing& w, const LayoutRates& rates,
                                    LayoutTimes* times, std::vector<LayoutRental>* rentals);

// The layout decoding is in and the one solved for the sessions measured, both priced for those sessions
// (price_layout_rounds), and the move from the one to the other (layout_move_ms, its solve aside).
struct SessionsQuote {
  LayoutRoundPrices current, measured;
  double move_ms = 0.0;
};
// The loss and the wait against each count of sessions belong to that count alone, until decoding leaves its layout.
using SessionRentals = std::map<int, LayoutRental>;
// The layout for `current` sessions against the one for `w.together`, both rated for `w.together` (layout_rate), that
// count's rental at the quote's move plus `solve_ms`.
LayoutChoice weigh_session_layouts(const SessionsQuote& quote, int current, double solve_ms, const DecodeWeighing& w,
                                   const LayoutRounds& rounds, SessionRentals* rentals);

// What a decode home gives the weighing (UnifiedPlanner::weigh_decode_layouts).
struct DecodeHome {
  int beside = 0;                        // the other generations running
  bool move_waits = false;               // its last weighing's move waits (DecodeHomeChoice::once_shown)
  bool ended = false;                    // the reply decodes no more
  int budget = 0;                        // the tokens its generation may still decode
  std::function<PlanRequest()> request;  // its decode request: binding, position, runtime state; asked where needed
  std::function<LayoutRounds()> rounds;  // the load's rounds as the acceptance now is; asked once at most
  int prices_at = 0;                     // the context the installed round prices are at (exec::RoundPrices::at)
  std::vector<int> cache_layers;         // the layers the published expert cache serves
  ReplyObjective objective = {};         // the reply's
  bool first_output_shown = true;        // its first output is shown
  int given = 0;                         // the tokens it has given
  std::optional<PromptTransfers> prompt;  // once per prompt, at the first return to decode
  bool refresh = false;                  // another program took or returned device memory: solve even a lone layout
};
// Decode layouts taken (UnifiedPlanner::take_decode_layouts), with what the load's lines print of them.
struct LayoutsTaken {
  // A round of the caller's solve (UnifiedPlanner::prepare_load_layouts), whichever layout is entered.
  struct SolvedRound {
    double ms = 0.0;       // UnifiedPlan::exec_ms
    uint64_t off_gpu = 0;  // bytes_off_gpu
  };
  struct Layout {
    DecodeLayoutRound round;
    std::vector<double> move_ms;  // PreparedLayout::move_ms
  };
  int entered = 0;
  // Tokens a millisecond, by the acceptance a session starts from, or for other sessions by what was decoded and timed
  // (one layout: none).
  std::vector<double> rates;
  std::vector<Layout> layouts;
  std::optional<SolvedRound> solved;  // of a load's layouts (none: that solve failed)
};
// The layout decoding starts in once `layouts` are prepared: the one whose best round gives the most tokens a
// millisecond by the acceptance a session starts from (prepared_rates of no mix), the first of equals. When
// refreshing a displaced layout, keep its newly solved class if the lead is within the move margin.
LayoutsTaken start_layout(const std::vector<PreparedLayout>& layouts, const LayoutRounds& rounds,
                          std::optional<ReplyClass> previous = {});
// What a weighing chose, with every number its lines print and what executing it installs.
struct DecodeHomeChoice {
  DecodeWeighing weighing;                   // what was measured (no tokens: nothing weighed)
  std::optional<LayoutChoice> sessions;      // the layouts for two counts of sessions, where both were solved
  std::optional<LayoutsTaken> taken;         // layouts prepared anew for a change in sessions or device room
  std::optional<LayoutChoice> drafters;      // the prepared layouts, where there are two or more
  std::optional<LayoutRoundPrices> install;  // a move: the entered layout's prices, the chooser's from now on
  // A move pays more once the reply's first output is shown: nothing is entered, and what was measured waits to be
  // weighed again then.
  bool once_shown = false;
  bool weighed() const { return mix_tokens(weighing.mix) > 0.0; }
  bool moved() const { return install.has_value(); }
  MoveTiming timing() const {
    return once_shown ? MoveTiming::once_shown : moved() ? MoveTiming::now : MoveTiming::stay;
  }
};
// A reply after a round, for whether it asks for a decode home of its own to weigh the layouts (weighing_due).
struct WeighingAt {
  bool ended = false;               // it decodes no more
  bool replan_due = false;
  bool move_waits = false;          // its last weighing's move waits (DecodeHomeChoice::once_shown)
  bool first_output_shown = false;
};

}  // namespace flyx::plan
