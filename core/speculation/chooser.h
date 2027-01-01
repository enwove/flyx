// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Which round a session launches next: the one place that decides it, by
// core/plan's choices over the rounds it quotes (unified_planner.h).
//
// Two sources of drafts: the model's drafters, the drafter and width
// SpecController picks from measured cost and the acceptance each has had,
// and the sequence itself (LookupDrafter):
// when the text just written occurred before, a round verifies what followed
// it there, with no drafter run.
//
// A lookup round's drafts continue the tokens before it, so the round ahead
// must have been read when it is launched: a round launched behind another
// takes the place of the lookup round that read may call for, and is priced by
// the chance it does (quote_behind; UnifiedPlanner::in_flight_limit).  Apart from probes,
// where a lookup round pays (lookup_due: plan::lookup_pays): what the width it would launch
// (lookup_pick: plan::fastest_lookup) is expected to give a millisecond
// (lookup_quote: at the width's measured cost) against what the round the
// controller would launch in its place is expected to give (the drafter's or
// plain decoding's tokens at its cost; a tie keeps the controller's round).
// A lookup draft is accepted where the copy it continues goes on.  Two things
// say how likely that is (kept()): the copy's length at the draft (LookupDrafter::
// copied() at the proposal, one more for each draft before it: a copy that has
// gone on longer is likelier to go on), and what the reply's drafts at that
// length have shown, from how often copies have broken off at any length
// (the hazard) where they have shown little.  Most short matches in source code
// are chance ones (Qwen4-35B-A3B on a 256K-token prompt of C++ sources asking
// for a Python module: proposals that continued copies of 4 to 15 tokens kept
// about two drafts in three), so a reply that writes new code takes lookup
// rounds only at long copies, while one that copies its context, where few
// copies break off, takes them at once, also where it goes back to its source
// after an edit.  Every round read teaches the
// chances, a lookup round or not (the shadow): the proposal at the end of the
// sequence a round started from, held against the tokens the round gave
// (verification keeps the target's tokens whatever was drafted: they are what a
// lookup round there would have been held to).  The hazard starts from the
// engine's: a reply begins with what the last rounds read in any of the
// engine's sessions showed (SharedTokens::lookup_seen: each round that put
// lookup drafts to the test, a lookup round or a shadow, kept kLookDecay a
// later one: the last ten or so), one that begins before any was read with
// kLookPriorHazard.  Such a reply probes (one that opens by copying its context
// shows it there, before its copy is long): until a draft of its own has been
// put to the test, a proposal made with no round in flight is looked up
// whatever its chances say, at lookup_pick's width where that pays and at the
// widest narrow width where it does not; one made with a round in flight is
// put to the test by that round's shadow instead, which ends the probe as a
// lookup round would.
// A long verified copy can also buy a timing of an unseen or stale width (lookup_price_probe).
// Otherwise an overestimated load price can rule it out forever, even if every draft is accepted.
// Where the drafter's rounds give more (Qwen4-35B-A3B's MTP on a 16 GB card,
// its experts partly in host memory: a 16-row lookup round reads more cold
// experts than an MTP round of 2 to 4 rows), the repeat takes no lookup round.
//
// Among several sessions' rounds (the scheduler's: candidates(), commit()) the
// same rule says whether a lookup round is due, and the planner places it,
// rating it as that rule does (lookup_tokens): it goes out only in the rows the
// other sessions' rounds leave it (commit()'s `room`), and a round held back for
// it makes every session's next round wait for the host, which the planner
// prices.  So no lookup round is taken to be due while none fits those rows, and
// one that was due and was passed over rests lookup twice as long each time in
// a row.
//
// While the reply's first output waits, the round to launch with none in flight
// may be another than the one that gives the most a millisecond: the one that
// brings that output soonest for what it costs (plan::first_output_round, at
// the reply's first output weight).
//
// The generation loop launches what next() names and reports each result; it
// holds no speculation policy of its own.
#pragma once

#include <array>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>
#include <utility>
#include <vector>

#include "core/interfaces/model.h"
#include "core/speculation/confidence.h"
#include "core/speculation/controller.h"
#include "core/speculation/lookup.h"

namespace flyx {

class RoundCosts;

namespace plan {
struct BatchOption;  // core/plan/batch_schedule.h
struct FirstOutputWait;
struct LaunchState;
}

// A round to launch.
struct RoundChoice {
  bool lookup = false;    // its drafts are given (RoundChooser::drafts()); no drafter runs
  size_t index = 0;       // which plan: of the drafters' rounds, or of the lookup widths
  int width = 0;          // drafts the round verifies (max width when adaptive)
  int drafter = -1;       // the drafter that drafts them (-1: none, or looked up)
  bool adaptive = false;  // run the drafter's intra-round adaptive stopping plan
  int retry_width = 0;    // checkpoint offered a lower price on this launch only
  bool measure_lookup = false;  // time this width on a verified copy
  int source_left = INT_MAX;    // lookup drafts before the source turn ends

  // An adaptive round's work is the fixed plan's of the drafts it verified where it drafted those only: a step
  // drafter's (FLYX_STOP_STEP).  A block drafter's pays for its whole block whatever it verifies (none of it
  // included), and DSpark's may verify fewer drafts than it drafted (FLYX_STOP_STEP_EARLIER), so theirs measure a
  // fixed plan's cost only when they verified their full width (no early stop).
  bool measures_fixed_cost(const interfaces::Model& model, int actual_drafts = -1) const {
    return !adaptive || model.stop_mode(drafter) == FLYX_STOP_STEP || (actual_drafts > 0 && actual_drafts == width);
  }
};

// One option a session can run on its next round, for joint scheduling across
// concurrent sessions (UnifiedPlanner::plan_batches weighs it as batch_option(candidate)).
struct RoundCandidate {
  RoundChoice choice{};
  double expected_tokens = 1.0;  // expected tokens this round will produce
  double solo_ms = 1.0;          // measured solo cost in ms
  bool batchable = true;         // false for rounds that must run alone (trees, relaxed acceptance)
  bool preferred = false;        // the solo unconstrained choice
};
// The candidate as UnifiedPlanner::plan_batches weighs it: its choice's lookup, width and drafter, and its numbers.
plan::BatchOption batch_option(const RoundCandidate& candidate);

class RoundChooser {
 public:
  RoundChooser() = default;
  RoundChooser(const RoundChooser&) = delete;  // its controller prices rounds through priced_, a member
  RoundChooser& operator=(const RoundChooser&) = delete;
  // A lookup round passed over (commit() of another of the session's candidates) rests lookup kLookupRest tokens,
  // twice as long for each one passed over since the last lookup round taken or the reply's start, up to
  // kLookupRest << kPassedMost.
  static constexpr int kLookupRest = 32;
  static constexpr int kPassedMost = 6;
  // commit()'s room of a round that goes out alone.
  static constexpr int kAnyRoom = FLYX_MAX_WIDE_ROWS;
  // Rounds in a row that put no draft of a drafter's to the test at a position, after which the scheduler's
  // candidates rate that draft by the drafter estimate (shared_tokens).
  static constexpr int kUnreadRounds = 2;
  // Base and maximum re-probe intervals (in skipped runs) when a drafter's wider runs do not pay (16 -> 32 -> 64 -> 128).
  static constexpr int kRunProbe = 16, kRunProbeMax = 128;

  // The rounds to choose from (plan::Plans): round i verifies widths[i] drafts
  // of drafter drafters[i] (-1: none, plain decoding) at its measured cost.
  // lookup_widths: the widths of rounds whose drafts are given (empty: no such
  // rounds).  trunks: as SpecController::reset (null: no trees).  lookup_cost_ms: measured
  // costs of lookup_widths (optional).  costs, lookup_costs: what the rounds and
  // the lookup rounds cost at a context (RoundCosts) in place of the measured
  // costs, which are then not read (null: those).  trained_chains[d]: the drafts one pass of drafter d
  // drafts as it was trained (Model::block_drafts), the width a round of it
  // must reach to start a run (copied; null or past its end: no runs for that
  // drafter).  source_ends: the model's sequence and turn ends.
  // The other vectors, source_ends and the models must outlive the chooser.
  // Starts the acceptance history over.
  void configure(const std::vector<int>* widths, const std::vector<int>* drafters, const std::vector<double>* cost_ms,
                 const std::vector<int>* lookup_widths, const std::vector<int>* trunks = nullptr,
                 const std::vector<double>* lookup_cost_ms = nullptr,
                 const std::vector<std::vector<int>>* adaptive_checkpoints = nullptr,
                 SharedTokens* shared = nullptr, const RoundCostModel* costs = nullptr,
                 const RoundCosts* lookup_costs = nullptr, const std::vector<int>* trained_chains = nullptr,
                 std::span<const int32_t> source_ends = {});
  bool configured() const { return widths_ != nullptr; }
  // Diagnostics: writes one JSON record per decision and result to this stream.
  void trace_to(std::FILE* stream) { trace_ = stream; }

  // A reply begins (after its prompt's prefill).  lookup: it may take drafts
  // from the sequence; wide: its lookup rounds may verify more than
  // FLYX_MAX_ROWS - 1 drafts; adaptive: it may use intra-round confidence
  // stopping on drafters with an adaptive plan.  What the session has learned
  // (acceptance, the index of its tokens) is kept.
  void begin(bool lookup, bool wide = true, bool adaptive = true);
  // Pre-index `tokens` in the lookup table ahead of the first round (overlapped with the final async prefill pass) so
  // r00 does not pay the full prompt indexing latency inside decode_ms.
  void warm_lookup(const std::vector<int32_t>& tokens) { lookup_.sync(tokens); }
  // Whether drafter d's adaptive round stops on the device on this session now (the backend's seq_stops_on_device):
  // where it does not, no adaptive round is chosen for it and the controller's fixed widths run in its place, each
  // teaching its cost (an adaptive round no device stops would run at its widest checkpoint whatever its policy says).
  // Every drafter's does until told otherwise.
  void stops_on_device(int drafter, bool on);
  // Current online stopping policy for drafter `d` (null if unavailable).
  const flyx_stop_policy* stop_policy(int drafter) const;
  // The same, its checkpoints' costs and plain decoding's first taken at a context of `context` tokens (the engine's
  // learned costs, RoundCosts, where it has them): the policy an adaptive round launched there runs by.
  const flyx_stop_policy* stop_policy_at(RoundChoice& round, int context);
  // Forget this session's lookup and adaptive timings after a mid-decode layout rebalance.
  void layout_changed();
  // Forget what each drafter's adaptive rounds took against their price (Priced::scale): read while something else
  // held the rounds up, a ratio that ends the drafting is never read again.
  void forget_ratios();
  // What a round launched behind `ahead` (in flight, not read) meets, into *at: the round this chooser would launch
  // there (behind, drafter_runs: a cycle's next, else the controller's); the lookup round a read could launch instead
  // (lookup) and the chance one is due at ahead's (lookup_chance: in lookup rounds, that the copy goes on; else the
  // share of such reads that found one due); the chances `ahead` shows the first output `wait`s for (ahead_shows; 0
  // where it is shown) and gives all the tokens the reply has left (ahead_ends).  At the sequence's length as last
  // chosen for or read: `ahead` begins there.
  void quote_behind(const RoundChoice& ahead, const plan::FirstOutputWait& wait, plan::LaunchState* at) const;
  // What `round` costs at a context of `context` tokens (ms): an adaptive round as the plan of the widest drafts it
  // verifies.
  double price(const RoundChoice& round, int context) const;
  // The chance `round` gives `tokens` tokens or more (a tree: by its trunk's drafts as a chain).  copied: a lookup
  // round's copy at its first draft (LookupDrafter::copied() where its drafts were proposed); not read for the
  // controller's rounds.
  double reaches(const RoundChoice& round, int tokens, int copied) const;
  // The chance `round` shows the first output `wait`s for.
  double shows(const RoundChoice& round, const plan::FirstOutputWait& wait, int copied) const;
  static const plan::FirstOutputWait kShown;  // no first output waits
  // The round to launch after `tokens` (the sequence so far), with
  // `in_flight` rounds launched and not yet read.  wait: as candidates().
  RoundChoice next(const std::vector<int32_t>& tokens, int in_flight, const plan::FirstOutputWait& wait = kShown);
  // Candidate rounds for joint scheduling across concurrent sessions.  Does not
  // advance chooser counters; follow with commit() for the chosen candidate.
  // If lookup candidates are returned, drafts() holds the lookup proposal until
  // the next call, and the controller's rounds follow them as the scheduler's
  // other choices (none preferred, none adaptive): what the session runs where a
  // round of several sessions does not take its lookup round (next() takes the
  // lookup round; commit() of another rests lookup).
  // Where the controller holds plain decoding the better round at the session's
  // own prices, the narrowest round of each drafter follows it (not preferred):
  // a row of a round of several sessions costs a fraction of a round of its own.
  // The first draft the session's rounds have not put to the test for
  // kUnreadRounds rounds is rated by the drafter estimate where that says more
  // than the moving average, in the narrowest round that holds it (shared_tokens).
  // A tree round never shares a round with other sessions' (batchable false).
  // wait: the reply's first output; where it weighs, the preferred round with none in flight is
  // plan::first_output_round's.
  void candidates(const std::vector<int32_t>& tokens, int in_flight, std::vector<RoundCandidate>* out,
                  const plan::FirstOutputWait& wait = kShown);
  // Commits one of the candidates returned by candidates().  room: the rows a lookup round of the session's could
  // take in the round of several sessions this one goes out in (the rows such a round takes less the other
  // sessions' rows); kAnyRoom: it goes out alone.
  void commit(const RoundChoice& choice, int in_flight, int room = kAnyRoom);
  // The drafts of the lookup round next() / candidates() just proposed (valid until the next call).
  const std::vector<int32_t>& drafts() const { return proposal_; }
  // The drafter's round whatever the text, at a context of `context` tokens:
  // the round that chooses a token again after the grammar rejected it.
  RoundChoice next_drafted(int context);
  // Tests: launch these rounds (indices into the plans, Engine::load checks
  // EngineOptions::cycle's) in turn instead of choosing among them; empty:
  // choose.
  void cycle(std::vector<size_t> rounds) {
    cycle_ = std::move(rounds);
    cycled_ = 0;
  }
  // The result of the oldest round in flight.  emitted: it produced tokens
  // (a round launched past the end of the reply does not).  tokens: the
  // sequence after it; in_flight: rounds still not read.  learn: the reply
  // goes on (false for rounds read after it ended).  trunk_accepted: a tree's
  // drafts its trunk accepted (SpecController::observe).  actual_width: the drafts an adaptive round verified (its
  // checkpoint, 0 included: a block drafter's stop that verified none of its block; -1: a fixed round's width).
  // ms: what the round took where the clock tells it (the session's rounds alone on the device:
  // RoundCosts::observe's), else 0.  costs_learned: that time taught the
  // engine's costs (configure's `costs`) the round's plan (RoundChoice::measures_fixed_cost), so Priced need not.
  // trunk: a tree's drafts that were its trunk (tree_chain_rows; -1: the round's trunks[i]).
  void result(const RoundChoice& round, bool emitted, int accepted, const std::vector<int32_t>& tokens, int in_flight,
              bool learn, int trunk_accepted = 0, int actual_width = -1, const float* draft_prob = nullptr,
              const float* draft_margin = nullptr, double ms = 0, bool costs_learned = false, int trunk = -1);

  // The sequence was cut back to n tokens (a rollback, a new prompt).
  void cut(size_t n) {
    lookup_.cut(n);
    spec_.clear_in_flight();
    clear_run_in_flight();
    shadow_at_ = 0;
    confirmed_copy_ = 0;
    measure_due_ = false;
  }
  // The sequence is gone (after an error).
  void forget() {
    lookup_.reset();
    spec_.clear_in_flight();
    clear_run_in_flight();
    shadow_at_ = 0;
    confirmed_copy_ = 0;
    measure_due_ = false;
  }
  // The session's rounds go out with other sessions' (the scheduler's rounds of several sessions) or alone again:
  // the session's rounds are priced at the engine's costs, without what its own clock measured alone (Priced).
  void batched(bool on) {
    priced_.shared = on;
    if (!on) room_ = kAnyRoom;
  }

 private:
  void trace_choice(const RoundChoice& choice, int context, int in_flight) const;
  void trace_result(const RoundChoice& choice, bool emitted, int accepted, size_t context, int in_flight,
                    bool learn, int trunk_accepted, int actual_width, const float* draft_prob,
                    const float* draft_margin, double ms, int trunk) const;

  // Whether a round may be looked up at this context: lookup is on and not
  // resting.
  bool looks_up(size_t context) const;
  // Round i runs alone, never in a round of several sessions: a tree's (launch_batch), or one of more rows than such
  // a round holds.
  bool runs_alone(size_t i) const;
  // The controller's round at context_: preview()'s, widened by a run (can_widen_run), or its drafter's adaptive round
  // (its width the widest checkpoint), which only a `preferred` round may be.  forced, untried: preview()'s.
  RoundChoice preferred_round(bool preferred, bool* forced, bool* untried) const;
  // The round whose cost and tokens rate `round` (preferred_round's): itself, but an adaptive round whose controller's
  // plan is wider than it reaches the plan of the widest drafts it verifies.
  size_t rated_as(const RoundChoice& round) const;
  // The candidates' preferred round moved to plan::first_output_round's.  probe: the lookup rounds among them are
  // rated as a copy that has gone on.
  void prefer_first_output(std::vector<RoundCandidate>* out, bool probe, const plan::FirstOutputWait& wait);
  // The scheduler's other choices beside the controller's round `pref` (candidates()): the
  // drafter's other rounds and plain decoding (an untried drafter's: its own alone), or, where plain decoding is
  // the controller's round, the narrowest round of each drafter.
  void alternates(const RoundChoice& pref, bool untried, std::vector<RoundCandidate>* out) const;
  // The tokens round i is expected to give, as the scheduler's candidates rate it: the moving average's, but the
  // narrowest round of its drafter that puts the drafter's first unread draft to the test by the drafter estimate
  // from that draft on, where that says more.  A draft is unread once the session's rounds have not put it to the
  // test for kUnreadRounds rounds in a row (unread_; with `plain`, plain decoding the controller's round, the first
  // draft at once).  The scheduler gives a session the rounds its ratings earn, and a draft it does not give
  // teaches nothing: by the moving average alone a draft that a few rejections rated low would stay there, the
  // first one (the session left to plain decoding) as much as the second or the third (the session held to a
  // narrower round than its text pays for).  The estimate is optimistic where it has seen little, so the draft is
  // put to the test again, one round wider, and its average moves.  Plain decoding, a tree and a round of more rows
  // than a round of several sessions holds: the controller's rating.
  double shared_tokens(size_t i, bool plain) const;

  SpecController spec_;
  std::span<const int32_t> source_ends_;
  LookupDrafter lookup_;
  std::vector<ConfidenceStopper> stoppers_;
  // Per drafter: its narrowest round of at least one draft that may share a round of several sessions (-1: none; no
  // tree, no round of more than FLYX_MAX_ROWS rows).
  std::vector<int> narrowest_;
  std::vector<std::vector<size_t>> stop_rounds_;  // per drafter: the round of each of its stopper's checkpoints
  std::vector<char> device_stops_;                // per drafter: stops_on_device()
  size_t plain_ = SIZE_MAX;                       // plain decoding's round (SIZE_MAX: none)
  bool adaptive_on_ = false;
  bool adaptive_for(int drafter) const {
    return drafter >= 0 && size_t(drafter) < device_stops_.size() && device_stops_[size_t(drafter)] &&
           stop_policy(drafter) != nullptr;
  }
  const std::vector<int>* widths_ = nullptr;
  const std::vector<int>* drafters_ = nullptr;
  const std::vector<int>* lookup_widths_ = nullptr;
  const std::vector<double>* lookup_cost_ = nullptr;
  const RoundCosts* lookup_costs_ = nullptr;
  bool lookup_on_ = false;       // this reply may use lookup rounds
  SharedTokens* shared_ = nullptr;  // the engine's lookup acceptance (null: each reply's own from the prior)
  // The text just written appears earlier: the round after those in flight is
  // to be a lookup round, or one is in flight.  Looked at again whenever nothing
  // is in flight and at every read with a round in flight (where none may be
  // looked up, it is cleared); a rest clears it.
  bool lookup_mode_ = false;
  bool measure_due_ = false;  // a verified copy is waiting for a solo timing behind the round in flight
  bool offered_lookup_ = false;  // the last candidates() held lookup rounds (commit())
  int passed_ = 0;               // lookup rounds passed over since the last one taken or the reply's start
  int room_ = kAnyRoom;          // commit()'s room of the session's last round
  // Per drafter and position: the rounds committed in a row that put no draft of the drafter's to the test there
  // (plain decoding, a narrower round, another drafter's), up to kUnreadRounds.
  std::vector<std::array<int, FLYX_MAX_ROWS>> unread_;
  size_t rests_until_ = 0;       // sequence length before which no lookup round is taken
  // Wide lookup rounds (lookup widths past FLYX_MAX_ROWS - 1, as YASAKANI's wide copy passes): taken after
  // wide_need_ lookup rounds of FLYX_MAX_ROWS - 1 drafts in a row were accepted whole (full_runs_); every
  // kWideJudge wide rounds (or at one not accepted whole) their tokens a millisecond, by the rounds' measured costs,
  // are held against a full round of FLYX_MAX_ROWS - 1 (plan::wide_lookups_lose): short of it, back to those rounds
  // and wide_need_ doubles (up to kWideNeedMost), else it is kWideNeed again.
  static constexpr int kWideNeed = 2, kWideNeedMost = 16, kWideJudge = 4;
  bool wide_ok_ = false;         // this reply may take wide rounds (no penalty, relaxed acceptance or grammar)
  int full_runs_ = 0, wide_need_ = kWideNeed, wide_rounds_ = 0;
  double wide_tokens_ = 0, wide_ms_ = 0;
  // The chance a lookup draft is missed, by the copy's length at it (copy_bucket: a copy of under 8, 16, 32 or 64
  // tokens, or longer): in bucket b, missed_[b] of the tested_[b] drafts the reply put to the test there, from the
  // hazard there counting as kLookPriorDrafts drafts.  The hazard (miss_ / look_) times kCopyHazard[b]: miss_ counts
  // the drafts put to the test that were missed, look_ those put to the test, each weighed by its kCopyHazard (a
  // draft at a long copy says less of how often copies break off than one at a short copy).  A reply starts them from
  // the engine's (SharedTokens::lookup_seen, which every learn_lookup of the engine's sessions adds to: the last ten
  // or so rounds that put drafts to the test) and adds its own; the engine's start from kLookPriorHazard counting as
  // kLookPriorDrafts drafts at a short copy.  So a bucket the reply has put few drafts to the test in goes by how
  // often copies have broken off at any length, and one it has put many to the test in by its own.  Each round's
  // counts are kept kLookDecay a later round that tested drafts (the last ten or so).  The shape and the prior are
  // what Qwen4-35B-A3B's 256K-token prompt of C++ showed written token by token (0.38, 0.25, 0.13, 0.06 and 0.02 to
  // 0.07 of the drafts missed), the prior a little above it: before any of the engine's lookup drafts has been put to
  // the test, drafts at copies of under 8, 16, 32 and 64 tokens and longer are kept with the chances 0.6, 0.75, 0.85,
  // 0.93 and 0.95.  A round of w drafts at a copy of c tokens gives 1 plus, for each i <= w, the product of the
  // chances at c to c + i - 1 (lookup_tokens); the width that gives the most a millisecond is launched (a copy that
  // breaks every 30 tokens or so: 31, an unbroken one: 63).
  static constexpr int kCopyBuckets = 5;
  static constexpr double kCopyHazard[kCopyBuckets] = {1.0, 0.625, 0.375, 0.175, 0.125};
  static constexpr double kLookPriorHazard = 0.4, kLookDecay = 0.9, kLookPriorDrafts = 16;
  // How often a lookup round was due at a read outside lookup's rounds: entry_due_ of entry_reads_ reads, [0] the
  // reply's first read, [1] its others, each kept kLookDecay a later one, from the engine's (SharedTokens::
  // lookup_entries) as a reply begins.  Before any, a reply's start is taken to copy its context, as its probe is, at
  // one read's weight; past it no copy is expected, at the weight the counts settle at.
  static constexpr double kStartPriorReads = 1, kStartPriorDue = 1;
  static constexpr double kEntryPriorReads = 1 / (1 - kLookDecay), kEntryPriorDue = 0;
  std::array<double, 2> entry_reads_{kStartPriorReads, kEntryPriorReads};
  std::array<double, 2> entry_due_{kStartPriorDue, kEntryPriorDue};
  bool first_read_ = true;  // the reply's next read learned from is its first
  // Match lengths at recent entries into copying. The next round can change the odds of continuing any of
  // them, so keep the lengths and price them at today's odds. The shortest global match counts once.
  std::array<double, LookupDrafter::kCopyMost + 1> entry_lengths_{};
  void note_entry(bool due, bool probe);
  static size_t copy_bucket(int copied) {
    return copied < 8 ? 0 : copied < 16 ? 1 : copied < 32 ? 2 : copied < 64 ? 3 : 4;
  }
  double look_ = kLookPriorDrafts, miss_ = kLookPriorDrafts * kLookPriorHazard;
  std::array<double, kCopyBuckets> tested_{}, missed_{};
  double kept(int copied) const;  // the chance a lookup draft at a copy of `copied` tokens is accepted
  // A proposal made at a copy of `copied` tokens had its first `accepted` drafts accepted, then one missed where
  // `missed` (the drafts past it not put to the test): the counts learn it, and the engine's hazard.
  void learn_lookup(int copied, int accepted, bool missed, int source_left, SharedTokens::ModelAtEntry model = {});
  // The proposal at the end of `tokens` (proposal_), the shadow until the tokens after it are read; returns the widest
  // lookup width it fills (-1: none).
  int propose(const std::vector<int32_t>& tokens);
  int source_left_ = INT_MAX;
  int proposal_copied_ = 0;  // LookupDrafter::copied() of proposal_
  int launched_copied_ = 0;  // of the lookup round in flight (one at most)
  // The proposal where the last round was read (or the last candidates() ran with none in flight), held against the
  // tokens written after it once a round gives them: what a lookup round there would have kept (result()).
  std::vector<int32_t> shadow_;
  size_t shadow_at_ = 0;  // the sequence's length it was made at (0: none)
  int shadow_copied_ = 0;
  int confirmed_copy_ = 0;  // consecutive drafts verified in this reply, including by the shadow
  bool copied_round_ = false;  // a lookup round accepted whole in this reply, timed or not
  int checked_width_ = 0;   // widest lookup tried on a verified copy in this reply, even if untimed
  bool await_clock_ = false;  // pause probes after an untimed copy until a solo round teaches a price
  size_t copy_index_ = 0;
  double copy_ms_ = 0;  // last fully accepted lookup, for the next choice on this copy only
  bool wide_ready() const { return wide_ok_ && full_runs_ >= wide_need_; }
  double lookup_cost(size_t k, int context) const;
  // The tokens a lookup round of width k of the current proposal is expected to give, each draft accepted with the
  // chance at its copy's length (kept()); probe: as a copy that has gone on (LookupDrafter::kCopyMost).  The
  // tokens of lookup_quote, and what candidates() rates its lookup rounds by.
  double lookup_tokens(size_t k, bool probe = false) const;
  // Of a lookup round of `drafts` drafts at a copy of `copied` tokens: the tokens it is expected to give, and the
  // chance all its drafts are accepted (1 for none).
  double copy_tokens(int copied, int drafts) const;
  double copy_reach(int copied, int drafts) const;
  bool expects_new_match() const { return !first_read_ && !probe_due_ && !lookup_mode_ && !wide_ready(); }
  // Before a read, a lookup can continue the same source or start at another match.
  struct LookupForecast {
    int remaining = INT_MAX;
    double continuing = 0.0;  // conditional on a lookup being due
  };
  plan::RoundQuote lookup_quote(size_t k, const LookupForecast* forecast = nullptr) const;
  size_t model_round() const;
  plan::RoundQuote model_on_match(size_t i, bool before_read = false) const;
  int lookup_limit(int last, int matched, double model_ms) const;
  // The lookup width to launch where the proposal fills widths up to max_lookup: the narrow one (at most
  // FLYX_MAX_ROWS - 1 drafts; plans.h given_widths) expected to give the most tokens a millisecond, or a wide one
  // expected to give more once wide rounds are ready (wide_ready): plan::fastest_lookup over lookup_quote.
  int lookup_pick(int max_lookup, const LookupForecast* forecast = nullptr) const;
  // One width to time on a confirmed copy, or -1 to keep the best round at current prices.
  int lookup_price_probe(int look, int max_lookup, double rate, double drafted) const;
  // A timing trial on a verified copy, else the fastest paying lookup, else the first copy's probe.
  struct LookupChoice {
    int index = -1;
    int last = -1;         // last eligible alternative for the scheduler
    bool probe = false;    // first copy, quote it as a long run
    bool measure = false;  // verified copy, time this width even if it currently loses
  };
  LookupChoice lookup_due(int max_lookup) const;
  // The probe: the engine had put no lookup draft to the test when the reply began, nor has the reply since.
  bool probe_due_ = false;
  // A drafter round that kept almost all of the chain its drafter was trained to draft (run_width: at least that many
  // drafts, all but one accepted): the next round of that drafter goes one width wider (a DFlash2 block of 8, its
  // trained chain 7, drafting 15: basalt's wide block after a window that kept most of a block).  Its drafts past the
  // chain are accepted far more often after such a round than on average, where the controller's per-width choice
  // cannot see it (RTX PRO 6000, the 27B's 7 -> 15 drafts cost 15.2 -> 19.1 ms).  An adaptive round counts by the
  // drafts it verified (its checkpoint), so one that verified its drafter's run width or more and kept all but one
  // starts a run too; a run the drafter has no wider round for holds its width, and a width past the adaptive round's
  // reach stays a fixed round while its runs last, as does a chain the controller already prefers wider than the run's
  // round (its own estimate, which an adaptive round reaching no further than the run went would replace).
  // Only while it pays: every wider round of a drafter (past its run width) is held against the run-width round it
  // replaced, as if that round had kept the same first drafts (its tokens min(accepted, run width) + 1, at its cost),
  // over the last ten or so such rounds of the reply (aged across skipped runs so regime flips recover on a single
  // winning probe); wider rounds that give fewer tokens a millisecond (plan::wider_paid) stop it (prose and lists
  // on the 27B, where a near-whole chain of 7 says little of the drafts past it), backing off exponentially from
  // kRunProbe up to kRunProbeMax (one probe in flight at a time) on consecutive losing probes and resetting immediately
  // if a probe pays or a new reply begins.
  static constexpr double kRunDecay = 0.9;
  struct RunState {
    double wide_tok = 0, wide_ms = 0, alt_tok = 0, alt_ms = 0;
    int skips = 0;            // skipped runs at run_w since the last wider round or probe launch
    int probe = kRunProbe;    // current re-probe interval while !pays() (kRunProbe..kRunProbeMax)
    int probe_gap = 0;        // skipped runs accumulated before the in-flight backoff probe
    int probe_in_flight = 0;  // wider-chain probes committed while !pays() and not yet read
    bool pays() const;  // plan::wider_paid: the wider rounds against those they replaced
    bool probe_due() const { return probe_in_flight == 0 && skips >= probe; }
    bool can_widen() const { return pays() || probe_due(); }
  };
  // Per drafter, the drafts a round must reach to start a run: configure()'s trained chains (Model::block_drafts),
  // INT_MAX for a drafter the chooser was not told of (no runs: nothing says where its training ends).
  std::vector<int> run_widths_;
  std::vector<RunState> runs_;  // per drafter
  int run_width(int drafter) const {
    return drafter >= 0 && size_t(drafter) < run_widths_.size() ? run_widths_[size_t(drafter)] : INT_MAX;
  }
  int run_drafter_ = -1, run_width_ = 0;  // the last round's drafter and width when it was such a run, else -1
  bool runs_pay(int drafter) const {
    return drafter < 0 || size_t(drafter) >= runs_.size() || runs_[size_t(drafter)].pays();
  }
  bool can_widen_run(int drafter) const {
    return drafter >= 0 && size_t(drafter) < runs_.size() && runs_[size_t(drafter)].can_widen();
  }
  bool is_wide_chain(const RoundChoice& r) const {
    return !r.lookup && !r.adaptive && r.drafter >= 0 && size_t(r.drafter) < runs_.size() && !spec_.is_tree(r.index) &&
           r.width > run_width(r.drafter);
  }
  void release_run_probe(const RoundChoice& round);
  void clear_run_in_flight();
  // What a drafter's adaptive rounds cost against what the controller prices them at.  A drafter that drafts in
  // parallel teaches no round's cost from its adaptive rounds that stop early (they pay for the whole draft block, PR
  // #83: RoundChoice::measures_fixed_cost), so the controller prices them at the load's timings, taken at 64 tokens,
  // while plain decoding's rounds teach their cost at the context.  At a long context every verified row reads the context and, with experts in host memory, its
  // own cold experts, so the drafted rounds' price fell further and further behind: Inkling-2 NVFP4 + DSpark on an RTX
  // 5070 Ti at 30K tokens (88 of 128 experts a layer), adaptive rounds priced at 16.4 ms (one draft) took 29-31 ms, and
  // were chosen at 1.68 tokens a round where plain decoding took 14.6 ms a token (53.9 against 68.7 tok/s at that
  // placement).  So the chooser prices the controller's rounds of each drafter's chains (Priced, given to it as its
  // cost model) at the engine's costs times that drafter's ratio: what the clock measured for its adaptive rounds over
  // what the plan of the drafts each verified costs at the context it ran at, a moving average like the acceptance's
  // (SpecController::kAcceptKeep) that starts at 1 as SpecController::kPrior rounds, a reading clipped to within
  // RoundCosts::kClip of the ratio (a stall now and then).  Rounds the clock does not time (several sessions' rounds
  // together, the first after a prefill) teach nothing, nor do adaptive rounds whose time taught the engine's costs
  // their plan already (result's costs_learned: a sequential drafter's, or a parallel one's at its full width), which
  // would count the same time twice; plain decoding's, lookup's and trees' costs are the engine's.  So where no
  // adaptive round runs (the session's device cannot stop one: stops_on_device) every scale stays 1: the controller
  // prices every round at the engine's costs, which every round read teaches.
  // The ratio is the session's reading of its rounds alone on the device.  Among several sessions' rounds (`shared`,
  // batched()) the clock times none, so a ratio could be neither checked nor corrected there, and a session's drafts
  // cost a batch what any other session's do: every round is priced at the engine's costs.
  class Priced final : public RoundCostModel {
   public:
    explicit Priced(const RoundChooser& chooser) : owner(chooser) {}
    double load_ms(size_t round) const override { return engine ? engine->load_ms(round) : (*load)[round]; }
    double cost(size_t round, int context) const override;
    // A drafter's chains within its device-side adaptive stopper's reach run inside the adaptive round graph and
    // teach the stopper their bucket costs online, so the controller need not force fixed-width wider_probe rounds
    // (which would capture extra fixed CUDA graphs) for them while adaptive stopping is active.
    bool learned(size_t round) const override;
    double unscaled(size_t round, int context) const;  // the engine's (or the load's) cost
    bool shared = false;                                // the session's rounds go out among other sessions'
    const RoundCostModel* engine = nullptr;           // null: the load's timings below
    const std::vector<double>* load = nullptr;
    const RoundChooser& owner;
    std::vector<TimeRatio> scale;  // per drafter: its adaptive rounds' time over their price
  };
  Priced priced_{*this};
  std::vector<int32_t> proposal_;
  std::vector<size_t> cycle_;    // cycle()
  size_t cycled_ = 0;
  // The sequence's length at the last candidates() (commit()'s), next_drafted() or result().
  int context_ = 0;
  std::FILE* trace_ = nullptr;
};

}  // namespace flyx
