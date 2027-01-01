// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The speculation controller: which drafter drafts the next round, and how many drafts it verifies.
#pragma once

#include <algorithm>
#include <array>
#include <climits>
#include <memory>
#include <mutex>
#include <vector>

#include "flyx/backend_abi.h"

namespace flyx {

namespace plan {
struct RoundQuote;  // core/plan/unified_planner.h
}

// What an engine's sessions' trees gave a round, by round (the counts kept kKeep a round): what a tree's branches added
// past its trunk, and by the trunk's accepted drafts k how far its trunk reached and what its branches added there,
// the means every reply's estimate of the tree starts from (a session's first reply too); how many of its drafter's
// rounds the sessions launched since the tree last drafted (its probe's clock: a reply of a few dozen rounds is too
// short for one of its own); each drafter's acceptance by position; the lookup rounds' acceptance; and how often a
// lookup round was due where a round that was none was read.  Any thread.
class SharedTokens {
 public:
  static constexpr double kKeep = 0.998;
  // The trunk depths a tree's account keeps (a trunk of more drafts is counted at its last).
  static constexpr int kDepths = FLYX_MAX_WIDE_ROWS;
  void resize(size_t rounds) {
    std::lock_guard<std::mutex> lock(mu_);
    sum_.assign(rounds, 0.0);
    n_.assign(rounds, 0.0);
    reach_sum_.assign(rounds, {});
    reach_n_.assign(rounds, {});
    at_sum_.assign(rounds, {});
    at_n_.assign(rounds, {});
    idle_.assign(rounds, 0);
    tested_.clear();
    accepted_.clear();
    look_ = miss_ = -1;
    entries_ = {};
    on_match_.assign(rounds, {});
  }
  // A session launched a round of tree round `round`'s drafter: the tree itself (`drafted`), or another of its rounds.
  void tree_launched(size_t round, bool drafted) {
    std::lock_guard<std::mutex> lock(mu_);
    if (round < idle_.size()) idle_[round] = drafted ? 0 : std::min(idle_[round] + 1, INT_MAX / 2);
  }
  // The rounds of its drafter the sessions launched since tree round `round` last drafted (since resize(): since the
  // load, where it never did).
  int tree_idle(size_t round) const {
    std::lock_guard<std::mutex> lock(mu_);
    return round < idle_.size() ? idle_[round] : 0;
  }
  void add(size_t round, double tokens) {
    std::lock_guard<std::mutex> lock(mu_);
    if (round >= n_.size()) return;
    sum_[round] = kKeep * sum_[round] + tokens;
    n_[round] = kKeep * n_[round] + 1;
  }
  // A tree round's trunk of `trunk` drafts accepted `trunk_accepted` of them and its branches added `more` tokens past
  // them: for each j up to trunk_accepted, whether the trunk reached past its j-th draft; at trunk_accepted, `more`.
  void add_tree(size_t round, int trunk_accepted, int trunk, double more) {
    std::lock_guard<std::mutex> lock(mu_);
    if (round >= at_n_.size()) return;
    const int k = std::clamp(trunk_accepted, 0, kDepths - 1);
    at_sum_[round][size_t(k)] = kKeep * at_sum_[round][size_t(k)] + more;
    at_n_[round][size_t(k)] = kKeep * at_n_[round][size_t(k)] + 1;
    for (int j = 0; j <= k; ++j) {
      reach_sum_[round][size_t(j)] = kKeep * reach_sum_[round][size_t(j)] + (j < trunk ? 1.0 : 0.0);
      reach_n_[round][size_t(j)] = kKeep * reach_n_[round][size_t(j)] + 1;
    }
  }
  // The mean, `guess` counting as `weight` rounds.
  double mean(size_t round, double guess, double weight) const {
    std::lock_guard<std::mutex> lock(mu_);
    const double s = round < n_.size() ? sum_[round] : 0.0, n = round < n_.size() ? n_[round] : 0.0;
    return (weight * guess + s) / (weight + n);
  }
  // Tree round `round`'s means at trunk depths k < n (at most kDepths), each guess counting as `weight` rounds:
  // reach[k], the chance its trunk reaches past its k-th draft once it accepted k (guessed 1: a whole trunk), and
  // bonus[k], what its branches add where its trunk accepted k (guessed `bonus_guess`).
  void tree_means(size_t round, int n, double bonus_guess, double weight, double* reach, double* bonus) const {
    std::lock_guard<std::mutex> lock(mu_);
    const bool known = round < at_n_.size();
    for (int k = 0; k < std::min(n, kDepths); ++k) {
      const double rs = known ? reach_sum_[round][size_t(k)] : 0.0, rn = known ? reach_n_[round][size_t(k)] : 0.0;
      const double bs = known ? at_sum_[round][size_t(k)] : 0.0, bn = known ? at_n_[round][size_t(k)] : 0.0;
      reach[k] = (weight + rs) / (weight + rn);
      bonus[k] = (weight * bonus_guess + bs) / (weight + bn);
    }
  }
  // A round of drafter `drafter` put its first `width` drafts to the test and accepted `accepted` of them: the drafts
  // after the first rejection say nothing.
  void add_accepted(size_t drafter, int width, int accepted) {
    std::lock_guard<std::mutex> lock(mu_);
    if (drafter >= tested_.size()) tested_.resize(drafter + 1), accepted_.resize(drafter + 1);
    for (int i = 0; i < std::min({width, accepted + 1, kDepths}); ++i) {
      tested_[drafter][size_t(i)] = kKeep * tested_[drafter][size_t(i)] + 1;
      accepted_[drafter][size_t(i)] = kKeep * accepted_[drafter][size_t(i)] + (i < accepted ? 1.0 : 0.0);
    }
  }
  // The share of the drafter's drafts at position i accepted where those before it were, `guess` counting as `weight`
  // rounds.
  double acceptance(size_t drafter, int i, double guess, double weight) const {
    std::lock_guard<std::mutex> lock(mu_);
    const bool known = drafter < tested_.size() && i < kDepths;
    return (weight * guess + (known ? accepted_[drafter][size_t(i)] : 0.0)) /
           (weight + (known ? tested_[drafter][size_t(i)] : 0.0));
  }
  // Prompt lookup's drafts put to the test over the engine's sessions' rounds (RoundChooser's: each weighed by how
  // likely a draft at its copy's length is to be missed) and those missed, where a reply starts: false before any.
  bool lookup_seen(double* look, double* miss) const {
    std::lock_guard<std::mutex> lock(mu_);
    if (!(look_ > 0)) return false;
    *look = look_;
    *miss = miss_;
    return true;
  }
  struct ModelAtEntry {
    size_t round;
    int tokens;
  };
  // A round put drafts weighing `tested` to the test and missed `missed`: the counts kept `keep`, from `look0`,
  // `miss0` before any. If a model drafted at a new match, count its tokens on that same observation.
  void lookup_add(double tested, double missed, double keep, double look0, double miss0, ModelAtEntry model = {}) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!(look_ > 0)) look_ = look0, miss_ = miss0;
    look_ = keep * look_ + tested;
    miss_ = keep * miss_ + missed;
    // Age the model samples even when lookup wins. Otherwise a poor sample can keep its plan out forever.
    for (Match& m : on_match_) {
      m.tokens *= keep;
      m.rounds *= keep;
    }
    if (model.tokens && model.round < on_match_.size()) {
      Match& m = on_match_[model.round];
      m.tokens += model.tokens;
      m.rounds += 1.0;
    }
  }
  // The model's tokens at new matches, counting the prior once.
  double on_match(size_t round, double guess) const {
    std::lock_guard<std::mutex> lock(mu_);
    if (round >= on_match_.size()) return guess;
    const Match& m = on_match_[round];
    return (guess + m.tokens) / (1.0 + m.rounds);
  }
  // The reads outside lookup's rounds over the engine's sessions (`start`: replies' first reads, else their others),
  // and those a lookup round was due at: false before any.
  bool lookup_entries(bool start, double* reads, double* due) const {
    std::lock_guard<std::mutex> lock(mu_);
    const Entries& e = entries_[start];
    if (!(e.reads > 0)) return false;
    *reads = e.reads;
    *due = e.due;
    return true;
  }
  // One such read (due 1: a lookup round was due, else 0): the counts kept `keep`, from `reads0`, `due0` before any.
  void lookup_entry_add(bool start, double due, double keep, double reads0, double due0) {
    std::lock_guard<std::mutex> lock(mu_);
    Entries& e = entries_[start];
    if (!(e.reads > 0)) e = {reads0, due0};
    e.reads = keep * e.reads + 1.0;
    e.due = keep * e.due + due;
  }

 private:
  mutable std::mutex mu_;
  std::vector<double> sum_, n_;
  std::vector<std::array<double, kDepths>> reach_sum_, reach_n_, at_sum_, at_n_;  // per round, by trunk depth
  std::vector<int> idle_;                                                          // per round: tree_idle()
  std::vector<std::array<double, kDepths>> tested_, accepted_;                     // per drafter, by position
  double look_ = -1, miss_ = -1;
  struct Entries {
    double reads = 0, due = 0;
  };
  std::array<Entries, 2> entries_{};  // lookup_entries(), by `start`
  struct Match {
    double tokens = 0, rounds = 0;
  };
  std::vector<Match> on_match_;
};

// What a round costs at a context (RoundCosts: the load's timings, then the rounds the engine's sessions read).
class RoundCostModel {
 public:
  virtual ~RoundCostModel() = default;
  virtual double cost(size_t round, int context) const = 0;
  // The initial price of this layout, for diagnostics even after the fit has changed.
  virtual double load_ms(size_t round) const = 0;
  // Whether round i's cost has been read from rounds the sessions ran (false: still the load's start, which the
  // controller may probe: SpecController::preview).  A model that learns nothing has nothing to probe.
  virtual bool learned(size_t round) const = 0;
};

// Chooses the next round among plain decoding and every drafter's widths
// by expected tokens per millisecond at the context the round runs at
// (plan::FastestRound over the quotes, first in round order on ties).
// A RoundCostModel prices the round there when reset() is given one.
// Otherwise the controller uses the fixed load price.
//   * plain decoding or a drafted round, by each drafter's per-position
//     acceptance as a moving average (with one drafter, the whole choice), which starts from what the engine's
//     sessions' rounds accepted there (SharedTokens), and no lower than a guess that has a new session draft first;
//   * drafted, the drafter: the one whose best round its drafter estimate
//     rates highest (of equal rates the lower drafter), at its best width by the moving average.  Per position,
//     the drafter estimate's posterior mean m_i = (kPrior * min(prior_i, m_{i-1}) + hits_i) / n_i,
//     n_i = kPrior + rounds_i (capping the prior at the preceding position's mean so unobserved tails after an early
//     rejection stay bounded), its counts kept kKeepCounts a round it drafts and forgotten kForget a round it does
//     not.  The round's expected-token variance Var(E) = sum_i (dE/dm_i)^2 m_i (1 - m_i) / n_i is propagated by the
//     delta method (so deep unobserved positions are weighted by the probability of reaching them instead of
//     multiplying independent per-position upper bounds), giving E + kUcb sqrt(Var(E)) capped at the round's
//     maximum tokens.  A non-preferred drafter with a round already in flight is not probed again until that round
//     is read.  Every drafter drafts once first.
// Plain rounds teach no draft acceptance. They save a fraction of their measured
// cost toward the extra cost of a probe. The probe verifies a fixed width so it
// observes the chosen drafts even when the adaptive stopper is pessimistic.
// After a gap, new acceptance evidence carries more weight than stale history.
//
// A wider chain whose cost no round has taught yet (RoundCostModel::learned) is priced by the load's start, which may
// be wrong in its slope as well as its scale (a prior seeded from equations at 4.8 ms a draft where a draft cost 1: a
// chain of 1 chosen for 148 rounds of 151 at 32K tokens).  So where the chosen chain's deepest draft is accepted at
// least kWiderAccept of the time (by the moving average, after kWiderSeen rounds' worth of counts there: low
// acceptance, prose, never probes), the drafter's next wider chain drafts once in its place (a forced round: a fixed
// width), backing off exponentially from kWiderProbe up to kWiderProbeMax while its cost stays untaught (resetting
// once learned or preferred).  A width never changes the output.
//
// A drafter's tree (FLYX_DRAFT_TREE) is its chain of a trunk's drafts and
// branches: a trunk of trunks[i] drafts every round (EAGLE-4's), or as many as
// the round's best-first order took down the chain (a calibrated tree's,
// ops/draft/ref.h best_first_tree: at most trunks[i], each round's own L, which
// observe() is told).  The trunk reaches past its k-th draft (L > k) with the
// chance c_k over the tree's rounds whose trunk accepted k drafts or more, so
// the trunk accepts draft k, after its first k, with c_k a_k (a_k the chain's
// acceptance by position, which a tree's rounds teach as much as a chain's at
// the drafts of their trunk: the trunk is the chain; a calibrated tree's trunk
// is longer where the drafter is surer, as an adaptive chain's stop is later).
// Where its trunk stops (k of its drafts accepted) its branches add b_k, the
// tokens its rounds of that k gave beyond their trunk's, so its tokens are the
// sum over k of P(the trunk accepts k) (1 + k + b_k): branches matter most
// where the trunk fails early, which one mean beside the chain's tokens leaves
// out (EAGLE-4's trees of 15 on chat prompts: where its chain's first drafts
// failed, the anchor's four children still gave a token most of the time, and
// one mean had chains of 3 chosen there over trees that paid more).  c_k and
// b_k start from the engine's sessions' account of the tree (SharedTokens: a
// whole trunk, and B, before any of its rounds), which counts as kGuessRounds
// of the session's own rounds of it: what a tree's trunk reaches and its
// branches add are its drafter's and its calibration's, alike from one reply
// to the next, which a reply's few rounds of a tree read seldom would only make
// noisy, while what the text allows now is the chain's moving average a_k.
// (Each tree's own prior had a calibrated tree of 15, its trunk longer, priced
// below the trees of 9 and 11 at every reply's start: fewer tokens past its
// trunk, and its trunk's reach taken as whole.)  B: the session's mean over all
// the tree's rounds, from what the engine's sessions' rounds of it added
// (kBonusPrior before any, counting as kGuessRounds rounds; kBonusPrior is what
// DFlash2's first two branches add on Qwen3.8-27B, 0.3 to 0.46, EAGLE-4's add
// about a token).  The session's sums and counts are kept kBonusKeep a tree
// round (the gain is a few tenths of a token and noisy: some 30 rounds), the
// engine's SharedTokens::kKeep.  A drafter's tree holds each of its narrower
// trees (best first: a tree of fewer takes its first drafts), so it is priced
// at no fewer tokens than any of them.
// A tree of the chosen round's drafter other than it drafts the round once its
// probe is due (the one idle longest): once kTreeProbe of its drafter's rounds
// went by without it over the engine's sessions (a reply of a few dozen rounds
// is too short for a probe of its own), as many times more as it costs more
// than the round chosen, so what its branches add stays known at under
// 1/kTreeProbe of the time where it loses, however dear it grows.  So a tree
// wins its rounds where its rows cost little against what its branches add:
// the round costs are this GPU's, measured at load.
class SpecController {
 public:
  static constexpr int kTreeProbe = 64;
  static constexpr double kPrior = 2.0, kKeepCounts = 0.95, kForget = 0.03, kUcb = 2.0;
  static constexpr double kBonusPrior = 0.4, kBonusKeep = 0.97, kGuessRounds = 8.0;
  // The moving average of a drafter's acceptance by position: over roughly the last ten rounds.
  static constexpr double kAcceptKeep = 0.9;
  // Retries during a fallback to plain decoding are capped at 5% of the plain decode time (kRetryShare = 0.05:
  // each plain round contributes that share of its measured cost).  Initial drafting before the first fallback to
  // plain sits outside this retry budget: about 2.5% of a 256-token request at 0% acceptance.
  static constexpr double kRetryShare = 0.05;
  static constexpr int kWiderProbe = 16, kWiderProbeMax = 128;
  static constexpr double kWiderAccept = 0.5, kWiderSeen = 4.0;

  // Round i verifies widths[i] drafts of drafter drafters[i] (-1: none) at a load price of cost_ms[i].
  // trunks[i] > 0 for a tree whose first trunks[i] drafts are the drafter's chain (null: no trees). shared: what the
  // engine's sessions' trees' branches added (null: the controller's own).  costs: what the rounds cost at a context
  // in place of cost_ms (null: keep the load prices).  The vectors and the model must outlive the controller.  Starts
  // the acceptance history over.
  void reset(const std::vector<int>* widths, const std::vector<int>* drafters, const std::vector<double>* cost_ms,
             const std::vector<int>* trunks = nullptr, SharedTokens* shared = nullptr,
             const RoundCostModel* costs = nullptr);
  // The round to launch next at a context of `context` tokens (index into widths), without counting it as launched
  // (commit() does, advancing the idle and probe counters).  max_width: the most drafts a round may verify;
  // allow_trees: false leaves the tree rounds out.
  // forced (optional): set true when a mandatory probe forced the round; untried (optional): set true when the first
  // untried drafter is being tried.
  int preview(int context = 0, int max_width = kAnyWidth, bool allow_trees = true, bool* forced = nullptr,
              bool* untried = nullptr) const;
  // Records that `round` was launched at a context of `context` tokens (the untried drafters, the idle and probe
  // counters, the forgotten counts), whichever round the caller chose (preview()'s, or one of several sessions' rounds
  // scheduled together: UnifiedPlanner::plan_batches).
  void commit(size_t round, int context = 0);
  // Round i's result: its drafts accepted, and for a tree those its trunk accepted (the common start of its accepted
  // tokens and its trunk's drafts) and its trunk's drafts (tree_chain_rows: at most trunks[i]; -1: trunks[i]).
  void observe(size_t round, int accepted, int trunk_accepted = 0, int trunk = -1);
  // Releases a committed round whose result will not be passed to observe() (e.g. past EOS, unlearned, or stopped at
  // zero drafts), clearing its in-flight probe count without altering acceptance history.
  void release(size_t round);
  // Clears all in-flight probe counts when zero rounds remain in flight (new reply, rollback, or drain).
  void clear_in_flight() { std::fill(in_flight_.begin(), in_flight_.end(), 0); }
  // Tokens a round of `width` drafts of `drafter` is expected to give (1 with no drafter): by the moving average,
  // or by the drafter estimate; its drafts from position `hopeful_from` on by whichever of the two says more.
  double expected_tokens(int drafter, int width, bool drafter_estimate = false, int hopeful_from = kPositions) const;
  // The chance a round of `drafter` keeps its first `drafts` drafts, by the moving average: the products
  // expected_tokens() sums.  1 for none; 0 past a round's drafts or with no drafter.
  double chain_accepted(int drafter, int drafts) const;
  // Tokens round i is expected to give (a tree: its trunk's and its branches').
  double round_tokens(size_t round, bool drafter_estimate = false) const;
  // Tokens a chain of `width` drafts of `drafter` gives by the engine's sessions' acceptance (SharedTokens), each
  // position's guess counting as kGuessRounds rounds: what a decode layout's rounds are rated by
  // (plan::layout_rate).  Unlike a session's start, not raised to the guess: a layout is chosen by what
  // the sessions saw, the probes that keep it honest are each session's own (kRetryShare).
  static double layout_tokens(const SharedTokens& shared, int drafter, int width);
  // Round i's cost at a context of `context` tokens: the cost model's (reset's `costs`), else the load's; kLeastMs at
  // least (the rates divide by it).
  static constexpr double kLeastMs = 1e-3;
  double cost(size_t round, int context) const;
  // Round i at a context of `context` tokens: its cost (cost()) and the tokens it is expected to give (round_tokens),
  // what each choice by tokens a millisecond weighs it by (plan::FastestRound).
  plan::RoundQuote quote(size_t round, int context, bool drafter_estimate = false) const;
  // Round i is a tree round (such a round runs alone: launch_batch).
  bool is_tree(size_t round) const { return tree(round); }
  double retry_credit_ms() const { return retry_ms_; }  // diagnostic trace
  int plain_results() const { return plain_seen_; }

 private:
  // A round's drafts by position: a tree round's rows at most (FLYX_MAX_WIDE_ROWS tokens, its drafts one fewer).
  static constexpr int kPositions = FLYX_MAX_WIDE_ROWS - 1;
  using PerPosition = std::array<double, kPositions>;
  static constexpr int kAnyDrafter = -2;
  static constexpr int kAnyWidth = INT_MAX;  // preview(): no limit on a round's drafts
  // Posterior mean and variance of drafter's conditional acceptance at position i, with its prior capped by the
  // preceding position's posterior mean `prev_m` so unobserved tails after an early rejection stay bounded.
  void posterior_at(int drafter, int i, double prev_m, double* mean, double* var) const;
  // The round with the most expected tokens per ms among drafter's (kAnyDrafter: every drafter's; with_plain: and
  // plain decoding's), of max_width drafts at most, a tree only when allow_trees: plan::FastestRound over their quotes
  // in the rounds' order, so of equal rates the lower index.
  int best_round(int drafter, bool with_plain, bool drafter_estimate, int context, int max_width = kAnyWidth,
                 bool allow_trees = true) const;
  int retry_round(size_t plain, int context, int max_width, bool allow_trees) const;
  // The chain of chosen round `best`'s drafter one width wider whose cost is still the load's start, where the chosen
  // chain's acceptance says it is worth reading (the class comment's probe); -1: none.
  int wider_probe(size_t best, int max_width) const;
  bool tree(size_t i) const { return trunks_ && (*trunks_)[i] > 0; }
  // Tree round i's tokens by its own account (round_tokens: no fewer than a narrower tree's of its drafter).
  double tree_tokens(size_t i, bool drafter_estimate) const;

  const std::vector<int>* widths_ = nullptr;
  const std::vector<int>* drafters_ = nullptr;
  const std::vector<double>* cost_ = nullptr;
  const RoundCostModel* costs_ = nullptr;
  const std::vector<int>* trunks_ = nullptr;
  std::vector<double> bonus_sum_, bonus_n_;  // per round (trees): tokens beyond the trunk, counted
  // per round (trees), by the trunk's accepted drafts k: the tokens beyond them, counted (kBonusKeep a round of that k)
  std::vector<std::array<double, kPositions + 1>> bonus_at_sum_, bonus_at_n_;
  // per round (trees), by k: of its rounds whose trunk accepted k drafts or more, those whose trunk reached past its
  // k-th draft, counted (kBonusKeep a round of that k or more)
  std::vector<std::array<double, kPositions + 1>> reach_sum_, reach_n_;
  SharedTokens* shared_ = nullptr;             // the engine's sessions' trees' branches
  std::unique_ptr<SharedTokens> own_;          // ... when the caller gives none
  std::vector<int> since_;                   // per round: rounds committed since it was last launched (wider_probe)
  // per round: wider_probe backoff in rounds (0: unprobed; else kWiderProbe..kWiderProbeMax)
  std::vector<int> wider_probe_gap_;
  std::vector<PerPosition> accept_;        // per drafter: P(draft i accepted | drafts before it were), moving average
  std::vector<PerPosition> hits_, rounds_;  // per drafter: the drafter estimate's counts
  std::vector<int> idle_;                   // per drafter: rounds chosen since it last drafted
  std::vector<int> in_flight_;              // per drafter: committed rounds not yet observed or released
  double retry_ms_ = 0.0;                  // kRetryShare of the plain rounds' cost since the last drafted round
  int plain_seen_ = 0;                     // plain results since the last informative draft result
  std::vector<int> untried_;               // drafters that have not drafted yet, in order
};

}  // namespace flyx
