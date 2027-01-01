// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Which conversations at rest leave the device for a request.
#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <optional>
#include <vector>

#include "core/plan/reply_objective.h"

namespace flyx::plan {

// Which conversations requests come for.  A load's conversations are ranked by how recently a request came for each, 1
// the last one's, whether its state is on the device or has left it, and as many are followed as the load has sessions
// for: the next one's session goes to another conversation wherever its state is, so what parking it cost is over.
//
// A request passes the conversations of the ranks before the one it comes for, all of them where it begins a new one.
// So each conversation is counted once at each rank it reaches: come for there, or passed.  One still at rest has been
// counted at the ranks it was passed at and nowhere else; it is taken neither for one that returns nor for one that
// does not.
class ConversationReturns {
 public:
  // A request came for the conversation of rank `came_for` (0: for a new one) among the `ranked` followed.
  void arrived(int came_for, int ranked);
  // For each rank from 1 to `sessions`, the chance that a request which has passed the ranks before it comes for the
  // conversation there.
  std::vector<double> comes_for(int sessions) const;

 private:
  struct Rank {
    double reached = 0.0, came = 0.0;
  };
  std::vector<Rank> ranks_;
};
// The evidence the chances start from, in requests: one, as likely as not to begin a new conversation, else to come for
// any of those the load has sessions for alike.
inline constexpr double kPriorArrivals = 1.0;
// The weight a request's evidence keeps with each later one (that reaches its rank): about the last twenty count, so
// that a load whose clients change is followed within as many requests.
inline constexpr double kArrivalKeep = 0.95;
// The chance that the conversation of `rank` is come for before its session would have gone to another.
double return_chance(const std::vector<double>& comes_for, int rank);
// What the queue behind the requests admitted weighed (IdleStates::queued), in the mean.
struct QueueBehind {
  double requests = 0.0, weights = 0.0;
  void admitted(double queued) {
    requests = kArrivalKeep * requests + 1.0;
    weights = kArrivalKeep * weights + queued;
  }
  double mean() const { return requests > 0.0 ? weights / requests : 0.0; }
};

// What a conversation at rest costs to leave the device and come back: its state's way out, which the admission waits
// for, and when its next request comes the way back and the rows of it computed again.
struct StateRoundTrip {
  double save_ms = 0.0, load_ms = 0.0, recompute_ms = 0.0;
  int rank = 2;  // among the conversations (ConversationReturns) once the request beside it is admitted, which is 1
};
// What a conversation of `rank` kept on the device costs the requests after this one, by the objective: `saves_ms` each
// while it stays, and its way out (`out_ms`) where its session goes to another.  Each later request may park it instead,
// for the way out and, by the chance that it returns, the way back (`back_ms`).
double keeping_ms(const std::vector<double>& comes_for, int rank, double saves_ms, double out_ms, double back_ms);

// What prompt rows take in passes on a decode layout whose missing weights each pass reads.
struct PromptPrice {
  double pass_ms = 0.0;  // a pass of one row (0: not priced)
  double row_ms = 0.0;   // each further row of it
  int pass_rows = 1;     // the most a pass takes
  bool priced() const { return pass_ms > 0.0; }
  double ms(int rows) const;
};
// A request admitted beside conversations at rest.
struct IdleStates {
  bool holds_layers = true;    // its decode layout holds every layer (Engine::KvForecast::holds_layers)
  int sessions = 1;            // the conversations the load has sessions for
  int reply_tokens = 0;        // the most its reply may decode
  double round_ms = 0.0;       // a decode round of its reply
  PromptPrice prompt = {};     // its prompt's passes
  ReplyObjective objective = {};
  double queued = 0.0;         // the other queued requests, queued_weight each
};
// The same request with some of them parked: its round and its prompt's passes then, the rows they compute, and those
// they do not because the session it takes over holds them (with none parked they compute both).
struct IdleStateQuote {
  double round_ms = 0.0;
  PromptPrice prompt = {};
  int prompt_rows = 0, shared_rows = 0;
};
// The rounds a reply gains by the parked states' room: those the load's replies take, within the tokens it may decode;
// and of them those before its first output.
struct ReplyRounds {
  double all = 0.0, unshown = 0.0;
};
ReplyRounds reply_rounds(const ReplyEstimates& e, int reply_tokens);
// What parking them saves, by the objective: this request, and each later one beside which they would have stayed.
struct ParkingGain {
  double now_ms = 0.0, later_ms = 0.0;
};
// The reply's rounds are faster by the weights that take the parked states' room, and so are its prompt's passes, which
// do not compute the shared rows either.  The passes, and the rounds until its first output, count at that output's
// weight too.  A later request is taken to be as this one, but at the replies' mean rounds and weight and sharing no
// rows.
ParkingGain parking_gain(const IdleStates& idle, const IdleStateQuote& without, const ReplyEstimates& replies);

// How many conversations at rest leave for a request, what that saves it (`saved_ms`) and the requests after it
// (`later_ms`), and what their way out and back costs.  Where none leaves, the option that came nearest.
struct IdleParking {
  size_t park = 0;
  double saved_ms = 0.0, later_ms = 0.0, cost_ms = 0.0;
};
// The weights of a round trip's two ways: the way out holds up the first output of the request it is made for
// (`now`: its own and the queue's); the way out of a later request, and every way back, those of a later one (`later`).
struct ParkingWeights {
  double now = 1.0, later = 1.0;
};
// The number of `trips`, the least recently used first, that pays the most beyond its cost, among those that save this
// request anything.  gain(n): with the first n gone (nullopt: not known); each of them is taken to give a like part of
// what the room of all n saves.
template <typename Gain>
IdleParking conversations_to_park(const std::vector<StateRoundTrip>& trips, const std::vector<double>& comes_for,
                                  const ParkingWeights& weights, Gain&& gain) {
  const auto out_ms = [&](const StateRoundTrip& t) { return weights.later * t.save_ms; };
  const auto back_ms = [&](const StateRoundTrip& t) { return weights.later * (t.load_ms + t.recompute_ms); };
  const auto kept_ms = [&](const StateRoundTrip& t, double saves_ms) {
    return keeping_ms(comes_for, t.rank, saves_ms, out_ms(t), back_ms(t));
  };
  std::vector<double> cost_ms;
  for (const StateRoundTrip& t : trips)
    cost_ms.push_back(weights.now * t.save_ms + return_chance(comes_for, t.rank) * back_ms(t));
  IdleParking best;
  double best_ms = -std::numeric_limits<double>::infinity();
  for (size_t n = trips.size(); n > 0; --n) {
    const std::optional<ParkingGain> g = gain(n);
    if (!g) continue;
    // Fewer of them save no more.
    if (g->now_ms <= 0.0) break;
    IdleParking of{.park = n, .saved_ms = g->now_ms};
    double fewer_ms = 0.0, most_fewer_ms = 0.0;  // the most fewer than n can pay past now_ms: each saving all n do
    for (size_t i = 0; i < n; ++i) {
      of.later_ms += kept_ms(trips[i], g->later_ms / double(n));
      of.cost_ms += cost_ms[i];
      if (i + 1 < n) most_fewer_ms = std::max(most_fewer_ms, fewer_ms += kept_ms(trips[i], g->later_ms) - cost_ms[i]);
    }
    if (const double pays = of.saved_ms + of.later_ms - of.cost_ms; pays > best_ms) best = of, best_ms = pays;
    if (g->now_ms + most_fewer_ms <= std::max(best_ms, 0.0)) break;
  }
  if (!(best_ms > 0.0)) best.park = 0;
  return best;
}
// UnifiedPlanner::idle_states_to_park's choice, with what its log line prints.
struct IdleChoice {
  IdleParking parking;
  size_t at_rest = 0;         // the conversations weighed
  ReplyRounds rounds;         // reply_rounds
  ParkingWeights weights;
  double return_chance = 0.0;  // of the first to leave
};

}  // namespace flyx::plan
