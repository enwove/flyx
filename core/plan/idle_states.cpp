// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/idle_states.h"

#include <utility>

namespace flyx::plan {

void ConversationReturns::arrived(int came_for, int ranked) {
  const int reached = came_for > 0 ? came_for : ranked;
  if (reached > int(ranks_.size())) ranks_.resize(size_t(reached));
  for (int rank = 1; rank <= reached; ++rank) {
    Rank& r = ranks_[size_t(rank - 1)];
    r.reached = kArrivalKeep * r.reached + 1.0;
    r.came = kArrivalKeep * r.came + (rank == came_for ? 1.0 : 0.0);
  }
}

std::vector<double> ConversationReturns::comes_for(int sessions) const {
  std::vector<double> chances;
  for (int rank = 1; rank <= sessions; ++rank) {
    // The prior's 1 / (2 sessions) a rank, of the requests that passed those before it.
    const double prior = 1.0 / double(2 * sessions - rank + 1);
    const Rank r = rank <= int(ranks_.size()) ? ranks_[size_t(rank - 1)] : Rank{};
    chances.push_back((r.came + kPriorArrivals * prior) / (r.reached + kPriorArrivals));
  }
  return chances;
}

double return_chance(const std::vector<double>& comes_for, int rank) {
  double gone = 1.0;
  for (size_t at = size_t(std::max(rank, 1)); at <= comes_for.size(); ++at) gone *= 1.0 - comes_for[at - 1];
  return 1.0 - gone;
}

double keeping_ms(const std::vector<double>& comes_for, int rank, double saves_ms, double out_ms, double back_ms) {
  const int sessions = int(comes_for.size());
  saves_ms = std::max(saves_ms, 0.0);
  std::vector<double> reaches(comes_for.size() + 1, 1.0);  // by rank - 1: the share of requests that pass those before
  for (size_t at = 0; at < comes_for.size(); ++at) reaches[at + 1] = reaches[at] * (1.0 - comes_for[at]);
  // From the last rank up: what one beside a request costs from there on, the cheaper of leaving at that request and
  // staying until one comes for it or passes it to the next rank.
  double next = out_ms, returns = 0.0;
  for (int at = sessions; at >= std::max(rank, 1); --at) {
    const double comes = comes_for[size_t(at - 1)], reached = reaches[size_t(at - 1)];
    returns = comes + (1.0 - comes) * returns;
    const double here = std::min(out_ms + returns * back_ms, saves_ms / reached + (1.0 - comes) * next);
    // The next request after this one comes for it (nothing more), passes it, or comes for one before it.
    if (at == std::max(rank, 1)) return reached * (1.0 - comes) * next + (1.0 - reached) * here;
    next = here;
  }
  return out_ms;
}

double PromptPrice::ms(int rows) const {
  if (rows <= 0) return 0.0;
  const int passes = (rows - 1) / std::max(pass_rows, 1) + 1;
  return passes * pass_ms + (rows - passes) * row_ms;
}

ReplyRounds reply_rounds(const ReplyEstimates& e, int reply_tokens) {
  const double all = std::min(double(std::max(reply_tokens, 0)), e.decode_rounds);
  // The prompt's last pass gives the first token.
  const double a_token = e.reply_tokens > 0.0 ? e.decode_rounds / e.reply_tokens : 1.0;
  return {.all = all, .unshown = std::min(all, std::max(e.tokens_until_shown - 1.0, 0.0) * a_token)};
}

ParkingGain parking_gain(const IdleStates& idle, const IdleStateQuote& without, const ReplyEstimates& replies) {
  const PromptPrice& gone = without.prompt.priced() ? without.prompt : idle.prompt;
  const int kept_rows = without.prompt_rows + without.shared_rows;
  const double round_ms = idle.round_ms - without.round_ms, prompt_ms = idle.prompt.ms(kept_rows);
  const auto saves = [&](int reply_tokens, double weight, int rows) {
    const ReplyRounds rounds = reply_rounds(replies, reply_tokens);
    return (rounds.all + weight * rounds.unshown) * round_ms + (1.0 + weight) * (prompt_ms - gone.ms(rows));
  };
  return {.now_ms = saves(idle.reply_tokens, idle.objective.first_output_weight, without.prompt_rows),
          .later_ms = saves(std::numeric_limits<int>::max(), replies.first_output_weight, kept_rows)};
}

}  // namespace flyx::plan
