// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/load_fit.h"

#include <algorithm>
#include <climits>
#include <limits>

namespace flyx::plan {

namespace {

RequestSpan span(int reused, int prompt_end, int outputs, int rows, int round_rows = 1) {
  RequestSpan s;
  s.reused = std::max(0, reused);
  s.begin = std::max(s.reused + 1, prompt_end);
  s.end = s.begin + std::max(0, outputs);
  s.chunk = std::max(1, rows);
  s.rows = std::max(1, round_rows);
  return s;
}

// The span's decode rounds' attention (positions [begin, end), the candidate's switch).
double attention_ms(const AttentionCost& a, const RequestSpan& s, const PlanPoint& p) {
  // A round's rows (16 at most) read the keys once: its attention is a round's, whatever its rows.
  return a.priced() ? a.rounds(s.begin, s.end, p.strata_from) : 0.0;
}

// A candidate's chat (its turns) and the long request, on `shape`'s routes.
struct Chat {
  double fresh_prefill = 0, turns_prefill = 0, decode = 0, first = 0, last = 0, per_token = 0;
};
Chat price_chat(const MemorySizeCalculator& shape, const LinkModel& link, const PlanPoint& pt, const LoadFitGuard& guard,
                int outputs, int chat_end, const AttentionCost& attention) {
  Chat c;
  int reused = 0, prompt_end = std::min(guard.chat_prompt, chat_end), turns = 0;
  while (prompt_end < chat_end || turns == 0) {
    const RequestSpan s = span(reused, prompt_end, outputs, pt.rows, guard.round_rows);
    const RequestCost t = request_cost(shape, pt, s, link);
    const double decode = t.decode_ms + attention_ms(attention, s, pt);
    (turns == 0 ? c.fresh_prefill : c.turns_prefill) += t.prefill_ms;
    c.decode += decode;
    if (turns == 0) c.first = decode / outputs;
    c.last = decode / outputs;
    reused = prompt_end + outputs;
    prompt_end = reused + std::max(1, guard.turn_rows);
    ++turns;
  }
  c.per_token = c.decode / (double(turns) * outputs);
  return c;
}

}  // namespace

bool AttentionCost::priced() const {
  return depths.size() >= 2 && exact_ms.size() == depths.size() && strata_ms.size() == depths.size();
}

double AttentionCost::at(double depth, bool copy) const {
  if (!priced()) return 0;
  const std::vector<double>& v = copy ? strata_ms : exact_ms;
  size_t hi = 1;
  while (hi + 1 < depths.size() && depths[hi] < depth) ++hi;
  const double a = depths[hi - 1], b = depths[hi];
  const double f = b > a ? (depth - a) / (b - a) : 0.0;
  return std::max(0.0, v[hi - 1] + f * (v[hi] - v[hi - 1]));
}

double AttentionCost::rounds(int from, int to, int strata_from) const {
  if (!priced() || to <= from) return 0;
  // The trapezoid rule between the breakpoints (the depths measured, the switch): exact on each piece of a line.
  std::vector<int> cut{from, to};
  for (int d : depths)
    if (d > from && d < to) cut.push_back(d);
  if (strata_from > from && strata_from < to) cut.push_back(strata_from);
  std::sort(cut.begin(), cut.end());
  double sum = 0;
  for (size_t i = 0; i + 1 < cut.size(); ++i) {
    const int a = cut[i], b = cut[i + 1];
    if (b <= a) continue;
    const bool copy = a >= strata_from;
    sum += double(b - a) * 0.5 * (at(a, copy) + at(b - 1, copy));
  }
  return sum;
}

int AttentionCost::copy_pays_from() const {
  if (!priced()) return INT_MAX;
  for (size_t i = 0; i < depths.size(); ++i) {
    bool pays = true;
    for (size_t j = i; j < depths.size() && pays; ++j) pays = strata_ms[j] < exact_ms[j];
    if (pays) return depths[i];
  }
  return INT_MAX;
}

int choose_load_fit(const MemorySizeCalculator& shape, const LinkModel& link, const std::vector<LoadFitCandidate>& cands,
                    int incumbent, int ctx, const LoadFitGuard& guard, std::vector<LoadFitPriced>* priced,
                    const AttentionCost& attention) {
  const int n = int(cands.size());
  std::vector<LoadFitPriced> p(size_t(std::max(0, n)));
  const int outputs = std::max(1, std::min(guard.outputs, std::max(1, ctx / 2)));
  const int full_prompt = std::max(1, ctx - outputs);
  const int chat_end = std::clamp(guard.chat_end, 1, ctx);
  const double w = std::clamp(guard.long_weight, 0.0, 1.0);
  MemorySizeCalculator uniform = shape;  // the guard's other routes: uniform routing's (request_plan.cpp: cold_bytes)
  uniform.cold_rows.clear();
  uniform.cold_touched.clear();
  for (int i = 0; i < n; ++i) {
    if (!cands[size_t(i)].fits) continue;
    const PlanPoint& pt = cands[size_t(i)].point;
    LoadFitPriced& c = p[size_t(i)];
    const RequestSpan full = span(0, full_prompt, outputs, pt.rows, guard.round_rows);
    c.full = request_cost(shape, pt, full, link);
    c.full.decode_ms += attention_ms(attention, full, pt);
    const Chat chat = price_chat(shape, link, pt, guard, outputs, chat_end, attention);
    c.fresh_prefill_ms = chat.fresh_prefill;
    c.turns_prefill_ms = chat.turns_prefill;
    c.chat_ms_per_token = chat.per_token;
    c.first_ms_per_token = chat.first;
    c.last_ms_per_token = chat.last;
    c.chat_ms = chat.fresh_prefill + chat.turns_prefill + chat.decode;
    c.weighed_ms = (1.0 - w) * c.chat_ms + w * c.full.total();
    const Chat u = price_chat(uniform, link, pt, guard, outputs, chat_end, attention);
    c.chat_uniform = u.per_token;
    c.first_uniform = u.first;
    c.last_uniform = u.last;
  }
  const bool have_incumbent = incumbent >= 0 && incumbent < n && cands[size_t(incumbent)].fits;
  int chosen = have_incumbent ? incumbent : -1;
  if (have_incumbent) {
    const LoadFitPriced& inc = p[size_t(incumbent)];
    // A round's whole time beside its priced part (its link and CPU reads, its attention): the load's measured round
    // less what the model prices the incumbent's round at where it was timed (0 where none was: the priced part
    // alone, the stricter).  Each measure's base is the incumbent's priced part plus it.
    double rest = 0;
    if (guard.round_ms > 0 && guard.round_at > 0) {
      const PlanPoint& ip = cands[size_t(incumbent)].point;
      const RequestSpan at = span(guard.round_at - 1, guard.round_at, 1, ip.rows);
      const double priced_round = request_cost(shape, ip, at, link).decode_ms + attention_ms(attention, at, ip);
      rest = std::max(0.0, guard.round_ms - priced_round);
    }
    // Every measure the bar names, the cold experts at the more of the profile's and uniform routing's difference.
    auto worse = [&](double c_profile, double i_profile, double c_uniform, double i_uniform) {
      return std::max(c_profile - i_profile, c_uniform - i_uniform);
    };
    for (int i = 0; i < n; ++i) {
      if (!cands[size_t(i)].fits) continue;
      LoadFitPriced& c = p[size_t(i)];
      c.guarded = i == incumbent ||
                  (worse(c.first_ms_per_token, inc.first_ms_per_token, c.first_uniform, inc.first_uniform) <=
                       guard.decode * (rest + inc.first_ms_per_token) &&
                   worse(c.chat_ms_per_token, inc.chat_ms_per_token, c.chat_uniform, inc.chat_uniform) <=
                       guard.decode * (rest + inc.chat_ms_per_token) &&
                   worse(c.last_ms_per_token, inc.last_ms_per_token, c.last_uniform, inc.last_uniform) <=
                       guard.ttft * (rest + inc.last_ms_per_token) &&
                   c.fresh_prefill_ms - inc.fresh_prefill_ms <= guard.ttft * inc.fresh_prefill_ms &&
                   c.turns_prefill_ms - inc.turns_prefill_ms <= guard.ttft * inc.turns_prefill_ms);
    }
    double least = std::numeric_limits<double>::infinity();
    for (int i = 0; i < n; ++i)
      if (cands[size_t(i)].fits && p[size_t(i)].guarded) least = std::min(least, p[size_t(i)].weighed_ms);
    if (least < inc.weighed_ms * (1.0 - guard.min_gain)) {
      // Within the tie of the cheapest: the most experts, then the narrower passes.
      chosen = -1;
      for (int i = 0; i < n; ++i) {
        const LoadFitCandidate& c = cands[size_t(i)];
        if (!c.fits || !p[size_t(i)].guarded || p[size_t(i)].weighed_ms > least * (1.0 + kJointTie)) continue;
        if (chosen < 0) {
          chosen = i;
          continue;
        }
        const PlanPoint& a = c.point;
        const PlanPoint& b = cands[size_t(chosen)].point;
        if (a.experts > b.experts || (a.experts == b.experts && a.rows < b.rows)) chosen = i;
      }
    }
  }
  if (priced) *priced = std::move(p);
  return chosen;
}

}  // namespace flyx::plan
