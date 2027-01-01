// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/speculation/round_costs.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace flyx {

void RoundCosts::reset(const std::vector<double>& base_ms, int at, const std::vector<int>* narrower, bool learns) {
  std::lock_guard<std::mutex> lock(mu_);
  lines_.assign(base_ms.size(), Line{});
  pools_.resize(lines_.size());
  quotes_.resize(lines_.size());
  for (size_t i = 0; i < base_ms.size(); ++i) {
    Line& l = lines_[i];
    const double a = base_ms[i];
    l.load = l.a0 = std::isfinite(a) && a > 0 ? a : 0.0;  // 0: untimed, its first reading takes the load's place
    const int n = narrower && i < narrower->size() ? (*narrower)[i] : -1;
    l.narrower = n >= 0 && size_t(n) < base_ms.size() && n != int(i) ? n : -1;
  }
  // Widths ascend along a chain, so following narrower ends; a malformed table (a cycle) is cut here.
  for (size_t i = 0; i < lines_.size(); ++i) {
    size_t steps = 0;
    for (int j = lines_[i].narrower; j >= 0; j = lines_[size_t(j)].narrower)
      if (++steps > lines_.size()) {
        lines_[i].narrower = -1;
        break;
      }
  }
  for (size_t i = 0; i < lines_.size(); ++i)
    if (const int n = lines_[i].narrower; n >= 0) {
      int& w = lines_[size_t(n)].wider;
      if (w < 0 || lines_[i].a0 < lines_[size_t(w)].a0) w = int(i);
    }
  // An untimed round not read yet: the cheapest the load timed, so that it is chosen and read (1 ms where none was
  // timed); never nothing, which a rate would divide by.
  untimed_ = 0;
  for (const Line& l : lines_)
    if (l.a0 > 0 && (untimed_ == 0 || l.a0 < untimed_)) untimed_ = l.a0;
  if (!(untimed_ > 0)) untimed_ = 1.0;
  at_ = at;
  verifier_ms_ = verifier_weight_ = 0;
  learns_ = learns;
}

size_t RoundCosts::size() const {
  std::lock_guard<std::mutex> lock(mu_);
  return lines_.size();
}

double RoundCosts::load_ms(size_t round) const {
  std::lock_guard<std::mutex> lock(mu_);
  return round < lines_.size() ? lines_[round].load : 0.0;
}

double RoundCosts::x_of(int context) const { return std::max(0, context - at_) / 1000.0; }

// The line minimizing kPriorRounds (a - a0)^2 + kSlopeRounds (b - b0)^2 + the observations' kept squared errors, its
// slope no less than 0 (a round reads no fewer keys at a longer context) and its cost at `at` no less than kFloor
// times the load's: one line across a knee (the GPU's part of the K/V, auto's switch) would otherwise tilt down to
// nothing at short contexts, and the clip keep their rounds there from bringing it back.  Its cost at `at` and slope.
RoundCosts::Fitted RoundCosts::fit_line(const Line& l, double scale) {
  if (!(l.a0 > 0)) return {};  // untimed and not read yet (priced() gives it a price)
  // Spread retained growth over the fit's span when it extends beyond the previous layout's readings.
  const double a0 = scale * l.a0;
  const double b0 = scale * (l.reach > l.prior_reach ? prior_growth(l, l.reach) / l.reach : l.b0);
  const double p = kPriorRounds, q = kSlopeRounds;
  const double m11 = p + l.s1, m12 = l.sx, m22 = q + l.sxx;
  const double r1 = p * a0 + l.sy, r2 = q * b0 + l.sxy;
  double b = (m11 * r2 - m12 * r1) / (m11 * m22 - m12 * m12);
  double a = (r1 - m12 * b) / m11;
  if (b < 0) b = 0, a = r1 / m11;
  // Clamp `a` to kFloor * l.a0 only when a positive long-context slope tilts the short-context intercept down
  // (a knee between GPU-resident and hosted K/V); flat short-context speedups (e.g. expert heat convergence) track.
  if (b > 0.0) {
    if (const double least = kFloor * a0; a < least) a = least, b = std::max(0.0, (r2 - m12 * least) / m22);
  }
  return {a, b};
}

double RoundCosts::fit(const Line& l, double x, double scale) {
  if (l.s1 == 0) return scale * prior(l, x);
  const Fitted f = fit_line(l, scale);
  // A fixed error in the load's cost can look like a steep slope over a short reply. Carry the correction
  // at the edge to a longer prompt, without multiplying that slope by the length of the unseen suffix.
  if (x <= l.reach) return f.a + f.b * x;
  return f.a + f.b * l.reach + scale * (prior_growth(l, x) - prior_growth(l, l.reach));
}

// The variance of the fitted line at x, against the load's line alone there: under half, the readings weigh more.
bool RoundCosts::read_at(const Line& l, double x) {
  const double m11 = kPriorRounds + l.s1, m12 = l.sx, m22 = kSlopeRounds + l.sxx;
  const double fitted = (m22 - 2 * x * m12 + x * x * m11) / (m11 * m22 - m12 * m12);
  return 2 * fitted < 1 / kPriorRounds + x * x / kSlopeRounds;
}

// Reconcile measured widths together. A narrow round last timed during cold fills can cost
// more than two wider ones do now. Raising both to the old price makes the extra drafts free.
double RoundCosts::measured(size_t round, double x) const {
  int first = int(round);
  int below = lines_[round].narrower;
  while (below >= 0 && lines_[size_t(below)].wider == first) {
    first = below;
    below = lines_[size_t(first)].narrower;
  }
  // A side branch cannot lower the price of its trunk. The trunk looks up its own
  // preferred successor, so its price never depends on this branch.
  const double floor = below < 0 ? 0.0 : priced(size_t(below), x);
  double prev = floor;
  int count = 0, index = 0;
  for (int i = first; i >= 0; i = lines_[size_t(i)].wider) {
    const Line& l = lines_[size_t(i)];
    if (!read_at(l, x)) continue;
    const double base = below < 0 ? 0.0 : prior(lines_[size_t(below)], x);
    const double price = fit(l, x, base > prev ? prev / base : 1.0);
    append_cost(pools_.data(), count, index++, price, l.recent);
    prev = std::max(prev, price);
    below = i;
  }
  index = 0;
  size_t pool = 0;
  for (int i = first; i >= 0; i = lines_[size_t(i)].wider) {
    if (!read_at(lines_[size_t(i)], x)) continue;
    quotes_[size_t(i)] = std::max(floor, pools_[pool].mean);
    if (pools_[pool].last == index++) ++pool;
  }
  return quotes_[round];
}

double RoundCosts::priced(size_t round, double x) const {
  if (quotes_[round] == 0.0)
    quotes_[round] = read_at(lines_[round], x) ? measured(round, x) : interpolate(round, x);
  return quotes_[round];
}

// A wider chain costs at least as much as the next narrower one, a tree at least as much as its trunk's
// chain. An adaptive round stopped early teaches only the narrower width. Carry its price to the wider
// one so the latter cannot stay cheap where neither pays. If the narrower round beats its prior, scale
// the wider prior and the gap alike until the wider round's own readings tell us what it costs.
// A round read at x passes over the narrower ones that were not; one that was not read there looks to the next
// wider one that was.  (So neither waits on the other's price: this ends.)
double RoundCosts::interpolate(size_t round, double x) const {
  const Line& l = lines_[round];
  int below = l.narrower, above = l.wider;
  while (above >= 0 && !read_at(lines_[size_t(above)], x)) above = lines_[size_t(above)].wider;
  const double own = prior(l, x), most = above >= 0 ? priced(size_t(above), x) : HUGE_VAL;
  if (below < 0) return std::min(l.a0 > 0 ? fit(l, x) : untimed_, most);
  const Line& n = lines_[size_t(below)];
  const double pn = priced(size_t(below), x);
  const double rn = prior(n, x);
  if (above >= 0) {
    const double ra = prior(lines_[size_t(above)], x);
    const double between = pn + (most - pn) * (ra > rn ? std::clamp((own - rn) / (ra - rn), 0.0, 1.0) : 1.0);
    return l.a0 > 0 ? std::clamp(fit(l, x, between / own), pn, most) : between;
  }
  const bool faster = rn > 0 && pn <= rn;
  const double scale = faster ? pn / rn : 1.0;
  // The priors can cover different contexts. Growth retained by the wider round alone already
  // enters its own fit. Adding it to the narrower round's measured growth would count it twice.
  const double gap = faster ? scale * std::max(0.0, own - rn) : std::clamp(own - rn, 0.0, std::max(0.0, l.a0 - n.a0));
  return std::max(l.a0 > 0 ? fit(l, x, scale) : untimed_, faster && l.s1 >= 1.0 ? pn : pn + gap);
}

bool RoundCosts::learned(size_t round) const {
  std::lock_guard<std::mutex> lock(mu_);
  return !learns_ || (round < lines_.size() && lines_[round].s1 >= 1.0);
}

bool RoundCosts::learns() const {
  std::lock_guard<std::mutex> lock(mu_);
  return learns_;
}

double RoundCosts::cost(size_t round, int context) const {
  std::lock_guard<std::mutex> lock(mu_);
  if (round >= lines_.size()) return 1.0;
  if (!learns_) return lines_[round].a0 > 0 ? prior(lines_[round], x_of(context)) : untimed_;
  std::fill(quotes_.begin(), quotes_.end(), 0.0);
  return priced(round, x_of(context));
}

bool RoundCosts::observe(size_t round, int context, double ms) {
  std::lock_guard<std::mutex> lock(mu_);
  if (!learns_ || round >= lines_.size() || !(ms > 0) || !std::isfinite(ms)) return false;
  Line& l = lines_[round];
  if (!(l.a0 > 0)) l.load = l.a0 = ms;
  std::fill(quotes_.begin(), quotes_.end(), 0.0);
  const double x = x_of(context), said = priced(round, x), y = std::clamp(ms, said / kClip, said * kClip);
  // Discount the weight in a conflict across widths. Keep a positive weight even
  // after a long absence, without forgetting the width's own fit or measured range.
  for (Line& other : lines_)
    other.recent = std::max(std::numeric_limits<double>::epsilon(), kKeep * other.recent);
  l.recent += 1;
  l.reach = std::max(x, kKeep * l.reach);
  l.s1 = kKeep * l.s1 + 1;
  l.sx = kKeep * l.sx + x;
  l.sxx = kKeep * l.sxx + x * x;
  l.sy = kKeep * l.sy + y;
  l.sxy = kKeep * l.sxy + x * y;
  return true;
}

void RoundCosts::observe_verifier(double chain_load_ms, double ms) {
  std::lock_guard<std::mutex> lock(mu_);
  if (!learns_ || lines_.empty() || !(ms > 0) || !std::isfinite(ms)) return;
  const double base = lines_.front().load;
  if (!(base > 0 && base <= chain_load_ms)) return;
  // priced() compares the priors across widths. Keep them on one scale once a lookup
  // teaches the fit, or a later chain can erase the price gap to an unread width.
  if (std::ranges::any_of(lines_, [](const Line& l) { return l.s1 > 0; })) return;
  verifier_ms_ = kKeep * verifier_ms_ + std::min(base, ms);
  verifier_weight_ = kKeep * verifier_weight_ + 1;
  const double scale = verifier_ms_ / (verifier_weight_ * base);
  for (Line& l : lines_) l.a0 = l.load * scale;
}

void RoundCosts::layout_changed() {
  std::lock_guard<std::mutex> lock(mu_);
  verifier_ms_ = verifier_weight_ = 0;
  for (Line& l : lines_) {
    // After eliminating the intercept in fit_line, this is the readings' weight against kSlopeRounds.
    // Keep an older, longer prior through a few short readings, but let a well measured slope replace
    // it even at a shorter context (a tree timed at 12K after a previous reply at 32K).
    const double weight = l.sxx - l.sx * l.sx / (kPriorRounds + l.s1);
    if (l.reach > 0 && (l.reach >= l.prior_reach || weight >= kSlopeRounds)) {
      l.b0 = fit_line(l).b;
      l.prior_reach = l.reach;
    }
    l.a0 = l.load;
    l.recent = l.reach = l.s1 = l.sx = l.sxx = l.sy = l.sxy = 0.0;
  }
}

}  // namespace flyx
