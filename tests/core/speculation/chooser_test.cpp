// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// RoundChooser (core/speculation/chooser.h): which round a session launches
// next.  The drafter's widths by acceptance and cost; with two drafters the
// better one, the other tried now and then; rounds of drafts looked up in the
// sequence when its last tokens occurred before; what a round launched behind
// one in flight meets (quote_behind: the chance a lookup round is due in its
// place, its price); the round while the first output waits; the rest after a
// lookup round passed over.  And a decode simulation
// (decode_sim): auto against the best fixed choice on a block drafter's chains
// and calibrated trees.  No model.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/plan/unified_planner.h"
#include "core/speculation/chooser.h"
#include "core/speculation/round_costs.h"
#include "core/speculation/tree_calibration.h"
#include "nlohmann/json.hpp"
#include "ops/draft/ref.h"
#include "ops/speculation/ref.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

std::vector<int32_t> range(int32_t from, int n) {
  std::vector<int32_t> v;
  for (int i = 0; i < n; ++i) v.push_back(from + i);
  return v;
}

void append(std::vector<int32_t>* to, const std::vector<int32_t>& more, size_t from = 0, size_t n = size_t(-1)) {
  for (size_t i = from; i < more.size() && i - from < n; ++i) to->push_back(more[i]);
}

nlohmann::json read_event(std::FILE* trace) {
  char line[4096];
  return std::fgets(line, sizeof(line), trace) ? nlohmann::json::parse(line) : nlohmann::json::object();
}

const std::vector<int> kWidths = {0, 1, 3, 7};
const std::vector<int> kDrafters = {-1, 0, 0, 0};          // plain decoding, then the drafter's rounds
const std::vector<double> kCost = {5.0, 5.6, 6.3, 8.4};  // ms a round, as measured at load
const std::vector<int> kLookupWidths = {15};

// What a round launched behind `ahead` meets, the first output shown and the reply far from its end.
plan::LaunchState behind(const RoundChooser& c, const RoundChoice& ahead) {
  plan::LaunchState at;
  c.quote_behind(ahead, {.left = 1000}, &at);
  return at;
}
bool near(double a, double b) { return std::abs(a - b) < 1e-9; }
// Whether the lookup round that may be due gives more tokens a millisecond than the round behind.
bool lookup_faster(const plan::LaunchState& at) { return plan::lookup_pays(at.lookup, at.behind); }

// A decode simulation: one engine's sessions replying to a prompt set in turn, a block drafter of DFlash2's shape (a
// trained chain of 7 drafts, stretched to 15) beside the target.  Each reply's RoundChooser chooses among plain
// decoding, the drafter's chains of 1, 2, 3, 5, 7 and 15 (adaptive stopping at 0, 1, 2, 3, 5 or 7 drafts on the
// device, emulated by ops::stop_decide_block_ref) and its calibrated trees of 9, 11 and 15 drafts (trunk 7:
// ops::best_first_tree on the engine's TreeCalibration), as generation does: the engine's RoundCosts, SharedTokens
// and TreeCalibration learn across replies, each reply's first round untimed, the tree's narrower round in RoundCosts
// the engine's (the widest chain no wider than its trunk).  The text, position by position: an acceptance logit (an
// AR(1) process about mu, kRho a position, less by `depth` a draft deeper and by `stretch` past the trained chain);
// the target's token the drafter's top candidate with its sigmoid, else, with chance kAlt, one of its next three
// (55/30/15), each less likely once the accepted path left the drafter's chain (kOffTrunk); the drafter's confidence
// in its top candidate a noisy function of the same logit.  The costs are Muse-Glimmer-1.5-30B NVFP4's with DFlash2
// on an RTX 5090 (plain 11.3 ms, a round of 16 rows 16.2: Wave 88), a tree's rows dearer by tree_ms.  The same rounds
// on every compiler (splitmix64; Box-Muller).
namespace decode_sim {

constexpr int kDepths = 15, kCand = 4, kChain = 7;
constexpr double kRho = 0.6, kOffTrunk = 0.8, kAlt = 0.7, kConfSlope = 0.8, kConfBias = -0.6, kConfNoise = 0.7;
constexpr double kPlainMs = 11.3, kDraftMs = 3.8, kRowMs = 0.05, kStretchMs = 0.15, kAdaptiveMs = 0.1;
constexpr double kShare[kCand] = {0, 0.55, 0.30, 0.15};  // the other candidates' shares of what the top one leaves

struct Rng {
  uint64_t s;
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  double uniform() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
  double normal() {
    const double u1 = std::max(uniform(), 1e-300), u2 = uniform();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
  }
};

struct Workload {
  double mu, sigma, depth, stretch;  // the acceptance logit: its mean, its spread, less a draft deeper, past the chain
  int replies, tokens, prompt;       // the prompt set: replies of `tokens` tokens after a prompt of `prompt`
  double tree_ms = 0.0;              // a tree round's cost past its rows (a slow tree at a long context)
  double load_tree = 1.0;            // the load's price of a tree against what its rounds take
};

// What a reply decodes with: auto (every round), the chains alone (auto without trees), or one fixed round.
enum Policy { kAuto, kChains, kTree15, kChain15, kTree11, kTree9, kChain7, kPolicies };

struct Result {
  double tokens = 0, ms = 0;
  long rounds = 0, trees = 0, wide = 0;  // wide: chains of 15
  double rate() const { return tokens / ms; }
  void add(const Result& o) {
    tokens += o.tokens, ms += o.ms, rounds += o.rounds, trees += o.trees, wide += o.wide;
  }
};

double sigmoid(double z) { return 1.0 / (1.0 + std::exp(-z)); }
double chain_ms(int width) {
  return width == 0 ? kPlainMs : kPlainMs + kDraftMs + kRowMs * width + (width > kChain ? kStretchMs : 0.0);
}

struct Text {
  std::vector<double> lam, u, v, e;  // per position: the acceptance logit, two uniforms, the confidence's noise
};

Text make_text(const Workload& w, Rng* rng, int n) {
  Text t;
  double s = rng->normal() * w.sigma;
  for (int i = 0; i < n; ++i) {
    s = kRho * s + std::sqrt(1 - kRho * kRho) * w.sigma * rng->normal();
    t.lam.push_back(w.mu + s);
    t.u.push_back(rng->uniform());
    t.v.push_back(rng->uniform());
    t.e.push_back(rng->normal());
  }
  return t;
}

double logit_at(const Workload& w, const Text& t, int pos, int d) {
  return t.lam[size_t(pos)] - w.depth * d - (d >= kChain ? w.stretch : 0.0);
}

// The target's token at position `pos`, reached by a draft at depth d: candidate c of the drafter's, or -1 (none).
int target_choice(const Workload& w, const Text& t, int pos, int d, bool off_trunk) {
  const double factor = off_trunk ? kOffTrunk : 1.0;
  if (t.u[size_t(pos)] < sigmoid(logit_at(w, t, pos, d)) * factor) return 0;
  double acc = 0;
  for (int c = 1; c < kCand; ++c) {
    acc += kAlt * factor * kShare[c];
    if (t.v[size_t(pos)] < acc) return c;
  }
  return -1;
}

// The drafter's probabilities of its candidates at depth d.
void drafter_probs(const Workload& w, const Text& t, int pos, int d, double* q) {
  q[0] = std::clamp(sigmoid(kConfSlope * logit_at(w, t, pos, d) + kConfBias + kConfNoise * t.e[size_t(pos)]), 0.02,
                    0.999);
  for (int c = 1; c < kCand; ++c) q[c] = (1 - q[0]) * kShare[c];
}

int32_t token_of(int d, int c) { return 1000 + 10 * d + c; }

struct Plans {
  std::vector<int> widths, drafters, trunks, narrower, trained{kChain}, lookup;
  std::vector<double> load, cost;  // the load's prices and what the rounds take
  std::vector<std::vector<int>> checkpoints;
};

Plans make_plans(const Workload& w, Policy p) {
  Plans pl;
  auto add = [&](int width, int drafter, int trunk) {
    const double ms = trunk > 0 ? kPlainMs + kDraftMs + kRowMs * width + w.tree_ms : chain_ms(width);
    pl.widths.push_back(width);
    pl.drafters.push_back(drafter);
    pl.trunks.push_back(trunk);
    pl.cost.push_back(ms);
    pl.load.push_back(trunk > 0 ? ms * w.load_tree : ms);
  };
  switch (p) {
    case kTree15: add(15, 0, kChain); break;
    case kChain15: add(15, 0, 0); break;
    case kTree11: add(11, 0, kChain); break;
    case kTree9: add(9, 0, kChain); break;
    case kChain7: add(7, 0, 0); break;
    default:
      add(0, -1, 0);
      for (const int width : {1, 2, 3, 5, 7, 15}) add(width, 0, 0);
      if (p == kAuto)
        for (const int width : {9, 11, 15}) add(width, 0, kChain);
      pl.checkpoints = {{0, 1, 2, 3, 5, 7}};
  }
  // RoundCosts' narrower rounds as the engine's (a chain's: the next narrower chain; a tree's: the widest chain no
  // wider than its trunk), and the load's prices rising with them.
  pl.narrower.assign(pl.widths.size(), -1);
  for (size_t i = 0; i < pl.widths.size(); ++i) {
    if (pl.drafters[i] < 0) continue;
    const int most = pl.trunks[i] > 0 ? pl.trunks[i] : pl.widths[i] - 1;
    for (size_t j = 0; j < pl.widths.size(); ++j)
      if (pl.drafters[j] == pl.drafters[i] && pl.trunks[j] == 0 && pl.widths[j] <= most &&
          (pl.narrower[i] < 0 || pl.widths[j] > pl.widths[size_t(pl.narrower[i])]))
        pl.narrower[i] = int(j);
  }
  for (size_t i = 0; i < pl.widths.size(); ++i)
    if (pl.narrower[i] >= 0 && pl.load[i] <= pl.load[size_t(pl.narrower[i])])
      pl.load[i] = pl.load[size_t(pl.narrower[i])] + 0.05;
  return pl;
}

Result run(const Workload& w, Policy policy, uint64_t seed) {
  const Plans pl = make_plans(w, policy);
  const bool adaptive = !pl.checkpoints.empty();
  RoundCosts costs;
  costs.reset(pl.load, w.prompt, &pl.narrower);
  SharedTokens shared;
  shared.resize(pl.widths.size());
  TreeCalibration calibration;
  calibration.resize(1);
  Rng rng{seed};
  Result res;
  for (int reply = 0; reply < w.replies; ++reply) {
    const Text t = make_text(w, &rng, w.tokens + 64);
    RoundChooser c;
    c.configure(&pl.widths, &pl.drafters, &pl.load, &pl.lookup, &pl.trunks, nullptr,
                adaptive ? &pl.checkpoints : nullptr, &shared, &costs, nullptr, &pl.trained);
    c.begin(false, true, adaptive);
    std::vector<int32_t> tokens(size_t(w.prompt), 7);
    bool first = true;
    for (int made = 0; made < w.tokens;) {
      const int n = made, context = int(tokens.size());
      RoundChoice r = c.next(tokens, 0);
      const bool tree = pl.trunks[r.index] > 0;
      int accepted = 0, actual = -1, trunk = -1, trunk_accepted = 0;
      double ms = 0;
      float prob[FLYX_MAX_ROWS] = {}, margin[FLYX_MAX_ROWS] = {};
      std::vector<int32_t> drafts, parents, emitted;
      std::vector<float> edge;
      if (r.drafter < 0) {
        ms = pl.cost[r.index];
      } else if (tree) {
        flyx_tree_calibration cal{};
        calibration.get(0, &cal);
        std::vector<int32_t> cand(size_t(kDepths) * kCand);
        std::vector<double> lq(size_t(kDepths) * kCand);
        for (int d = 0; d < kDepths; ++d) {
          double q[kCand];
          drafter_probs(w, t, n + d, d, q);
          for (int k = 0; k < kCand; ++k) {
            cand[size_t(d * kCand + k)] = token_of(d, k);
            lq[size_t(d * kCand + k)] = std::log(q[k]);
          }
        }
        drafts.assign(size_t(r.width), 0);
        parents.assign(size_t(r.width), 0);
        std::vector<double> ep(static_cast<size_t>(r.width));
        ops::best_first_tree(r.width, kChain, kCand, 0, cand.data(),
                             [&](int32_t, int d, int k) { return lq[size_t(d * kCand + k)]; }, drafts.data(),
                             parents.data(), &cal, ep.data());
        for (const double q : ep) edge.push_back(float(q));
        // The target walks the tree.
        int at = -1;
        bool off = false;
        for (int d = 0; d < kChain; ++d) {
          const int choice = target_choice(w, t, n + d, d, off);
          int child = -1;
          for (int i = 0; i < r.width && child < 0 && choice >= 0; ++i)
            if (parents[size_t(i)] == at && drafts[size_t(i)] == token_of(d, choice)) child = i;
          if (child < 0) break;
          emitted.push_back(drafts[size_t(child)]);
          off = off || choice != 0;
          at = child;
        }
        accepted = int(emitted.size());
        trunk = tree_chain_rows(parents.data(), r.width, pl.trunks[r.index]);
        while (trunk_accepted < accepted && trunk_accepted < trunk &&
               drafts[size_t(trunk_accepted)] == emitted[size_t(trunk_accepted)])
          ++trunk_accepted;
        ms = pl.cost[r.index];
        ++res.trees;
      } else {
        // A chain: fixed, or adaptive (the device's stop on the drafter's confidences).
        int width = r.width;
        double q[kCand], dprob[FLYX_MAX_ROWS] = {}, dmargin[FLYX_MAX_ROWS] = {};
        for (int d = 0; d < std::min(r.width, kDepths); ++d) {
          drafter_probs(w, t, n + d, d, q);
          prob[d] = float(q[0]);
          dprob[d] = q[0];
        }
        if (r.adaptive) {
          const flyx_stop_policy* sp = c.stop_policy_at(r, context);
          width = actual = sp->widths[ops::stop_decide_block_ref(dprob, dmargin, *sp)];
          ms = (width == 0 ? kPlainMs + kDraftMs : chain_ms(width)) + kAdaptiveMs;
        } else {
          ms = pl.cost[r.index];
          res.wide += r.width > kChain;
        }
        for (int d = 0; d < width; ++d) {
          drafts.push_back(token_of(d, 0));
          parents.push_back(d - 1);
          edge.push_back(prob[d]);
          if (int(emitted.size()) == d && target_choice(w, t, n + d, d, false) == 0) emitted.push_back(token_of(d, 0));
        }
        accepted = int(emitted.size());
      }
      emitted.push_back(1);  // the target's own token
      for (int i = 0; i <= accepted; ++i) tokens.push_back(7);
      made += accepted + 1;
      // The clock: every round but the reply's first; a fixed round's cost, or an adaptive one's that drafted its plan.
      const bool timed = !first;
      first = false;
      long ran = long(r.index);
      if (r.adaptive) {
        ran = -1;
        for (size_t i = 0; actual > 0 && i < pl.widths.size(); ++i)
          if (pl.drafters[i] == r.drafter && pl.widths[i] == actual && pl.trunks[i] == 0) ran = long(i);
      }
      const bool learned = timed && ran >= 0 && (!r.adaptive || actual == r.width);
      if (learned) costs.observe(size_t(ran), context, ms);
      c.result(r, true, accepted, tokens, 0, true, trunk_accepted, r.adaptive ? actual : -1, prob, margin,
               timed ? ms : 0.0, learned, trunk);
      if (r.drafter >= 0 && !drafts.empty())
        calibration.observe(0, drafts.data(), parents.data(), edge.data(), int(drafts.size()), emitted.data(),
                            accepted);
      res.tokens += accepted + 1;
      res.ms += ms;
      ++res.rounds;
    }
  }
  return res;
}

}  // namespace decode_sim

// The first few readings at a long context can make a wider checkpoint look too expensive even at perfect
// confidence. Only the width the step drafter actually verifies teaches the clock, just as in Generation::round.
void test_step_prices() {
  const std::vector<int> widths = {0, 1, 3}, drafters = {-1, 0, 0}, narrower = {-1, 0, 1}, lookup;
  const std::vector<double> load = {10., 12., 16.};
  const std::vector<std::vector<int>> checkpoints = {{1, 3}};
  constexpr int prompt = 260000, rounds = 200;
  enum class Trial { faster, next_reply, expensive, weak, untimed };
  for (Trial trial : {Trial::faster, Trial::next_reply, Trial::expensive, Trial::weak, Trial::untimed}) {
    RoundCosts clock;
    clock.reset(load, 64, &narrower);
    // A previous cold reply timed both plans here. A fresh chooser sees those readings through the shared clock.
    clock.observe(1, prompt, 16.);
    clock.observe(2, prompt, 32.);
    RoundChooser c;
    c.configure(&widths, &drafters, &load, &lookup, nullptr, nullptr, &checkpoints, nullptr, &clock);
    c.begin(false, false, true);
    std::vector<int32_t> tokens(prompt, 7);
    int wide = 0, tail = 0, made = 0;
    double elapsed = 0;
    const bool faster = trial == Trial::faster || trial == Trial::next_reply;
    bool traced_retry = false;
    for (int i = -24; i < rounds; ++i) {
      if (i == 0 && trial == Trial::next_reply) {
        c.begin(false, false, true);
        tokens.resize(prompt);
      }
      const int context = int(tokens.size());
      RoundChoice r = c.next(tokens, 0);
      const bool weak = i >= 0 && trial == Trial::weak;
      const float p = weak ? 0.01f : 0.99f;
      const float prob[] = {p, p, p}, margin[3] = {};
      size_t ran = r.index;
      if (r.adaptive) {
        const auto& policy = *c.stop_policy_at(r, context);
        const double probs[] = {p, p, p}, margins[3] = {};
        double survival = 0;
        const int more = ops::stop_decide_step_ref(probs, margins, policy, 0, 1, false, &survival);
        ran = size_t(1 + more);  // the fixed plan corresponding to this checkpoint
      }
      const int width = widths[ran], accepted = weak ? 0 : width;
      const double ms = width == 0 ? load[0] : width == 1 ? (i < 0 ? 16. : 8.) : (i >= 0 && faster ? 10.5 : 32.);
      const bool timed = context != prompt && (i < 0 || trial != Trial::untimed);
      if (timed) clock.observe(ran, context, ms);
      tokens.insert(tokens.end(), size_t(accepted + 1), 7);
      // A retry is offered at launch, after the choice was traced. Read one real launch's result.
      std::FILE* trace = trial == Trial::faster && r.retry_width && !traced_retry ? std::tmpfile() : nullptr;
      if (trace) c.trace_to(trace);
      c.result(r, true, accepted, tokens, 0, true, 0, r.adaptive ? width : -1, prob, margin, timed ? ms : 0., timed);
      if (trace) {
        c.trace_to(nullptr);
        std::rewind(trace);
        const auto event = read_event(trace);
        std::fclose(trace);
        traced_retry = true;
        check(event.value("retry_width", 0) == r.retry_width && event.value("actual_width", -1) == width,
              "step pricing: trace both the retry offered and the width verified");
      }
      if (i < 0) continue;
      wide += width == 3;
      tail += i >= rounds * 3 / 4 && r.adaptive && width == 3;
      made += accepted + 1;
      elapsed += ms;
    }
    if (trial == Trial::faster) check(traced_retry, "step pricing: traced a retry");
    if (faster) {
      check(tail > rounds / 8, std::string("step pricing: recover the faster checkpoint ") +
                                   (trial == Trial::next_reply ? "in a new reply" : "within the reply") +
                                   " (" + std::to_string(tail) + " of the last 50 rounds)");
    } else if (trial == Trial::expensive) {
      // The narrow checkpoint makes two tokens in 8 ms. Charge only the excess over the same number of tokens.
      check(elapsed <= 1.10 * made * 4., "step pricing: costly probes add at most 10% (" +
                                             std::to_string(elapsed) + " ms for " + std::to_string(made) + " tokens)");
    } else {
      check(wide <= 1, std::string("step pricing: no repeated wide probes ") +
                           (trial == Trial::weak ? "on weak drafts" : "without timings") +
                           " (" + std::to_string(wide) + " wide rounds)");
    }
  }
}

// A repeated suffix alone says nothing about the reply. Once enough of the reply actually continues it,
// measure a neighbouring width even when the load price slightly favours the shorter one.
void test_lookup_prices() {
  const std::vector<int> widths = {0, 3}, drafters = {-1, 0}, lookup = {3, 7}, narrower = {-1, 0};
  const std::vector<double> costs = {8., 10.};
  const auto source = range(1000, 512);
  enum class Trial { cheap, expensive, untimed, fixed, shared, offload, stale, losing, capture };
  for (Trial trial : {Trial::cheap, Trial::expensive, Trial::untimed, Trial::fixed, Trial::shared, Trial::offload,
                      Trial::stale, Trial::losing}) {
    const std::vector<double> prices = {4., trial == Trial::offload ? 80. : trial == Trial::losing ? 14. : 7.85};
    RoundCosts clock;
    clock.reset(prices, 0, &narrower);
    if (trial == Trial::stale) clock.observe(1, int(source.size()), 9.);
    if (trial == Trial::losing) clock.observe(1, int(source.size()), prices[1]);
    RoundChooser c;
    c.configure(&widths, &drafters, &costs, &lookup, nullptr, &prices, nullptr, nullptr, nullptr,
                trial == Trial::fixed ? nullptr : &clock);
    c.begin(true);
    c.batched(trial == Trial::shared);
    auto seq = source;
    append(&seq, source, 0, 64);
    auto step = [&]() {
      const RoundChoice r = c.next(seq, 0);
      if (!r.lookup) return -1;
      const bool timed = trial != Trial::fixed && trial != Trial::shared && !(trial == Trial::untimed && r.width == 7);
      const double ms = r.width == 3 || trial == Trial::cheap ? 4. : 24.;
      if (timed) clock.observe(r.index, int(seq.size()), ms);
      append(&seq, source, seq.size() - source.size(), size_t(r.width + 1));
      c.result(r, true, r.width, seq, 0, true, 0, -1, nullptr, nullptr, timed ? ms : 0., timed);
      return r.width;
    };
    bool narrow = true;
    for (int i = 0; i < 6; ++i) narrow &= step() == 3;
    check(narrow, "lookup pricing: verify the reply before probing a wider round");
    const bool probe = trial == Trial::cheap || trial == Trial::expensive || trial == Trial::untimed ||
                       trial == Trial::stale;
    check(step() == (probe ? 7 : 3), "lookup pricing: try a stale or unseen width only at an affordable solo price");
    check(step() == (trial == Trial::cheap ? 7 : 3), "lookup pricing: keep a saving, no repeated costly or untimed probe");
  }

  // The middle width loses even on a perfect copy. Its price says nothing about the next width.
  for (Trial trial : {Trial::cheap, Trial::expensive, Trial::untimed, Trial::offload, Trial::capture}) {
    const std::vector<int> choices = {3, 7, 15}, parent = {-1, 0, 1};
    const std::vector<double> prices = {4., 8.2, trial == Trial::offload ? 100. : 16.2};
    RoundCosts clock;
    clock.reset(prices, 0, &parent);
    RoundChooser c;
    c.configure(&widths, &drafters, &costs, &choices, nullptr, &prices, nullptr, nullptr, nullptr, &clock);
    c.begin(true);
    auto seq = source;
    append(&seq, source, 0, 64);
    int middle = 0, broad = 0;
    bool recovered = false;
    for (int i = 0; i < 20; ++i) {
      const RoundChoice r = c.next(seq, 0);
      if (!r.lookup) break;
      middle += r.width == 7;
      broad += r.width == 15;
      if (trial == Trial::capture && r.width == 15 && broad == 1)
        check(recovered, "lookup pricing: wait for a valid reading after a capture");
      const bool timed = !(trial == Trial::untimed && middle) && !(trial == Trial::capture && r.width == 7);
      if (timed && middle && r.width == 3) recovered = true;
      const double ms = r.width == 3 ? 4. : r.width == 15 && trial == Trial::expensive ? 32. : 10.;
      if (timed) clock.observe(r.index, int(seq.size()), ms);
      append(&seq, source, seq.size() - source.size(), size_t(r.width + 1));
      c.result(r, true, r.width, seq, 0, true, 0, -1, nullptr, nullptr, timed ? ms : 0., timed);
    }
    check(middle == 1, "lookup pricing: a losing intermediate width gets one probe");
    if (trial == Trial::cheap || trial == Trial::capture)
      check(broad > 1, "lookup pricing: discover and keep the cheaper wide round with a working clock");
    else
      check(broad == (trial == Trial::expensive ? 1 : 0), "lookup pricing: respect the clock and transfer budget");
  }

  // No lookup round pays at the load prices. A model drafter's rounds can still verify a copy by the shadow.
  const std::vector<int> one = {3};
  const std::vector<double> dear = {18.};
  RoundCosts clock;
  clock.reset(dear, 0);
  SharedTokens seen;
  seen.resize(widths.size());
  seen.lookup_add(0, 0, 1., 16, 16 * 0.4);  // no cold-start probe
  RoundChooser c;
  c.configure(&widths, &drafters, &costs, &one, nullptr, &dear, nullptr, &seen, nullptr, &clock);
  c.begin(true);
  auto seq = source;
  append(&seq, source, 0, 64);
  // The shadow holds three proposals per round. Its fourth emitted token is unseen.
  for (int i = 0; i < 6; ++i) {
    const RoundChoice r = c.next(seq, 0);
    check(!r.lookup && r.width == 3, "lookup pricing: a short shadow leaves the drafter in charge");
    append(&seq, source, seq.size() - source.size(), 4);
    c.result(r, true, 3, seq, 0, true);
  }
  std::vector<RoundCandidate> offered;
  c.candidates(seq, 0, &offered);
  check(offered.front().choice.lookup, "lookup pricing: a long verified shadow earns a measurement");
  c.cut(seq.size());
  check(!c.next(seq, 0).lookup, "lookup pricing: a rollback clears the verified run");

  // A previous reply timed the best lookup. If the clock gives no reading on its retry,
  // the next wider lookup cannot earn a measurement either.
  const std::vector<double> old = {16.5, 34.};
  RoundCosts previous;
  previous.reset(old, 0);
  previous.observe(0, int(source.size()), old.front());
  RoundChooser retry;
  retry.configure(&widths, &drafters, &costs, &lookup, nullptr, &old, nullptr, &seen, nullptr, &previous);
  retry.begin(true);
  seq = source;
  append(&seq, source, 0, 64);
  bool retried = false;
  for (int i = 0; i < 24; ++i) {
    const RoundChoice r = retry.next(seq, 0);
    append(&seq, source, seq.size() - source.size(), size_t(r.width + 1));
    retry.result(r, true, r.width, seq, 0, true, 0, -1, nullptr, nullptr, 0., false);
    if (r.lookup) {
      retried = r.width == 3 && i >= 4;
      break;
    }
  }
  check(retried && !retry.next(seq, 0).lookup, "lookup pricing: a stale width gets one try without a clock");
}

// A previous copy of seven drafts can lift every width. An unrelated repeat needs evidence
// for each expensive width anew, even when the clock missed the last round.
void test_copy_entry() {
  const std::vector<int> widths = {0, 3}, drafters = {-1, 0}, lookup = {3, 7, 15};
  const std::vector<double> costs = {8., 10.};
  const auto source = range(1000, 512);
  struct Case { bool timed, cheap, ends; };
  for (const auto& [timed, cheap, ends] : {Case{true, true, false}, Case{false, true, false},
                                         Case{true, false, false}, Case{true, true, true}, Case{true, false, true}}) {
    const std::vector<double> prices = {cheap ? 8. : 11., 12., 20.};
    RoundCosts clock;
    clock.reset(prices, 0);
    SharedTokens seen;
    seen.resize(widths.size());
    seen.lookup_add(512, 0, 1., 16, 16 * 0.4);
    RoundChooser c;
    // End on the last verifier token, or two tokens into the new match after two model rounds.
    std::vector<int32_t> stops;
    if (ends) {
      stops.push_back(source[cheap ? 64 + 3 * 8 - 1 : 384 + 8 + 2]);
      if (!cheap) seen.lookup_entry_add(false, 1., 1., 1., 1.);  // allow a new match on the next read
    }
    c.configure(&widths, &drafters, &costs, &lookup, nullptr, &prices, nullptr, &seen, nullptr, &clock, nullptr, stops);
    c.begin(true);
    auto seq = source;
    append(&seq, source, 0, 64);
    auto take = [&](RoundChoice r, size_t from, bool leave = false) {
      const double ms = timed && r.lookup ? prices[r.index] : 0.;
      if (ms > 0) clock.observe(r.index, int(seq.size()), ms);
      append(&seq, source, from, size_t(r.width + 1));
      if (leave) seq.back() = 0;  // all drafts accepted, then a different bonus token
      c.result(r, true, r.width, seq, 0, true, 0, -1, nullptr, nullptr, ms, ms > 0);
    };
    for (int i = 0; i < 3; ++i) {
      std::vector<RoundCandidate> choices;
      c.candidates(seq, 0, &choices);
      const auto seven = std::find_if(choices.begin(), choices.end(), [](const RoundCandidate& cand) {
        return cand.choice.lookup && cand.choice.width == 7;
      });
      check(seven != choices.end(), "copy: the scheduler can fit a seven-draft round");
      if (seven == choices.end()) return;
      c.commit(seven->choice, 0);
      if (ends && cheap && i == 2)
        check(near(behind(c, seven->choice).lookup.ms, prices.front()),
              "a new match after the source ends cannot inherit a costly width");
      take(seven->choice, seq.size() - source.size(), i == 2);
    }
    const size_t restart = seq.size();
    int verified = 0;
    for (int expected : {-1, -1, 3, 3, 3, 7, 15}) {
      if (expected == 3) {
        std::vector<RoundCandidate> choices;
        c.candidates(seq, 0, &choices);
        for (const auto& cand : choices)
          if (cand.choice.lookup) check(cheap && cand.choice.width <= 3, "copy: no costly scheduler alternative");
        if (!cheap) {
          const RoundChoice model = c.next(seq, 0);
          check(!model.lookup, "copy: no eligible width leaves the model round");
          if (ends)
            check(behind(c, model).lookup_chance == 0, "a short shadow cannot verify an expensive width");
          c.cut(source.size());
          c.begin(true);
          seq = source;
          append(&seq, source, 0, 64);
          check(c.next(seq, 0).lookup, "copy: the next reply starts with no reentry limit");
          break;
        }
      }
      const RoundChoice r = c.next(seq, 0);
      check((r.lookup ? r.width : -1) == expected,
            "copy: first the cheap round, then only the widths the new continuation confirms");
      if (r.lookup) {
        verified += r.width;
        if (verified < 7)
          check(near(behind(c, r).lookup.ms, prices.front()), "copy: even a full round cannot yet qualify seven");
      }
      take(r, 384 + seq.size() - restart);  // outside the local edit window
    }
  }

  // A lookup that consistently costs more than its load estimate isn't a fresh opportunity each reply.
  const std::vector<int> wide = {15};
  const std::vector<double> load = {20.};
  RoundCosts model, slow;
  model.reset(costs, 0);
  slow.reset(load, 0);
  model.observe(1, int(source.size()), costs[1]);
  for (int i = 0; i < 32; ++i) slow.observe(0, int(source.size()), 60.);
  SharedTokens seen;
  seen.resize(widths.size());
  seen.lookup_add(0, 0, 1., 16, 16 * 0.4);
  RoundChooser c;
  c.configure(&widths, &drafters, &costs, &wide, nullptr, &load, nullptr, &seen, &model, &slow);
  for (int reply = 0; reply < 3; ++reply) {
    c.cut(source.size());
    c.begin(true);
    auto seq = source;
    append(&seq, source, 0, 64);
    for (int i = 0; i < 12; ++i) {
      const RoundChoice r = c.next(seq, 0);
      check(!r.lookup, "copy: a persistently expensive width gets no fresh probe on each reply");
      append(&seq, source, seq.size() - source.size(), size_t(r.width + 1));
      c.result(r, true, r.width, seq, 0, true);
    }
  }
}

// The same match can lead into a new turn or continue through a passage.
void test_lookup_source_ends() {
  const std::vector<int> widths = {0}, drafters = {-1}, lookup = {3, 7, 15};
  const std::vector<double> costs = {10.}, prices = {2., 2., 2.};
  const std::array<int32_t, 2> ends = {5000, 5001};
  const auto match = range(100, 12);
  SharedTokens seen;
  seen.resize(widths.size());
  seen.lookup_entry_add(true, 0, 1., 1., 0.);  // no unrelated match expected
  for (const int left : {0, 1, 3, 6, 7, 8, 9, 14, 15, 16, 17, 20}) {
    RoundChooser c;
    c.configure(&widths, &drafters, &costs, &lookup, nullptr, &prices, nullptr, &seen, nullptr, nullptr, nullptr, ends);
    auto text = match;
    append(&text, range(200, left));
    text.push_back(ends[size_t(left % 2)]);
    append(&text, range(300, 20));
    append(&text, match);
    c.begin(true);
    std::vector<RoundCandidate> candidates;
    c.candidates(text, 0, &candidates);
    const int expected = left > 7 ? 15 : left > 3 ? 7 : left > 0 ? 3 : 0;
    const auto preferred =
        std::find_if(candidates.begin(), candidates.end(), [](const auto& r) { return r.preferred; });
    check(preferred != candidates.end() && preferred->choice.width == expected,
          "at equal cost use the narrowest width covering the source prefix");
    for (const auto& r : candidates) {
      if (r.choice.lookup)
        check(r.expected_tokens <= left + 1, "the next turn adds no tokens to a lookup quote");
    }
    if (left >= 15 && preferred != candidates.end()) {
      c.commit(preferred->choice, 0);
      const auto next = behind(c, preferred->choice);
      check(left <= 16 ? next.lookup_chance == 0.0 : next.lookup_chance > 0 && next.lookup.tokens <= left - 15,
            "the forecast sees a source end past the widest draft, including the verifier's token");
    }
    if (left == 8 || left == 9) {
      const auto seven = std::find_if(candidates.begin(), candidates.end(),
                                      [](const auto& r) { return r.choice.width == 7; });
      check(seven != candidates.end(), "the narrower plan is available for batching");
      if (seven == candidates.end()) continue;
      c.commit(seven->choice, 0);
      const auto next = behind(c, seven->choice);
      check((next.lookup_chance > 0) == (left == 9),
            "the bonus token can exhaust the source before another lookup");
      if (left == 9) {
        check(next.lookup.tokens <= 2, "one remaining source draft can buy at most two tokens on the next read");
        const std::vector<double> plain = {1.}, by_width = {3.5, 3.5, 8.};
        RoundChooser tail;
        tail.configure(&widths, &drafters, &plain, &lookup, nullptr, &by_width, nullptr, &seen, nullptr, nullptr,
                       nullptr, ends);
        tail.begin(true);
        const RoundChoice first = tail.next(text, 0);
        const auto state = behind(tail, first);
        check(first.lookup && first.width == 7 && !lookup_faster(state) &&
                  plan::in_flight_choice(state, {.turn_ms = 0.05}).limit == 2,
              "launch behind a profitable copy when the remaining source cannot pay for another");
      }
    }
  }
  // The first read finds a copy while a second model round is already in flight.
  for (int left : {1, 2}) {
    RoundChooser c;
    c.configure(&widths, &drafters, &costs, &lookup, nullptr, &prices, nullptr, &seen, nullptr, nullptr, nullptr, ends);
    auto text = range(100, 6);
    append(&text, range(200, left));
    text.push_back(ends[0]);
    append(&text, range(300, 20));
    append(&text, range(100, 5));
    c.begin(true);
    const auto first = c.next(text, 0);
    const auto queued = c.next(text, 1);
    text.push_back(105);
    c.result(first, true, 0, text, 1, true);
    const auto next = behind(c, queued);
    check(!first.lookup && !queued.lookup && (left == 1 ? next.lookup_chance == 0.0
                                                        : next.lookup_chance > 0 && next.lookup.tokens <= 2),
          "the queued model round consumes at least one token of the newly found copy");
  }
  // The shortest plan cannot pay for a single remaining draft. The next
  // turn would make the same plan look profitable.
  const std::vector<double> dear = {21., 22., 23.};
  RoundChooser c;
  c.configure(&widths, &drafters, &costs, &lookup, nullptr, &dear, nullptr, nullptr, nullptr, nullptr, nullptr, ends);
  auto text = match;
  text.push_back(200);
  text.push_back(ends[0]);
  append(&text, range(300, 20));
  append(&text, match);
  c.begin(true);
  check(!c.next(text, 0).lookup, "do not spend a lookup round on the following turn");

  // A model round tests the same proposal by its shadow. Neither it nor lookup should learn a miss
  // from the source ending, but a mismatch inside the source still counts.
  const std::vector<int> plans = {0, 3}, ds = {-1, 0};
  const std::vector<double> ms = {10., 11.};
  for (bool shadow : {false, true}) {
    for (bool hit : {false, true}) {
      SharedTokens history;
      history.resize(plans.size());
      history.lookup_add(0, 0, 1, 1, 0);
      RoundChooser learner;
      learner.configure(&plans, &ds, &ms, &lookup, nullptr, &prices, nullptr, &history, nullptr, nullptr, nullptr, ends);
      learner.begin(true);
      std::vector<RoundCandidate> choices;
      learner.candidates(text, 0, &choices);
      const auto take = std::find_if(choices.begin(), choices.end(), [shadow](const auto& r) {
        return r.choice.lookup != shadow && r.choice.width == 3;
      });
      check(take != choices.end(), "one source draft can be tested by lookup or the model");
      if (take == choices.end()) continue;
      learner.commit(take->choice, 0);
      auto reply = text;
      if (hit) reply.push_back(200);
      reply.push_back(999);
      learner.result(take->choice, true, hit ? 1 : 0, reply, 0, true);
      double tested = 0, missed = 0;
      check(history.lookup_seen(&tested, &missed) && near(missed, hit ? 0.0 : 1.0),
            "only a miss before the source ends changes the shared failure count");
    }
  }
}

// A model round already in flight when the first match appeared gets to show what it gives there.
void test_model_on_match() {
  const std::vector<int> widths = {0, 15}, drafters = {-1, 0}, lookup = {15};
  const std::vector<double> cost = {8., 10.}, prices = {10.};
  const auto source = range(1000, 100);
  auto text = source;
  append(&text, range(5000, 10));
  SharedTokens seen;
  seen.resize(widths.size());
  seen.lookup_add(0, 0, 1., 16, 16 * 0.15);
  const auto session = [&](RoundChooser& c) {
    c.configure(&widths, &drafters, &cost, &lookup, nullptr, &prices, nullptr, &seen);
    c.begin(true);
  };
  RoundChooser c;
  session(c);
  const auto first = c.next(text, 0), queued = c.next(text, 1);
  append(&text, source, 0, 6);
  c.result(first, true, 5, text, 1, true);
  const auto match = text;
  check(lookup_faster(behind(c, queued)), "a new match can beat the model on ordinary text");
  append(&text, range(6000, 16));  // the model gave sixteen where lookup would have given one
  c.result(queued, true, 15, text, 0, true);
  RoundChooser next;
  session(next);
  const auto choice = next.next(match, 0);
  check(!choice.lookup && choice.width == 15, "compare against the model's yield at new matches");
  const auto at = behind(next, choice);
  check(at.behind.tokens > 8 && at.behind.tokens < 16, "the same observation prices a launch behind");
  for (int i = 0; i < 50; ++i) seen.lookup_add(10, 2, 0.9, 16, 16 * 0.15);
  RoundChooser later;
  session(later);
  check(later.next(match, 0).lookup, "other matches retire a stale drafter observation");

  // Before a later read reveals a match, a model needs a chance to supply the missing observations.
  seen.resize(widths.size());
  seen.lookup_add(0, 0, 1., 16, 16 * 0.15);
  seen.lookup_entry_add(false, 1, 0.9, 10, 0);
  RoundChooser blind;
  session(blind);
  text = source;
  const auto start = blind.next(text, 0);
  append(&text, range(5000, 3));
  blind.result(start, true, 2, text, 0, true);
  const auto ahead = blind.next(text, 0);
  const auto unknown = behind(blind, ahead);
  check(unknown.lookup_chance > 0 && near(unknown.behind.tokens, 16) &&
            plan::in_flight_choice(unknown, {.turn_ms = 0.1}).limit == 2,
        "a possible match alone leaves room to learn what the model gives there");
  for (int i = 0; i < 6; ++i) seen.lookup_add(10, 1, 0.9, 16, 16 * 0.15, {1, 1});
  const auto slow = behind(blind, ahead);
  check(lookup_faster(slow) && plan::in_flight_choice(slow, {.turn_ms = 0.1}).limit == 1,
        "when the model loses at new matches it pays to wait again");

  // The controller quotes three drafts but the adaptive round verifies all fifteen.
  const std::vector<int> plans = {0, 3, 15}, ids = {-1, 0, 0};
  const std::vector<double> times = {8., 10., 100.}, expensive = {20.};
  const std::vector<std::vector<int>> stops = {{3, 15}};
  seen.resize(plans.size());
  seen.lookup_add(0, 0, 1., 16, 16 * 0.4);
  RoundChooser adaptive;
  adaptive.configure(&plans, &ids, &times, &lookup, nullptr, &expensive, &stops, &seen);
  adaptive.begin(true);
  text = match;
  const auto wide = adaptive.next(text, 0);
  check(wide.adaptive && wide.index == 1 && wide.width == 15, "an adaptive round can verify past its quote");
  append(&text, range(7000, 16));
  adaptive.result(wide, true, 15, text, 0, true, 0, 15);
  check(near(seen.on_match(1, 4), 4), "sixteen tokens cannot credit the three-draft plan with more than four");

  // Conversely an early stop must retire the optimistic quote, even if it never verifies the full width.
  const std::vector<double> cheap = {8., 10., 11.};
  seen.resize(plans.size());
  seen.lookup_add(0, 0, 1., 16, 16 * 0.4);
  for (int i = 0; i < 6; ++i) {
    RoundChooser stopped;
    stopped.configure(&plans, &ids, &cheap, &lookup, nullptr, &expensive, &stops, &seen);
    stopped.begin(true);
    text = match;
    const auto r = stopped.next(text, 0);
    check(r.adaptive && r.index == 2, "the controller prices an adaptive launch at fifteen drafts");
    append(&text, range(7000, 4));
    stopped.result(r, true, 3, text, 0, true, 0, 3);
  }
  check(seen.on_match(2, 16) < 7 && near(seen.on_match(1, 3), 3),
        "early stops teach the launch they priced, leaving the fixed shorter plan alone");
}

// A model drafter confirms eight tokens against the shadow. The best lookup (15) loses at its old
// price, but a full copy could pay. Wait for any round ahead, then measure it just once.
void test_shadow_copy() {
  const std::vector<int> widths = {0, 3}, drafters = {-1, 0}, lookup = {3, 7, 15}, narrower = {-1, 0, 1};
  const std::vector<double> costs = {8., 10.};
  const auto source = range(1000, 512);
  enum class Trial { queued, warm, layout, untimed, dear, risky, shared, fixed, frozen, cut, miss };
  for (Trial trial : {Trial::queued, Trial::warm, Trial::layout, Trial::untimed, Trial::dear, Trial::risky,
                      Trial::shared, Trial::fixed, Trial::frozen, Trial::cut, Trial::miss}) {
    const bool warm = trial == Trial::warm || trial == Trial::layout;
    const std::vector<double> prices = {30., 42., trial == Trial::dear ? 56. : 46.};
    RoundCosts clock;
    clock.reset(prices, 0, &narrower, trial != Trial::frozen);
    clock.observe(2, int(source.size()), prices[2]);
    SharedTokens seen;
    seen.resize(widths.size());
    seen.lookup_add(0, 0, 1., 16, 16 * (trial == Trial::risky ? 0.7 : 0.4));  // no cold-start probe
    RoundChooser c;
    c.configure(&widths, &drafters, &costs, &lookup, nullptr, &prices, nullptr, &seen, nullptr,
                trial == Trial::fixed ? nullptr : &clock);
    c.begin(true);
    c.batched(trial == Trial::shared);
    auto seq = source;
    append(&seq, source, 0, 8);
    for (int i = 0; i < 2; ++i) {
      const RoundChoice r = c.next(seq, 0);
      check(!r.lookup && r.width == 3, "shadow: a prompt match and a partial continuation do not buy a probe");
      const bool queued = i == 1 && trial == Trial::queued;
      const RoundChoice ahead = queued ? c.next(seq, 1) : RoundChoice{};
      append(&seq, source, seq.size() - source.size(), 4);
      if (i == 1 && trial == Trial::miss) seq.back() = 0;
      c.result(r, true, 3, seq, queued ? 1 : 0, true);
      if (queued) {
        check(plan::in_flight_choice(behind(c, ahead), {.turn_ms = 1.0}).limit == 1,
              "shadow: drain the round ahead before launching the measurement");
        append(&seq, source, seq.size() - source.size(), size_t(ahead.width + 1));
        c.result(ahead, true, ahead.width, seq, 0, true);
      }
    }
    if (trial == Trial::cut) c.cut(seq.size());
    const RoundChoice r = c.next(seq, 0);
    if (trial != Trial::queued && !warm && trial != Trial::untimed) {
      check(!r.lookup, "shadow: require an unbroken match, solo timing, an affordable full price and limited loss");
      continue;
    }
    check(r.lookup && r.width == 15, "shadow: measure the best losing lookup on the verified continuation");
    check(plan::in_flight_choice(behind(c, r), {.turn_ms = 1.0}).limit == 1,
          "shadow: no launch behind a timing trial can obscure its reading");
    const bool timed = trial != Trial::untimed;
    const double ms = trial == Trial::layout ? 1. : warm ? prices[2] / 2 : timed ? prices[2] : 0.;
    if (timed) clock.observe(r.index, int(seq.size()), ms);
    append(&seq, source, seq.size() - source.size(), 16);
    c.result(r, true, 15, seq, 0, true, 0, -1, nullptr, nullptr, ms, timed);
    if (warm) {
      std::vector<RoundCandidate> choices;
      c.candidates(seq, 0, &choices);
      const auto priced_at = [&](double cost) {
        return std::any_of(choices.begin(), choices.end(), [&](const RoundCandidate& x) {
          return x.choice.lookup && x.choice.index == r.index && x.solo_ms == cost;
        });
      };
      const double engine = clock.cost(r.index, int(seq.size()));
      const double local = trial == Trial::layout ? engine / RoundCosts::kClip : ms;
      check(priced_at(local) && local < engine, "shadow: use the bounded cost of the last full lookup");
      if (trial == Trial::layout) {
        clock.layout_changed();
        c.layout_changed();
        choices.clear();
        c.candidates(seq, 0, &choices);
        check(!priced_at(local), "shadow: a layout change clears the previous copy's price");
        continue;
      }
      const RoundChoice next = c.next(seq, 0);
      check(next.lookup && next.width == 15, "shadow: repeat the full copy at its measured price");
      append(&seq, source, seq.size() - source.size(), 16);
      c.result(next, true, 15, seq, 0, true);
      choices.clear();
      c.candidates(seq, 0, &choices);
      check(priced_at(clock.cost(r.index, int(seq.size()))), "shadow: an untimed round restores the engine price");
    } else {
      check(!c.next(seq, 0).lookup, "shadow: a losing or untimed early measurement gets no second probe");
    }
  }
}

}  // namespace

int main() {
  test_step_prices();
  test_lookup_prices();
  test_lookup_source_ends();
  test_shadow_copy();
  test_model_on_match();
  test_copy_entry();
  const std::vector<int32_t> passage = range(100, 20), filler = range(200, 10);

  // The lookup drafter's cursor: a reply copying its source keeps drafting from there; past an edit, kLocalN tokens
  // that agree again near the place it left put it back (the nearest such place, not a look-alike further on).
  {
    std::vector<int32_t> src;  // lines that differ in one token each: 1 2 3 4 k 5 6 7 8 9 (k = 50 + line)
    for (int line = 0; line < 6; ++line) {
      append(&src, {1, 2, 3, 4, 50 + line, 5, 6, 7, 8, 9});
    }
    std::vector<int32_t> seq = src, drafts;
    seq.push_back(0);                        // the reply starts
    append(&seq, src, 0, 10);                // copies line 0 (its 10 tokens)
    LookupDrafter d;
    d.sync(seq);
    check(d.propose(seq, 5, &drafts) > 0 && drafts == std::vector<int32_t>({1, 2, 3, 4, 51}),
          "a copy of line 0 drafts line 1 from the source");
    check(d.copied() == 10, "  the copy behind it: line 0's 10 tokens (" + std::to_string(d.copied()) + ")");
    append(&seq, {1, 2, 3, 4});              // follows the source
    d.sync(seq);
    check(d.propose(seq, 3, &drafts) == LookupDrafter::kMaxN && drafts == std::vector<int32_t>({51, 5, 6}),
          "the reply kept to the source: the cursor drafts on from there");
    check(d.copied() == 14, "  a copy of 14 tokens now (" + std::to_string(d.copied()) + ")");
    append(&seq, {77, 5, 6, 7, 8});          // an edit: 77 for 51, then the source again
    d.sync(seq);
    check(d.propose(seq, 3, &drafts) > 0 && drafts == std::vector<int32_t>({9, 1, 2}),
          "past an edit the cursor is back at line 1, not at a look-alike line");
    check(d.copied() == 4, "  a copy of the 4 tokens since the edit (" + std::to_string(d.copied()) + ")");
    append(&seq, {9, 1, 2, 3, 4});
    d.sync(seq);
    check(d.propose(seq, 1, &drafts) > 0 && drafts == std::vector<int32_t>({52}), "and copies line 2 next");
  }

  // The drafter alone: it is tried first; drafts that are all rejected teach
  // plain decoding; plain decoding saves for a retry at the measured price; drafts
  // that are accepted bring the widest round back.
  {
    RoundChooser c;
    c.configure(&kWidths, &kDrafters, &kCost, nullptr);
    c.begin(true);
    const std::vector<int32_t> text = range(1, 10);
    RoundChoice r = c.next(text, 0);
    check(!r.lookup && r.width > 0 && kWidths[r.index] == r.width && r.drafter == 0, "a new session drafts first");
    const plan::LaunchState at = behind(c, r);
    check(at.lookup_chance == 0.0 && at.ahead_ends == 0.0 && at.ahead_shows == 0.0 && at.drafter_runs,
          "a drafter's round behind another, no lookup round to take its place");
    for (int i = 0; i < 40; ++i) {
      r = c.next(text, 0);
      c.result(r, true, 0, text, 0, true);
    }
    check(c.next(text, 0).width == 0, "drafts rejected every round: plain decoding");
    int probes = 0;
    for (int i = 0; i < 64; ++i) {
      r = c.next(text, 0);
      probes += r.width > 0;
      c.result(r, true, 0, text, 0, true);
    }
    const int period = 1 + static_cast<int>(std::ceil((kCost[1] - kCost[0]) /
                                                      (SpecController::kRetryShare * kCost[0])));
    check(probes >= 64 / period && probes <= 64 / period + 1,
          "plain decoding retries at the measured price (" + std::to_string(probes) + " in 64)");
    for (int i = 0; i < 200; ++i) {
      r = c.next(text, 0);
      c.result(r, true, r.width, text, 0, true);
    }
    check(c.next(text, 0).width == kWidths.back(), "drafts accepted every round: the widest round");
  }
  // Cold 32K request traces, 88 and 80 resident experts. The prices are the observed
  // median timed milliseconds per verified width in request 0. Seed the state with
  // its recorded results through the short run of one-draft rounds, then simulate
  // recovery from that dip. The output past an untried width is synthetic.
  {
    struct Observed {
      int width, accepted;
    };
    struct Replay {
      std::vector<double> ms;
      std::vector<Observed> observations;
    };
    const std::vector<int> widths = {0, 1, 2, 3, 5, 7}, drafters = {-1, 0, 0, 0, 0, 0};
    const std::vector<std::vector<int>> checkpoints = {{1, 2, 3, 5, 7}};
    const Replay replays[] = {
        {{10.208699993789196, 17.134549997746944, 23.070700004696846, 26.647549998015165,
          36.9632999971509, 44.460299998521805},
         {{2, 2}, {1, 1}, {3, 2}, {3, 3}, {2, 2}, {5, 4}, {1, 0}, {2, 1}, {1, 1}, {7, 7}, {7, 5},
          {7, 5}, {1, 1}, {1, 0}, {3, 3}, {5, 4}, {3, 2}, {5, 5}, {2, 2}, {2, 0}, {2, 2}, {5, 5},
          {3, 3}, {2, 2}, {3, 2}, {1, 1}, {5, 5}, {5, 5}, {3, 3}, {1, 1}, {1, 1}, {2, 1}, {1, 1},
          {1, 1}, {1, 0}, {1, 0}, {1, 1}, {1, 0}, {1, 0}, {1, 1}, {0, 0}, {1, 0}, {1, 0}}},
        {{10.877599999308586, 18.32040000334382, 22.561599999666214, 29.559399999678135,
          39.6199000030756, 48.700699999928474},
         {{2, 2}, {1, 1}, {3, 2}, {5, 5}, {5, 5}, {1, 0}, {2, 1}, {1, 1}, {7, 7}, {7, 5}, {7, 5},
          {1, 1}, {1, 0}, {3, 3}, {5, 5}, {5, 5}, {5, 5}, {3, 3}, {5, 5}, {1, 1}, {3, 3}, {5, 2},
          {1, 1}, {5, 5}, {5, 5}, {5, 5}, {1, 1}, {2, 1}, {1, 0}, {1, 0}, {1, 1}, {1, 0}, {1, 0},
          {1, 1}, {1, 0}, {1, 0}}},
    };
    for (const auto& replay : replays) {
      RoundChooser c;
      c.configure(&widths, &drafters, &replay.ms, nullptr, nullptr, nullptr, &checkpoints);
      c.begin(false);
      std::vector<int32_t> text = range(0, 32769);
      std::vector<RoundCandidate> candidates;
      for (const auto& o : replay.observations) {
        const size_t i = static_cast<size_t>(std::find(widths.begin(), widths.end(), o.width) - widths.begin());
        const RoundChoice r{false, i, o.width, drafters[i]};
        c.candidates(text, 0, &candidates);
        c.commit(r, 0);
        text.insert(text.end(), o.accepted + 1, 0);
        c.result(r, true, o.accepted, text, 0, true);
      }
      const int wait = static_cast<int>(std::ceil((replay.ms[1] - replay.ms[0]) /
                                                 (SpecController::kRetryShare * replay.ms[0])));
      // Two launches in flight, as in generation. A plain fallback can leave
      // another plain launch queued when the first retry result comes back.
      std::vector<RoundChoice> flight;
      int first_retry = -1, first_wide = -1, wide = 0;
      int launched = 0;
      for (int step = 0; step < 3 * wait + 20; ++step) {
        while (flight.size() < 2) {
          const RoundChoice r = c.next(text, static_cast<int>(flight.size()));
          if (r.width > 0 && first_retry < 0) {
            first_retry = launched;
            check(!r.adaptive && r.width == 1, "first retry verifies exactly the priced one-draft checkpoint");
          }
          if (widths[r.index] >= 5) {
            if (first_wide < 0) first_wide = launched;
            ++wide;
          }
          ++launched;
          flight.push_back(r);
        }
        const RoundChoice r = flight.front();
        flight.erase(flight.begin());
        const int verified = widths[r.index];
        text.insert(text.end(), verified + 1, 0);
        c.result(r, true, verified, text, static_cast<int>(flight.size()), true, 0, r.adaptive ? verified : -1);
      }
      check(first_retry == wait && first_wide > first_retry && first_wide <= 3 * wait && wide >= 20,
            "recorded dip: retry at its measured price and recover to wide rounds (" +
                std::to_string(first_retry) + ", " + std::to_string(first_wide) + ", " + std::to_string(wide) + ")");

      // With zero acceptance forever, the retries spend from past plain time,
      // even when costs differ. During stationary high acceptance they never run.
      for (const bool high : {false, true}) {
        RoundChooser steady;
        steady.configure(&widths, &drafters, &replay.ms, nullptr);
        steady.begin(false);
        for (int k = 0; k < 200; ++k) {
          const RoundChoice r = steady.next(text, 0);
          steady.result(r, true, high ? r.width : 0, text, 0, true);
        }
        double extra = 0, plain_ms = 0;
        int probes = 0;
        bool all_drafted = true;
        for (int k = 0; k < 1000; ++k) {
          const RoundChoice r = steady.next(text, 0);
          if (r.width == 0) plain_ms += replay.ms[0];
          else extra += replay.ms[r.index] - replay.ms[0], ++probes;
          steady.result(r, true, high ? r.width : 0, text, 0, true);
          all_drafted = all_drafted && r.width > 0;
        }
        if (high)
          check(all_drafted, "stationary high acceptance keeps drafting");
        else
          check(probes > 0 && extra <= SpecController::kRetryShare * (plain_ms + wait * replay.ms[0]),
                "continuing zero acceptance bounds probe premiums by measured plain time");
      }
    }
  }
  // Decision and observation diagnostics report the actual forced-cycle choice,
  // exact model inputs and the measured result. Enabling tracing leaves the cycle intact.
  {
    RoundChooser c;
    c.configure(&kWidths, &kDrafters, &kCost, nullptr);
    c.cycle({0, 2});
    c.begin(false);
    std::FILE* trace = std::tmpfile();
    check(trace != nullptr, "open chooser diagnostics stream");
    if (trace) {
      c.trace_to(trace);
      const auto text = range(1, 25);
      const RoundChoice plain = c.next(text, 0);
      const RoundChoice drafted = c.next(text, 1);
      c.result(plain, true, 0, text, 1, true, 0, -1, nullptr, nullptr, 5.25);
      c.result(drafted, true, 2, text, 0, true, 0, -1, nullptr, nullptr, 6.75);
      check(c.next(text, 0).index == 0, "traced cycle continues in order");
      std::rewind(trace);
      const auto first = read_event(trace), second = read_event(trace);
      const auto read_plain = read_event(trace), read_draft = read_event(trace);
      check(first["event"] == "spec_choice" && first["context"] == 25 && first["round"] == 0 &&
                first["plans"][2]["cost_ms"] == kCost[2] && first["plans"][2]["load_ms"] == kCost[2] &&
                first["plans"][2]["tokens"].get<double>() > 1.0 &&
                second["round"] == 2 && second["width"] == 3 && second["in_flight"] == 1 &&
                read_plain["event"] == "spec_result" && read_plain["ms"] == 5.25 && read_plain["accepted"] == 0 &&
                read_draft["round"] == 2 && read_draft["accepted"] == 2 && read_draft["ms"] == 6.75 &&
                !read_draft.contains("retry_width"),
            "trace preserves exact pricing, decision, pipeline depth, acceptance and timing");
      std::fclose(trace);
    }
  }
  // Plain decoding the better round at the session's own prices: candidates() still gives the scheduler the
  // drafter's narrowest round to choose (not preferred; rated by the drafter estimate, more than one token a round
  // while a draft may still be accepted); next() keeps plain decoding; that round taken and its draft accepted, the
  // drafter's rounds are the preferred ones again.  Plain decoding retries the drafter where its rounds have paid a
  // retry's premium (SpecController::kRetryShare), a round offered alone: the checks begin after a retry, where the
  // next round is plain decoding's at any share.
  {
    RoundChooser c;
    c.configure(&kWidths, &kDrafters, &kCost, nullptr);
    c.begin(true);
    const std::vector<int32_t> text = range(1, 10);
    RoundChoice r, before;
    for (int i = 0; i < 25 || (i < 25 + 64 && !(before.width == 0 && r.width > 0)); ++i) {
      before = r;
      r = c.next(text, 0);
      c.result(r, true, 0, text, 0, true);
    }
    check(before.width == 0 && r.width == 1 && r.drafter == 0,
          "every draft rejected: plain decoding, the drafter's narrowest round retried at its price");
    std::vector<RoundCandidate> cands;
    c.candidates(text, 0, &cands);
    check(cands.size() == 2 && cands[0].choice.width == 0 && cands[0].choice.drafter < 0 && cands[0].preferred &&
              cands[1].choice.width == 1 && cands[1].choice.drafter == 0 && cands[1].choice.index == 1 &&
              !cands[1].preferred && cands[1].batchable && !cands[1].choice.adaptive,
          "plain decoding preferred: the drafter's narrowest round is the scheduler's other choice (" +
              std::to_string(cands.size()) + " candidates)");
    check(cands.size() == 2 && cands[1].expected_tokens > 1.05 && cands[1].expected_tokens < 1.8,
          "  rated by the drafter estimate (" +
              std::to_string(cands.size() == 2 ? cands[1].expected_tokens : 0.0) + " tokens a round)");
    check(c.next(text, 0).width == 0, "  next() keeps plain decoding");
    c.result(RoundChoice{}, true, 0, text, 0, true);
    c.candidates(text, 0, &cands);
    c.commit(cands.back().choice, 0);
    c.result(cands.back().choice, true, 1, text, 0, true);
    c.candidates(text, 0, &cands);
    check(cands.front().preferred && cands.front().choice.drafter == 0 && cands.front().choice.width > 0,
          "  the round taken and its draft accepted: the drafter's rounds preferred again");
  }
  // Long chains accepted whole, then the first draft rejected eleven rounds in a row: the moving average of the first
  // draft is at 0.3, the later drafts' still high, so the controller keeps the drafter (its widest round) and the
  // scheduler, which rates a round of one draft by that average, may give the session none; unread, the average
  // would stay there.  After kUnreadRounds rounds of plain decoding the narrowest round is rated by the drafter
  // estimate (some 0.77 here), the wider ones as before; a drafter round taken, by the moving average again.
  {
    RoundChooser c;
    c.configure(&kWidths, &kDrafters, &kCost, nullptr);
    c.begin(true);
    const std::vector<int32_t> text = range(1, 10);
    const RoundChoice widest{false, 3, 7, 0};
    for (int i = 0; i < 30; ++i) {
      c.commit(widest, 0);
      c.result(widest, true, 7, text, 0, true);
    }
    for (int i = 0; i < 11; ++i) {
      c.commit(widest, 0);
      c.result(widest, true, 0, text, 0, true);
    }
    std::vector<RoundCandidate> cands;
    auto rated = [&](int width) {
      c.candidates(text, 0, &cands);
      for (const auto& k : cands)
        if (k.choice.drafter == 0 && k.choice.width == width && !k.choice.adaptive) return k.expected_tokens;
      return 0.0;
    };
    const double one = rated(1), three = rated(3);
    check(cands.front().preferred && cands.front().choice.drafter == 0, "the controller keeps the drafter");
    check(one > 1.25 && one < 1.4 && three > 1.7 && three < 2.0,
          "  its rounds rated by the moving average (" + std::to_string(one) + ", " + std::to_string(three) +
              " tokens a round of 1 and of 3 drafts)");
    for (int i = 0; i < RoundChooser::kUnreadRounds; ++i) {
      c.commit(RoundChoice{}, 0);
      c.result(RoundChoice{}, true, 0, text, 0, true);
    }
    const double unread_one = rated(1), unread_three = rated(3);
    check(unread_one > 1.65 && unread_one < 1.9 && unread_three == three,
          "  " + std::to_string(RoundChooser::kUnreadRounds) +
              " rounds of plain decoding: the narrowest round rated by the drafter estimate (" +
              std::to_string(unread_one) + "), the wider ones as before");
    c.commit(RoundChoice{false, 1, 1, 0}, 0);
    c.result(RoundChoice{false, 1, 1, 0}, true, 1, text, 0, true);
    const double read_one = rated(1);
    check(read_one > 1.3 && read_one < 1.5, "  a drafter round read: by the moving average again (" +
                                                std::to_string(read_one) + ")");
  }
  // A session whose first draft is accepted and whose second is rejected, round after round: the second draft's
  // moving average falls, and the scheduler, rating by it, may hold the session to rounds of one draft, where the
  // second draft is never put to the test again.  After kUnreadRounds such rounds the narrowest round that holds
  // the second draft (3 drafts here) is rated by the drafter estimate from that draft on; the wider round and the
  // round of one draft as before; the round of 3 taken, by the moving average again.
  {
    RoundChooser c;
    c.configure(&kWidths, &kDrafters, &kCost, nullptr);
    c.begin(true);
    const std::vector<int32_t> text = range(1, 10);
    const RoundChoice three{false, 2, 3, 0}, one{false, 1, 1, 0};
    for (int i = 0; i < 20; ++i) {
      c.commit(three, 0);
      c.result(three, true, 1, text, 0, true);
    }
    std::vector<RoundCandidate> cands;
    auto rated = [&](int width) {
      c.candidates(text, 0, &cands);
      for (const auto& k : cands)
        if (k.choice.drafter == 0 && k.choice.width == width && !k.choice.adaptive) return k.expected_tokens;
      return 0.0;
    };
    const double one0 = rated(1), three0 = rated(3), seven0 = rated(7);
    check(one0 > 1.8 && three0 > one0 && three0 < one0 + 0.3,
          "a second draft rejected round after round: a round of 3 rated little over a round of 1 (" +
              std::to_string(three0) + ", " + std::to_string(one0) + ")");
    for (int i = 0; i < RoundChooser::kUnreadRounds; ++i) {
      c.commit(one, 0);
      c.result(one, true, 1, text, 0, true);
    }
    const double one1 = rated(1), three1 = rated(3), seven1 = rated(7);
    check(three1 > three0 + 0.2 && seven1 < seven0 + 0.05 && one1 < one0 + 0.05,
          "  " + std::to_string(RoundChooser::kUnreadRounds) +
              " rounds of one draft: the round of 3 rated by the drafter estimate from its second draft on (" +
              std::to_string(three1) + "), the rounds of 1 and of 7 as before (" + std::to_string(one1) + ", " +
              std::to_string(seven1) + ")");
    c.commit(three, 0);
    c.result(three, true, 1, text, 0, true);
    const double three2 = rated(3);
    check(three2 < three0 + 0.05, "  the round of 3 taken and read: by the moving average again (" +
                                      std::to_string(three2) + ")");
  }
  // Rounds read after the reply ended teach nothing.
  {
    RoundChooser c;
    c.configure(&kWidths, &kDrafters, &kCost, nullptr);
    c.begin(true);
    const std::vector<int32_t> text = range(1, 10);
    const RoundChoice first = c.next(text, 0);
    for (int i = 0; i < 40; ++i) c.result(first, true, 0, text, 0, false);
    check(c.next(text, 0).width == first.width, "results after the reply ended do not change the choice");
  }
  // A pinned width.
  {
    const std::vector<int> one = {3}, drafter = {0};
    const std::vector<double> cost = {6.3};
    RoundChooser c;
    c.configure(&one, &drafter, &cost, &kLookupWidths);
    c.begin(false);
    const std::vector<int32_t> text = range(1, 10);
    bool same = true;
    for (int i = 0; i < 8; ++i) {
      const RoundChoice r = c.next(text, 0);
      same = same && !r.lookup && r.width == 3 && r.index == 0;
      c.result(r, true, 0, text, 0, true);
    }
    check(same, "a pinned width is the only choice");
  }
  // Two drafters, the second's rounds dearer: each drafts once first; then the one whose drafts are
  // accepted; when the other's become the better ones it takes over, the first, cheaper, drafting now and then (its
  // estimate optimistic while it is seen little); when neither's drafts are accepted, plain decoding, each drafter
  // retrying at its measured price.
  {
    const std::vector<int> widths = {0, 1, 3, 7, 3, 7}, drafters = {-1, 0, 0, 0, 1, 1};
    const std::vector<double> cost = {5.0, 5.6, 6.3, 8.4, 7.0, 9.0};
    RoundChooser c;
    c.configure(&widths, &drafters, &cost, nullptr);
    c.begin(true);
    const std::vector<int32_t> text = range(1, 10);
    int by[2] = {0, 0}, plain = 0;
    auto run = [&](int good, int rounds) {
      by[0] = by[1] = plain = 0;
      for (int i = 0; i < rounds; ++i) {
        const RoundChoice r = c.next(text, 0);
        check(widths[r.index] == r.width && drafters[r.index] == r.drafter, "a choice names its round");
        if (r.drafter >= 0) ++by[r.drafter];
        else ++plain;
        c.result(r, true, r.drafter == good ? r.width : 0, text, 0, true);
      }
    };
    run(0, 320);  // the first drafter's drafts accepted, the second's rejected
    check(by[0] == 319 && by[1] == 1,
          "each drafter drafts once first, then the better one (" + std::to_string(by[0]) + ", " +
              std::to_string(by[1]) + ")");
    run(1, 200);  // then the other way round
    const int switched = by[1];
    run(1, 100);
    check(switched >= 150 && by[1] >= 90,
          "the other drafter takes over when its drafts become the better ones (" + std::to_string(switched) +
              " of the next 200 rounds, " + std::to_string(by[1]) + " of the 100 after)");
    run(-1, 200);  // neither drafter's drafts accepted
    run(-1, 64);
    const double premium = by[0] * (cost[1] - cost[0]) + by[1] * (cost[4] - cost[0]);
    check(by[0] > 0 && by[1] > 0 && std::abs(by[0] - by[1]) <= 1 &&
              premium <= SpecController::kRetryShare * plain * cost[0] + (cost[4] - cost[0]),
          "neither drafter pays: both retry in turn within the cost budget");
    // Pinned to 3 drafts: a round of each drafter's, no plain decoding; the better drafter drafts.
    const std::vector<int> three = {3, 3}, two = {0, 1};
    const std::vector<double> cost3 = {6.3, 7.0};
    RoundChooser p;
    p.configure(&three, &two, &cost3, nullptr);
    p.begin(false);
    int second = 0, none = 0;
    for (int i = 0; i < 64; ++i) {
      const RoundChoice r = p.next(text, 0);
      second += r.drafter == 1;
      none += r.width != 3;
      p.result(r, true, r.drafter == 1 ? 3 : 0, text, 0, true);
    }
    check(none == 0 && second >= 54, "pinned width, two drafters: every round 3 drafts, mostly the better drafter's (" +
                                          std::to_string(second) + " of 64)");
  }

  // A drafter's trees (FLYX_DRAFT_TREE): its chains of 3 and 7, its trees of 9 and 11 whose first 7 drafts are
  // its chain of 7.  Every round the drafter's drafts are accepted 3 deep.  Where a tree's branches add 3 more tokens,
  // the trees' trial rounds (one each in kTreeProbe) find it and the tree that gives the most tokens a millisecond
  // drafts; where they add nothing, the chain that does (the chain of 3), the trees tried once in kTreeProbe rounds.
  // A choice names the drafter and the width it verifies.
  {
    const std::vector<int> widths = {0, 3, 7, 9, 11}, drafters = {-1, 0, 0, 0, 0}, trunks = {0, 0, 0, 7, 7};
    const std::vector<double> cost = {5.0, 6.3, 8.4, 9.2, 10.0};
    RoundChooser c;
    c.configure(&widths, &drafters, &cost, nullptr, &trunks);
    c.begin(true);
    const std::vector<int32_t> text = range(1, 10);
    int by[5] = {}, named = 0;
    auto run = [&](int branches, int rounds) {
      for (int& b : by) b = 0;
      for (int i = 0; i < rounds; ++i) {
        const RoundChoice r = c.next(text, 0);
        named += widths[r.index] == r.width && drafters[r.index] == r.drafter;
        ++by[r.index];
        const bool tree = trunks[r.index] > 0;
        c.result(r, true, std::min(3, r.width) + (tree ? branches : 0), text, 0, true, tree ? 3 : 0);
      }
    };
    auto counts = [&] {
      return std::to_string(by[0]) + " " + std::to_string(by[1]) + " " + std::to_string(by[2]) + " " +
             std::to_string(by[3]) + " " + std::to_string(by[4]);
    };
    run(3, 300);  // 4 + 3 tokens in 9.2 ms: the tree of 9 (the chain of 3: 4 in 6.3)
    run(3, 200);
    check(named == 500, "a tree round names its drafter and width");
    check(by[3] >= 180, "branches that add tokens: the tree giving the most tokens a ms (rounds by kind: " + counts() +
                            ")");
    run(0, 200);  // the branches add nothing: the chain of 3
    run(0, 128);
    check(by[1] >= 122 && by[3] + by[4] <= 6,
          "branches that add nothing: the chain, each tree once in 64 rounds (rounds by kind: " + counts() + ")");
  }

  // A tree with a trunk priced by where its trunk stops: its trunk (the chain's first 7) accepts nothing or one draft,
  // in turn, and where it stops the branches add a token (EAGLE-4's chat rounds on Qwen3.8-27B).  The tree of 15 gives
  // 2.5 tokens a round in 8.0 ms against the chain of 1's 1.5 in 5.6 and plain decoding's 1 in 5.0: the tree drafts.
  {
    const std::vector<int> widths = {0, 1, 3, 7, 15}, drafters = {-1, 0, 0, 0, 0}, trunks = {0, 0, 0, 0, 7};
    const std::vector<double> cost = {5.0, 5.6, 6.3, 8.4, 8.0};
    RoundChooser c;
    c.configure(&widths, &drafters, &cost, nullptr, &trunks);
    c.begin(true);
    const std::vector<int32_t> text = range(1, 10);
    int by[5] = {};
    for (int i = 0; i < 600; ++i) {
      const RoundChoice r = c.next(text, 0);
      if (i >= 300) ++by[r.index];
      const int deep = std::min(i % 2, r.width), tree = trunks[r.index] > 0;
      c.result(r, true, deep + tree, text, 0, true, tree ? deep : 0);
    }
    check(by[4] >= 270, "a trunk that stops at once but branches that add a token: the tree (rounds by kind: " +
                            std::to_string(by[0]) + " " + std::to_string(by[1]) + " " + std::to_string(by[2]) + " " +
                            std::to_string(by[3]) + " " + std::to_string(by[4]) + ")");
  }

  // A reply's estimate of what a tree's branches add starts from the engine's sessions' (SharedTokens), not from
  // kBonusPrior: after a session whose tree of 15's branches added 3 tokens a round, the next session drafts the tree
  // from its first rounds (7 + 3 tokens in 10 ms against the chain of 7's 8 in 8.4), where a session of an engine with
  // no rounds yet prices the branches at kBonusPrior and drafts the chain until its tree's probe.
  {
    const std::vector<int> widths = {0, 7, 15}, drafters = {-1, 0, 0}, trunks = {0, 0, 7};
    const std::vector<double> cost = {5.0, 8.4, 10.0};
    const std::vector<int32_t> text = range(1, 10);
    auto session = [&](SharedTokens* engine, int rounds) {
      RoundChooser c;
      c.configure(&widths, &drafters, &cost, nullptr, &trunks, nullptr, nullptr, engine);
      c.begin(true);
      int trees = 0;
      for (int i = 0; i < rounds; ++i) {
        const RoundChoice r = c.next(text, 0);
        const bool tree = trunks[r.index] > 0;
        trees += tree;
        c.result(r, true, r.width >= 7 ? 7 + (tree ? 3 : 0) : 0, text, 0, true, tree ? 7 : 0);
      }
      return trees;
    };
    SharedTokens engine, fresh;  // an engine's, sized to its rounds (Engine::load)
    engine.resize(widths.size());
    fresh.resize(widths.size());
    session(&engine, 300);
    const int after = session(&engine, 32), first = session(&fresh, 32);
    check(after >= 28 && first <= 4,
          "a session's tree starts from the engine's sessions' branches (trees in its first 32 rounds: " +
              std::to_string(after) + " after a session, " + std::to_string(first) + " in a new engine)");
  }

  // A session's acceptance by position starts from the engine's sessions' too, where they accepted more than the guess
  // a new engine starts from: after a session whose drafts were all accepted the next one drafts the chain of 12 from
  // its first round; after one whose drafts were never accepted it still drafts first.
  {
    const std::vector<int> widths = {0, 4, 12}, drafters = {-1, 0, 0};
    const std::vector<double> cost = {5.0, 7.0, 11.0};
    auto first = [&](SharedTokens* engine) {
      SpecController c;
      c.reset(&widths, &drafters, &cost, nullptr, engine);
      return c.preview();
    };
    auto after = [&](bool accepted) {
      SharedTokens engine;
      engine.resize(widths.size());
      SpecController c;
      c.reset(&widths, &drafters, &cost, nullptr, &engine);
      for (int i = 0; i < 100; ++i) c.observe(2, accepted ? 12 : 0);
      return first(&engine);
    };
    SharedTokens fresh;
    fresh.resize(widths.size());
    const int guessed = first(&fresh), all = after(true), none = after(false);
    check(guessed == 1 && all == 2 && none == guessed,
          "a session's first round goes by the engine's sessions' acceptance (round " + std::to_string(guessed) +
              " in a new engine, " + std::to_string(all) + " after drafts all accepted, " + std::to_string(none) +
              " after none)");
  }

  // Of rounds that give equal tokens a millisecond the controller keeps the first in the rounds' order: plain decoding
  // before a drafter's round; one bit faster, the drafter's round is taken.
  {
    const std::vector<int> widths = {0, 1}, drafters = {-1, 0};
    std::vector<double> cost = {1.0, 1.0};
    SpecController c;
    c.reset(&widths, &drafters, &cost);
    c.commit(1);
    c.release(1);
    cost[1] = c.round_tokens(1);
    const int tied = c.preview();
    cost[1] = std::nextafter(cost[1], 0.0);
    const int faster = c.preview();
    check(c.retry_credit_ms() == 0 && tied == 0 && faster == 1,
          "plain decoding and a drafter's round at equal tokens a ms: plain decoding (round " + std::to_string(tied) +
              "; one bit faster, round " + std::to_string(faster) + ")");
  }
  // Two drafters whose estimates give equal tokens a millisecond: the lower drafter, though the moving averages rate
  // the other higher.
  {
    const std::vector<int> widths = {0, 1, 1}, drafters = {-1, 0, 1};
    std::vector<double> cost = {10.0, 1.0, 1.0};
    SpecController c;
    c.reset(&widths, &drafters, &cost);
    c.commit(1);
    c.commit(2);
    c.release(1);
    c.release(2);
    for (int i = 0; i < 20; ++i) c.observe(2, 1);
    check(c.round_tokens(2) > c.round_tokens(1) && c.round_tokens(1, true) == 2.0 && c.round_tokens(2, true) == 2.0,
          "two drafters' estimates capped at their rounds' tokens, the second's moving average higher");
    const int tied = c.preview();
    cost[2] = std::nextafter(1.0, 0.0);
    const int faster = c.preview();
    check(tied == 1 && faster == 2, "two drafters at equal tokens a ms: the lower one (round " + std::to_string(tied) +
                                        "; the other one bit faster, round " + std::to_string(faster) + ")");
  }
  // Lookup widths at equal tokens a millisecond: the narrower one.  A lookup round that gives as many as the
  // controller's round: the controller's.
  {
    SharedTokens seen;  // an engine whose lookup drafts showed the prior's hazard (no probe)
    seen.resize(2);
    seen.lookup_add(0, 0, 1.0, 16, 16 * 0.4);
    std::vector<int32_t> text = range(1000, 100);
    append(&text, range(5000, 10));
    append(&text, range(1000, 40));  // a copy of 40 tokens
    // The lookup widths offered, their expected tokens and the width preferred (-1: none of them).
    struct Offered {
      std::vector<int> widths;
      std::vector<double> tokens;
      int preferred = -1;
    };
    const auto offered = [&text](RoundChooser& c) {
      std::vector<RoundCandidate> cands;
      c.candidates(text, 0, &cands);
      Offered o;
      for (const RoundCandidate& r : cands)
        if (r.choice.lookup) {
          o.widths.push_back(r.choice.width);
          o.tokens.push_back(r.expected_tokens);
          if (r.preferred) o.preferred = r.choice.width;
        }
      return o;
    };
    {
      const std::vector<int> widths = {0, 3}, drafters = {-1, 0}, lookup_w = {3, 7};
      const std::vector<double> cost = {8.0, 10.0};
      std::vector<double> lookup_ms = {1.0, 1.0};
      RoundChooser c;
      c.configure(&widths, &drafters, &cost, &lookup_w, nullptr, &lookup_ms, nullptr, &seen);
      c.begin(true);
      const Offered first = offered(c);
      const bool two = first.widths == lookup_w && first.tokens[0] < first.tokens[1];
      check(two, "a copy of 40 tokens: lookup rounds of 3 and 7 drafts offered");
      if (two) {
        lookup_ms = first.tokens;  // each at exactly 1 token a ms, the controller's rounds below
        const Offered tied = offered(c);
        lookup_ms[1] = std::nextafter(first.tokens[1], 0.0);
        const Offered faster = offered(c);
        check(tied.tokens == first.tokens && tied.preferred == 3 && faster.preferred == 7,
              "two lookup widths at equal tokens a ms: the narrower (" + std::to_string(tied.preferred) +
                  " drafts; the wider one bit faster, " + std::to_string(faster.preferred) + ")");
      }
    }
    {
      const std::vector<int> widths = {0}, drafters = {-1}, lookup_w = {3};
      const std::vector<double> cost = {1.0};
      std::vector<double> lookup_ms = {0.5};
      RoundChooser c;
      c.configure(&widths, &drafters, &cost, &lookup_w, nullptr, &lookup_ms, nullptr, &seen);
      c.begin(true);
      const Offered first = offered(c);
      check(first.preferred == 3, "a lookup round cheaper than plain decoding's: taken");
      if (!first.tokens.empty()) {
        lookup_ms = first.tokens;  // 1 token a ms, as plain decoding
        const Offered tied = offered(c);
        lookup_ms[0] = std::nextafter(first.tokens[0], 0.0);
        const Offered faster = offered(c);
        check(tied.widths.empty() && faster.preferred == 3,
              "a lookup round at the controller's round's tokens a ms does not pay; one bit faster, it does");
      }
    }
  }

  // A calibrated tree's trunk is each round's own (tree_chain_rows, at most trunks[i]): its rounds teach the chain only
  // the drafts their trunk held, and the controller prices the tree by how far its trunk reaches.  The drafter's chain
  // of 7 is accepted whole every chain round; its tree of 15's trunk is 2 drafts every tree round, both accepted, and a
  // branch adds a token (4 tokens a round).
  {
    const std::vector<int> widths = {0, 7, 15}, drafters = {-1, 0, 0}, trunks = {0, 0, 7};
    const std::vector<double> cost = {5.0, 8.0, 10.0};
    SpecController dynamic, fixed;
    dynamic.reset(&widths, &drafters, &cost, &trunks);
    fixed.reset(&widths, &drafters, &cost, &trunks);
    for (int i = 0; i < 60; ++i) {
      dynamic.observe(1, 7);
      fixed.observe(1, 7);
      dynamic.observe(2, 3, 2, 2);  // the trunk's 2 drafts accepted, the round 3
      fixed.observe(2, 3, 2);       // ... read as a trunk of 7 (its third draft rejected)
    }
    check(dynamic.expected_tokens(0, 7) > 7.0 && fixed.expected_tokens(0, 7) < 6.0,
          "a tree's rounds teach the chain only the drafts its trunk held (the chain of 7 expected to give " +
              std::to_string(dynamic.expected_tokens(0, 7)) + " tokens; read as a trunk of 7: " +
              std::to_string(fixed.expected_tokens(0, 7)) + ")");
    const double tree = dynamic.round_tokens(2);
    check(tree > 3.6 && tree < 4.6,
          "the tree priced by how far its trunk reaches: about its 4 tokens a round (" + std::to_string(tree) + ")");
    // A static trunk (EAGLE-4's, every round trunks[i]): told or not, the same account.
    SpecController told, untold;
    told.reset(&widths, &drafters, &cost, &trunks);
    untold.reset(&widths, &drafters, &cost, &trunks);
    for (int i = 0; i < 40; ++i) {
      const int trunk_accepted = i % 8, accepted = std::min(trunk_accepted + i % 3, 15);
      told.observe(2, accepted, trunk_accepted, 7);
      untold.observe(2, accepted, trunk_accepted);
    }
    check(told.round_tokens(2) == untold.round_tokens(2) && told.expected_tokens(0, 7) == untold.expected_tokens(0, 7),
          "a static trunk: its rounds' account whether the trunk is told or not");
  }

  // Adaptive rounds that something else held up (the pages another program's memory moved) read ten times their price
  // and end the drafting: no later round reads the ratio again.  Forgotten, the drafter is priced as loaded and drafts.
  {
    const std::vector<int> widths = {0, 1, 3, 7}, drafters = {-1, 0, 0, 0}, lookup = {};
    const std::vector<double> load = {6.0, 7.0, 9.0, 13.0};
    const std::vector<std::vector<int>> checkpoints = {{1, 3, 7}};
    RoundChooser c;
    c.configure(&widths, &drafters, &load, &lookup, nullptr, nullptr, &checkpoints);
    c.begin(false, true, true);
    std::vector<int32_t> text = range(1, 100);
    const auto drafted = [&](int rounds, double slower) {
      int n = 0;
      for (int k = 0; k < rounds; ++k) {
        const RoundChoice r = c.next(text, 0);
        const bool drafts = r.drafter >= 0;
        const int accepted = drafts ? 2 : 0;
        for (int t = 0; t <= accepted; ++t) text.push_back(7);
        c.result(r, true, accepted, text, 0, true, 0, r.adaptive ? 3 : -1, nullptr, nullptr,
                 slower * (r.adaptive ? 9.0 : load[r.index]), !r.adaptive);
        n += drafts;
      }
      return n;
    };
    const int before = drafted(64, 1.0);
    (void)drafted(64, 10.0);
    const int held_up = drafted(64, 1.0);
    c.forget_ratios();
    c.layout_changed();
    const int after = drafted(64, 1.0);
    check(before > 48 && held_up < 16 && after > 48,
          "rounds held up end the drafting until their ratio is forgotten (" + std::to_string(before) + ", " +
              std::to_string(held_up) + ", " + std::to_string(after) + " of 64 rounds drafted)");
  }

  // A tree slower at a long context than the load priced it: the drafter's chain of 7 and its tree of 15 priced at 30
  // and 33 ms at load (64 tokens); from 12000 tokens on the chain's rounds take 40 ms and give 4 tokens, the tree's
  // take 62 ms and give 5.  The engine's costs (RoundCosts, the tree priced from its chain: narrower) learn each timed
  // round as generation does (RoundChoice::measures_fixed_cost); every 24 rounds a publish changes the layout
  // (RoundCosts::layout_changed), and the round after it and each plan's first launch after it go untimed (the
  // clock's read, the graph's capture).  The tree gives way to the chain within its first readings, and runs only its
  // probes (one in SpecController::kTreeProbe drafter rounds) after, whatever the publishes.
  {
    const std::vector<int> widths = {0, 7, 15}, drafters = {-1, 0, 0}, trunks = {0, 0, 7}, narrower = {-1, -1, 1};
    const std::vector<double> load = {20.0, 30.0, 33.0}, took = {25.0, 40.0, 62.0};
    RoundCosts engine;
    engine.reset(load, 64, &narrower);
    RoundChooser c;
    c.configure(&widths, &drafters, &load, nullptr, &trunks, nullptr, nullptr, nullptr, &engine);
    c.begin(false);
    std::vector<int32_t> text = range(1, 12000);
    std::vector<bool> captured(widths.size(), true);
    bool after_change = false;
    int trees = 0, trees_late = 0;
    double tokens = 0, spent = 0;
    constexpr int kRounds = 256, kChangeEvery = 24, kFirstReadings = 16;
    for (int k = 0; k < kRounds; ++k) {
      if (k > 0 && k % kChangeEvery == 0) {
        engine.layout_changed();
        captured.assign(widths.size(), false);
        after_change = true;
      }
      const RoundChoice r = c.next(text, 0);
      const bool tree = trunks[r.index] > 0;
      const int accepted = r.drafter < 0 ? 0 : tree ? 4 : 3;  // a tree: its trunk's 3 and a branch's token
      const int ran_at = int(text.size());
      for (int t = 0; t <= accepted; ++t) text.push_back(7);
      const bool timed = !after_change && captured[r.index];
      after_change = false;
      captured[r.index] = true;
      if (timed) engine.observe(r.index, ran_at, took[r.index]);
      c.result(r, true, accepted, text, 0, true, tree ? 3 : 0, -1, nullptr, nullptr, timed ? took[r.index] : 0.0, timed,
               tree ? trunks[r.index] : -1);
      trees += tree;
      trees_late += tree && k >= kFirstReadings;
      tokens += accepted + 1;
      spent += took[r.index];
    }
    check(trees_late <= kRounds / SpecController::kTreeProbe + 2 && trees >= 2,
          "a tree read at 62 ms at 12K against its chain's 40 (33 and 30 at load): after its first readings only its "
          "probes, across " +
              std::to_string(kRounds / kChangeEvery) + " layout changes (" + std::to_string(trees_late) +
              " tree rounds of " + std::to_string(kRounds - kFirstReadings) + ", " + std::to_string(trees) +
              " in all)");
    check(tokens / spent >= 0.99 * (4.0 / 40.0),
          "  the throughput the chain's (" + std::to_string(tokens / spent) + " tokens a ms against 0.1)");
  }

  // Auto against the best fixed choice on the decode simulation (decode_sim), over three prompt sets of each workload:
  // the oracle the chains alone (auto without trees) or one fixed round (a tree of 15, 11 or 9, a chain of 15 or 7),
  // whichever decodes fastest.  Wave 88 (RTX 5090, Muse-Glimmer-1.5-30B NVFP4 + DFlash2) found auto 3 to 8% behind a
  // fixed tree of 15 on conv, prose, code_short and chat_short, a chain of 15 best on struct.  Here auto as it was
  // (main before the engine's account of each tree, its probes over the sessions' rounds and the tree's price from
  // its trunk's chain) gave conv 0.969 of the oracle, prose 0.958, code_short 0.961, chat_short 0.972: a tree of 15
  // priced below the trees of 9 and 11 at every reply's start (its reach taken as a whole trunk, its branches the
  // engine's few tenths of a token, so the trees differed by what they add past their trunks: least for the longest),
  // and no probe in replies of a few dozen rounds, nor of a tree while another tree was chosen.  struct gave 0.937, the
  // slow trees at 12K 0.954.  forms (a chain of 15 accepted almost whole) gave 0.549: the controller chose the chain of
  // 15 and an adaptive round of 7 ran in its place every round, the run that followed one widening to nothing wider.
  {
    using decode_sim::Workload;
    struct Case {
      const char* name;
      Workload w;
    };
    const Case cases[] = {
        {"conv", {1.2, 1.6, 0.15, 1.0, 24, 256, 1500}},
        {"prose", {0.6, 1.4, 0.15, 1.0, 16, 512, 600}},
        {"code_short", {2.6, 1.8, 0.12, 1.0, 32, 128, 400}},
        {"chat_short", {1.3, 1.6, 0.15, 1.0, 32, 128, 300}},
        // a chain of 15 best, a tree of 15 0.97 of it (Wave 88: 940 tok/s against 970)
        {"struct", {3.0, 1.5, 0.10, 2.0, 16, 256, 800}},
        // conv at 12K tokens, a tree round 15 ms dearer than its rows (about twice a chain's), the load pricing it at
        // 0.55 of that (#557's slow trees: 62 ms against the chain's 40 at 12K, 33 and 30 at load)
        {"slow trees at 12K", {1.2, 1.6, 0.15, 1.0, 16, 256, 12000, 15.0, 0.55}},
        {"forms", {5.0, 1.0, 0.05, 0.0, 16, 256, 800}},
    };
    const char* names[] = {"auto", "the chains", "a tree of 15", "a chain of 15", "a tree of 11", "a tree of 9",
                           "a chain of 7"};
    for (const Case& k : cases) {
      decode_sim::Result r[decode_sim::kPolicies];
      for (uint64_t seed = 1; seed <= 3; ++seed)
        for (int p = 0; p < decode_sim::kPolicies; ++p) r[p].add(decode_sim::run(k.w, decode_sim::Policy(p), seed));
      int best = decode_sim::kChains;
      for (int p = decode_sim::kChains; p < decode_sim::kPolicies; ++p)
        if (r[p].rate() > r[best].rate()) best = p;
      const decode_sim::Result& a = r[decode_sim::kAuto];
      const double of_oracle = a.rate() / r[best].rate(), of_chains = a.rate() / r[decode_sim::kChains].rate();
      const std::string what = std::string(k.name) + ": auto " + std::to_string(of_oracle) + " of the oracle (" +
                               names[best] + "), " + std::to_string(of_chains) + " of the chains alone, " +
                               std::to_string(a.trees) + " tree rounds and " + std::to_string(a.wide) +
                               " chains of 15 of " + std::to_string(a.rounds);
      const std::string name = k.name;
      if (name == "struct") {
        check(of_oracle >= 0.94 && of_chains >= 0.99, "where a chain beats the trees, they cost auto under 1%: " + what);
      } else if (name == "slow trees at 12K") {
        check(of_oracle >= 0.96 && a.trees <= 3 * a.rounds / SpecController::kTreeProbe,
              "trees twice a chain's cost: their probes stretched by it, under 1/kTreeProbe of the rounds each: " +
                  what);
      } else if (name == "forms") {
        check(of_oracle >= 0.8 && a.wide >= a.rounds / 2,
              "a chain of 15 the controller prefers runs, past the adaptive round's reach: " + what);
      } else {
        check(of_oracle >= 0.975, "where a tree of 15 is best, auto within 2.5% of it: " + what);
      }
    }
  }

  // Lookup: the last tokens occurred before, so a round verifies what
  // followed them there, and such a round runs alone.
  std::vector<int32_t> text = passage;
  append(&text, filler);
  append(&text, passage, 0, 8);  // the passage starts again
  {
    RoundChooser c;
    c.configure(&kWidths, &kDrafters, &kCost, &kLookupWidths);
    c.begin(true);
    RoundChoice r = c.next(text, 0);
    std::vector<int32_t> want(passage.begin() + 8, passage.end());  // the rest of the passage, then what followed it
    append(&want, filler, 0, 3);
    check(r.lookup && r.width == 15 && r.index == 0 && c.drafts() == want, "text seen before: its continuation is the draft");
    check(near(behind(c, r).lookup_chance, 1.0),
          "a reply's first round looked up: another is taken to be due after it");

    // All 15 accepted (and the token after them): the copy goes on.
    std::vector<int32_t> more = text;
    append(&more, want);
    more.push_back(filler[3]);
    c.result(r, true, 15, more, 0, true);
    r = c.next(more, 0);
    check(r.lookup && !c.drafts().empty() && c.drafts()[0] == filler[4], "a lookup round that was accepted is followed by another");

    // One draft accepted: the copy broke there.  The text repeats again at once: a lookup round again, where one
    // still pays (16 rows here cost a fraction of the drafter's round).
    std::vector<int32_t> after = more;
    after.push_back(c.drafts()[0]);
    after.push_back(900);
    c.result(r, true, 1, after, 0, true);
    append(&after, passage, 0, 8);
    check(c.next(after, 0).lookup, "a lookup round that kept one draft: the next repeat is looked up again");
  }
  // The text starts to repeat while another round is in flight: the round behind
  // it would take the place of the lookup round that starts where it ends.
  {
    RoundChooser c;
    c.configure(&kWidths, &kDrafters, &kCost, &kLookupWidths);
    c.begin(true);
    std::vector<int32_t> t = passage;
    append(&t, filler);
    const RoundChoice r1 = c.next(t, 0), r2 = c.next(t, 1);
    check(!r1.lookup && !r2.lookup && behind(c, r1).lookup_chance == 1.0,
          "new text: the drafter's rounds; a fresh engine's reply is taken to start by copying");
    append(&t, passage, 0, 8);
    c.result(r1, true, r1.width, t, 1, true);
    const plan::LaunchState at = behind(c, r2);
    check(at.lookup_chance == 1.0 && lookup_faster(at),
          "the text repeats with a round in flight: a lookup round is due once it is read, and faster");
    append(&t, passage, 8, 2);
    c.result(r2, true, 1, t, 0, true);
    const RoundChoice r3 = c.next(t, 0);
    check(r3.lookup && c.drafts()[0] == passage[10], "then a lookup round from where that round ended");
  }
  // A reply that may not use lookup; the same sequence after a cut.
  {
    RoundChooser c;
    c.configure(&kWidths, &kDrafters, &kCost, &kLookupWidths);
    c.begin(false);
    const RoundChoice drafted = c.next(text, 0);
    check(!drafted.lookup && behind(c, drafted).lookup_chance == 0.0,
          "lookup off for a reply: the drafter's rounds only");
    c.begin(true);
    check(c.next(text, 0).lookup, "lookup on again for the next reply");
    std::vector<int32_t> again(text.begin(), text.begin() + 30);  // cut back to before the repeat
    c.cut(again.size());
    check(!c.next(again, 0).lookup, "cut back to before the repeat: nothing to look up");
    append(&again, passage, 0, 8);
    const RoundChoice r = c.next(again, 0);
    check(r.lookup && c.drafts()[0] == passage[8], "the repeat written again after a cut is found again");
  }
  // No lookup rounds in the engine at all.
  {
    RoundChooser c;
    c.configure(&kWidths, &kDrafters, &kCost, nullptr);
    c.begin(true);
    check(!c.next(text, 0).lookup, "an engine without lookup rounds never looks up");
  }
  // A lookup round only where it pays against the drafter's round, each draft rated by the copy's length at it, once
  // a lookup draft has been put to the test (`seen`: an engine whose drafts showed the prior's hazard).  Dearer than
  // any copy repays: never taken, nor does a round behind lose anything against it.  Dearer than the drafter's round (a
  // 16-row round of an MoE whose rows read experts of their own): a repeat of 8 tokens, most such a chance match, goes
  // to the drafter; a copy of 40 tokens takes the lookup round.  Before any draft was put to the test,
  // the reply's first proposal is its probe, whatever it costs, at the widest narrow width.
  {
    const std::vector<int> widths = {0, 3}, drafters = {-1, 0};
    const std::vector<double> cost = {8.0, 10.0};
    const std::vector<int> lookup_w = {15};
    const std::vector<double> dear = {500.0}, lookup_ms = {20.0};
    SharedTokens seen;
    seen.resize(widths.size());
    seen.lookup_add(0, 0, 1.0, 16, 16 * 0.4);  // the prior's: 16 drafts at short copies, 0.4 of them missed
    RoundChooser never;
    never.configure(&widths, &drafters, &cost, &lookup_w, nullptr, &dear, nullptr, &seen);
    never.begin(true);
    std::vector<int32_t> t = text;
    const RoundChoice n1 = never.next(t, 0);
    const plan::LaunchState start = behind(never, n1);
    check(!n1.lookup && start.lookup_chance == 1.0 && !lookup_faster(start),
          "a lookup round dearer than any copy repays: never taken, a round behind loses nothing against it");
    const RoundChoice n2 = never.next(t, 1);
    append(&t, passage, 8, size_t(n1.width + 1));  // the copy goes on
    never.result(n1, true, n1.width, t, 1, true);
    check(behind(never, n2).lookup_chance == 0.0, "  nor is one taken to be due where the text repeats");

    RoundChooser fresh;
    fresh.configure(&widths, &drafters, &cost, &lookup_w, nullptr, &dear);
    fresh.begin(true);
    std::vector<int32_t> f = text;
    const RoundChoice probe = fresh.next(f, 0);
    check(probe.lookup && probe.width == 15, "nothing put to the test yet: the reply's first proposal is its probe");
    f.push_back(7000);  // its first draft rejected
    fresh.result(probe, true, 0, f, 0, true);
    append(&f, passage, 0, 8);
    const RoundChoice after = fresh.next(f, 0);
    check(!after.lookup && behind(fresh, after).lookup_chance == 0.0,
          "  after it, a lookup round dearer than any copy repays: none");

    const std::vector<int32_t> source = range(1000, 100);
    for (const int copy : {8, 40}) {
      RoundChooser c;
      c.configure(&widths, &drafters, &cost, &lookup_w, nullptr, &lookup_ms, nullptr, &seen);
      c.begin(true);
      std::vector<int32_t> u = source;
      append(&u, range(5000, 10));
      append(&u, source, 0, size_t(copy));
      const RoundChoice r = c.next(u, 0);
      check(copy == 8 ? !r.lookup : r.lookup && r.width == 15,
            "a lookup round dearer than the drafter's, at a copy of " + std::to_string(copy) + " tokens: " +
                (copy == 8 ? "the drafter's round" : "the lookup round"));
      // The one reply of this engine that read a round (`never`) found none due at its first read: 0.9 of 1.9.
      const plan::LaunchState at = behind(c, r);
      const double start_share = 0.9 / 1.9, on = copy == 8 ? 0.0 : c.reaches({true, 0, 16, -1}, 17, copy);
      check(near(at.lookup_chance, on + (1.0 - on) * start_share) && lookup_faster(at),
            "  another due at its read: " + std::to_string(at.lookup_chance));
    }
  }
  // Every round read teaches the hazard, a lookup round or not: the proposal where it started held against the tokens
  // it gave.  A reply that writes the first 8 tokens of each of its source's phrases of 16, by the drafter's rounds,
  // then the rest of the phrase: its repeats go on, and once its rounds have shown it, a lookup round dearer than the
  // drafter's takes them.  One that goes on with text of its own: its repeats are chance matches, and it never does.
  // The hazard is the engine's: a reply after one whose repeats went on takes its first lookup round sooner than one
  // from the prior.
  {
    const std::vector<int> widths = {0, 3}, drafters = {-1, 0};
    const std::vector<double> cost = {8.0, 10.0};
    const std::vector<int> lookup_w = {15};
    const std::vector<double> lookup_ms = {20.0};
    constexpr int kPhrases = 24;
    const std::vector<int32_t> source = range(1000, 16 * kPhrases);
    // The lookup rounds the reply took; *first_at: the reply's tokens before the first (-1: none).
    auto reply = [&](RoundChooser& c, bool goes_on, int* first_at) {
      c.begin(true);
      std::vector<int32_t> u = source;
      int looked = 0;
      *first_at = -1;
      int32_t own = 20000;
      for (int p = 0; p < kPhrases; ++p) {
        std::vector<int32_t> written(source.begin() + 16 * p, source.begin() + 16 * p + 8);
        for (int k = 0; k < 8; ++k) written.push_back(goes_on ? source[size_t(16 * p + 8 + k)] : own++);
        for (int k = 0; k < 4; ++k) written.push_back(own++);
        for (size_t at = 0; at < written.size();) {
          const RoundChoice r = c.next(u, 0);
          int accepted = 0;
          if (r.lookup) {
            ++looked;
            if (*first_at < 0) *first_at = 20 * p + static_cast<int>(at);
            while (accepted < r.width && at + size_t(accepted) + 1 < written.size() &&
                   c.drafts()[size_t(accepted)] == written[at + size_t(accepted)])
              ++accepted;
          } else {
            accepted = std::min(r.width, static_cast<int>(written.size() - at) - 1);
          }
          append(&u, written, at, size_t(accepted + 1));
          at += size_t(accepted + 1);
          c.result(r, true, accepted, u, 0, true);
        }
      }
      return looked;
    };
    // Engines whose drafts showed the prior's hazard (no probe).
    SharedTokens copies_seen, chance_seen;
    for (SharedTokens* e : {&copies_seen, &chance_seen}) {
      e->resize(widths.size());
      e->lookup_add(0, 0, 1.0, 16, 16 * 0.4);
    }
    int copies_at = -1, chance_at = -1, after_at = -1, fresh_at = -1;
    RoundChooser copies, chance, after, fresh;
    copies.configure(&widths, &drafters, &cost, &lookup_w, nullptr, &lookup_ms, nullptr, &copies_seen);
    chance.configure(&widths, &drafters, &cost, &lookup_w, nullptr, &lookup_ms, nullptr, &chance_seen);
    after.configure(&widths, &drafters, &cost, &lookup_w, nullptr, &lookup_ms, nullptr, &copies_seen);
    fresh.configure(&widths, &drafters, &cost, &lookup_w, nullptr, &lookup_ms);
    const int copies_looked = reply(copies, true, &copies_at), chance_looked = reply(chance, false, &chance_at);
    // The first repeat is seen 8 tokens in, a copy of 8 tokens: the prior takes no lookup round there.
    check(copies_looked > kPhrases / 2 && copies_at > 8,
          "repeats that go on: lookup rounds once the drafter's rounds have shown it (" +
              std::to_string(copies_looked) + ", the first " + std::to_string(copies_at) + " tokens in)");
    check(chance_looked == 0, "chance repeats: none (" + std::to_string(chance_looked) + ")");
    reply(after, true, &after_at);
    check(after_at >= 0 && after_at < copies_at,
          "the engine's hazard: a reply after one whose repeats went on looks up sooner (" + std::to_string(after_at) +
              " tokens in against " + std::to_string(copies_at) + ")");
    const int fresh_looked = reply(fresh, false, &fresh_at);
    check(fresh_looked == 1 && fresh_at == 8,
          "chance repeats with nothing put to the test before: the probe at the first only (" +
              std::to_string(fresh_looked) + ", " + std::to_string(fresh_at) + " tokens in)");
  }
  // A reply that copies its source makes an edit of 3 tokens of its own.  Past it, back on the source (kLocalN tokens
  // agree again), the copy behind the proposal is short, but the reply's copies have not broken off (its hazard is
  // low): the next round is a lookup round, dearer than the drafter's as it is (a reply that has shown nothing yet
  // takes none at so short a copy: the copy of 8 tokens above).
  {
    const std::vector<int> widths = {0, 3}, drafters = {-1, 0};
    const std::vector<double> cost = {8.0, 10.0};
    const std::vector<int> lookup_w = {15};
    const std::vector<double> lookup_ms = {20.0};
    const std::vector<int32_t> source = range(1000, 400);
    constexpr size_t kEdit = 200;
    std::vector<int32_t> written(source.begin(), source.begin() + kEdit);
    append(&written, range(7000, 3));
    append(&written, source, kEdit + 3, 120);
    RoundChooser c;
    c.configure(&widths, &drafters, &cost, &lookup_w, nullptr, &lookup_ms);
    c.begin(true);
    std::vector<int32_t> u = source;
    append(&u, range(5000, 10));
    int looked_before = 0, drafted_after = 0;
    bool back = false;
    for (size_t at = 0; at + 20 < written.size() && !back;) {
      const RoundChoice r = c.next(u, 0);
      int accepted = 0;
      if (r.lookup) {
        while (accepted < r.width && at + size_t(accepted) + 1 < written.size() &&
               c.drafts()[size_t(accepted)] == written[at + size_t(accepted)])
          ++accepted;
        if (at <= kEdit) ++looked_before;  // at kEdit: the round that meets the edit
        else back = accepted > 0;
      } else {
        accepted = std::min(r.width, static_cast<int>(written.size() - at) - 1);
        if (at > kEdit) ++drafted_after;
      }
      append(&u, written, at, size_t(accepted + 1));
      at += size_t(accepted + 1);
      c.result(r, true, accepted, u, 0, true);
    }
    check(looked_before > 0 && back && drafted_after <= 2,
          "past an edit in a copy: back to lookup rounds once the source agrees again (" + std::to_string(looked_before) +
              " lookup rounds before it, " + std::to_string(drafted_after) + " drafter rounds after it)");
  }

  // Multi-width lookup ({3, 7, 15}): on a copy of 40 tokens a solo round picks 15 and offers {3, 7, 15} as candidates,
  // each rated by the chances at its drafts' copy lengths, the controller's rounds behind them as the scheduler's
  // other choices.  No rest after a lookup round that missed: where the text repeats again, so does lookup.  The
  // lookup rounds cost little beside the drafter's (weights on the GPU): they pay.  Where 15 drafts cost much more
  // than 7, the narrower round gives more tokens a millisecond and is picked.
  {
    const std::vector<int> multi_lookup = {3, 7, 15};
    const std::vector<double> lookup_ms = {6.0, 7.0, 9.0};
    const std::vector<int32_t> source = range(1000, 100);
    std::vector<int32_t> copy40 = source;
    append(&copy40, range(5000, 10));
    append(&copy40, source, 0, 40);
    RoundChooser c;
    c.configure(&kWidths, &kDrafters, &kCost, &multi_lookup, nullptr, &lookup_ms);
    c.begin(true);
    std::vector<RoundCandidate> cands;
    c.candidates(copy40, 0, &cands);
    check(cands.size() > 3 && cands[0].choice.lookup && cands[0].choice.width == 3 && cands[1].choice.width == 7 &&
              cands[2].choice.lookup && cands[2].choice.width == 15 && cands[2].preferred && !cands[0].preferred,
          "multi-width lookup offers {3, 7, 15} with 15 preferred on a long copy");
    // Each draft, at a copy of 40 to 54 tokens, kept with the prior's chance there (0.93).
    const double three = 1 + 0.93 + 0.93 * 0.93 + 0.93 * 0.93 * 0.93;
    const double fifteen = 1 + 0.93 * (1 - std::pow(0.93, 15)) / (1 - 0.93);
    check(cands.size() > 3 && std::abs(cands[0].expected_tokens - three) < 1e-9 &&
              std::abs(cands[2].expected_tokens - fifteen) < 1e-9,
          "  rated by the copy's length (" + std::to_string(cands.size() > 3 ? cands[0].expected_tokens : 0.0) +
              " and " + std::to_string(cands.size() > 3 ? cands[2].expected_tokens : 0.0) + " tokens)");
    bool others = cands.size() > 3;
    for (size_t k = 3; k < cands.size(); ++k)
      others = others && !cands[k].choice.lookup && !cands[k].choice.adaptive && !cands[k].preferred &&
               cands[k].batchable;
    check(others, "  behind them the controller's rounds: none preferred, none adaptive (" +
                      std::to_string(cands.size() - 3) + ")");
    // Repeated candidates() calls without commit() do not mutate state.
    std::vector<RoundCandidate> again;
    c.candidates(copy40, 0, &again);
    bool same = again.size() == cands.size();
    for (size_t k = 0; same && k < cands.size(); ++k)
      same = again[k].choice.index == cands[k].choice.index && again[k].choice.lookup == cands[k].choice.lookup &&
             again[k].expected_tokens == cands[k].expected_tokens && again[k].solo_ms == cands[k].solo_ms &&
             again[k].preferred == cands[k].preferred;
    check(same, "candidates() is side-effect-free before commit()");
    // Width 3 committed, its 3 drafts accepted: lookup rounds to choose from again.
    c.commit(cands[0].choice, 0);
    check(near(behind(c, cands[0].choice).lookup_chance, 1.0), "a lookup candidate committed: another is due after it");
    std::vector<int32_t> next_text = copy40;
    append(&next_text, source, 40, 4);
    c.result(cands[0].choice, true, 3, next_text, 0, true);
    c.candidates(next_text, 0, &cands);
    check(!cands.empty() && cands.front().choice.lookup, "3/3 accepted on lookup width 3 keeps lookup active");
    // Two of 3 accepted, the copy left there; 20 tokens later the text repeats another part of the source.
    c.commit(cands[0].choice, 0);
    append(&next_text, source, 44, 2);
    next_text.push_back(7000);
    c.result(cands[0].choice, true, 2, next_text, 0, true);
    append(&next_text, source, 50, 20);
    c.candidates(next_text, 0, &cands);
    check(!cands.empty() && cands.front().choice.lookup, "  2/3 accepted: no rest, the next repeat is looked up");

    // Solo next() still picks the widest lookup width (15) on a long copy, where it maximizes tokens/ms.
    RoundChooser cs;
    cs.configure(&kWidths, &kDrafters, &kCost, &multi_lookup, nullptr, &lookup_ms);
    cs.begin(true);
    const RoundChoice solo_lk = cs.next(copy40, 0);
    check(solo_lk.lookup && solo_lk.width == 15 && solo_lk.index == 2,
          "solo next() still picks widest lookup width (15) when {3, 7, 15} are configured");

    // A lookup round of 15 drafts much dearer than one of 7, which gives more tokens a millisecond: 7.
    const std::vector<double> steep_ms = {9.0, 12.0, 19.5};
    RoundChooser cost_aware;
    cost_aware.configure(&kWidths, &kDrafters, &kCost, &multi_lookup, nullptr, &steep_ms);
    cost_aware.begin(true);
    const RoundChoice p2 = cost_aware.next(copy40, 0);
    check(p2.lookup && p2.width == 7 && p2.index == 1,
          "cost-aware narrow lookup picks width 7 over dearer 15 when expected tokens/ms is higher (got " +
              std::to_string(p2.width) + ")");

    // The scheduler takes one of the controller's rounds where a lookup round was there to take (no rows for it
    // among several sessions' rounds): lookup rests for kLookupRest tokens, no lookup round due meanwhile.
    RoundChooser p;
    p.configure(&kWidths, &kDrafters, &kCost, &multi_lookup, nullptr, &lookup_ms);
    p.begin(true);
    p.candidates(text, 0, &cands);
    check(cands.front().choice.lookup && !cands.back().choice.lookup && !cands.back().preferred,
          "a lookup round and the controller's to choose from");
    p.commit(cands.back().choice, 0);
    check(behind(p, cands.back().choice).lookup_chance == 0.0, "the controller's round taken: no lookup round due");
    std::vector<int32_t> on = text;
    const size_t rests_until = on.size() + RoundChooser::kLookupRest;
    p.result(cands.back().choice, true, 0, on, 0, true);
    bool rested = true, none_due = true;
    for (int32_t t = 7000; on.size() < rests_until; ++t) {
      p.candidates(on, 0, &cands);
      rested = rested && !cands.front().choice.lookup && cands.front().preferred;
      p.commit(cands.front().choice, 0);
      // Until the round in flight may end past the rest.
      if (on.size() + 1 + kWidths.back() < rests_until)
        none_due = none_due && behind(p, cands.front().choice).lookup_chance == 0.0;
      p.result(cands.front().choice, true, 0, on, 0, true);
      on.push_back(t);
    }
    check(rested && none_due, "  lookup rests for the next 32 tokens, the controller's rounds preferred, none due");
    append(&on, passage, 0, 8);
    p.candidates(on, 0, &cands);
    check(cands.front().choice.lookup, "  after the rest, lookup rounds to choose from again");
    // Passed over again: twice the rest.  A lookup round taken, then one passed over: kLookupRest again.
    size_t at = on.size();
    p.commit(cands.back().choice, 0);
    p.result(cands.back().choice, true, 0, on, 0, true);
    for (int32_t t = 8000; on.size() < at + RoundChooser::kLookupRest; ++t) on.push_back(t);
    append(&on, passage, 0, 8);  // the text repeats past kLookupRest tokens, within twice as many
    p.candidates(on, 0, &cands);
    const bool long_rest = !cands.front().choice.lookup;
    p.commit(cands.front().choice, 0);
    p.result(cands.front().choice, true, 0, on, 0, true);
    for (int32_t t = 9000; on.size() < at + 2 * RoundChooser::kLookupRest; ++t) on.push_back(t);
    append(&on, passage, 0, 8);
    p.candidates(on, 0, &cands);
    check(long_rest && cands.front().choice.lookup, "  a lookup round passed over twice in a row: twice the rest");
    const RoundChoice taken = cands.front().choice;  // the lookup round of 3 drafts, accepted whole
    const std::vector<int32_t> copied = p.drafts();
    p.commit(taken, 0);
    append(&on, copied, 0, size_t(taken.width));
    p.result(taken, true, taken.width, on, 0, true);
    p.candidates(on, 0, &cands);
    const bool offered = cands.front().choice.lookup;
    at = on.size();
    p.commit(cands.back().choice, 0);
    p.result(cands.back().choice, true, 0, on, 0, true);
    for (int32_t t = 9500; on.size() < at + RoundChooser::kLookupRest; ++t) on.push_back(t);
    append(&on, passage, 0, 8);
    p.candidates(on, 0, &cands);
    check(taken.lookup && taken.width == 3 && offered && cands.front().choice.lookup,
          "  after a lookup round taken, one passed over rests kLookupRest tokens again");
  }
  // A session whose rounds go out among other sessions': the text starts to repeat with a round in flight.  Where
  // the others' rounds leave a lookup round its rows (4 for the narrowest, of 3 drafts), one is due at that round's
  // read, as alone; where they leave fewer, none is; alone again (batched(false)), one is.
  {
    const std::vector<int> multi_lookup = {3, 7, 15};
    for (const int room : {4, 3}) {
      RoundChooser c;
      c.configure(&kWidths, &kDrafters, &kCost, &multi_lookup);
      c.begin(true);
      c.batched(true);
      std::vector<int32_t> t = passage;
      append(&t, filler);
      std::vector<RoundCandidate> cands;
      c.candidates(t, 0, &cands);
      const RoundChoice r1 = cands.front().choice;
      c.commit(r1, 0, room);
      c.candidates(t, 1, &cands);
      const RoundChoice r2 = cands.front().choice;
      c.commit(r2, 1, room);
      append(&t, passage, 0, 8);
      c.result(r1, true, r1.width, t, 1, true);
      check(!r1.lookup && !r2.lookup && behind(c, r2).lookup_chance == (room >= 4 ? 1.0 : 0.0),
            std::string("the text repeats, the session's rounds among others' that leave a lookup round ") +
                std::to_string(room) + " rows: " + (room >= 4 ? "one is due" : "none is due"));
      if (room < 4) {
        c.batched(false);
        append(&t, passage, 8, 2);
        c.result(r2, true, 1, t, 1, true);
        check(behind(c, r2).lookup_chance == 1.0, "  alone again: one is due");
      }
    }
  }
  // The chance a round gives so many tokens: the products its expected tokens sum.
  {
    const std::vector<int> widths = {0, 3, 7}, drafters = {-1, 0, 0}, lookup_w = {15};
    const std::vector<double> cost = {8.0, 10.0, 12.0}, lookup_ms = {20.0};
    SpecController spec;
    spec.reset(&widths, &drafters, &cost);
    for (const int kept : {3, 0, 7, 5, 1}) spec.observe(2, kept);
    bool sums = spec.chain_accepted(-1, 1) == 0.0 && spec.chain_accepted(0, 0) == 1.0 &&
                spec.chain_accepted(-1, 0) == 1.0 && spec.chain_accepted(0, FLYX_MAX_WIDE_ROWS) == 0.0;
    for (int w = 1; w <= 15; ++w)
      sums = sums && near(spec.expected_tokens(0, w) - spec.expected_tokens(0, w - 1), spec.chain_accepted(0, w));
    check(sums, "a chain's first w drafts kept: what its w-th draft adds to its expected tokens");

    SharedTokens seen;
    seen.resize(widths.size());
    seen.lookup_add(0, 0, 1.0, 16, 16 * 0.4);
    RoundChooser c;
    c.configure(&widths, &drafters, &cost, &lookup_w, nullptr, &lookup_ms, nullptr, &seen);
    c.begin(true);
    const RoundChoice looked{true, 0, 15, -1}, plain{false, 0, 0, -1}, seven{false, 2, 7, 0};
    check(near(c.reaches(looked, 5, 0), 0.1296) && near(c.reaches(looked, 5, 40), std::pow(0.93, 4)) &&
              near(c.reaches(looked, 16, 40), std::pow(0.93, 15)) &&
              near(c.reaches(looked, 16, 64), std::pow(0.95, 15)) &&
              c.reaches(looked, 17, 40) == 0.0,
          "a lookup round's tokens by its copy's length, none past its drafts");
    std::vector<int32_t> u = range(1000, 100);
    append(&u, range(5000, 10));
    append(&u, range(1000, 40));
    std::vector<RoundCandidate> cands;
    c.candidates(u, 0, &cands);
    double sum = 0;
    for (int t = 1; t <= 16; ++t) sum += c.reaches(looked, t, 40);
    check(cands.front().choice.lookup && near(cands.front().expected_tokens, sum), "  they sum to its expected tokens");
    check(c.reaches(plain, 1, 0) == 1.0 && c.reaches(plain, 2, 0) == 0.0 && c.reaches(seven, 9, 0) == 0.0 &&
              near(c.reaches(seven, 4, 0), 0.8 * 0.78 * 0.76),
          "a plain round gives one token, a drafter's up to its width and one more");
  }
  // How often a lookup round is due at a read: a reply's first and its others, over the engine's sessions.
  {
    const std::vector<int> widths = {0, 3}, drafters = {-1, 0}, lookup_w = {15};
    const std::vector<double> cost = {8.0, 10.0}, lookup_ms = {20.0};
    const std::vector<int32_t> source = range(1000, 100);
    std::vector<int32_t> fresh = source;
    append(&fresh, range(5000, 10));
    const auto engine = [&] {
      auto seen = std::make_unique<SharedTokens>();
      seen->resize(widths.size());
      seen->lookup_add(0, 0, 1.0, 16, 16 * 0.4);
      return seen;
    };
    const auto session = [&](SharedTokens* seen) {
      auto c = std::make_unique<RoundChooser>();
      c->configure(&widths, &drafters, &cost, &lookup_w, nullptr, &lookup_ms, nullptr, seen);
      c->begin(true);
      return c;
    };
    const auto seen = engine();
    auto c = session(seen.get());
    std::vector<int32_t> u = fresh;
    RoundChoice r = c->next(u, 0);
    plan::LaunchState at;
    c->quote_behind(r, {.left = 1000}, &at);
    check(near(c->price(r, 0), 10.0) && near(at.behind.ms, 10.0) && at.lookup_chance == 1.0 &&
              near(at.lookup.ms, 20.0) && std::abs(at.lookup.tokens - 11.197466627) < 1e-8,
          "a fresh engine's reply: a lookup round is due at its first read, priced as a copy that has gone on");
    append(&u, range(6000, 4));  // no part of the source
    c->result(r, true, 3, u, 0, true);
    r = c->next(u, 0);
    at = behind(*c, r);
    check(at.lookup_chance == 0.0, "  after a read that found none, none");
    // Before any later read has found a copy, price a new one at the shortest global match (six tokens).
    // Its first two drafts are each kept with chance .6, the next eight with .75 and the last five with .85.
    double short_copy = 1.0, all = 1.0;
    for (int i = 0; i < 15; ++i) short_copy += (all *= i < 2 ? 0.6 : i < 10 ? 0.75 : 0.85);
    at.lookup_chance = 1.0;
    check(near(at.lookup.tokens, short_copy) && plan::in_flight_choice(at, {.turn_ms = 0.1}).limit == 2,
          "  even if due, an ordinary new match does not hold the next round for a long copy");
    c->result(r, true, 3, u, 0, true);
    append(&u, source, 0, 40);  // the text copies as the next round is read
    r = c->next(u, 1);
    c->result(r, true, 0, u, 0, true);
    append(&u, range(8000, 4));
    const RoundChoice own = c->next(u, 0);
    at = behind(*c, own);
    const double long_copy = (1.0 - std::pow(0.93, 16)) / 0.07;
    check(!own.lookup && at.lookup_chance > 0.0 && near(at.lookup.tokens, (short_copy + long_copy) / 2),
          "  an entry at 40 tokens counts its expected yield beside that of a short match");
    {
      auto next = session(seen.get());
      const RoundChoice first = next->next(fresh, 0);
      check(near(behind(*next, first).lookup_chance, 0.9 / 1.9), "  the next reply's start: once in 1.9");
      std::vector<int32_t> v = fresh;
      append(&v, range(7000, 4));
      next->result(first, true, 3, v, 0, true);
      const RoundChoice second = next->next(v, 0);
      check(near(behind(*next, second).lookup_chance, 1.0 / (0.9 * (0.9 * 10 + 1) + 1)),
            "  and past it: one of the engine's last reads, " + std::to_string(behind(*next, second).lookup_chance));
    }

    // Behind a lookup round: the copy goes on through its drafts and the token after them, or one is due as anywhere.
    const auto other = engine();
    c = session(other.get());
    u = fresh;
    r = c->next(u, 0);
    append(&u, source, 0, 40);
    c->result(r, true, r.width, u, 0, true);
    const RoundChoice looked = c->next(u, 0);
    c->quote_behind(looked, {.left = 1000}, &at);
    check(looked.lookup && looked.width == 15 && near(c->price(looked, 0), 20.0) &&
              near(at.lookup_chance, std::pow(0.93, 16)) &&
              at.ahead_ends == 0.0,
          "a lookup round ahead at a copy of 40 tokens: another due as the copy goes on, " +
              std::to_string(at.lookup_chance));
    c->quote_behind(looked, {.tokens = 3.0, .left = 5}, &at);
    double shows = std::pow(0.93, 4);  // 5 tokens or more: the reply's last
    for (int gives = 1; gives < 5; ++gives) shows += std::pow(0.93, gives - 1) * 0.07 * gives / (3.0 + gives);
    check(near(at.ahead_ends, std::pow(0.93, 4)) && near(at.ahead_shows, shows),
          "  the chances it ends a reply of 5 more tokens, and shows an output about 3 off");

    // A round goes out behind it, and its read finds the copy broken off: none due, as anywhere.  That round's own
    // read is one outside lookup's rounds, and is counted.
    const RoundChoice after = c->next(u, 1);
    double reads = 0, due = 0;
    append(&u, range(6000, 1));
    c->result(looked, true, 0, u, 1, true);
    const bool counted = other->lookup_entries(false, &reads, &due);
    check(!after.lookup && !counted && behind(*c, after).lookup_chance == 0.0,
          "  its copy broken off as it is read, a round behind it: none due at that one's read");
    append(&u, range(6100, 1));
    c->result(after, true, 0, u, 0, true);
    check(other->lookup_entries(false, &reads, &due) && due == 0.0 && near(reads, 10.0),
          "  which is counted as one outside lookup's rounds");
  }
  // A new match that just paid can stop paying once its very first draft misses.
  {
    const std::vector<int> widths = {0}, drafters = {-1}, lookup_w = {3};
    const std::vector<double> cost = {10.0}, lookup_ms = {20.6};
    SharedTokens seen;
    seen.resize(widths.size());
    seen.lookup_add(0, 0, 1.0, 16, 16 * 0.4);  // the engine already probed
    RoundChooser c;
    c.configure(&widths, &drafters, &cost, &lookup_w, nullptr, &lookup_ms, nullptr, &seen);
    c.begin(true);
    auto t = range(1000, 100);
    append(&t, range(5000, 10));
    for (int i = 0; i < LookupDrafter::kMinN; ++i) {
      const auto plain = c.next(t, 0);
      t.push_back(1000 + i);
      c.result(plain, true, 0, t, 0, true);
    }
    const auto copy = c.next(t, 0);
    check(copy.lookup, "a six-token match pays before the miss");
    t.push_back(9000);
    c.result(copy, true, 0, t, 0, true);
    const auto ahead = c.next(t, 0);
    const auto at = behind(c, ahead);
    check(!ahead.lookup && at.lookup_chance > 0 && !lookup_faster(at) &&
              plan::in_flight_choice(at, {.turn_ms = 0.005}).limit == 2,
          "a new match is priced with the miss just seen, so the next launch need not wait");
  }
  // The lookup round taken to be due is the one the read would launch: a wide one once wide rounds are ready, a
  // narrower one where only that pays; a round behind that the widest narrow one does not beat is held for it.
  {
    const std::vector<int> widths = {0, 3}, drafters = {-1, 0};
    const std::vector<double> cost = {8.0, 10.0};
    const std::vector<int32_t> source = range(1000, 400);
    struct Case {
      std::vector<int> lookup_widths;
      std::vector<double> ms;  // from the reply's second full lookup round on
      int width;
    };
    for (const Case& k : {Case{{3, 7, 15, 63}, {90.0, 90.0, 90.0, 30.0}, 63}, Case{{3, 7, 15}, {3.0, 90.0, 90.0}, 3}}) {
      std::vector<double> lookup_ms(k.lookup_widths.size(), 1.0);
      RoundChooser c;
      c.configure(&widths, &drafters, &cost, &k.lookup_widths, nullptr, &lookup_ms);
      c.begin(true);
      std::vector<int32_t> t = source;
      append(&t, range(5000, 10));
      append(&t, source, 0, 40);
      size_t at_source = 40;
      bool full = true;
      for (int n = 0; n < 2; ++n) {
        const RoundChoice r = c.next(t, 0);
        full = full && r.lookup && r.width == 15;
        append(&t, source, at_source, 16);
        at_source += 16;
        c.result(r, true, 15, t, 0, true);
      }
      lookup_ms = k.ms;
      append(&t, range(6000, 8));  // text of its own
      const RoundChoice ahead = c.next(t, 0);
      plan::LaunchState at = behind(c, ahead);
      at.lookup_chance = 1.0;
      append(&t, source, 200, 60);  // it copies again as that round is read
      c.result(ahead, true, 3, t, 0, true);
      const RoundChoice next = c.next(t, 0);
      const double ms = k.ms.back() < 90.0 ? k.ms.back() : k.ms.front();
      check(full && !ahead.lookup && next.lookup && next.width == k.width && at.lookup.ms == ms &&
                plan::in_flight_choice(at, {.turn_ms = 4.0}).limit == 1,
            "a lookup round of " + std::to_string(k.width) + " drafts the one to launch: quoted, and held for (" +
                std::to_string(next.width) + ", " + std::to_string(at.lookup.ms) + " ms)");
    }
  }
  // The round behind is quoted where the round ahead begins: past the tokens read since that one was launched.
  {
    const std::vector<int> widths = {0, 3}, drafters = {-1, 0};
    const std::vector<double> cost = {8.0, 10.0};
    RoundCosts engine;
    engine.reset(cost, 0);
    for (size_t i = 0; i < cost.size(); ++i) engine.observe(i, 1024, 1.5 * cost[i]);
    RoundChooser c;
    c.configure(&widths, &drafters, &cost, nullptr, nullptr, nullptr, nullptr, nullptr, &engine);
    c.begin(false);
    std::vector<int32_t> t = range(100, 20);
    const RoundChoice r1 = c.next(t, 0), r2 = c.next(t, 1);
    append(&t, range(200, 4));
    c.result(r1, true, 3, t, 1, true);
    const plan::LaunchState at = behind(c, r2);
    std::vector<RoundCandidate> cands;
    c.candidates(t, 1, &cands);
    check(at.behind.ms == cands.front().solo_ms && c.price(r2, 24) == engine.cost(r2.index, 24) &&
              c.price(r2, 24) > c.price(r2, 20),
          "the round behind priced at the sequence as read: " + std::to_string(at.behind.ms) + " ms");
  }
  // An adaptive round the controller's plan is wider than: priced, and quoted, as the plan of the most it verifies.
  {
    const std::vector<int> widths = {0, 1, 3, 7, 15}, drafters = {-1, 0, 0, 0, 0};
    const std::vector<double> cost = {40.0, 40.1, 40.2, 40.4, 40.5};
    const std::vector<std::vector<int>> checkpoints = {{1, 3, 7}};
    RoundChooser c;
    c.configure(&widths, &drafters, &cost, nullptr, nullptr, nullptr, &checkpoints);
    c.begin(false);
    std::vector<int32_t> t = range(100, 20);
    std::vector<RoundCandidate> cands;
    for (int n = 0; n < 12; ++n) {
      const RoundChoice r = c.next(t, 0);
      append(&t, range(1000 + 100 * n, r.width + 1));
      c.result(r, true, r.width, t, 0, true, 0, r.adaptive ? r.width : -1);
    }
    c.candidates(t, 0, &cands);
    const RoundCandidate first = cands.front();
    c.commit(first.choice, 0);
    const plan::LaunchState at = behind(c, first.choice);
    c.candidates(t, 1, &cands);
    check(first.choice.adaptive && widths[first.choice.index] == 15 && first.choice.width == 7 &&
              first.solo_ms == cost[3] && c.price(first.choice, 0) == first.solo_ms &&
              at.behind.ms == cands.front().solo_ms && at.behind.tokens == cands.front().expected_tokens,
          "an adaptive round of at most " + std::to_string(first.choice.width) + " drafts for the controller's " +
              std::to_string(widths[first.choice.index]) + ": priced as that (" +
              std::to_string(c.price(first.choice, 0)) + " ms)");
  }
  // The round behind is quoted as next() then launches it: preview's, in a widened run, and after a losing one.
  {
    const std::vector<int> widths = {0, 3, 7, 15}, drafters = {-1, 0, 0, 0}, trained = {7};
    const std::vector<double> cost = {12.7, 14.4, 15.2, 19.1};
    RoundChooser c;
    c.configure(&widths, &drafters, &cost, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                &trained);
    c.begin(false);
    const std::vector<int32_t> text = range(100, 20);
    RoundChoice ahead = c.next(text, 0);
    SpecController read;  // what the rounds read tell of the drafter
    read.reset(&widths, &drafters, &cost);
    int widened = 0, other = 0, wrong = 0;
    for (int i = 0; i < 120; ++i) {
      const plan::LaunchState at = behind(c, ahead);
      std::vector<RoundCandidate> cands;
      c.candidates(text, 1, &cands);
      const RoundChoice r = cands.front().choice;
      c.commit(r, 1);
      // (The scheduler may rate a round's unread drafts higher: shared_tokens.)
      wrong += at.behind.ms != cost[r.index] || !near(at.behind.tokens, read.round_tokens(r.index)) ||
               at.behind.tokens > cands.front().expected_tokens || at.drafter_runs != (r.drafter >= 0);
      ++(r.width == 15 ? widened : other);
      const int kept = i < 60 ? ahead.width : std::min(ahead.width, i % 4);
      c.result(ahead, true, kept, text, 1, true);
      read.observe(ahead.index, kept);
      ahead = r;
    }
    check(wrong == 0 && widened > 5 && other > 5,
          "the round behind quoted as it is launched: " + std::to_string(widened) + " widened, " +
              std::to_string(other) + " others, " + std::to_string(wrong) + " wrong");
  }
  // While the first output waits, the round that brings it soonest for what it costs; none moved at weight 0 or behind
  // another round.
  {
    const std::vector<int> lookup_w = {15};
    const std::vector<double> lookup_ms = {9.0};
    RoundChooser c;
    c.configure(&kWidths, &kDrafters, &kCost, &lookup_w, nullptr, &lookup_ms);
    c.begin(true);
    std::vector<RoundCandidate> cands;
    const auto preferred = [&](const std::vector<int32_t>& tokens, int in_flight, double weight) {
      c.candidates(tokens, in_flight, &cands, {.weight = weight, .tokens = 1.0, .left = 1});
      RoundChoice pick;
      int n = 0;
      for (const RoundCandidate& k : cands)
        if (k.preferred) pick = k.choice, ++n;
      check(n == 1, "one round preferred");
      return pick;
    };
    const RoundChoice drafts = preferred(filler, 0, 0.0);
    check(drafts.width > 1 && preferred(filler, 0, 1e6).width == 1 &&
              preferred(filler, 1, 1e6).width == drafts.width,
          "the next token shows the first output: the untried drafter's cheapest round, none in flight");
    c.result(c.next(filler, 0), true, 0, filler, 0, true);
    check(preferred(filler, 0, 1e6).width == 0, "  once the drafter has drafted, plain decoding");
    check(preferred(filler, 0, 0.0).index == preferred(filler, 1, 1e6).index,
          "  the controller's round at weight 0 or behind another");
    c.cut(0);
    const RoundChoice looked = preferred(text, 0, 0.0);
    check(looked.lookup, "a repeat: its lookup round");
    const RoundChoice first = c.next(text, 0, {.weight = 1e6, .tokens = 1.0, .left = 1});
    c.result(first, true, 0, text, 0, true);
    check(!first.lookup && preferred(text, 0, 0.0).lookup,
          "  a plain round first while the output waits: lookup does not rest for it");
  }
  // ... and where the output is a run of tokens off, the round that gives them: a drafter's whose drafts are
  // accepted, a lookup round at a long copy (by its copy's length: at a short one plain rounds would bring them
  // sooner).
  {
    RoundChooser c;
    c.configure(&kWidths, &kDrafters, &kCost, nullptr);
    c.begin(false);
    for (int n = 0; n < 12; ++n) {
      const RoundChoice r = c.next(filler, 0);
      c.result(r, true, r.width, filler, 0, true);
    }
    std::vector<RoundCandidate> cands;
    const auto preferred = [&](RoundChooser& of, const std::vector<int32_t>& tokens, plan::FirstOutputWait wait) {
      wait.weight = 10.0;
      of.candidates(tokens, 0, &cands, wait);
      for (const RoundCandidate& k : cands)
        if (k.preferred) return k.choice;
      return RoundChoice{};
    };
    const plan::FirstOutputWait off{.tokens = 50.0}, next_token{.tokens = 1.0, .left = 1};
    const int far = preferred(c, filler, off).width, one = preferred(c, filler, next_token).width;
    check(far > 0 && one == 0, "the first output about 50 tokens off: the drafter's round; the next: plain decoding (" +
                                   std::to_string(far) + ", " + std::to_string(one) + " drafts)");
    check(preferred(c, filler, {.tokens = 1.0, .left = 1, .turn_ms = 1e4}).width == far,
          "  and after it a host's turn that outweighs the wait: the drafter's round again");

    const std::vector<int> plain_w = {0}, plain_d = {-1}, lookup_w = {15};
    const std::vector<double> plain_ms = {5.0}, lookup_ms = {15.0};
    SharedTokens seen;
    seen.resize(plain_w.size());
    seen.lookup_add(0, 0, 1.0, 16, 16 * 0.4);
    RoundChooser copies;
    copies.configure(&plain_w, &plain_d, &plain_ms, &lookup_w, nullptr, &lookup_ms, nullptr, &seen);
    copies.begin(true);
    std::vector<int32_t> u = range(1000, 100);
    append(&u, range(5000, 10));
    append(&u, range(1000, 40));
    check(preferred(copies, u, off).lookup && !preferred(copies, u, next_token).lookup,
          "  a copy of 40 tokens: its lookup round, for the next token plain decoding");
  }
  // Among several sessions' rounds as alone: a lookup round dearer than any copy repays is never among a session's
  // candidates, a long copy's or a short one's (once a lookup draft has been put to the test: no probe).
  {
    const std::vector<int> lookup_w = {15};
    const std::vector<double> dear = {500.0};
    SharedTokens seen;
    seen.resize(kWidths.size());
    seen.lookup_add(0, 0, 1.0, 16, 16 * 0.4);  // the prior's hazard
    RoundChooser c;
    c.configure(&kWidths, &kDrafters, &kCost, &lookup_w, nullptr, &dear, nullptr, &seen);
    c.begin(true);
    c.batched(true);
    std::vector<int32_t> t = text;
    std::vector<RoundCandidate> cands;
    c.candidates(t, 0, &cands);
    const bool short_none = !cands.empty() && !cands.front().choice.lookup && cands.front().preferred;
    c.commit(cands.front().choice, 0, FLYX_MAX_ROWS);
    append(&t, passage, 8, 12);  // the passage goes on: a copy of 20
    append(&t, filler);          // and on: of 30
    c.result(cands.front().choice, true, 0, t, 0, true);
    c.candidates(t, 0, &cands);
    check(short_none && !cands.empty() && !cands.front().choice.lookup,
          "a lookup round dearer than any copy repays is never a session's candidate");
  }

  // Wide lookup rounds ({15, 31, 63}) on a long copy: after two 15-draft rounds accepted whole, the widest (alone,
  // never in a batch); kept while it yields more tokens a millisecond than full 15-draft rounds, else back to 15 and
  // twice the full rounds before widening again.  A reply that may not widen (penalties, relaxed acceptance, grammar)
  // never does.
  {
    const std::vector<int> wide_lookup = {15, 31, 63};
    const std::vector<double> wide_ms = {16.5, 20.0, 27.0};
    const std::vector<int32_t> source = range(1000, 600);
    std::vector<int32_t> seq = source;
    append(&seq, range(5000, 10));
    append(&seq, source, 0, 64);
    size_t copied = 64;  // the reply follows the source; `accepted` is what each round claims
    RoundChooser c;
    c.configure(&kWidths, &kDrafters, &kCost, &wide_lookup, nullptr, &wide_ms);
    c.begin(true);
    auto round = [&](int accepted, int* width, bool* batchable) {
      std::vector<RoundCandidate> cands;
      c.candidates(seq, 0, &cands);
      RoundChoice pick = cands.front().choice;
      *batchable = true;
      for (const auto& k : cands)
        if (k.preferred) {
          pick = k.choice;
          *batchable = k.batchable;
        }
      c.commit(pick, 0);
      *width = pick.lookup ? pick.width : -1;
      append(&seq, source, copied, size_t(std::min(accepted, pick.width) + 1));
      copied += size_t(std::min(accepted, pick.width) + 1);
      c.result(pick, true, std::min(accepted, pick.width), seq, 0, true);
    };
    int w = 0;
    bool batchable = true;
    round(15, &w, &batchable);
    check(w == 15 && batchable, "wide: the first copy round verifies 15 drafts");
    round(15, &w, &batchable);
    check(w == 15, "wide: one full round is not enough");
    round(40, &w, &batchable);
    check(w == 63 && !batchable, "wide: after two full rounds the widest, alone");
    round(10, &w, &batchable);
    check(w == 63, "wide: 41 tokens in 27 ms beat full 15-draft rounds: still wide");
    round(15, &w, &batchable);
    check(w == 15, "wide: 11 tokens in 27 ms fall short: back to 15 drafts");
    round(15, &w, &batchable);
    round(15, &w, &batchable);
    round(15, &w, &batchable);
    check(w == 15, "wide: after backing off, four full rounds before widening");
    round(63, &w, &batchable);
    check(w == 63, "wide: widened again after the fourth");

    RoundChooser n;
    n.configure(&kWidths, &kDrafters, &kCost, &wide_lookup, nullptr, &wide_ms);
    n.begin(true, false);
    bool narrow = true;
    for (int i = 0; i < 4; ++i) {
      const RoundChoice r = n.next(seq, 0);
      narrow = narrow && r.lookup && r.width == 15;
      std::vector<int32_t> more = seq;
      append(&more, source, copied, 16);
      n.result(r, true, 15, more, 0, true);
    }
    check(narrow, "wide: a reply that may not widen stays at 15 drafts");

    // A copy that breaks every dozen tokens or so (four 15-draft rounds cut at 12), then two full rounds: widened, the
    // width that gives the most tokens a millisecond for drafts that miss about one in 25 is 31, not 63.
    RoundChooser b;
    b.configure(&kWidths, &kDrafters, &kCost, &wide_lookup, nullptr, &wide_ms);
    b.begin(true);
    auto bround = [&](int accepted, int* width) {
      const RoundChoice r = b.next(seq, 0);
      *width = r.lookup ? r.width : -1;
      const int a = std::min(accepted, r.width);
      append(&seq, source, copied, size_t(a + 1));
      copied += size_t(a + 1);
      b.result(r, true, a, seq, 0, true);
    };
    for (int i = 0; i < 4; ++i) bround(12, &w);
    bround(15, &w);
    bround(15, &w);
    bround(31, &w);
    check(w == 31, "wide: drafts that miss one in 25 or so widen to 31, not 63 (" + std::to_string(w) + ")");
  }

  // A drafter round that kept almost all of a long chain (7 drafts, 6 or 7 accepted): the next one drafts one width
  // wider (15: a DFlash2 block of 8 drafting wide); after one that kept less, the controller's own choice again.
  {
    const std::vector<int> widths = {0, 3, 7, 15};
    const std::vector<int> drafters = {-1, 0, 0, 0};
    const std::vector<double> cost = {12.7, 14.4, 15.2, 19.1};
    const std::vector<int> trained = {7};  // the block of 8's chain, where its runs start
    RoundChooser c;
    c.configure(&widths, &drafters, &cost, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                &trained);
    c.begin(false);
    const std::vector<int32_t> text = range(100, 20);
    RoundChoice r{false, 2, 7, 0};
    c.commit(r, 0);
    c.result(r, true, 6, text, 0, true);
    const RoundChoice wide = c.next(text, 0);
    check(!wide.lookup && wide.width == 15, "a chain of 7 that kept 6: the next round drafts 15 (" +
                                                std::to_string(wide.width) + ")");
    c.result(wide, true, 4, text, 0, true);
    const RoundChoice after = c.next(text, 0);
    check(after.width != 15 || after.drafter < 0, "a chain of 15 that kept 4: no run, the controller's choice (" +
                                                      std::to_string(after.width) + ")");
    c.result(after, true, 0, text, 0, true);
    RoundChoice three{false, 1, 3, 0};
    c.commit(three, 0);
    c.result(three, true, 3, text, 0, true);
    const RoundChoice short_run = c.next(text, 0);
    check(short_run.width != 15, "a chain of 3 kept whole is no long run (" + std::to_string(short_run.width) + ")");

    // Wider rounds that give fewer tokens a millisecond than the chain of 7 would have (15 drafts keeping 7 or 8 at
    // 19.1 ms against 8 tokens at 15.2): runs stop widening, and widen again once every kRunProbe runs.
    RoundChooser p;
    p.configure(&widths, &drafters, &cost, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                &trained);
    p.begin(false);
    RoundChoice seven{false, 2, 7, 0}, fifteen{false, 3, 15, 0};
    for (int i = 0; i < 4; ++i) {
      p.commit(fifteen, 0);
      p.result(fifteen, true, 7, text, 0, true);
    }
    int widened = 0;
    for (int i = 0; i < 16; ++i) {
      p.commit(seven, 0);
      p.result(seven, true, 7, text, 0, true);
      std::vector<RoundCandidate> cands;
      p.candidates(text, 0, &cands);
      for (const auto& k : cands)
        if (k.preferred && k.choice.width == 15) ++widened;
    }
    check(widened == 1, "wider rounds that do not pay: runs stop widening, one try in " +
                            std::to_string(16) + " (" + std::to_string(widened) + ")");
  }

  // batch_option: what the planner reads of a candidate, over two whose fields differ.
  {
    const plan::BatchOption a = batch_option({{true, 3, 7, -1, false}, 6.25, 24.5, false, true});
    check(a.lookup && a.width == 7 && a.drafter == -1 && a.expected_tokens == 6.25 && a.solo_ms == 24.5 &&
              !a.batchable && a.preferred,
          "a lookup round that runs alone, as the planner weighs it");
    const plan::BatchOption b = batch_option({{false, 1, 2, 1, false}, 2.5, 15.0, true, true});
    check(!b.lookup && b.width == 2 && b.drafter == 1 && b.expected_tokens == 2.5 && b.solo_ms == 15.0 &&
              b.batchable && b.preferred,
          "a drafted round, as the planner weighs it");
  }

  // LookupDrafter flat hash table: latest match wins, periodic repeat, cut() invalidates stale entries, growth/rehash.
  {
    LookupDrafter ld;
    std::vector<int32_t> seq = range(1000, 12);
    append(&seq, range(2000, 4));  // first continuation after 1000..1007: 1008, 1009, 1010, 1011
    append(&seq, range(1000, 8));  // second occurrence of 1000..1007
    append(&seq, range(3000, 5));  // second continuation: 3000..3004
    append(&seq, range(1000, 8));  // tail matches both; latest (3000..3004) must win
    ld.sync(seq);
    std::vector<int32_t> draft;
    check(ld.propose(seq, 4, &draft) == 8 && draft == range(3000, 4), "lookup picks latest earlier continuation");

    // Cutting back before the second occurrence removes it so the first occurrence wins again.
    seq.resize(16);  // 1000..1011 + 2000..2003
    append(&seq, range(1000, 8));
    ld.cut(16);
    ld.sync(seq);
    check(ld.propose(seq, 4, &draft) == 8 && draft == range(1008, 4), "lookup cut invalidates stale entries");

    // Growth across multiple rehashes (5000 tokens -> 15k n-grams) + repeated reset generations.
    std::vector<int32_t> big = range(5000, 5000);
    append(&big, range(5100, 8));
    ld.reset();
    ld.sync(big);
    check(ld.propose(big, 6, &draft) == 8 && draft == range(5108, 6), "lookup stays exact after multi-step rehash");
    ld.reset();
    check(ld.propose(big, 6, &draft) == 0 && draft.empty(), "lookup reset clears all entries in O(1)");

    // Cutting back to n == indexed_ (last token rolled back and replaced) must drop the active copy cursor.
    std::vector<int32_t> tail_cut = range(7000, 12);
    append(&tail_cut, range(7000, 8));
    ld.sync(tail_cut);
    check(ld.propose(tail_cut, 4, &draft) == 8 && draft == range(7008, 4),
          "lookup sets active copy cursor before single-token rollback");
    tail_cut.pop_back();
    ld.cut(tail_cut.size());  // n == indexed_: must still clear src_/left_/at_
    tail_cut.push_back(999999);
    check(ld.propose(tail_cut, 4, &draft) == 0 && draft.empty(),
          "lookup cut(indexed_) invalidates active copy cursor on divergent continuation");
  }

    // A run widened past the drafter's adaptive round (checkpoints up to 7, the run's next width 15) keeps the fixed
    // width; both fixed and adaptive rounds reaching the drafter's trained chain (7: a block of 8) trigger widening,
    // sustained 15-draft runs stay at 15, and shorter adaptive rounds or broken runs return to adaptive stopping.
  {
    const std::vector<int> widths = {0, 1, 3, 5, 7, 15};
    const std::vector<int> drafters = {-1, 0, 0, 0, 0, 0};
    const std::vector<double> costs = {12.7, 13.5, 14.4, 14.8, 15.2, 19.1};
    const std::vector<int> lk_widths = {};
    const std::vector<std::vector<int>> cps = {{1, 3, 5, 7}};
    const std::vector<int> trained = {7};
    RoundChooser rc;
    rc.configure(&widths, &drafters, &costs, &lk_widths, nullptr, nullptr, &cps, nullptr, nullptr, nullptr,
                 &trained);
    rc.begin(false, true, true);
    const RoundChoice first = rc.next({}, 0);
    check(first.adaptive, "no run: the adaptive round");
    // Short adaptive checkpoint (actual_width=3 accepted whole) must not widen to 15.
    rc.result(first, true, 3, {}, 0, true, 0, 3);
    const RoundChoice still_adapt = rc.next({}, 0);
    check(still_adapt.adaptive, "adaptive round stopping at width 3 stays adaptive (no premature widening)");
    // Adaptive round reaching checkpoint 7 with accepted=6 widens next round to fixed 15.
    rc.result(still_adapt, true, 6, {}, 0, true, 0, 7);
    const RoundChoice wide = rc.next({}, 0);
    check(!wide.adaptive && wide.width == 15, "adaptive run at width 7 widens past checkpoints up to 7 to fixed 15 (" +
                                                  std::to_string(wide.width) + (wide.adaptive ? ", adaptive)" : ")"));
    // Sustained 15-draft run stays on fixed 15 instead of oscillating back to adaptive 7.
    rc.result(wide, true, 14, {}, 0, true);
    const RoundChoice hold = rc.next({}, 0);
    check(!hold.adaptive && hold.width == 15, "sustained 15-draft run holds fixed 15 (" +
                                                  std::to_string(hold.width) + (hold.adaptive ? ", adaptive)" : ")"));
    // Once the 15-draft streak breaks, immediately return to adaptive stopping.
    rc.result(hold, true, 4, {}, 0, true);
    const RoundChoice back = rc.next({}, 0);
    check(back.adaptive, "broken 15-draft streak returns immediately to adaptive round");
  }

    // A run starts at the chain its drafter was trained to draft (Model::block_drafts; here a block of 4, 3 drafts),
    // not at a block of 8's 7: an adaptive round keeping nearly all of its 3 widens to 7, past its checkpoints.  The
    // same round starts no run for a drafter trained on 7, nor for one the chooser was told no chain of.
  {
    const std::vector<int> widths = {0, 1, 2, 3, 7};
    const std::vector<int> drafters = {-1, 0, 0, 0, 0};
    const std::vector<double> costs = {12.7, 13.5, 14.0, 14.4, 19.1};  // 7 dear: the controller's own choice is <= 3
    const std::vector<int> lk_widths = {};
    const std::vector<std::vector<int>> cps = {{1, 2, 3}};
    auto after_kept_3 = [&](const std::vector<int>* trained) {
      RoundChooser rc;
      rc.configure(&widths, &drafters, &costs, &lk_widths, nullptr, nullptr, &cps, nullptr, nullptr,
                   nullptr, trained);
      rc.begin(false, true, true);
      const RoundChoice first = rc.next({}, 0);
      rc.result(first, true, 2, {}, 0, true, 0, 3);  // the adaptive round's checkpoint 3, 2 of its 3 drafts kept
      return std::make_pair(first, rc.next({}, 0));
    };
    const std::vector<int> three = {3}, seven = {7};
    const auto [first3, after3] = after_kept_3(&three);
    check(first3.adaptive && !after3.adaptive && after3.width == 7,
          "a run of a drafter trained on 3 drafts widens to 7 (" + std::to_string(after3.width) +
              (after3.adaptive ? ", adaptive)" : ")"));
    const auto [first7, after7] = after_kept_3(&seven);
    check(first7.adaptive && after7.adaptive, "3 kept of a drafter trained on 7 starts no run");
    const auto [first_none, after_none] = after_kept_3(nullptr);
    check(first_none.adaptive && after_none.adaptive, "a drafter of no known trained chain starts no run");
  }

    // Where the controller prefers a width past the adaptive round's widest checkpoint (wide rounds nearly free: 7
    // drafts preferred, checkpoints up to 3), the adaptive round runs and is scored as the plan of its widest
    // checkpoint; a fixed round's tokens train the stopper's throughput at that round's own cost, not the widest's.
  {
    const std::vector<int> widths = {0, 1, 3, 7};
    const std::vector<int> drafters = {-1, 0, 0, 0};
    const std::vector<double> costs = {10.0, 10.05, 10.1, 10.2};
    const std::vector<int> lk_widths = {};
    const std::vector<std::vector<int>> cps = {{1, 3}};
    RoundChooser rc;
    rc.configure(&widths, &drafters, &costs, &lk_widths, nullptr, nullptr, &cps);
    rc.begin(false, true, true);
    std::vector<RoundCandidate> cands;
    rc.candidates({}, 0, &cands);
    const bool adaptive_first = !cands.empty() && cands.front().preferred && cands.front().choice.adaptive;
    const bool prefers_7 = cands.size() > 1 && !cands[1].choice.adaptive && cands[1].choice.width == 7;
    const RoundCandidate* three = nullptr;  // the fixed candidate of 3, scored as its own plan
    for (const RoundCandidate& c : cands)
      if (!c.choice.adaptive && c.choice.width == 3) three = &c;
    check(adaptive_first && prefers_7 && three && cands.front().choice.width == 3 &&
              cands.front().expected_tokens == three->expected_tokens && cands.front().solo_ms == three->solo_ms,
          "a preferred 7 past adaptive checkpoints up to 3: the adaptive round, scored as the plan of 3");
    // A fixed round of 7 accepted whole, through the chooser: lambda moves toward 8 tokens over 7's own cost (10.2 ms),
    // not checkpoint 3's (10.1 ms).
    ConfidenceStopper ref_own, ref_three;
    ref_own.configure({1, 3}, {10.05, 10.1}, 10.0);
    ref_three.configure({1, 3}, {10.05, 10.1}, 10.0);
    ref_own.observe(7, 7, nullptr, 10.2);
    ref_three.observe(7, 7, nullptr, 10.1);
    const RoundChoice seven{false, 3, 7, 0, false};
    rc.commit(seven, 0);
    rc.result(seven, true, 7, std::vector<int32_t>(8, 1), 0, true);
    check(std::fabs(rc.stop_policy(0)->lambda - ref_own.policy().lambda) < 1e-6f &&
              rc.stop_policy(0)->lambda < ref_three.policy().lambda,
          "a fixed round of 7 past checkpoints up to 3 trains the stopper at its own cost (10.2 ms), not 3's (10.1)");
  }

    // ConfidenceStopper online calibration + RoundChooser adaptive candidate selection (solo adaptive, batched fixed).
  {
    const std::vector<int> widths = {0, 1, 3, 5, 7, 15};
    const std::vector<int> drafters = {-1, 0, 0, 0, 0, 0};
    const std::vector<double> costs = {15.6, 17.5, 20.7, 23.8, 26.8, 35.8};
    const std::vector<int> lk_widths = {};
    const std::vector<std::vector<int>> adaptive_cps = {{1, 3, 5, 7, 15}};
    RoundChooser rc;
    rc.configure(&widths, &drafters, &costs, &lk_widths, nullptr, nullptr, &adaptive_cps);
    rc.begin(false, true, true);
    check(rc.stop_policy(0) != nullptr && rc.stop_policy(0)->n_buckets == 5 && rc.stop_policy(0)->enabled == 1,
          "adaptive chooser exposes initialized stop_policy");
    const float lam_27b = rc.stop_policy(0)->lambda;
    // Scale-invariant initial lambda: a 10x faster model yields 10x higher initial lambda.
    ConfidenceStopper fast;
    fast.configure({1, 3, 5, 7, 15}, {1.75, 2.07, 2.38, 2.68, 3.58}, 1.56);
    check(std::fabs(fast.policy().lambda - 10.f * lam_27b) < 1e-4f, "ConfidenceStopper initial lambda is scale-invariant");

    // Monotonic cost sanitization: calibration jitter on fast models never yields dc <= 0.
    ConfidenceStopper jitter;
    jitter.configure({1, 3, 5}, {2.05, 2.00, 1.98}, 1.80);
    check(jitter.policy().costs[1] > jitter.policy().costs[0] && jitter.policy().costs[2] > jitter.policy().costs[1],
          "ConfidenceStopper enforces strictly increasing bucket costs under jitter");

    // Cross-model logit scale adaptation (sharp separation from flat logits) and uncalibrated noise fallback.
    ConfidenceStopper small_m;
    small_m.configure({1, 3, 5, 7}, {17.5, 20.7, 23.8, 26.8}, 15.6);
    const float lo_p[FLYX_MAX_ROWS] = {0.55f, 0.55f, 0.55f};
    const float hi_p[FLYX_MAX_ROWS] = {0.92f, 0.92f, 0.92f};
    const float wl_init = small_m.policy().w_logit_p;
    for (int i = 0; i < 30; ++i) {
      small_m.observe(3, 3, hi_p);
      small_m.observe(3, 0, lo_p);
    }
    check(small_m.policy().w_logit_p > wl_init, "2x2 Newton Platt adapts w_logit_p up for flat-logit model families");

    ConfidenceStopper noisy;
    noisy.configure({1, 3, 5, 7}, {17.5, 20.7, 23.8, 26.8}, 15.6);
    for (int i = 0; i < 60; ++i) {
      noisy.observe(3, 0, hi_p);  // high confidence rejected, low confidence accepted -> zero signal
      noisy.observe(3, 3, lo_p);
    }
    check(noisy.policy().w_logit_p < wl_init && noisy.policy().w_logit_p >= 0.f,
          "uncalibrated drafter decays w_logit_p cleanly toward zero");

    std::vector<RoundCandidate> cands;
    rc.candidates({}, 0, &cands);
    check(!cands.empty() && cands.front().preferred && cands.front().choice.adaptive && !cands.front().batchable,
          "solo preferred candidate is adaptive and non-batchable");
    bool has_batchable = false;
    for (const auto& c : cands)
      if (!c.choice.adaptive && c.batchable && c.choice.drafter == 0) has_batchable = true;
    check(has_batchable, "adaptive chooser still emits fixed batchable candidates for multi-session scheduling");

    // Online calibration moves bias up when high-margin drafts are accepted and updates p_pos / lambda.
    const float bias0 = rc.stop_policy(0)->w_bias;
    const float hp[FLYX_MAX_ROWS] = {0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
    const float hm[FLYX_MAX_ROWS] = {10.f, 10.f, 10.f, 10.f, 10.f, 10.f, 10.f};
    const RoundChoice ch = rc.next({}, 0);
    check(ch.adaptive && ch.drafter == 0, "next() selects adaptive round when enabled");
    for (int i = 0; i < 10; ++i) rc.result(ch, true, 7, {}, 0, true, 0, 7, hp, hm);
    check(rc.stop_policy(0)->p_pos[0] > 0.90f && rc.stop_policy(0)->w_bias >= bias0,
          "online ConfidenceStopper updates p_pos and logistic bias from adaptive results");

    // Tree rounds must neither update linear ConfidenceStopper nor trigger linear-run widening.
    const std::vector<int> tw = {0, 1, 3, 5, 7, 7};
    const std::vector<int> td = {-1, 0, 0, 0, 0, 0};
    const std::vector<double> tc = {15.6, 17.5, 20.7, 23.8, 26.8, 27.2};
    const std::vector<int> trunks = {0, 0, 0, 0, 0, 4};
    const std::vector<std::vector<int>> t_cps = {{1, 3, 5, 7}};
    RoundChooser trc;
    trc.configure(&tw, &td, &tc, &lk_widths, &trunks, nullptr, &t_cps);
    trc.begin(false, true, true);
    const flyx_stop_policy before = *trc.stop_policy(0);
    const RoundChoice tree_round{false, 5, 7, 0, false};
    for (int i = 0; i < 20; ++i) trc.result(tree_round, true, 7, {}, 0, true, 4, 7, hp, hm);
    check(std::memcmp(&before, trc.stop_policy(0), sizeof(before)) == 0,
          "tree round results do not mutate linear ConfidenceStopper");
    trc.begin(false, true, false);  // non-adaptive: check tree result does not force linear-run widening
    trc.result(RoundChoice{false, 5, 7, 0, false}, true, 7, {}, 0, false, 4);
    const RoundChoice after_tree = trc.next({}, 0);
    check(after_tree.width != 7 || after_tree.index != 4,
          "tree round acceptance does not trigger linear-chain wide-run widening");
  }

  // A drafter's adaptive rounds priced by what the clock measured (RoundChooser::Priced), at the costs of Inkling-2
  // NVFP4 + DSpark with experts in host memory at 30K tokens: plain decoding 12.7 ms a round (as learned there), the
  // load's 16.4 ms for one draft and 22.8 for three (timed at 64 tokens).  Adaptive rounds whose stopper verifies one
  // draft and keeps it 2 times in 3 take 29 ms by the clock: the controller, priced at the load's costs, drafted every
  // round (1.67 tokens in 29 ms against plain decoding's 1 in 12.7); priced at what they take it decodes plain, the
  // drafter still tried at fixed widths. Rounds that take what they are priced at, or that the
  // clock does not time, change nothing: the adaptive round every round where it pays (4 tokens in 28 ms).
  {
    const std::vector<int> widths = {0, 1, 2, 3, 5, 7};
    const std::vector<int> drafters = {-1, 0, 0, 0, 0, 0};
    const std::vector<double> costs = {12.7, 16.4, 20.3, 22.8, 29.3, 35.3};
    const std::vector<int> lk = {};
    const std::vector<std::vector<int>> cps = {{1, 2, 3, 5, 7}};
    // Rounds 0..n-1: how many adaptive, and how many of the last `late`; the adaptive rounds verify `verify` drafts,
    // keep them in `hits` rounds of 3 (none in the others) and take `ms` by the clock (0: it tells none).
    auto run = [&](int verify, int hits, double ms, int n, int late, int* drafted_late, int* fixed_late) {
      RoundChooser rc;
      rc.configure(&widths, &drafters, &costs, &lk, nullptr, nullptr, &cps);
      rc.begin(false, true, true);
      std::vector<int32_t> text = range(1, 30000);
      int adaptive = 0, k = 0;
      *drafted_late = *fixed_late = 0;
      for (int i = 0; i < n; ++i) {
        const RoundChoice r = rc.next(text, 0);
        if (i >= n - late && r.drafter >= 0) {
          ++*drafted_late;
          if (!r.adaptive) ++*fixed_late;
        }
        int accepted = 0;
        if (r.adaptive) {
          ++adaptive;
          accepted = k++ % 3 < hits ? verify : 0;
        }
        for (int t = 0; t <= accepted; ++t) text.push_back(7);
        rc.result(r, true, accepted, text, 0, true, 0, r.adaptive ? verify : -1, nullptr, nullptr,
                  r.adaptive ? ms : r.drafter < 0 ? 12.7 : 0.0);
      }
      return adaptive;
    };
    int late = 0, fixed = 0;
    run(1, 2, 29.0, 400, 300, &late, &fixed);
    check(fixed > 0 && fixed == late && late <= 300 * SpecController::kRetryShare + 1,
          "adaptive rounds that lose after repricing fall back to plain with occasional fixed probes (" +
              std::to_string(fixed) + " fixed probes of " + std::to_string(late) + " late draft rounds)");
    const int untimed = run(1, 2, 0.0, 400, 300, &late, &fixed);
    check(untimed == 400, "  rounds the clock does not time: as the controller says, every round (" +
                              std::to_string(untimed) + " adaptive rounds of 400)");
    const int priced = run(1, 2, 16.4, 400, 300, &late, &fixed);
    check(priced == 400, "  rounds that take what they are priced at: every round (" + std::to_string(priced) +
                             " adaptive rounds of 400)");
    const int pays = run(3, 3, 28.0, 400, 300, &late, &fixed);
    check(pays == 400, "adaptive rounds of 4 tokens in 28 ms (priced at 22.8): the adaptive round every round (" +
                           std::to_string(pays) + " of 400)");
    // Among other sessions' rounds (batched()) the clock times none of the session's rounds and every session's
    // drafts cost the batch the same: the session whose adaptive rounds took 29 ms alone is priced there at the
    // engine's costs (its candidates' and its controller's choice: a drafter's round every round, 16.4 ms for one
    // draft), as a session that never ran alone is; alone again, at what its clock measured (plain decoding).
    {
      RoundChooser rc;
      rc.configure(&widths, &drafters, &costs, &lk, nullptr, nullptr, &cps);
      rc.begin(false, true, true);
      std::vector<int32_t> text = range(1, 30000);
      int k = 0;
      auto drafted = [&](int n, bool timed) {  // n rounds as the chooser names them: how many drafted
        int count = 0;
        for (int i = 0; i < n; ++i) {
          const RoundChoice r = rc.next(text, 0);
          const int accepted = r.drafter >= 0 && k++ % 3 < 2 ? 1 : 0;
          count += r.drafter >= 0;
          for (int t = 0; t <= accepted; ++t) text.push_back(7);
          rc.result(r, true, accepted, text, 0, true, 0, r.adaptive ? 1 : -1, nullptr, nullptr,
                    !timed ? 0.0 : r.adaptive ? 29.0 : r.drafter < 0 ? 12.7 : 0.0);
        }
        return count;
      };
      drafted(100, true);
      const int alone = drafted(96, true);
      rc.batched(true);
      std::vector<RoundCandidate> cands;
      rc.candidates(text, 0, &cands);
      bool engine_priced = !cands.empty();
      for (const RoundCandidate& c : cands)
        if (c.choice.drafter == 0 && !c.choice.adaptive)
          engine_priced = engine_priced && std::abs(c.solo_ms - costs[c.choice.index]) < 1e-9;
      const int shared = drafted(96, false);
      rc.batched(false);
      const int again = drafted(96, true);
      check(alone <= 96 * SpecController::kRetryShare + 1 && engine_priced && shared == 96 &&
                again <= 96 * SpecController::kRetryShare + 1,
            "  the same session among other sessions' rounds: priced at the engine's costs, a drafter's round every "
            "round (" + std::to_string(shared) + " of 96; alone before " + std::to_string(alone) + ", alone after " +
                std::to_string(again) + ")");
    }
  }

  // A session whose device cannot stop a drafter's adaptive round (seq_stops_on_device 0: a PLE store's host calls,
  // pageable K/V, no graphs): no adaptive round is chosen or offered, the controller's fixed widths run in its place;
  // told it can again, the adaptive round comes back.
  {
    const std::vector<int> widths = {0, 1, 3, 7};
    const std::vector<int> drafters = {-1, 0, 0, 0};
    const std::vector<double> costs = {10.0, 10.5, 11.0, 12.0};
    const std::vector<int> lk = {};
    const std::vector<std::vector<int>> cps = {{1, 3, 7}};
    RoundChooser rc;
    rc.configure(&widths, &drafters, &costs, &lk, nullptr, nullptr, &cps);
    rc.begin(false, true, true);
    check(rc.next({}, 0).adaptive, "stops on the device: the adaptive round");
    rc.stops_on_device(0, false);
    bool any_adaptive = false, drafted = false;
    std::vector<int32_t> text = range(1, 64);
    for (int i = 0; i < 40; ++i) {
      std::vector<RoundCandidate> cands;
      rc.candidates(text, 0, &cands);
      for (const RoundCandidate& c : cands) any_adaptive = any_adaptive || c.choice.adaptive;
      const RoundChoice r = rc.next(text, 0);
      any_adaptive = any_adaptive || r.adaptive;
      drafted = drafted || (r.drafter == 0 && r.width > 0);
      for (int t = 0; t <= r.width; ++t) text.push_back(7);
      rc.result(r, true, r.width, text, 0, true);
    }
    check(!any_adaptive && drafted, "cannot stop on the device: fixed widths only, the drafter's among them");
    rc.stops_on_device(0, true);
    check(rc.next(text, 0).adaptive, "  told it can again: the adaptive round");
  }

  // The stopper prices its checkpoints at the engine's live costs (RoundCosts at the round's context), keeping what
  // it learned; the stopper is fed a round's real time.
  {
    const std::vector<int> widths = {0, 1, 3, 7};
    const std::vector<int> drafters = {-1, 0, 0, 0};
    const std::vector<double> costs = {10.0, 10.5, 11.0, 12.0};
    const std::vector<int> lk = {};
    const std::vector<std::vector<int>> cps = {{1, 3, 7}};
    const std::vector<int> narrower = {-1, -1, 1, 2};
    RoundCosts engine;
    engine.reset(costs, 64, &narrower);
    RoundChooser rc;
    rc.configure(&widths, &drafters, &costs, &lk, nullptr, nullptr, &cps, nullptr, &engine);
    rc.begin(false, true, true);
    const flyx_stop_policy before = *rc.stop_policy(0);
    for (int k = 0; k < 60; ++k) {
      engine.observe(0, 64, 8.0);
      engine.observe(2, 64, 20.0);
    }
    RoundChoice launch;
    launch.drafter = 0;
    const flyx_stop_policy* live = rc.stop_policy_at(launch, 64);
    check(live && std::fabs(live->costs[1] - float(engine.cost(2, 64))) < 1e-3f &&
              std::fabs(live->costs[2] - float(engine.cost(3, 64))) < 1e-3f,
          "stop_policy_at: the checkpoints at the engine's learned costs (" + std::to_string(live->costs[1]) + " ms " +
              "for 3 drafts, " + std::to_string(engine.cost(2, 64)) + " learned)");
    check(std::memcmp(before.p_pos, live->p_pos, sizeof before.p_pos) == 0 && before.lambda == live->lambda &&
              before.w_bias == live->w_bias,
          "  what the stopper learned kept");
    const RoundChoice ad = rc.next(range(1, 64), 0);
    const float lam = rc.stop_policy(0)->lambda;
    rc.result(ad, true, 3, range(1, 68), 0, true, 0, 3, nullptr, nullptr, 25.0, true);
    check(ad.adaptive && rc.stop_policy(0)->lambda < lam && rc.stop_policy(0)->lambda > float(4.0 / 25.0),
          "  an adaptive round's real time (25 ms) pulls lambda toward 4/25 tok/ms");
  }

  // Given costs, the measured vectors are not read, which a layout move may be writing as another reply configures its
  // chooser: the same choices and the same stopper whatever they hold.
  {
    const std::vector<int> widths = {0, 1, 3, 7}, drafters = {-1, 0, 0, 0}, lk = {3, 7};
    const std::vector<double> load = {10.0, 10.5, 11.0, 12.0}, lookup_ms = {10.8, 11.9};
    const std::vector<double> other = {1.0, 900.0, 0.5, 70.0}, other_lookup = {500.0, 0.1};
    const std::vector<std::vector<int>> cps = {{1, 3, 7}};
    RoundCosts engine, engine_lookup;
    engine.reset(load, 64, nullptr, /*learns=*/false);
    engine_lookup.reset(lookup_ms, 64, nullptr, /*learns=*/false);
    RoundChooser a, b;
    a.configure(&widths, &drafters, &load, &lk, nullptr, &lookup_ms, &cps, nullptr, &engine, &engine_lookup);
    b.configure(&widths, &drafters, &other, &lk, nullptr, &other_lookup, &cps, nullptr, &engine, &engine_lookup);
    a.begin(true, true, true);
    b.begin(true, true, true);
    check(std::memcmp(a.stop_policy(0), b.stop_policy(0), sizeof(flyx_stop_policy)) == 0,
          "costs given: the stopper's are theirs, not the measured vectors'");
    std::vector<int32_t> text;
    for (int i = 0; i < 64; ++i) text.push_back(1 + i % 10);
    int unlike = 0, lookups = 0;
    for (int k = 0; k < 200; ++k) {
      const RoundChoice x = a.next(text, 0), y = b.next(text, 0);
      unlike += x.lookup != y.lookup || x.index != y.index || x.adaptive != y.adaptive;
      lookups += x.lookup;
      const int kept = k / 40 % 2 ? 0 : std::min(x.width, k % 9);
      for (int i = 0; i <= kept; ++i) text.push_back(k / 40 % 2 ? 100 + k : 1 + int(text.size()) % 10);
      a.result(x, true, kept, text, 0, true);
      b.result(y, true, kept, text, 0, true);
    }
    check(unlike == 0 && lookups > 10 && lookups < 190,
          "  and so is each of 200 choices, " + std::to_string(lookups) + " of them lookup rounds");
    std::FILE* trace = std::tmpfile();
    check(trace != nullptr, "open diagnostics for the engine's prices");
    if (trace) {
      engine.reset(load, 64);
      engine.observe(0, 64, 15.0);
      b.trace_to(trace);
      b.next(text, 0);
      b.trace_to(nullptr);
      std::rewind(trace);
      char line[8192];
      const auto event = std::fgets(line, sizeof(line), trace) ? nlohmann::json::parse(line) : nlohmann::json{};
      std::fclose(trace);
      check(event.contains("plans") && event["plans"][0]["load_ms"] == load[0] &&
                event["plans"][0]["cost_ms"] == engine.cost(0, int(text.size())) && engine.cost(0, 64) > load[0],
            "diagnostics distinguish the engine's initial price from its current estimate");
    }
  }

  // An adaptive round whose time taught the engine's costs (costs_learned: a sequential drafter's, or a full-width
  // parallel round) does not also scale the chooser's prices (Priced): counted once.  The costs of the Priced case
  // above, rounds at 29 ms by the clock where the load priced them at 16.4: with the time already the engine's, the
  // adaptive round every round, as with rounds the clock does not time.
  {
    const std::vector<int> widths = {0, 1, 2, 3, 5, 7};
    const std::vector<int> drafters = {-1, 0, 0, 0, 0, 0};
    const std::vector<double> costs = {12.7, 16.4, 20.3, 22.8, 29.3, 35.3};
    const std::vector<int> lk = {};
    const std::vector<std::vector<int>> cps = {{1, 2, 3, 5, 7}};
    RoundChooser rc;
    rc.configure(&widths, &drafters, &costs, &lk, nullptr, nullptr, &cps);
    rc.begin(false, true, true);
    std::vector<int32_t> text = range(1, 30000);
    int adaptive = 0;
    for (int i = 0, k = 0; i < 400; ++i) {
      const RoundChoice r = rc.next(text, 0);
      int accepted = 0;
      if (r.adaptive) {
        ++adaptive;
        accepted = k++ % 3 < 2 ? 1 : 0;
      }
      for (int t = 0; t <= accepted; ++t) text.push_back(7);
      rc.result(r, true, accepted, text, 0, true, 0, r.adaptive ? 1 : -1, nullptr, nullptr,
                r.adaptive ? 29.0 : r.drafter < 0 ? 12.7 : 0.0, r.adaptive);
    }
    check(adaptive == 400, "adaptive rounds whose time the engine's costs learned: Priced unscaled, every round (" +
                               std::to_string(adaptive) + " of 400)");
  }

  // A block drafter's adaptive rounds (FLYX_STOP_BLOCK) whose first checkpoint is 0, Qwen4-35B at 32K with DFlash2
  // (plain decoding 7.24 ms, 1, 2, 3 drafts 9.15, 10.53, 11.46 ms): checkpoint 0 is plain decoding's round with the
  // block drafted before the stop, priced at the load's costs and at the context's alike; a round that verified none
  // moves the stopper's throughput by the clock's time and teaches neither the controller's acceptance nor Priced.
  {
    const std::vector<int> widths = {0, 1, 2, 3, 5, 7};
    const std::vector<int> drafters = {-1, 0, 0, 0, 0, 0};
    const std::vector<double> costs = {7.24, 9.15, 10.53, 11.46, 13.1, 14.9};
    const std::vector<int> lk_widths = {};
    const std::vector<std::vector<int>> cps = {{0, 1, 2, 3, 5, 7}};
    RoundChooser rc;
    rc.configure(&widths, &drafters, &costs, &lk_widths, nullptr, nullptr, &cps);
    rc.begin(false, true, true);
    const flyx_stop_policy* sp = rc.stop_policy(0);
    const double want = 9.15 - (11.46 - 9.15) / 2;
    check(sp && sp->n_buckets == 6 && sp->widths[0] == 0 && std::fabs(sp->costs[0] - want) < 1e-3 &&
              sp->costs[0] > 7.24f && sp->costs[0] < sp->costs[1],
          "checkpoint 0 priced with the drafted block, above plain decoding and below one draft (" +
              std::to_string(sp ? sp->costs[0] : 0.f) + ")");
    RoundChoice launch;
    launch.drafter = 0;
    const flyx_stop_policy* at = rc.stop_policy_at(launch, 32768);
    check(at && std::fabs(at->costs[0] - want) < 1e-3, "stop_policy_at: checkpoint 0 priced the same way");

    std::vector<int32_t> text = range(1, 32768);
    const RoundChoice ch = rc.next(text, 0);
    check(ch.adaptive && ch.drafter == 0, "the block drafter's adaptive round");
    std::vector<RoundCandidate> before, after;
    rc.candidates(text, 0, &before);
    const float lam = rc.stop_policy(0)->lambda;
    const flyx_stop_policy pol = *rc.stop_policy(0);
    const float hp[FLYX_MAX_ROWS] = {0.2f, 0.2f, 0.2f, 0.2f, 0.2f, 0.2f, 0.2f};
    const float hm[FLYX_MAX_ROWS] = {0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
    std::vector<int32_t> grown = text;
    grown.push_back(7);
    rc.result(ch, true, 0, grown, 0, true, 0, 0, hp, hm, 8.4);
    const flyx_stop_policy& now = *rc.stop_policy(0);
    check(now.lambda < lam && now.lambda > float(1.0 / 8.4),
          "a stop at 0: the stopper's lambda learns one token over the round's real time (" +
              std::to_string(now.lambda) + " from " + std::to_string(lam) + ")");
    check(std::memcmp(pol.p_pos, now.p_pos, sizeof pol.p_pos) == 0 && pol.w_bias == now.w_bias &&
              pol.w_margin == now.w_margin && pol.w_logit_p == now.w_logit_p,
          "a stop at 0: no draft's acceptance or the head's calibration learned");
    for (int i = 0; i < 20; ++i) rc.result(ch, true, 0, grown, 0, true, 0, 0, hp, hm, 8.4);
    rc.candidates(text, 0, &after);
    bool same = before.size() == after.size();
    for (size_t i = 0; same && i < before.size(); ++i)
      same = before[i].choice.index == after[i].choice.index && before[i].expected_tokens == after[i].expected_tokens &&
             before[i].solo_ms == after[i].solo_ms;
    check(same, "stops at 0: the controller's expected tokens and prices unchanged (no draft tested, no plan's work)");
    // A stop that verified one draft and had it rejected does teach the controller, so the check above has teeth.
    for (int i = 0; i < 20; ++i) rc.result(ch, true, 0, grown, 0, true, 0, 1, hp, hm, 9.3);
    rc.candidates(text, 0, &after);
    bool moved = false;
    for (size_t i = 0; i < before.size() && i < after.size(); ++i)
      moved |= before[i].expected_tokens != after[i].expected_tokens;
    check(moved, "stops at 1 rejected: the controller learns the drafter's acceptance");
    // Nor do the engine's costs learn a fixed plan's from a block drafter's adaptive round short of its full width (it
    // paid its whole block): at 0 or 3 drafts of 7 no plan's cost, at 7 the plan of 7's.
    const RoundChoice zero{false, 5, 7, 0, true};
    struct BlockModel final : interfaces::Model {
      flyx_model_desc d{};
      const flyx_model_desc& desc() const override { return d; }
      int drafters() const override { return 1; }
      const char* drafter_name(int) const override { return "dflash2"; }
      const char* drafter() const override { return "dflash2"; }
      std::vector<int> draft_widths(int) const override { return {1, 2, 3, 5, 7}; }
      std::vector<int> adaptive_checkpoints(int) const override { return {0, 1, 2, 3, 5, 7}; }
      flyx_stop_mode stop_mode(int) const override { return FLYX_STOP_BLOCK; }
      int block_drafts(int) const override { return 7; }
      int trained_ctx() const override { return 0; }
      kv_storage::KvFormat default_kv_format() const override { return kv_storage::KvFormat::binary16; }
      std::vector<flyx_node> prefill_program() const override { return {}; }
      std::vector<flyx_node> round_program(int, int, bool) const override { return {}; }
    } block_model;
    check(!zero.measures_fixed_cost(block_model, 0) && !zero.measures_fixed_cost(block_model, 3) &&
              zero.measures_fixed_cost(block_model, 7),
          "a block drafter's adaptive round measures a fixed plan only at its full width");
  }

  // While a drafter's device-side adaptive stopper is active, unlearned wider chains within its reach
  // (<= max_width()) do not trigger forced fixed-width wider_probe rounds (which would drop out of the adaptive
  // CUDA graph and capture extra fixed graphs); once device stopping is off, wider_probe still runs as before,
  // and chains wider than max_width() remain eligible for wider_probe.
  {
    const std::vector<int> widths = {0, 1, 2, 3, 5, 7, 15};
    const std::vector<int> drafters = {-1, 0, 0, 0, 0, 0, 0};
    // Steep unlearned prior so controller prefers w=1 initially, while w=2..7 stay unlearned in RoundCosts.
    const std::vector<double> costs = {6.0, 7.5, 13.0, 18.0, 28.0, 38.0, 78.0};
    const std::vector<int> lk_widths = {};
    const std::vector<std::vector<int>> cps = {{0, 1, 2, 3, 5, 7}};
    const std::vector<int> narrower = {-1, -1, 1, 2, 3, 4, 5};
    RoundCosts engine;
    engine.reset(costs, 64, &narrower);
    RoundChooser rc;
    rc.configure(&widths, &drafters, &costs, &lk_widths, nullptr, nullptr, &cps, nullptr, &engine);
    rc.begin(false, true, true);
    std::vector<int32_t> text = range(1, 4096);
    int non_adaptive = 0;
    for (int i = 0; i < 60; ++i) {
      const RoundChoice r = rc.next(text, 0);
      if (!r.adaptive) ++non_adaptive;
      text.push_back(7);
      text.push_back(8);
      // Simulate block drafter stopping at checkpoint 1 (never teaches RoundCosts::learned for w=2..7).
      rc.result(r, true, 1, text, 0, true, 0, r.adaptive ? 1 : -1, nullptr, nullptr, 8.0, false);
    }
    check(non_adaptive == 0, "adaptive active: no forced fixed wider_probe rounds within stopper reach (" +
                                 std::to_string(non_adaptive) + " non-adaptive of 60)");
    // Disabling device stopping re-enables wider_probe for unlearned fixed widths.
    rc.stops_on_device(0, false);
    bool probed_w2 = false;
    for (int i = 0; i < 32; ++i) {
      const RoundChoice r = rc.next(text, 0);
      if (!r.adaptive && r.width == 2) probed_w2 = true;
      text.push_back(7);
      text.push_back(8);
      rc.result(r, true, std::min(1, r.width), text, 0, true);
    }
    check(probed_w2, "stops_on_device(false): wider_probe still probes unlearned wider fixed chain (w=2)");

    // Widths past max_width() (w=15 > 7) still trigger wider_probe when best is w=7 with high acceptance.
    // Alternate acc=7 (even rounds: tests & accepts pos 6, advancing rounds_[0][6]) and acc=4 (odd rounds: resets
    // run_drafter_ to -1), so any w=15 choice on an even round comes strictly from wider_probe, not run widening.
    const std::vector<double> flat_costs = {6.0, 7.0, 8.0, 9.0, 10.5, 11.5, 40.0};
    RoundCosts engine2;
    engine2.reset(flat_costs, 64, &narrower);
    RoundChooser rc2;
    rc2.configure(&widths, &drafters, &flat_costs, &lk_widths, nullptr, nullptr, &cps, nullptr, &engine2);
    rc2.begin(false, true, true);
    std::vector<int32_t> text2 = range(1, 4096);
    bool probed_w15 = false;
    for (int i = 0; i < 40; ++i) {
      const RoundChoice r = rc2.next(text2, 0);
      if (i % 2 == 0 && !r.adaptive && r.width == 15) probed_w15 = true;
      const int use_acc = (i % 2 == 0) ? 7 : 4;
      for (int t = 0; t <= use_acc; ++t) text2.push_back(7);
      rc2.result(r, true, std::min(use_acc, r.width), text2, 0, true, 0, r.adaptive ? 7 : -1, nullptr, nullptr, 11.5,
                 false);
    }
    check(probed_w15, "widths past stopper max_width() (w=15 > 7) remain eligible for wider_probe");
  }

  // warm_lookup() before configure()/begin() preserves exact lookup proposals after the first generated token.
  {
    std::vector<int32_t> prompt = passage;
    append(&prompt, filler);
    append(&prompt, passage, 0, LookupDrafter::kMinN);  // ends right before the first generated token
    std::vector<int32_t> after_first = prompt;
    after_first.push_back(passage[LookupDrafter::kMinN]);  // first generated token completes a 7-gram repeat

    RoundChooser cold, warm;
    warm.warm_lookup(prompt);  // called before configure()/begin(), as during a fresh session's first prefill
    cold.configure(&kWidths, &kDrafters, &kCost, &kLookupWidths);
    warm.configure(&kWidths, &kDrafters, &kCost, &kLookupWidths);
    cold.begin(true);
    warm.begin(true);

    const RoundChoice rc_cold = cold.next(after_first, 0);
    const RoundChoice rc_warm = warm.next(after_first, 0);
    check(rc_warm.lookup == rc_cold.lookup && rc_warm.width == rc_cold.width && warm.drafts() == cold.drafts() &&
              rc_warm.lookup && !warm.drafts().empty(),
          "warm_lookup() before configure()/begin() matches lazy sync proposals exactly");
  }

  // Issue #80: a drafter repeatedly rejected at position 0 must not have unobserved tail positions inflated to p=1
  // under UCB, nor launch paired consecutive probes while a probe is already in flight (lag=1, two rounds in flight).
  {
    // 1) Unobserved tail positions after position-0 rejections stay bounded in both chains and trees.
    const std::vector<int> tw = {0, 1, 15, 15}, td = {-1, 0, 0, 0}, tt = {0, 0, 0, 7};
    const std::vector<double> tc = {6.3, 9.0, 11.5, 12.0};
    SpecController sc;
    sc.reset(&tw, &td, &tc, &tt);
    for (int k = 0; k < 5; ++k) {
      sc.commit(2, 100);
      sc.observe(2, 0);
    }
    const double ucb1 = sc.expected_tokens(0, 1, true);
    const double ucb15 = sc.expected_tokens(0, 15, true);
    const double ucb_tree = sc.round_tokens(3, true);
    check(ucb1 > 1.3 && ucb1 < 2.0 && ucb15 < 3.0 && ucb_tree < 4.0,
          "5 pos-0 rejections keep 15-draft chain and tree UCB bounded (w1=" + std::to_string(ucb1) +
              ", w15=" + std::to_string(ucb15) + ", tree=" + std::to_string(ucb_tree) + ")");

    // 2) Two-drafter 2-in-flight (lag=1) workload from #80: drafter 0 high acceptance, drafter 1 rejected at pos 0.
    const std::vector<int> w_both = {0, 1, 3, 5, 7, 15, 3, 7, 15};
    const std::vector<int> d_both = {-1, 0, 0, 0, 0, 0, 1, 1, 1};
    const std::vector<double> c_both = {6.3, 6.65, 8.5, 9.9, 10.7, 14.4, 9.5, 10.3, 11.5};
    const std::vector<int> w_d0(w_both.begin(), w_both.begin() + 6);
    const std::vector<int> d_d0(d_both.begin(), d_both.begin() + 6);
    const std::vector<double> c_d0(c_both.begin(), c_both.begin() + 6);
    const std::array<double, 15> p_d0 = {0.88, 0.85, 0.82, 0.80, 0.78, 0.75, 0.72, 0.70,
                                         0.70, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70};
    const std::array<double, 15> p_d1_bad = {0.12, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50,
                                             0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50};
    const std::array<double, 15> p_d1_good = {0.92, 0.90, 0.88, 0.86, 0.84, 0.82, 0.80, 0.78,
                                              0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75};
    auto sim_lag1 = [&](const std::vector<int>& ws, const std::vector<int>& ds, const std::vector<double>& cs,
                        int rounds, int switch_at, uint64_t seed, int* d1_rounds, int* dd_pairs, int* d1_after) {
      RoundChooser rc;
      rc.configure(&ws, &ds, &cs, nullptr);
      rc.begin(false, false, false);
      decode_sim::Rng rng{seed};
      std::vector<int32_t> tok = range(1, 32);
      std::vector<std::pair<RoundChoice, int>> pending;
      double tokens = 0.0, ms = 0.0;
      int prev_d = -1;
      *d1_rounds = *dd_pairs = *d1_after = 0;
      for (int t = 0; t < rounds; ++t) {
        const RoundChoice r = rc.next(tok, static_cast<int>(pending.size()));
        if (r.drafter == 1) {
          ++*d1_rounds;
          if (prev_d == 1) ++*dd_pairs;
        }
        prev_d = r.drafter;
        pending.push_back({r, t});
        if (pending.size() > 1) {
          const auto [done, t_done] = pending.front();
          pending.erase(pending.begin());
          int acc = 0;
          if (done.drafter >= 0) {
            const auto& probs = done.drafter == 0 ? p_d0 : (switch_at >= 0 && t_done >= switch_at ? p_d1_good : p_d1_bad);
            while (acc < done.width && acc < 15 && rng.uniform() < probs[size_t(acc)]) ++acc;
          }
          rc.result(done, true, acc, tok, static_cast<int>(pending.size()), true);
          tokens += acc + 1;
          ms += cs[done.index];
          if (done.drafter == 1 && switch_at >= 0 && t_done >= switch_at) ++*d1_after;
        }
      }
      return tokens / ms * 1000.0;
    };
    int d1_cnt = 0, dd_cnt = 0, d1_after = 0, unused1 = 0, unused2 = 0, unused3 = 0;
    const double tps_d0 = sim_lag1(w_d0, d_d0, c_d0, 4000, -1, 17, &unused1, &unused2, &unused3);
    const double tps_both = sim_lag1(w_both, d_both, c_both, 4000, -1, 17, &d1_cnt, &dd_cnt, &d1_after);
    const double d1_share = double(d1_cnt) / 4000.0;
    const double dd_share = double(dd_cnt) / std::max(1, d1_cnt);
    check(d1_share < 0.05 && dd_share < 0.05 && tps_both >= 0.96 * tps_d0,
          "issue #80 (lag=1): poor drafter stays bounded without paired DD probes (D2=" +
              std::to_string(d1_share * 100.0) + "%, DD=" + std::to_string(dd_share * 100.0) + "%, both=" +
              std::to_string(tps_both) + " vs d0=" + std::to_string(tps_d0) + " tok/s)");

    // 3) Regime switch (lag=1): drafter 1 recovers quickly once it becomes faster than drafter 0.
    int sw_d1 = 0, sw_dd = 0, sw_after = 0;
    const double tps_sw = sim_lag1(w_both, d_both, c_both, 2000, 1000, 29, &sw_d1, &sw_dd, &sw_after);
    check(sw_after >= 750 && tps_sw > tps_d0,
          "issue #80 regime switch (lag=1): drafter 1 takes over when it beats drafter 0 (" +
              std::to_string(sw_after) + "/1000 after switch, " + std::to_string(tps_sw) + " tok/s)");

    // 4) In-flight probe guard suppresses consecutive probes while one is pending, and releases cleanly on
    //    unobserved results (!emitted, !learn, actual_width==0) so the drafter is never permanently locked out.
    RoundChooser guard_rc;
    guard_rc.configure(&w_both, &d_both, &c_both, nullptr);
    guard_rc.begin(false, false, false);
    const std::vector<int32_t> tok = range(1, 32);
    // Prime both drafters: drafter 0 accepted, drafter 1 rejected at position 0.
    for (int k = 0; k < 2; ++k) {
      const RoundChoice r = guard_rc.next(tok, 0);
      guard_rc.result(r, true, r.drafter == 0 ? r.width : 0, tok, 0, true);
    }
    // Advance until drafter 1 is probed again; while that probe is in flight (in_flight=1), next() must pick drafter 0.
    RoundChoice probe{};
    bool saw_probe = false;
    for (int k = 0; k < 120; ++k) {
      const RoundChoice r = guard_rc.next(tok, 0);
      if (r.drafter == 1) {
        probe = r;
        saw_probe = true;
        break;
      }
      guard_rc.result(r, true, 5, tok, 0, true);
    }
    const RoundChoice while_pending = guard_rc.next(tok, 1);
    check(saw_probe && while_pending.drafter == 0,
          "in-flight probe of drafter 1 suppresses a second consecutive probe (got drafter " +
              std::to_string(while_pending.drafter) + ")");
    // Release both in-flight rounds without learning (!emitted / !learn) and confirm drafter 1 can be probed again.
    guard_rc.result(probe, false, 0, tok, 1, true);
    guard_rc.result(while_pending, true, 0, tok, 0, false);
    bool probed_again = false;
    for (int k = 0; k < 120 && !probed_again; ++k) {
      const RoundChoice r = guard_rc.next(tok, 0);
      if (r.drafter == 1) probed_again = true;
      guard_rc.result(r, true, r.drafter == 0 ? 5 : 0, tok, 0, true);
    }
    check(probed_again, "releasing unlearned/unemitted in-flight probes does not lock out a drafter");
  }

  // What a decode layout's rounds are rated by (SpecController::layout_tokens): the guess before the engine's sessions
  // saw any, then what they saw, below the guess too.
  {
    SharedTokens fresh, accepting, rejecting;
    const double guess = SpecController::layout_tokens(fresh, 0, 15);
    for (int k = 0; k < 4000; ++k) {
      accepting.add_accepted(0, 15, 15);
      rejecting.add_accepted(0, 15, 0);
    }
    const double high = SpecController::layout_tokens(accepting, 0, 15),
                 low = SpecController::layout_tokens(rejecting, 0, 15);
    check(SpecController::layout_tokens(fresh, -1, 15) == 1.0 && SpecController::layout_tokens(fresh, 0, 0) == 1.0,
          "layout tokens: plain decoding gives one");
    check(guess > 2.0 && guess < 8.0 && high > 15.0 && low < 1.1,
          "layout tokens: the guess (" + std::to_string(guess) + "), every draft accepted (" + std::to_string(high) +
              "), none (" + std::to_string(low) + ")");
  }

  // Run-widening and wider_probe exponential backoff across losing (Regime B), 2-in-flight pipelined, regime-flip,
  // winning (Regime A), and unlearned-cost/layout-changed workloads.
  {
    const std::vector<int> widths = {0, 1, 3, 5, 7, 15};
    const std::vector<int> drafters = {-1, 0, 0, 0, 0, 0};
    const std::vector<double> steep_costs = {12.7, 13.5, 14.4, 14.8, 15.2, 20.5};  // +35% for stretched w=15
    const std::vector<double> cheap_costs = {10.0, 10.4, 10.8, 11.2, 11.5, 13.0};  // +13% for stretched w=15
    const std::vector<int> lk = {};
    const std::vector<std::vector<int>> cps = {{0, 1, 3, 5, 7}};
    const std::vector<int> trained = {7};
    const std::vector<int> narrower = {-1, -1, 1, 2, 3, 4};
    const std::vector<int32_t> tok = range(1, 64);

    // 1) Regime B (losing wider width): exponential backoff 16 -> 32 -> 64 -> 128 -> 128, and immediate reset on begin().
    {
      RoundChooser rc;
      rc.configure(&widths, &drafters, &steep_costs, &lk, nullptr, nullptr, &cps, nullptr, nullptr, nullptr,
                   &trained);
      rc.begin(false, true, true);
      const RoundChoice r0 = rc.next(tok, 0);
      rc.result(r0, true, 7, tok, 0, true, 0, r0.adaptive ? 7 : -1);
      const RoundChoice init_wide = rc.next(tok, 0);
      check(!init_wide.adaptive && init_wide.width == 15,
            "Regime B: first w=7 run widens to fixed w=15 to measure it");
      rc.result(init_wide, true, 7, tok, 0, true);
      std::vector<int> gaps;
      int skipped = 0;
      for (int step = 0; step < 600 && gaps.size() < 5; ++step) {
        const RoundChoice r = rc.next(tok, 0);
        if (!r.adaptive && r.width == 15) {
          gaps.push_back(skipped);
          skipped = 0;
          rc.result(r, true, 7, tok, 0, true);
        } else {
          ++skipped;
          rc.result(r, true, 7, tok, 0, true, 0, r.adaptive ? 7 : -1);
        }
      }
      const std::vector<int> want = {RoundChooser::kRunProbe, 2 * RoundChooser::kRunProbe, 4 * RoundChooser::kRunProbe,
                                     RoundChooser::kRunProbeMax, RoundChooser::kRunProbeMax};
      check(gaps == want, "Regime B: losing wider width backs off 16 -> 32 -> 64 -> 128 -> 128");

      // Session reset (begin()) resets backoff back to base interval immediately.
      rc.begin(false, true, true);
      const RoundChoice b0 = rc.next(tok, 0);
      rc.result(b0, true, 7, tok, 0, true, 0, b0.adaptive ? 7 : -1);
      const RoundChoice b_wide = rc.next(tok, 0);
      rc.result(b_wide, true, 7, tok, 0, true);
      int after_reset = 0;
      for (int step = 0; step < 40; ++step) {
        const RoundChoice r = rc.next(tok, 0);
        if (!r.adaptive && r.width == 15) break;
        ++after_reset;
        rc.result(r, true, 7, tok, 0, true, 0, r.adaptive ? 7 : -1);
      }
      check(!b_wide.adaptive && b_wide.width == 15 && after_reset == RoundChooser::kRunProbe,
            "Regime B: begin() resets run backoff back to kRunProbe (" + std::to_string(after_reset) + ")");
    }

    // 2) Regime B with 2-in-flight pipelining (lag=1): backoff probes never double-launch while one is in flight.
    {
      RoundChooser rc;
      rc.configure(&widths, &drafters, &steep_costs, &lk, nullptr, nullptr, &cps, nullptr, nullptr, nullptr,
                   &trained);
      rc.begin(false, true, true);
      std::vector<RoundChoice> pending;
      for (int step = 0; step < 8; ++step) {
        while (pending.size() < 2) pending.push_back(rc.next(tok, static_cast<int>(pending.size())));
        const RoundChoice done = pending.front();
        pending.erase(pending.begin());
        rc.result(done, true, 7, tok, static_cast<int>(pending.size()), true, 0, done.adaptive ? 7 : -1);
      }
      int wide_probes = 0, consecutive_wide = 0;
      bool prev_wide = !pending.empty() && !pending.back().adaptive && pending.back().width == 15;
      for (int step = 0; step < 400; ++step) {
        while (pending.size() < 2) {
          const RoundChoice r = rc.next(tok, static_cast<int>(pending.size()));
          const bool is_wide = !r.adaptive && r.width == 15;
          if (is_wide) {
            ++wide_probes;
            if (prev_wide) ++consecutive_wide;
          }
          prev_wide = is_wide;
          pending.push_back(r);
        }
        const RoundChoice done = pending.front();
        pending.erase(pending.begin());
        rc.result(done, true, 7, tok, static_cast<int>(pending.size()), true, 0, done.adaptive ? 7 : -1);
      }
      check(consecutive_wide == 0 && wide_probes >= 4 && wide_probes <= 6,
            "Regime B (2-in-flight): zero paired wide probes and exponential backoff (" +
                std::to_string(wide_probes) + " probes, " + std::to_string(consecutive_wide) +
                " paired in 400 rounds)");
    }

    // 3) Regime flip: after backing off to 64, acceptance jumps on the backoff probe -> immediate recovery & reset to 16.
    {
      RoundChooser rc;
      rc.configure(&widths, &drafters, &steep_costs, &lk, nullptr, nullptr, &cps, nullptr, nullptr, nullptr,
                   &trained);
      rc.begin(false, true, true);
      const RoundChoice r0 = rc.next(tok, 0);
      rc.result(r0, true, 7, tok, 0, true, 0, r0.adaptive ? 7 : -1);
      const RoundChoice init_w = rc.next(tok, 0);
      rc.result(init_w, true, 7, tok, 0, true);
      int failed_probes = 0;
      for (int step = 0; step < 100 && failed_probes < 2; ++step) {
        const RoundChoice r = rc.next(tok, 0);
        if (!r.adaptive && r.width == 15) {
          ++failed_probes;
          rc.result(r, true, 7, tok, 0, true);
        } else {
          rc.result(r, true, 7, tok, 0, true, 0, r.adaptive ? 7 : -1);
        }
      }
      int skipped_before_flip = 0;
      RoundChoice flip_probe{};
      for (int step = 0; step < 100; ++step) {
        const RoundChoice r = rc.next(tok, 0);
        if (!r.adaptive && r.width == 15) {
          flip_probe = r;
          break;
        }
        ++skipped_before_flip;
        rc.result(r, true, 7, tok, 0, true, 0, r.adaptive ? 7 : -1);
      }
      check(failed_probes == 2 && skipped_before_flip == 4 * RoundChooser::kRunProbe && flip_probe.width == 15,
            "Regime flip setup: backed off to 64 before regime flip (" + std::to_string(skipped_before_flip) + ")");
      rc.result(flip_probe, true, 14, tok, 0, true);  // 15 tok / 20.5 ms >> 8 tok / 15.2 ms
      const RoundChoice hold = rc.next(tok, 0);
      check(!hold.adaptive && hold.width == 15,
            "Regime flip: winning backoff probe immediately holds fixed w=15");
      // Flip back to losing w=15 until runs_pay() becomes false again, then verify backoff reset to kRunProbe (16).
      rc.result(hold, true, 14, tok, 0, true);
      int gap_after_flip = 0;
      bool stopped_widening = false;
      for (int step = 0; step < 80; ++step) {
        const RoundChoice r = rc.next(tok, 0);
        if (!r.adaptive && r.width == 15) {
          if (stopped_widening) break;
          rc.result(r, true, 7, tok, 0, true);
        } else {
          rc.result(r, true, 7, tok, 0, true, 0, r.adaptive ? 7 : -1);
          std::vector<RoundCandidate> next_cands;
          rc.candidates(tok, 0, &next_cands);
          const bool widens_now = !next_cands.empty() && !next_cands.front().choice.adaptive &&
                                  next_cands.front().choice.width == 15;
          if (!widens_now) {
            stopped_widening = true;
            ++gap_after_flip;
          } else if (stopped_widening) {
            ++gap_after_flip;
          }
        }
      }
      check(stopped_widening && gap_after_flip == RoundChooser::kRunProbe,
            "Regime flip: backoff interval reset cleanly to kRunProbe (" + std::to_string(gap_after_flip) + ")");
    }

    // 4) Regime A (winning wider width): widens immediately and holds w=15 with zero extra lag.
    {
      RoundChooser rc;
      rc.configure(&widths, &drafters, &cheap_costs, &lk, nullptr, nullptr, &cps, nullptr, nullptr, nullptr,
                   &trained);
      rc.begin(false, true, true);
      const RoundChoice first = rc.next(tok, 0);
      rc.result(first, true, 7, tok, 0, true, 0, first.adaptive ? 7 : -1);
      int wide_held = 0;
      for (int step = 0; step < 20; ++step) {
        const RoundChoice r = rc.next(tok, 0);
        if (!r.adaptive && r.width == 15) ++wide_held;
        rc.result(r, true, 14, tok, 0, true, 0, r.adaptive ? 7 : -1);
      }
      const RoundChoice break_r = rc.next(tok, 0);
      rc.result(break_r, true, 4, tok, 0, true);
      const RoundChoice adapt_r = rc.next(tok, 0);
      rc.result(adapt_r, true, 6, tok, 0, true, 0, adapt_r.adaptive ? 7 : -1);
      const RoundChoice reenter = rc.next(tok, 0);
      check(wide_held == 20 && adapt_r.adaptive && !reenter.adaptive && reenter.width == 15,
            "Regime A: winning wider width stays on w=15 and re-enters on the very first w=7 run (" +
                std::to_string(wide_held) + "/20)");
    }

    // 5) wider_probe respects RoundChooser's !runs_pay() backoff even when RoundCosts stays unlearned / resets.
    {
      RoundCosts engine;
      engine.reset(steep_costs, 64, &narrower);
      RoundChooser rc;
      rc.configure(&widths, &drafters, &steep_costs, &lk, nullptr, nullptr, &cps, nullptr, &engine,
                   nullptr, &trained);
      rc.begin(false, true, true);
      const RoundChoice r0 = rc.next(tok, 0);
      rc.result(r0, true, 7, tok, 0, true, 0, r0.adaptive ? 7 : -1);
      const RoundChoice init_w = rc.next(tok, 0);
      rc.result(init_w, true, 7, tok, 0, true);  // untimed: engine.learned(w=15) remains false
      std::vector<int> gaps;
      int skipped = 0;
      for (int step = 0; step < 140 && gaps.size() < 3; ++step) {
        if (step > 0 && step % 20 == 0) engine.layout_changed();
        const RoundChoice r = rc.next(tok, 0);
        if (!r.adaptive && r.width == 15) {
          gaps.push_back(skipped);
          skipped = 0;
          rc.result(r, true, 7, tok, 0, true);
        } else {
          ++skipped;
          rc.result(r, true, 7, tok, 0, true, 0, r.adaptive ? 7 : -1);
        }
      }
      const std::vector<int> want = {RoundChooser::kRunProbe, 2 * RoundChooser::kRunProbe, 4 * RoundChooser::kRunProbe};
      check(gaps == want,
            "wider_probe respects !runs_pay() exponential backoff even across unlearned costs and layout_changed()");
    }
  }

  return flyx::test::finish("chooser_test");
}
