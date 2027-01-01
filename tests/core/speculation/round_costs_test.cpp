// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// RoundCosts (core/speculation/round_costs.h): what a round costs at a context, the load's timings first, then the
// rounds read; and the controller choosing by it: a drafter's rounds that grow dear at a long context give way to
// plain decoding there, and win again at a short one; a tree priced from its chain and kept dear across layout changes
// where the clock found it so.  No model.
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "core/speculation/controller.h"
#include "core/speculation/round_costs.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

bool near(double got, double want, double rel) { return std::fabs(got - want) <= rel * want; }
std::string ms(double v) { return std::to_string(v) + " ms"; }

void the_load_first() {
  RoundCosts c;
  c.reset({10.0, 12.0}, 64);
  check(c.size() == 2 && c.cost(0, 64) == 10.0 && c.cost(0, 35000) == 10.0 && c.cost(1, 35000) == 12.0,
        "before any round is read: the load's cost at every context (" + ms(c.cost(1, 35000)) + ")");
  c.observe(0, 1064, 15.0);
  c.layout_changed();
  c.reset({11.0}, 64);
  check(c.size() == 1 && !c.learned(0) && c.cost(0, 35000) == 11.0,
        "a new load clears the previous layout's measured growth");
}

void learned_at_the_context() {
  RoundCosts c;
  c.reset({10.0, 12.0}, 64);
  for (int k = 0; k < 40; ++k) c.observe(1, 35000, 30.0);
  check(near(c.cost(1, 35000), 30.0, 0.05), "rounds read at 35000 tokens: their cost there (" +
                                                 ms(c.cost(1, 35000)) + ")");
  check(near(c.cost(1, 100), 12.0, 0.10), "  at a short context still the load's (" + ms(c.cost(1, 100)) + ")");
  check(c.cost(0, 35000) == 10.0, "  another round's cost unmoved (" + ms(c.cost(0, 35000)) + ")");
  for (int k = 0; k < 150; ++k) c.observe(1, 35000, 14.0);
  check(near(c.cost(1, 35000), 14.0, 0.10), "  dearer rounds forgotten as cheaper ones are read (" +
                                                 ms(c.cost(1, 35000)) + ")");
}

// #783: the load underpriced the drafted round. Two short replies teach its cost, then the next reply
// starts far beyond the contexts the clock has seen. Only a fresh controller owes the drafter a first try.
void short_replies_before_a_long_prompt(bool publish) {
  const std::vector<int> widths = {0, 7}, drafters = {-1, 0};
  const std::vector<double> load = {10.9, 12.7};
  RoundCosts costs;
  costs.reset(load, 64);
  SharedTokens tokens;
  tokens.resize(widths.size());
  SpecController spec;
  spec.reset(&widths, &drafters, &load, nullptr, &tokens, &costs);
  for (int reply = 0; reply < 2; ++reply) {
    spec.clear_in_flight();
    for (int k = 0; k < 100; ++k) {
      const int ctx = 168 + 5 * k;
      spec.commit(1, ctx);
      spec.observe(1, 4);
      if (k) costs.observe(1, ctx, 18.3);
    }
  }
  constexpr int start = 15633;
  spec.clear_in_flight();
  check(spec.preview(start) == 1, "the same session drafts from the start of a long reply");
  if (publish) spec.reset(&widths, &drafters, &load, nullptr, &tokens, &costs);
  spec.commit(1, start);
  spec.observe(1, 4);
  check(near(costs.cost(1, start), 18.3, 0.1), "short replies correct the load's price at 16K (" +
                                                  ms(costs.cost(1, start)) + ")");
  check(spec.preview(start + 5) == 1, "after short replies the drafter still wins beyond its first try at 16K (" +
                                        ms(costs.cost(1, start)) + ")");
  if (publish) {
    costs.layout_changed();
    check(spec.preview(start + 5) == 1, "a layout change does not turn short timings into a long-context penalty (" +
                                          ms(costs.cost(1, start)) + ")");
  }
  costs.observe(1, start, 18.8);
  if (publish)
    check(near(costs.cost(1, start), 18.8, 0.05), "the first long timing sets the price after a publish (" +
                                                     ms(costs.cost(1, start)) + ")");
  else
    check(near(costs.cost(1, start), 18.8, 0.1), "the first long timing with the short history still in the fit (" +
                                                    ms(costs.cost(1, start)) + ")");
  spec.clear_in_flight();
  check(spec.preview(23378) == 1, "the drafter still wins at the next longer prompt");
}

// Hold the price flat past the last timing, including after a layout change.
void beyond_the_contexts_read() {
  RoundCosts c;
  c.reset({10.0}, 64);
  for (int i = 0; i < 40; ++i) c.observe(0, 564, 15.0);
  const auto growth = [&] { return c.cost(0, 20564) - c.cost(0, 564); };
  check(growth() == 0.0, "no extrapolation beyond the last timing (" + ms(growth()) + ")");
  c.layout_changed();
  check(growth() == 0.0, "  also after a layout change (" + ms(growth()) + ")");
  const double limit = RoundCosts::kClip * c.cost(0, 20564);
  c.observe(0, 20564, 30.0);
  check(limit < 30.0 && near(c.cost(0, 20564), limit, 0.05), "  the first long reading is clipped to the prior");
  for (int i = 0; i < 4; ++i) c.observe(0, 20564, 30.0);
  check(near(c.cost(0, 20564), 30.0, 0.05), "  repeated long readings teach growth (" + ms(c.cost(0, 20564)) + ")");

  // The old layout saw a long context. The new one has only short timings: its correction must not
  // grow over the old layout's whole span, nor erase the growth the long timing established.
  c.layout_changed();
  const auto middle = [&] { return c.cost(0, 10564) - c.cost(0, 564); };
  const double before = middle();
  for (int i = 0; i < 10; ++i) c.observe(0, 564, 15.0);
  check(near(middle(), before, 1e-9), "  short timings keep the previous layout's growth at 10K (" +
                                           ms(middle()) + ")");
  c.layout_changed();
  check(before > 8.0 && near(middle(), before, 1e-9),
        "  short timings and a second publish still keep the earlier growth at 10K (" + ms(middle()) + ")");
}

// Reading one width more often than another cannot change the difference between their priors.
void widths_read_at_different_rates() {
  RoundCosts c;
  const std::vector<int> narrower = {-1, 0};
  c.reset({10.0, 11.0}, 64, &narrower);
  for (int i = 0; i < 10; ++i) {
    c.observe(0, 16064, 20.0);
    c.observe(1, 16064, 21.0);
  }
  c.layout_changed();
  for (int i = 0; i < 100; ++i) c.observe(0, 16064, 20.0);
  check(near(c.cost(1, 16064), 21.0, 0.01), "the wider chain counts context growth once (" +
                                                 ms(c.cost(1, 16064)) + ")");
  c.observe(1, 16064, 21.0);
  check(near(c.cost(1, 16064), 21.0, 0.01), "  also after the first wider reading (" + ms(c.cost(1, 16064)) + ")");

  // Only the narrower width ran in the next layout, at 4K on the same cost curve. Its shorter
  // retained range must not turn the wider width's 4K-to-16K growth into a surcharge.
  c.layout_changed();
  for (int i = 0; i < 8; ++i) c.observe(0, 4064, 12.5);
  c.layout_changed();
  c.observe(0, 16064, 20.0);
  c.observe(1, 16064, 21.0);
  check(near(c.cost(1, 16064), 21.0, 0.01), "  also across layouts with different ranges (" +
                                                 ms(c.cost(1, 16064)) + ")");
}

// A long reading that has faded from the fit cannot keep extending a new short slope, even through
// the price floor of a wider chain that the sessions never ran.
void an_old_long_reading_fades() {
  RoundCosts c;
  const std::vector<int> narrower = {-1, -1, 1};
  c.reset({10.9, 12.7, 13.2}, 64, &narrower);
  c.observe(1, 32768, 18.3);
  for (int i = 0; i < 500; ++i) c.observe(1, 564, 18.3);
  check(near(c.cost(2, 15633), 18.8, 0.1), "an old long reading does not extend the chain's short slope (" +
                                               ms(c.cost(2, 15633)) + ")");
}

void a_stall_moves_it_little() {
  RoundCosts c;
  c.reset({10.0}, 64);
  c.observe(0, 64, 1000.0);
  check(c.cost(0, 64) < 12.0, "one round 100 times its cost (a stall): the cost moves a little (" +
                                  ms(c.cost(0, 64)) + ")");
}

// A round flat to the GPU's part of the K/V and dear past it: one line through both keeps its cost at a short context
// no lower than half the load's, and the short context's rounds bring it back.
void a_knee_keeps_the_short_cost() {
  RoundCosts c;
  c.reset({13.0}, 64);
  for (int k = 0; k < 30; ++k) c.observe(0, 16000, 13.0);
  for (int k = 0; k < 30; ++k) c.observe(0, 35000, 45.0);
  check(c.cost(0, 64) >= 6.5, "rounds read either side of a knee: the cost at a short context no lower than half the "
                              "load's (" + ms(c.cost(0, 64)) + ")");
  for (int k = 0; k < 60; ++k) c.observe(0, 64, 13.0);
  check(near(c.cost(0, 64), 13.0, 0.25), "  and the short context's rounds bring it back (" + ms(c.cost(0, 64)) + ")");
}

// A drafter's chains of 1 and 3 drafts: an adaptive round that stops at one draft teaches the narrow chain only; the
// wide one costs no less than it, and the load's difference more.
void a_wider_chain_no_cheaper() {
  RoundCosts c;
  const std::vector<int> narrower = {-1, -1, 1};
  c.reset({10.0, 11.0, 12.0}, 64, &narrower);
  for (int k = 0; k < 40; ++k) c.observe(1, 35000, 40.0);
  check(c.cost(2, 35000) >= c.cost(1, 35000) + 1.0 && near(c.cost(2, 64), 12.0, 0.01),
        "the chain of 3 drafts at no less than the chain of 1 (" + ms(c.cost(2, 35000)) + " against " +
            ms(c.cost(1, 35000)) + "), about the load's at a short context (" + ms(c.cost(2, 64)) + ")");
  check(c.cost(0, 35000) == 10.0, "  plain decoding no chain of the drafter's");
}

// A round the load did not time (0 ms, or not finite): priced at the cheapest the load timed until read (1 ms where
// it timed none; never nothing, which a rate would divide by), then at what it was read at.
void untimed_rounds() {
  RoundCosts timed;
  timed.reset({5.0, 0.0, 8.0}, 64);
  check(timed.cost(1, 64) == 5.0, "an untimed round: the cheapest timed one's cost until read (" +
                                      ms(timed.cost(1, 64)) + ")");
  RoundCosts c;
  c.reset({0.0, std::nan("")}, 64);
  check(c.cost(0, 64) == 1.0 && c.cost(1, 64) == 1.0, "none timed: 1 ms until read");
  for (int k = 0; k < 20; ++k) {
    c.observe(0, 64, 7.0);
    c.observe(1, 64, 9.0);
  }
  check(near(c.cost(0, 64), 7.0, 0.01) && near(c.cost(1, 64), 9.0, 0.01),
        "  then what they were read at (" + ms(c.cost(0, 64)) + ", " + ms(c.cost(1, 64)) + ")");
}

// Plain decoding at 12 ms at 35000 tokens, the drafter's chain of 1 draft at 40 (its adaptive rounds stopping there),
// its chain of 3 never read: plain decoding there, not the chain of 3 at its load's cost.
void the_controller_leaves_a_stopping_drafter() {
  const std::vector<int> widths = {0, 1, 3}, drafters = {-1, 0, 0}, narrower = {-1, -1, 1};
  const std::vector<double> load = {10.0, 11.0, 12.0};
  RoundCosts costs;
  costs.reset(load, 64, &narrower);
  SpecController spec;
  spec.reset(&widths, &drafters, &load, nullptr, nullptr, &costs);
  spec.commit(2, 100);
  for (int k = 0; k < 64; ++k) spec.observe(2, k % 2 ? 3 : 0);  // half the first drafts accepted, then all
  for (int k = 0; k < 40; ++k) {
    costs.observe(1, 35000, 40.0);
    costs.observe(0, 35000, 12.0);
  }
  check(spec.preview(35000) == 0, "the chain of 1 at 40 ms at 35000 tokens, plain decoding at 12: plain decoding, "
                                  "not the chain of 3 (" + ms(spec.cost(2, 35000)) + ")");
  check(spec.preview(100) == 2, "  the chain of 3 at 100 tokens (" + ms(spec.cost(2, 100)) + ")");
}

// Plain decoding costs 10 ms and the drafter's round of 3 drafts 12 at load, the drafter accepting nearly every
// draft: its rounds win.  At 35000 tokens its rounds take 60 ms and plain decoding's 12: plain decoding wins there,
// the drafter still at 100 tokens.
void the_controller_follows() {
  const std::vector<int> widths = {0, 3}, drafters = {-1, 0};
  const std::vector<double> load = {10.0, 12.0};
  RoundCosts costs;
  costs.reset(load, 64);
  SpecController spec;
  spec.reset(&widths, &drafters, &load, nullptr, nullptr, &costs);
  spec.commit(1, 100);  // tried: no longer the drafter every choice tries first
  for (int k = 0; k < 64; ++k) spec.observe(1, 3);
  check(spec.preview(35000) == 1 && spec.preview(100) == 1, "the load's costs: the drafter's rounds at any context");
  for (int k = 0; k < 40; ++k) {
    costs.observe(1, 35000, 60.0);
    costs.observe(0, 35000, 12.0);
  }
  check(spec.preview(35000) == 0, "its rounds read at 60 ms at 35000 tokens, plain decoding's at 12: plain decoding "
                                  "there (" + ms(spec.cost(1, 35000)) + " against " + ms(spec.cost(0, 35000)) + ")");
  check(spec.preview(100) == 1, "  the drafter's rounds at 100 tokens (" + ms(spec.cost(1, 100)) + ")");
  SpecController fixed;
  fixed.reset(&widths, &drafters, &load);
  fixed.commit(1, 100);
  for (int k = 0; k < 64; ++k) fixed.observe(1, 3);
  check(fixed.preview(35000) == 1, "without a cost model: the load's costs throughout, the drafter's rounds");
}

void heat_convergence_tracks_faster_wider_round() {
  RoundCosts c;
  const std::vector<int> narrower = {-1, -1, 1};
  c.reset({13.6, 19.6, 41.7}, 64, &narrower);
  for (int k = 0; k < 120; ++k) {
    c.observe(0, 64, 9.0);
    c.observe(1, 64, 13.0);
    c.observe(2, 64, 18.0);
  }
  check(c.cost(2, 64) >= c.cost(1, 64) && c.cost(2, 64) < 22.0,
        "wider round tracks live heat-converged speedup instead of locking at startup delta (" +
            ms(c.cost(2, 64)) + " vs narrower " + ms(c.cost(1, 64)) + ")");
}

// The load priced a drafter's chains of 1 and 3 drafts at 12 and 20 ms; this machine runs the chain of 1 at 6 (its
// experts' heat, say).  The chain of 3 nobody read is scaled down as far (about 10 ms), not held at its load's 20 above
// the plain round's: a wider width the load overpriced is chosen, read and learned, not locked out.  At a long
// context's knee, where the narrower round costs more than its load's, the wider one keeps the load's whole difference.
void an_unread_wider_round_scales_down() {
  RoundCosts c;
  const std::vector<int> narrower = {-1, -1, 1};
  c.reset({10.0, 12.0, 20.0}, 64, &narrower);
  for (int k = 0; k < 60; ++k) c.observe(1, 64, 6.0);
  const double one = c.cost(1, 64);
  check(one < 0.65 * 12.0, "the chain of 1 read at 6 ms: well below its load's 12 (" + ms(one) + ")");
  check(near(c.cost(2, 64), 20.0 * one / 12.0, 1e-9) && c.cost(2, 64) > one && c.cost(2, 64) < one + 8.0,
        "  the chain of 3 never read: its load's scaled as far (" + ms(c.cost(2, 64)) + "), above the chain of 1, "
        "below it plus the load's whole difference (" + ms(one + 8.0) + ")");
  check(c.learned(1) && !c.learned(2) && !c.learned(0), "  learned: the chain of 1 alone");
  RoundCosts chain;
  const std::vector<int> three = {-1, 0, 1};
  chain.reset({10.0, 12.0, 14.0}, 64, &three);
  for (int k = 0; k < 60; ++k) chain.observe(0, 64, 5.0);
  const double scale = chain.cost(0, 64) / 10.0;
  check(scale < 0.65 && near(chain.cost(1, 64), 12.0 * scale, 1e-9) && near(chain.cost(2, 64), 14.0 * scale, 1e-9),
        "  the scale carried along a chain of three (" + ms(chain.cost(1, 64)) + ", " + ms(chain.cost(2, 64)) + ")");
  RoundCosts knee;
  knee.reset({10.0, 12.0, 20.0}, 64, &narrower);
  for (int k = 0; k < 60; ++k) knee.observe(1, 35000, 40.0);
  check(knee.cost(2, 35000) >= knee.cost(1, 35000) + 8.0 - 1e-9,
        "  past a knee (the chain of 1 dearer than its load's): the load's whole difference above it (" +
            ms(knee.cost(2, 35000)) + " against " + ms(knee.cost(1, 35000)) + ")");
}

// The short rounds ran only while the cache was cold. The two longer rounds then see warm weights.
void cold_readings_do_not_flatten_neighbors() {
  RoundCosts c;
  const std::vector<int> narrower = {-1, 0, 1, 2};
  const std::vector<double> load = {15., 26., 46., 66.};
  c.reset(load, 64, &narrower);
  for (int i = 0; i < 12; ++i) c.observe(0, 64, 10.);
  for (int i = 0; i < 19; ++i) c.observe(1, 64, 10.);
  for (int i = 0; i < 180; ++i) c.observe(2, 64, 7.4);
  for (int i = 0; i < 140; ++i) c.observe(3, 64, 9.4);
  check(c.cost(0, 64) <= c.cost(1, 64) && c.cost(1, 64) <= c.cost(2, 64) && c.cost(2, 64) + 0.5 < c.cost(3, 64),
        "cold narrow rounds cannot set the same price for both warmed widths");
  for (size_t i = 0; i < load.size(); ++i)
    check(c.learned(i) && c.load_ms(i) == load[i], "reconciling prices preserves readings and load costs");
  const std::vector<int> branches = {-1, 0, 0, 2, 3};
  c.reset({10., 11., 12., 13., 14.}, 64, &branches);
  for (int i = 0; i < 20; ++i) c.observe(3, 64, 13.);
  for (int i = 0; i < 100; ++i) c.observe(4, 64, 3.);
  check(c.cost(0, 64) == 10. && c.cost(0, 64) <= c.cost(2, 64) && c.cost(2, 64) <= c.cost(3, 64) &&
            c.cost(3, 64) <= c.cost(4, 64),
        "pooling a side branch respects the trunk's price through an unread width");
}

// Widths 0 to 7 and 15 of a drafter whose rounds of full width alone teach a price: the load guessed 2 ms a draft, the
// rounds of 7 and 15 were read at 9.7 and 14.4.  The chain of 6 nobody ran does not hold both at its guess (15 drafts
// for the price of 7); the chains between plain decoding and 7 are priced between their two readings.
void an_unread_round_lifts_none_that_was_read() {
  RoundCosts c;
  const std::vector<int> narrower = {-1, 0, 1, 2, 3, 4, 5, 6, 7};
  const std::vector<double> load = {6.4, 8.9, 10.9, 13.0, 15.0, 16.9, 18.8, 20.8, 36.8};
  c.reset(load, 64, &narrower);
  for (int k = 0; k < 400; ++k) {
    c.observe(0, 300 + k, 6.4);
    c.observe(7, 300 + k, 9.7);
    c.observe(8, 300 + k, 14.4);
  }
  const auto at = [&](size_t i) { return c.cost(i, 700); };
  check(at(7) < 11.5 && at(7) < load[6] && at(8) > at(7) + 3.0,
        "7 and 15 drafts at what they were read at (" + ms(at(7)) + ", " + ms(at(8)) + "), not at the guess for 6");
  bool between = true;
  for (size_t i = 1; i < 7; ++i)
    between = between && near(at(i), at(0) + (at(7) - at(0)) * (load[i] - load[0]) / (load[7] - load[0]), 1e-9);
  check(between, "  1 to 6 drafts, never read: between plain decoding and 7 as the load placed them (" + ms(at(1)) +
                     ", " + ms(at(6)) + ")");
  c.observe(6, 700, 9.2);
  check(at(6) < at(7) + 1e-9 && at(7) < 11.5, "  6 drafts read once: still no more than 7 (" + ms(at(6)) + ")");
  check(c.cost(1, 35000) <= c.cost(7, 35000), "  and at a context none was read at, no wider chain the cheaper");
}

// The chain of 3 was read at a short context alone, and the text now stops the drafter at 1 draft, at a context where
// that costs 40 ms: what was read elsewhere does not keep the chain of 3 cheap here.
void a_round_read_elsewhere_is_not_read_here() {
  RoundCosts c;
  const std::vector<int> narrower = {-1, -1, 1};
  c.reset({10.0, 11.0, 12.0}, 64, &narrower);
  for (int k = 0; k < 200; ++k) c.observe(2, 100, 12.0);
  for (int k = 0; k < 10; ++k) c.observe(1, 35000, 40.0);
  check(c.cost(2, 35000) >= c.cost(1, 35000) + 1.0 && near(c.cost(2, 100), 12.0, 0.01),
        "the chain of 3 read at 100 tokens alone: at 35000 no cheaper than the chain of 1 read there (" +
            ms(c.cost(2, 35000)) + " against " + ms(c.cost(1, 35000)) + ")");
}

// The controller tries the next wider chain nobody read once its narrower chain is read often and accepts well:
// a chain the load overpriced would otherwise never be read.  Once read it is chosen on its learned cost alone.
void the_controller_probes_a_wider_chain() {
  const std::vector<int> widths = {0, 1, 3}, drafters = {-1, 0, 0}, narrower = {-1, -1, 1};
  const std::vector<double> load = {10.0, 11.0, 40.0};
  RoundCosts costs;
  costs.reset(load, 64, &narrower);
  SpecController spec;
  spec.reset(&widths, &drafters, &load, nullptr, nullptr, &costs);
  bool probed = false;
  for (int k = 0; k < 40 && !probed; ++k) {
    const int r = spec.preview(100);
    if (r == 2) {
      probed = true;
      break;
    }
    spec.commit(size_t(r), 100);
    if (r >= 0 && widths[size_t(r)] > 0) {
      spec.observe(size_t(r), widths[size_t(r)]);
      costs.observe(size_t(r), 100, 11.0);
    } else {
      costs.observe(size_t(r), 100, 10.0);
    }
  }
  check(probed, "the chain of 3 (load 40 ms) tried once the chain of 1 is read and accepted");
  spec.commit(2, 100);
  spec.observe(2, 0);
  costs.observe(2, 100, 40.0);
  int again = 0;
  for (int k = 0; k < 16; ++k) {
    const int r = spec.preview(100);
    again += r == 2;
    spec.commit(size_t(r), 100);
    if (r >= 0 && widths[size_t(r)] > 0) spec.observe(size_t(r), r == 2 ? 0 : widths[size_t(r)]);
  }
  check(again == 0, "  read at 40 ms and accepting nothing: not tried again (" + std::to_string(again) + ")");
}

// An unlearned wider chain that stays unlearned across repeated wider_probe rounds (e.g. untimed/batched) backs off
// exponentially (kWiderProbe -> 2x -> 4x -> kWiderProbeMax), and resets once it becomes learned.
void wider_probe_backs_off_while_unlearned() {
  const std::vector<int> widths = {0, 1, 3}, drafters = {-1, 0, 0}, narrower = {-1, -1, 1};
  const std::vector<double> load = {10.0, 11.0, 40.0};
  RoundCosts costs;
  costs.reset(load, 64, &narrower);
  SpecController spec;
  spec.reset(&widths, &drafters, &load, nullptr, nullptr, &costs);
  std::vector<int> gaps;
  int between = 0;
  bool seen_first = false;
  for (int k = 0; k < 420 && gaps.size() < 5; ++k) {
    const int r = spec.preview(100);
    spec.commit(static_cast<size_t>(r), 100);
    if (r == 2) {
      if (seen_first) gaps.push_back(between);
      seen_first = true;
      between = 0;
      spec.observe(2, 0);  // never observe costs for r == 2: stays unlearned
    } else {
      if (seen_first) ++between;
      if (r >= 0 && widths[static_cast<size_t>(r)] > 0) {
        spec.observe(static_cast<size_t>(r), widths[static_cast<size_t>(r)]);
        costs.observe(static_cast<size_t>(r), 100, 11.0);
      }
    }
  }
  const std::vector<int> want = {SpecController::kWiderProbe, 2 * SpecController::kWiderProbe,
                                 4 * SpecController::kWiderProbe, SpecController::kWiderProbeMax,
                                 SpecController::kWiderProbeMax};
  check(seen_first && gaps == want, "unlearned wider_probe backs off exponentially (16 -> 32 -> 64 -> 128 -> 128)");
  // Once learned and later invalidated by layout_changed(), backoff resets to kWiderProbe.
  for (int k = 0; k < 20; ++k) costs.observe(2, 100, 12.0);
  spec.commit(2, 100);  // learned(2) == true -> resets wider_probe_gap_[2]
  costs.layout_changed();
  int after_reset = 0;
  bool reprobed = false;
  for (int k = 0; k < 30; ++k) {
    const int r = spec.preview(64);
    spec.commit(static_cast<size_t>(r), 64);
    if (r == 2) {
      reprobed = true;
      break;
    }
    ++after_reset;
    if (r >= 0 && widths[static_cast<size_t>(r)] > 0)
      spec.observe(static_cast<size_t>(r), widths[static_cast<size_t>(r)]);
  }
  check(reprobed && after_reset == SpecController::kWiderProbe,
        "wider_probe backoff resets to kWiderProbe once learned (" + std::to_string(after_reset) + ")");
}

// A layout change (an expert rebalance) forgets what the rounds read: the controller reads them again (learned() false)
// and a short context's cost is the load's again; at the long context they were read, each keeps the cost per token
// they measured, a prior that locks nothing out (faster rounds after the change are learned in a few readings).
void a_layout_change_keeps_the_context_growth() {
  RoundCosts c;
  const std::vector<int> narrower = {-1, -1, 1, 2};
  c.reset({7.0, 8.5, 9.5, 10.5}, 64, &narrower);
  for (int i = 0; i < 12; ++i) {
    c.observe(2, 32768, 12.0);
    c.observe(3, 32768, 13.5);
  }
  check(c.learned(2) && c.learned(3), "pre-rebalance observations marked learned");
  check(c.cost(2, 32768) > 10.5 && c.cost(3, 32768) > 12.0, "pre-rebalance costs reflect slow layout");
  const double two = c.cost(2, 32768), three = c.cost(3, 32768);
  c.layout_changed();
  check(!c.learned(2) && !c.learned(3), "a layout change forgets learned flags (the rounds are read again)");
  check(std::abs(c.cost(2, 64) - 9.5) < 1e-6 && std::abs(c.cost(3, 64) - 10.5) < 1e-6,
        "  at a short context the load's costs again (" + ms(c.cost(2, 64)) + ", " + ms(c.cost(3, 64)) + ")");
  check(near(c.cost(2, 32768), two, 0.03) && near(c.cost(3, 32768), three, 0.03),
        "  at 32768 tokens the context growth they measured (" + ms(c.cost(2, 32768)) + " of " + ms(two) + ", " +
            ms(c.cost(3, 32768)) + " of " + ms(three) + "), not the load's flat 9.5 and 10.5");
  for (int i = 0; i < 10; ++i) c.observe(2, 32768, 10.4);
  check(c.learned(2) && c.cost(2, 32768) < 10.5,
        "  post-rebalance fast cost learned in a few readings (" + ms(c.cost(2, 32768)) + ")");
}

// A tree verifies as many rows as its drafter's widest chain no wider than it and drafts its tree beside: linked to it
// (narrower), a tree no round has read costs no less than that chain where the chain grew dear with the context, the
// load's difference between the two above it; read, its own cost.
void a_tree_costs_no_less_than_its_chain() {
  RoundCosts c;
  const std::vector<int> narrower = {-1, -1, 1};  // plain decoding, the chain of 7, the tree of 15 (its chain: of 7)
  c.reset({20.0, 30.0, 33.0}, 64, &narrower);
  for (int k = 0; k < 20; ++k) c.observe(1, 12000, 40.0);
  check(c.cost(2, 12000) >= c.cost(1, 12000) + 3.0 - 1e-9 && !c.learned(2),
        "a tree no round read, its chain of 7 read at 40 ms at 12000 tokens: no less than the chain and the load's 3 ms "
        "more (" + ms(c.cost(2, 12000)) + ")");
  check(near(c.cost(2, 64), 33.0, 0.02), "  at a short context about the load's (" + ms(c.cost(2, 64)) + ")");
  for (int k = 0; k < 2; ++k) c.observe(2, 12000, 62.0);
  check(near(c.cost(2, 12000), 62.0, 0.08), "  read at 62 ms: its own cost (" + ms(c.cost(2, 12000)) + ")");
}

// Wave 86b's 12K prompt: a drafter's tree of 15 the load priced at 33 ms (its chain of 7 at 30, plain decoding at 20)
// takes 62 ms a round at 12000 tokens, its chain 40 and plain decoding 25; the chain accepts 3 drafts a round, the tree
// 3 down its trunk and one branch token more (5 tokens in 62 ms against the chain's 4 in 40).  The layout changes every
// 24 rounds (a mid-decode publish), and the first round after it, and each plan's first launch after it (a CUDA graph's
// capture), tell no cost (Generation::read).  The tree gives way to the chain after its first readings and stays out
// across the layout changes but for its probes (kTreeProbe), the throughput the chain's; at a short context, where it
// costs what the load timed, the tree drafts again.
void a_slow_tree_gives_way(bool longer_history) {
  const std::vector<int> widths = {0, 7, 15}, drafters = {-1, 0, 0}, trunks = {0, 0, 7}, narrower = {-1, -1, 1};
  const std::vector<double> load = {20.0, 30.0, 33.0}, took = {25.0, 40.0, 62.0};
  RoundCosts costs;
  costs.reset(load, 64, &narrower);
  if (longer_history) {
    // An earlier layout measured the same prices much farther out. The tree's 12K readings still
    // need to carry across publishes, even while the older slope covers a longer range.
    costs.observe(1, 32768, took[1]);
    costs.observe(2, 32768, took[2]);
    costs.layout_changed();
  }
  SpecController spec;
  spec.reset(&widths, &drafters, &load, &trunks, nullptr, &costs);
  int ctx = 12000, trees = 0, trees_late = 0;
  double tokens = 0, spent = 0;
  std::vector<bool> captured(widths.size(), true);
  bool after_change = false;
  constexpr int kRounds = 256, kChangeEvery = 24;
  for (int k = 0; k < kRounds; ++k) {
    if (k > 0 && k % kChangeEvery == 0) {
      costs.layout_changed();
      captured.assign(widths.size(), false);
      after_change = true;
    }
    const int r = spec.preview(ctx);
    const size_t i = size_t(r);
    spec.commit(i, ctx);
    int got = 1;
    if (r == 1) {
      spec.observe(i, 3);
      got = 4;
    }
    if (r == 2) {
      spec.observe(i, 4, 3, 7);
      got = 5;
    }
    const bool timed = !after_change && captured[i];
    if (timed) costs.observe(i, ctx, took[i]);
    after_change = false;
    captured[i] = true;
    trees += r == 2;
    trees_late += r == 2 && k >= 16;
    tokens += got;
    spent += took[i];
    ctx += got;
  }
  const double rate = tokens / spent, chain_rate = 4.0 / 40.0;
  check(trees_late <= kRounds / SpecController::kTreeProbe + 2,
        "a tree read at 62 ms against its chain's 40: after its first readings only its probes, across " +
            std::to_string(kRounds / kChangeEvery) + " layout changes (" + std::to_string(trees_late) + " tree rounds of " +
            std::to_string(kRounds - 16) + ", " + std::to_string(trees) + " in all)");
  check(trees >= 2, "  the tree still probed now and then (" + std::to_string(trees) + " rounds)");
  check(rate >= 0.99 * chain_rate, "  the throughput the chain's: " + std::to_string(rate) + " tokens a ms against " +
                                       std::to_string(chain_rate));
  check(spec.preview(100) == 2, "  at a short context, where the tree costs the load's 33 ms, the tree (" +
                                    ms(spec.cost(2, 100)) + " against the chain's " + ms(spec.cost(1, 100)) + ")");
}

void lookup_verification_costs() {
  const std::vector<int> narrower = {-1, 0, 1};
  const std::vector<double> load = {40., 72., 136.};
  RoundCosts c;
  c.reset(load, 64, &narrower);
  c.observe_verifier(32., 10.);
  check(c.cost(0, 64) == 40., "a cheaper chain at load cannot rule out extra work on the lookup path");
  c.observe_verifier(42., 10.);
  check(c.cost(0, 64) == 10. && c.cost(1, 64) == 18. && c.cost(2, 64) == 34.,
        "a chain prices a like-sized verification and keeps the relative cost of wider lookups");
  check(!c.learned(0) && !c.learned(2) && c.load_ms(0) == 40., "no lookup observation or change to the load timing");
  c.observe(2, 64, 60.);
  c.observe_verifier(42., 30.);
  check(c.learned(2) && c.cost(2, 64) > 34. && c.cost(0, 64) == 10. && c.cost(1, 64) == 18.,
        "a costly wide lookup raises its own price and fixes the prior scale for narrower widths");
  c.layout_changed();
  check(!c.learned(2) && c.cost(2, 64) == 136., "a new layout needs new verification times");
  c.observe_verifier(42., 80.);
  check(c.cost(0, 64) == 40., "extra drafting work cannot inflate the lookup price");
  c.observe_verifier(42., 10.);
  check(c.cost(0, 64) < 40., "the new layout can calibrate its priors again");
  c.reset(load, 64, &narrower);
  c.observe(0, 64, 40.);
  c.observe_verifier(42., 10.);
  check(c.cost(0, 64) == 40. && c.cost(1, 64) == 72. && c.cost(2, 64) == 136.,
        "a chain cannot make a wider lookup as cheap as the narrow one that already ran");
  c.reset(load, 64, &narrower);
  c.observe_verifier(42., 10.);
  c.observe(0, 64, 8.);
  const double measured = c.cost(0, 64);
  c.observe_verifier(42., 30.);
  check(measured < 10. && c.cost(0, 64) == measured && near(c.cost(1, 64), measured * 1.8, 1e-10) &&
            near(c.cost(2, 64), measured * 3.4, 1e-10),
        "after calibration the first lookup sets the scale for its unmeasured neighbours");
  c.reset(load, 64, &narrower, false);
  c.observe_verifier(42., 10.);
  check(c.cost(2, 64) == 136., "fixed prices ignore the chain");
}

void costs_that_do_not_learn() {
  const std::vector<double> load = {20.0, 30.0, 0.0};
  RoundCosts costs;
  costs.reset(load, 64, nullptr, /*learns=*/false);
  for (int k = 0; k < 50; ++k)
    for (size_t i = 0; i < load.size(); ++i) costs.observe(i, 1064, 500.0);
  check(costs.cost(0, 64) == 20.0 && costs.cost(0, 1064) == 20.0 &&
            costs.cost(1, 1064) == 30.0 && costs.cost(2, 64) == 20.0,
        "costs that do not learn: the load's at each context whatever is read, an untimed round at the cheapest's");
  check(costs.learned(0) && costs.learned(2), "  and nothing is left to probe");
  costs.reset(load, 64);
  check(!costs.observe(load.size(), 64, 20.0) && !costs.observe(0, 64, 0.0) &&
            !costs.observe(0, 64, std::numeric_limits<double>::infinity()) && !costs.learned(0),
        "  a missing round or invalid time teaches nothing");
  check(costs.observe(0, 64, 20.0) && costs.learned(0), "  reset without that: they learn");
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  the_load_first();
  learned_at_the_context();
  short_replies_before_a_long_prompt(false);
  short_replies_before_a_long_prompt(true);
  beyond_the_contexts_read();
  widths_read_at_different_rates();
  an_old_long_reading_fades();
  a_stall_moves_it_little();
  the_controller_follows();
  a_knee_keeps_the_short_cost();
  a_wider_chain_no_cheaper();
  untimed_rounds();
  the_controller_leaves_a_stopping_drafter();
  heat_convergence_tracks_faster_wider_round();
  cold_readings_do_not_flatten_neighbors();
  an_unread_wider_round_scales_down();
  an_unread_round_lifts_none_that_was_read();
  a_round_read_elsewhere_is_not_read_here();
  the_controller_probes_a_wider_chain();
  wider_probe_backs_off_while_unlearned();
  a_layout_change_keeps_the_context_growth();
  a_tree_costs_no_less_than_its_chain();
  a_slow_tree_gives_way(false);
  a_slow_tree_gives_way(true);
  lookup_verification_costs();
  costs_that_do_not_learn();
  return flyx::test::finish("round_costs_test");
}
