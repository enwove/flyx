// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The price of a prompt pass on the bound decode layout over expert groups kept in pageable host memory
// (core/plan/bound_pass_stage.h): a group's chance of being routed to, and the choice between staging the routed groups
// layer by layer and the prompt's own layout, which copies every group and publishes twice.
#include <algorithm>
#include <cmath>
#include <vector>

#include "core/plan/bound_pass_stage.h"
#include "tests/common/check.h"

using flyx::plan::BoundPassStagePrice;
using flyx::plan::PageableGroupRoute;
using flyx::plan::group_touch_probability;
using flyx::plan::price_bound_pass_stage;
using flyx::test::check;

namespace {

bool near(double a, double b) { return std::fabs(a - b) <= 1e-9 * std::max(1.0, std::fabs(b)); }

// A layer of 512 one-expert groups, 10 routed a row, whose `cold` coldest experts are pageable with `cold_share` of the
// layer's pairs between them; 36 such layers of 12 MiB experts.
std::vector<PageableGroupRoute> cold_layers(int cold, double cold_share, int top_k = 10) {
  std::vector<PageableGroupRoute> g;
  for (int layer = 0; layer < 36; ++layer)
    for (int e = 0; e < cold; ++e) g.push_back({layer, uint64_t(12) << 20, cold_share / cold, top_k});
  return g;
}

}  // namespace

int main() {
  // A row reaches a group with probability top_k * share, rows independently; capped at one, none without rows, every
  // group where top_k is unknown.
  check(near(group_touch_probability(0.01, 10, 1), 0.1), "one row: top_k times the share");
  check(near(group_touch_probability(0.01, 10, 3), 1.0 - std::pow(0.9, 3)), "rows independently");
  check(near(group_touch_probability(0.5, 10, 1), 1.0), "capped at one");
  check(group_touch_probability(0.01, 10, 0) == 0.0, "no rows, no route");
  check(group_touch_probability(0.0001, 0, 5) == 1.0, "unknown top_k: routed");

  // Flash-like (RTX PRO 6000): 100 pageable experts a layer taking 5% of its pairs, copies at 36.7 GB/s, a 30 us wait a
  // layer, a publish 1.5 s past its copies.  A 40-row prompt routes to about a third of them: staging those wins.
  const double rate = 36.7e9 / 1e3, wait = 0.03, publish = 1500.0;
  const auto flash = cold_layers(100, 0.05);
  const BoundPassStagePrice chat = price_bound_pass_stage(flash, 40, rate, wait, publish);
  check(chat.layers == 36 && chat.all_bytes == uint64_t(36) * 100 * (uint64_t(12) << 20), "every group, every layer");
  const double p40 = 1.0 - std::pow(1.0 - 10 * 0.0005, 40);
  check(near(chat.routed_bytes, p40 * double(chat.all_bytes)), "the expected routed bytes");
  check(near(chat.routed_ms, 36 * wait + chat.routed_bytes / rate), "the routed side: a wait a layer and its copies");
  check(near(chat.own_layout_ms, double(chat.all_bytes) / rate + 2 * publish), "the other: every copy, two publishes");
  check(chat.pays(), "a chat prompt stages its routed groups");

  // A session the layout was not walked for pays one publish first (its objects joining it): the publish rides on the
  // routed side, one of the two the other saves.
  const BoundPassStagePrice joined = price_bound_pass_stage(flash, 40, rate, wait, publish, 1);
  check(near(joined.routed_ms, chat.routed_ms + publish) && near(joined.own_layout_ms, chat.own_layout_ms) &&
            joined.pays(),
        "a joining session: one publish on the routed side, and it still pays");

  // Even without publishes a short prompt's routed copies beat copying every group.
  check(price_bound_pass_stage(flash, 40, rate, wait, 0.0).pays(), "fewer bytes pay without the publishes too");

  // A prompt routing to every group copies them all either way: its waits decide, against the publishes it saves.
  const auto hot = cold_layers(100, 0.9);
  const BoundPassStagePrice all = price_bound_pass_stage(hot, 400, rate, wait, 0.0);
  check(near(all.routed_bytes, double(all.all_bytes)), "every group routed");
  check(!all.pays(), "no publishes saved: the waits cost more than streaming them");
  check(price_bound_pass_stage(hot, 400, rate, wait, 1.0).pays(), "two publishes past the waits: it pays");
  check(!price_bound_pass_stage(hot, 400, rate, wait, 1.0, 1).pays(), "one of them paid to join: the waits decide");

  // Unknown top_k prices every group as routed; no groups, no rows or no rate: nothing to stage, no choice.
  const BoundPassStagePrice unknown = price_bound_pass_stage(cold_layers(4, 0.01, 0), 2, rate, wait, 0.0);
  check(near(unknown.routed_bytes, double(unknown.all_bytes)) && !unknown.pays(), "unknown top_k: all routed");
  check(!price_bound_pass_stage({}, 40, rate, wait, publish).pays(), "no groups");
  check(!price_bound_pass_stage(flash, 0, rate, wait, publish).pays(), "no rows");
  check(!price_bound_pass_stage(flash, 40, 0.0, wait, publish).pays(), "no rate");
  return flyx::test::finish("bound_pass_stage_test");
}
