// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The price of a prompt pass on the bound decode layout over expert groups kept in pageable host memory
// (plan::price_bound_pass_stage): a group's chance of being routed to, and the choice between staging the routed groups
// layer by layer and the prompt's own layout, which copies every group and publishes twice; and how wide a pass every
// session keeps room for on that layout (choose_bound_pass_rows), weighed a decoded token at a time at the round
// decoding runs (decoded_token_price), what else the prompt's own layout costs (OwnLayoutExtras), what it maps past the
// decode layout's (own_layout_vmm_ms), and a publish from the times its solves took (publish_from_solves_ms).
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "core/plan/unified_planner.h"
#include "tests/common/check.h"

using flyx::plan::BoundPassStagePrice;
using flyx::plan::BoundPassWidthQuote;
using flyx::plan::choose_bound_pass_rows;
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
    for (int e = 0; e < cold; ++e) g.push_back({layer, uint64_t(12) << 20, 1, cold_share / cold, top_k});
  return g;
}

}  // namespace

int main() {
  // A row routes to top_k different experts, so to one with top_k times its share; rows are independent.  None without
  // rows, every group where top_k is unknown.
  check(near(group_touch_probability(0.01, 1, 10, 1), 0.1), "one row: top_k times the share");
  check(near(group_touch_probability(0.01, 1, 10, 3), 1.0 - std::pow(0.9, 3)), "rows independently");
  check(near(group_touch_probability(0.02, 2, 10, 3), 1.0 - std::pow(90.0 * 89.0 / (100.0 * 99.0), 3)),
        "two experts of a hundred: a row's ten are of the other 98");
  check(near(group_touch_probability(0.1, 1, 10, 1), 1.0) && near(group_touch_probability(2.0, 1, 1, 1), 1.0),
        "an expert every row routes to is hit");
  check(group_touch_probability(0.01, 1, 10, 0) == 0.0, "no rows, no route");
  check(group_touch_probability(0.0001, 1, 0, 5) == 1.0, "unknown top_k: routed");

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

  // The room every session keeps: each width's sessions' bytes, the round of the layout solved without them, what a
  // prompt that wide saves on it.  NemoChonk Flash MXFP4's quotes at load on an RTX PRO 6000 (96 GB, 188 GB of RAM, two
  // sessions; a round of 30.186 ms without the room): a prompt on the bound layout saves about a second and a quarter
  // (its own layout's publishes, and the pageable groups it streams past those the pass's rows route to), and the
  // room's bytes push experts off the device, a round slower the wider it is.  Over a conversation's tokens, a round
  // each (kPriorPassTokens), 1,024 rows pay and 2,048 do not.
  const double round = 30.186;
  auto mib = [](double m) { return uint64_t(m * 1048576.0); };
  const std::vector<BoundPassWidthQuote> flash_widths = {
      {32, mib(132), 30.291, 1215.0},       {64, mib(180), 30.308, 1184.0},     {128, mib(316), 30.354, 1157.0},
      {256, mib(580), 30.456, 1147.0},      {512, mib(1176), 30.689, 1162.0},   {1024, mib(2304), 31.112, 1189.0},
      {2048, mib(4608), 32.055, 1237.0},    {4096, mib(9216), 34.068, 1351.0},  {8192, mib(18436), 38.927, 1691.0},
      {16384, mib(36868), 52.955, 2478.0}};
  const int conversation = flyx::plan::kPriorPassTokens;
  check(choose_bound_pass_rows(flash_widths, round, conversation, 0.0) == 1024,
        "Flash: the widest whose prompt pays for its room over a conversation's tokens");
  // Weighed over fewer tokens a wider room pays, ever wider: over 64, the whole context's 36 GB slowing every round by
  // three quarters; over many, none at all.
  check(choose_bound_pass_rows(flash_widths, round, 256, 0.0) == 4096, "weighed over 256 tokens: 4,096 rows");
  check(choose_bound_pass_rows(flash_widths, round, 64, 0.0) == 16384, "weighed over 64 tokens: the whole context");
  check(choose_bound_pass_rows(flash_widths, round, 1000000, 0.0) == 0, "weighed over enough tokens: no room at all");
  // A layout that leaves the bytes unused (every weight resident, room to spare) pays nothing for them: the widest
  // width that saves anything, here only the publishes and the granules its own layout would map past the decode
  // layout's.
  const std::vector<BoundPassWidthQuote> resident = {
      {128, 300u << 20, 12.0, 25.0}, {1024, uint64_t(2) << 30, 12.0, 40.0}, {8192, uint64_t(16) << 30, 12.0, 90.0}};
  check(choose_bound_pass_rows(resident, 12.0, 64, 0.0) == 8192, "bytes the layout leaves unused cost nothing");
  // A width the layout does not serve (nullopt), or that saves nothing, is never kept; a narrower one that pays is.
  std::vector<BoundPassWidthQuote> refused = flash_widths;
  refused[5].saved_ms.reset();
  check(choose_bound_pass_rows(refused, round, conversation, 0.0) == 512,
        "a width not on the layout: the next narrower that pays");
  check(choose_bound_pass_rows(std::vector<BoundPassWidthQuote>{{128, 1u << 20, 12.0, 0.0}}, 12.0, 64, 0.0) == 0,
        "saving nothing: no room");
  check(choose_bound_pass_rows({}, 12.0, 64, 0.0) == 0, "no width priced: none");
  // A round the room makes faster (a solve's noise) is no saving of its own.
  check(choose_bound_pass_rows(std::vector<BoundPassWidthQuote>{{256, 1u << 20, 11.0, 0.5}}, 12.0, 64, 0.0) == 256,
        "a faster round costs nothing");

  // By the objective, what a prompt saves before its reply's first token weighs 1 + the first output's weight: here all
  // but 100 ms, the publish back (75 ms) and the graphs it drops.
  std::vector<BoundPassWidthQuote> waited = flash_widths;
  for (BoundPassWidthQuote& q : waited) q.publish_ms = 75.0;
  check(waited[6].before_first_token_ms() == 1137.0 && choose_bound_pass_rows(waited, round, conversation, 0.0) == 1024,
        "a first output that weighs nothing: the room by whole time");
  check(choose_bound_pass_rows(waited, round, conversation, 1.0) == 2048, "one that weighs 1: 2,048 rows");
  check(choose_bound_pass_rows(waited, round, conversation, 10.0) == 16384, "one that weighs 10: the whole context");

  // With a drafter, decoding runs the round the speculation chooser picks, the one giving the most tokens a
  // millisecond, and a token costs that round over its tokens (decoded_token_price).  NemoChonk Nano with its MTP on
  // an RTX 5090, experts read from host memory: plain decoding and chains of 1, 3, 5, 7 and 15 drafts, priced at 9.2
  // to 47 ms for the tokens the acceptance a session starts from expects of each; a tree is rated as none.
  using flyx::plan::decoded_token_price;
  const std::vector<double> mtp_ms = {9.2, 11.5, 16.0, 21.0, 26.0, 47.0};
  const std::vector<double> mtp_tokens = {1.0, 1.8, 2.9, 3.5, 3.8, 4.0};
  const auto chosen = decoded_token_price(mtp_ms, mtp_tokens);
  check(chosen.round == 2 && near(chosen.ms, 16.0 / 2.9), "the chain of 3: 2.9 tokens for 16 ms, 5.5 ms a token");
  check(decoded_token_price(mtp_ms, std::vector<double>{1.0, 1.8, 0.0, 3.5, 3.8, 4.0}).round == 3,
        "a round rated as none is never the one decoding runs");
  check(decoded_token_price(std::vector<double>{9.2}, std::vector<double>{1.0}).ms == 9.2, "plain decoding: its round");
  check(decoded_token_price(mtp_ms, {}).round == -1 && decoded_token_price(mtp_ms, {}).ms == 0.0, "none rated");
  // The room's bytes push experts off the device, and each verified row reads more of them over the link: the solve,
  // which prices one round at the expected width (5 drafts, six rows: 36.108 ms without the room), quoted it 0.231 ms
  // slower at 32 rows and 3.423 ms at 1,024, against 86 to 257 ms a short prompt saves on the bound layout.  Charged at
  // that round a token, no room pays; charged at the round decoding runs, four rows giving 2.9 tokens, a token costs
  // a quarter of what the room adds to that round, and 64 rows pay.
  const std::vector<std::pair<int, double>> slower = {{32, 0.231}, {64, 0.288},  {128, 0.488},
                                                      {256, 0.852}, {512, 1.736}, {1024, 3.423}};
  const std::vector<double> saves = {86.0, 89.0, 86.0, 87.0, 190.0, 257.0};
  const std::vector<int> widths = {0, 1, 3, 5, 7, 15};
  std::vector<BoundPassWidthQuote> by_round, by_token;
  for (size_t i = 0; i < slower.size(); ++i) {
    const auto [rows, expected_ms] = slower[i];
    const double a_row = expected_ms / 6.0;
    std::vector<double> kept = mtp_ms;
    for (size_t r = 0; r < kept.size(); ++r) kept[r] += a_row * double(widths[r] + 1);
    by_round.push_back({rows, uint64_t(rows) << 20, 36.108 + expected_ms, saves[i]});
    by_token.push_back({rows, uint64_t(rows) << 20, decoded_token_price(kept, mtp_tokens).ms, saves[i]});
  }
  const int nano_tokens = flyx::plan::kPriorPassTokens;
  check(choose_bound_pass_rows(by_round, 36.108, nano_tokens, 0.0) == 0,
        "a drafter's room charged at the solve's round over as many rounds: none");
  check(choose_bound_pass_rows(by_token, chosen.ms, nano_tokens, 0.0) == 64,
        "charged a token at a time at the round decoding runs: 64 rows");

  // What a prompt's own layout costs past its publishes and its pass's streamed copies: its maps past the decode
  // layout's and the weights its publish back moves, as the planner prices them; never less than nothing.
  using flyx::plan::OwnLayoutExtras;
  check(near(OwnLayoutExtras{0.2, 6.2}.ms(), 6.4), "maps and the move back");
  check(OwnLayoutExtras{-1.0, -3.0}.ms() == 0.0 && OwnLayoutExtras{}.ms() == 0.0, "never a negative cost");
  // Of them, what comes after the first token: the publish back, the graphs it drops, the move back and the unmapping,
  // which the maps' cost holds.
  using flyx::plan::after_first_token_ms;
  check(after_first_token_ms(4.0, {.maps_ms = 3.0, .move_back_ms = 2.0, .unmaps_ms = 1.0}) == 4.0 + 25.0 + 2.0 + 1.0 &&
            OwnLayoutExtras{3.0, 2.0, 1.0}.ms() == 5.0 && after_first_token_ms(-1.0, {-1.0, -1.0, -1.0}) == 25.0,
        "after the first token: the publish back, the graphs, the move back, the unmapping");
  const BoundPassWidthQuote split{.rows = 32, .saved_ms = 40.0, .publish_ms = 4.0, .extras = {3.0, 2.0, 1.0}};
  const BoundPassWidthQuote late{.rows = 32, .saved_ms = 30.0, .publish_ms = 4.0, .extras = {3.0, 2.0, 1.0}};
  check(split.before_first_token_ms() == 8.0 && late.before_first_token_ms() == -2.0 &&
            BoundPassWidthQuote{}.before_first_token_ms() == 0.0,
        "before it: the rest of what the prompt saves, below 0 where the first token comes later");
  // A pass that routes to every group saves the publish back and delays the first token by its layer waits: a room that
  // costs decoding nothing pays by whole time, not where that token weighs 20.
  check(choose_bound_pass_rows(std::vector{late}, 0.0, nano_tokens, 0.0) == 32 &&
            choose_bound_pass_rows(std::vector{late}, 0.0, nano_tokens, 14.0) == 32 &&
            choose_bound_pass_rows(std::vector{late}, 0.0, nano_tokens, 20.0) == 0,
        "a first token 2 ms later is charged at its weight against the 30 ms saved");
  // A width the room barely misses pays once the own layout's move back is in what its prompt saves.  NemoChonk Flash
  // with its MTP on an RTX PRO 6000 keeps 1,024 rows at a token 0.96 ms slower over 1,024 tokens, 980 ms: a prompt
  // saving 970 ms of publishes and streamed copies would not pay for it, the 286 ms move back its own layout's publish
  // back pays (and 15 ms of maps) does.
  std::vector<BoundPassWidthQuote> moved = {{1024, uint64_t(2304) << 20, 30.497, 970.0}};
  check(choose_bound_pass_rows(moved, 29.540, nano_tokens, 0.0) == 0, "without the move back: no room");
  *moved[0].saved_ms += OwnLayoutExtras{15.4, 286.2}.ms();
  check(choose_bound_pass_rows(moved, 29.540, nano_tokens, 0.0) == 1024, "with it: 1,024 rows");

  // The width settled at the end of the served context too.  Qwen3.8-27B UD-Q4_K_XL at 262,144 tokens on an RTX 4090:
  // at the start every width leaves a token its 5.141 ms and the widest saves most; with the K/V full, 1,024 rows
  // (508 MiB) still leave every layer and the head on the device, wider rooms push them to host memory.
  using flyx::plan::narrower_prompt_passes;
  using flyx::plan::settle_bound_pass_rows;
  const std::vector<BoundPassWidthQuote> start = {{512, mib(238.0), 5.141, 81.0},
                                                  {1024, mib(508.0), 5.141, 81.0},
                                                  {2048, mib(814.0), 5.141, 90.0},
                                                  {16384, mib(5168.0), 5.141, 233.0}};
  check(choose_bound_pass_rows(start, 5.141, 1024, 0.0) == 16384, "at the start alone: the widest");
  const auto no_extra = [](size_t) { return 0.0; };
  const auto never = [](size_t) { return false; };
  std::vector<size_t> priced, prompts;
  auto quotes = start;
  check(settle_bound_pass_rows(quotes, 5.141, 1024, 0.0,
                               [&](size_t i) {
                                 priced.push_back(i);
                                 return i == 3 ? 45.0 : i == 2 ? 2.0 : 0.0;
                               },
                               [&](size_t i) {
                                 prompts.push_back(i);
                                 return false;
                               }) == 1024,
        "at both ends: 1,024 rows");
  check(priced == std::vector<size_t>{3, 2, 1}, "only the widths chosen on the way are priced at the end");
  check(prompts == std::vector<size_t>{1}, "a prompt is solved only for a width whose tokens pay");
  quotes = start;
  check(settle_bound_pass_rows(quotes, 5.141, 1024, 0.0, [](size_t) { return -1.0; }, never) == 16384,
        "a cheaper token at the end takes nothing off the start's");
  quotes = start;
  check(settle_bound_pass_rows(quotes, 5.141, 1024, 0.0, no_extra, [](size_t i) { return i >= 1; }) == 512,
        "a room that narrows a full context's prompt is dropped, whatever it saves");
  check(!quotes[0].narrows_prompt && quotes[1].narrows_prompt && quotes[3].narrows_prompt, "and marked so");
  quotes = start;
  check(settle_bound_pass_rows(quotes, 5.141, 1024, 0.0, no_extra, [](size_t) { return true; }) == 0,
        "every width narrows it: no room");
  // At the end as at the start a first output that weighs 10 takes the wider room where the prompt's time before it
  // pays: Flash's whole context where the room costs a token there no more than at the start, 8,192 rows where it costs
  // 30 ms; Qwen's 1,024 rows all the same; and a room that narrows a full context's prompt at no weight.
  quotes = waited;
  check(settle_bound_pass_rows(quotes, round, conversation, 10.0, no_extra, never) == 16384 &&
            quotes.back().token_ms == 52.955,
        "a first output that weighs 10, no dearer at the end: the whole context");
  quotes = waited;
  check(settle_bound_pass_rows(quotes, round, conversation, 10.0, [](size_t i) { return i == 9 ? 30.0 : 0.0; },
                               never) == 8192 &&
            near(quotes.back().token_ms, round + 30.0),
        "one that weighs 10, the widest room dearer at the end: 8,192 rows");
  quotes = start;
  check(settle_bound_pass_rows(quotes, 5.141, 1024, 10.0,
                               [](size_t i) { return i == 3 ? 45.0 : i == 2 ? 2.0 : 0.0; }, never) == 1024,
        "one that weighs 10 keeps every layer on the device: 1,024 rows");
  quotes = waited;
  check(settle_bound_pass_rows(quotes, round, conversation, 10.0, no_extra, [](size_t i) { return i >= 6; }) == 1024,
        "one that weighs 10 keeps no room that narrows a full context's prompt");
  std::vector<BoundPassWidthQuote> no_widths;
  check(settle_bound_pass_rows(no_widths, 5.141, 1024, 0.0, no_extra, never) == 0, "no widths");

  // Muse Glimmer INT4-Q4_K, 260,088 rows on an RTX 3090: layer by layer in passes of 32,768 rows without the room, of
  // 8,192 with one of 4,042 MiB.
  constexpr auto by_layer = flyx::interfaces::ManifestOrder::layer_by_layer;
  constexpr auto by_pass = flyx::interfaces::ManifestOrder::pass_by_pass;
  const flyx::plan::HandPlanShape wide{260088, by_layer, 8192, 32768}, narrow{260088, by_layer, 4096, 8192};
  check(narrower_prompt_passes(narrow, wide, 260088) && !narrower_prompt_passes(wide, narrow, 260088) &&
            !narrower_prompt_passes(wide, wide, 260088),
        "narrower passes");
  check(narrower_prompt_passes({260088, by_layer, 4096, 32768}, wide, 260088), "the same pass, narrower sub-batches");
  check(!narrower_prompt_passes({260088, by_pass, 0, 32768}, wide, 260088), "the same pass in the other order");
  check(narrower_prompt_passes(wide, {260088, by_pass, 0, 0}, 260088), "0 rows a pass: the whole prompt in one");

  // What a prompt's own layout maps past the decode layout's walk, for the pass and back: whole granules, each mapped,
  // made accessible and unmapped.  NemoChonk Nano MXFP4 resident on an RTX PRO 6000: a 1,003-row prompt's own layout
  // walks 12 MiB past the decode layout's 52.46 GiB, six 2 MiB granules at about 0.12 ms each as its publishes timed
  // them; the rest of its workspace is in the arena the decode layout maps already.
  using flyx::plan::own_layout_vmm_ms;
  const uint64_t decode_need = 56325308416ull, granule = uint64_t(2) << 20;
  check(near(own_layout_vmm_ms(decode_need + (uint64_t(12) << 20), decode_need, granule, 0.12), 6 * 0.12),
        "Nano resident: six granules past the decode layout's");
  check(near(own_layout_vmm_ms(decode_need + 1, decode_need, granule, 0.12), 0.12), "a byte past: a whole granule");
  check(own_layout_vmm_ms(decode_need, decode_need, granule, 0.12) == 0.0 &&
            own_layout_vmm_ms(decode_need - granule, decode_need, granule, 0.12) == 0.0,
        "no more than the decode layout's: nothing mapped");
  check(own_layout_vmm_ms(decode_need + granule, decode_need, 0, 0.12) == 0.0, "no granule size: nothing priced");
  check(own_layout_vmm_ms(decode_need + granule, decode_need, granule, -1.0) == 0.0, "never a negative cost");

  // A publish from three solves of the prompt's own layout and the decode layout back: half their median, whatever one
  // solve took.  NemoChonk Nano with 66 GB of the card held back, timed at load once a width: 22 ms at 128 rows and
  // 98 ms at 512, a swing one sample would decide the width by.
  using flyx::plan::publish_from_solves_ms;
  check(near(publish_from_solves_ms({22.0, 98.0, 30.0}), 15.0), "three solves: half the median");
  check(near(publish_from_solves_ms({98.0, 22.0, 24.0}), publish_from_solves_ms({24.0, 22.0, 98.0})),
        "the order the solves ran in does not matter");
  check(near(publish_from_solves_ms({40.0}), 20.0), "one solve: half of it");
  check(publish_from_solves_ms({}) == 0.0, "no solve timed: nothing priced");
  check(publish_from_solves_ms({-3.0, -1.0, -2.0}) == 0.0, "never a negative cost");
  return flyx::test::finish("bound_pass_stage_test");
}
