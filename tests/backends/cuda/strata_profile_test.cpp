// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// FLYX_KV_AUTO's measured switch, host side (backends/cuda/runtime/strata_profile.h): the rule that turns a probe's
// measurements into a switch (only ever earlier than the switch without them; the 10% preference for exact attention
// on every primary width; no width more than 10% slower anywhere in the interval it switches; the stagings' and hosted
// copies' DMA priced serial and overlapped; the spread, round_at's as time and a depth's own as a ratio, an RTX 5090's
// noisy round_at deciding as its quiet one does; the floor; evidence of another placement or incomplete, a device part
// past the evidence's reach the same placement), the depths a probe takes for a placement (powers of two, the same for
// a fallback and a device part that move with the free memory), the evidence a probe may give, the records a later
// load reads (key, round trip, damaged, stale, other keys', other widths' or schedules' records as misses, writes
// through a file of their own; one key for a fallback and a device part that move, another for a device part before
// the reach, other hosted copies, another resolution or option), and what a load publishes and keeps (a complete
// probe within its time alone, its kernels' first launches outside that time).  Option strata_profile's spellings.
#include "backends/cuda/runtime/strata_profile.h"
#include "tests/common/check.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using flyx::test::check;
namespace sp = flyx::cuda::strata_profile;
namespace fs = std::filesystem;

void modes() {
  sp::Mode m = sp::Mode::off;
  check(sp::parse_mode("auto", &m) && m == sp::Mode::automatic, "strata_profile=auto");
  check(sp::parse_mode("off", &m) && m == sp::Mode::off, "strata_profile=off");
  check(sp::parse_mode("nocache", &m) && m == sp::Mode::nocache, "strata_profile=nocache");
  m = sp::Mode::nocache;
  check(!sp::parse_mode("AUTO", &m) && !sp::parse_mode("", &m) && !sp::parse_mode("on", &m) && m == sp::Mode::nocache,
        "other spellings refused, the mode unchanged");
  for (sp::Mode x : {sp::Mode::automatic, sp::Mode::off, sp::Mode::nocache}) {
    sp::Mode back = sp::Mode::off;
    check(sp::parse_mode(sp::mode_name(x), &back) && back == x, "mode_name spells what parse_mode reads");
  }
}

void schedules() {
  // No calibration, a switch at its floor or no deep depth before it: nothing to measure.
  check(sp::schedule({262144, 262144, 0}, 142359, 8, 0).empty(), "no depth without a timed round");
  check(sp::schedule({1 << 20, 2048, 13}, 4096, 4, 64).empty(), "no depth with the switch at its floor");
  check(sp::schedule({1 << 20, 8192, 0}, 8192, 8, 64).empty(), "no depth before a switch at 8,192");
  // An RTX 5090 resident long context: the short depth first, then the deepest powers of two before the fallback.
  const std::vector<int> resident = sp::schedule({262144, 262144, 0}, 142359, 8, 64);
  check(resident == std::vector<int>({64, 131072, 65536, 32768, 16384}),
        "resident 262,144 below 142,359: 64, then 128K, 64K, 32K and 16K");
  // The fallback the open's lock gives moves with the free memory (an RTX 5090's loads: 140,258 to 142,430), and the
  // device part with it: the same depths for every one of them, so one record's key.
  for (const int fallback : {140279, 140258, 140362, 141127, 142430})
    for (const int dev : {262144, 499712, 493568})
      check(sp::schedule({1 << 20, dev, 0}, fallback, 8, 41) == std::vector<int>({41, 131072, 65536, 32768, 16384}),
            "fallback " + std::to_string(fallback) + ", device part " + std::to_string(dev) + ": the same depths");
  // A resident trial (the fallback the context): the powers of two its rows fit before the end.
  check(sp::schedule({131072, 131072, 0}, 131072, 8, 41) == std::vector<int>({41, 65536, 32768, 16384, 8192}),
        "a resident trial of 131,072: 64K down to 8K");
  check(sp::schedule({262144, 262144, 0}, 262144, 8, 64)[1] == 131072, "a resident trial of 262,144: from 128K");
  // A spilled 1M context, its device part (the fallback there) at 24,576: depths before it.
  const std::vector<int> spilled = sp::schedule({1 << 20, 24576, 4}, 24576, 4, 64);
  check(spilled == std::vector<int>({64, 16384, 8192}), "spilled 1M: the depths before D");
  for (const auto& s : {resident, spilled}) {
    check(int(s.size()) <= 1 + sp::kMaxDepths, "at most kMaxDepths deep depths");
    for (size_t i = 1; i < s.size(); ++i) check(s[i] >= 8192, "deep depths from 8192");
  }
}

// Evidence of a resident placement: plain rounds of 10 ms and 8-row rounds of 20 ms timed at 64 positions, their
// attention there 1 and 2 ms; at each depth the attention (both methods, every visit of a round) as given.
struct Sample {
  int depth;
  double plain_exact, plain_strata, wide_exact, wide_strata;
};
sp::Evidence evidence(int ctx, int dev, const std::vector<Sample>& at, bool complete = true) {
  sp::Evidence e;
  e.ctx = ctx;
  e.device_positions = e.staged_from = dev;
  e.visits = 8;
  e.exact_bytes = 1e4;  // 10 KB a position over the round's visits
  e.stage_gbps = e.copy_gbps = 10;
  e.round_at = 64;
  e.widths = {{1, 10.0}, {8, 20.0}};
  e.points = {{64, 1, 1.0, 1.5, 0}, {64, 8, 2.0, 3.0, 0}};
  for (const Sample& s : at) {
    e.points.push_back({s.depth, 1, s.plain_exact, s.plain_strata, 0});
    e.points.push_back({s.depth, 8, s.wide_exact, s.wide_strata, 0});
  }
  e.complete = complete;
  return e;
}

void rule() {
  constexpr int kCtx = 262144;
  const sp::Placement resident{kCtx, kCtx, 0};
  // 32K: an 8-row round 23 against 22 ms through the copy (safe, no win); 64K: 27 against 23 (the copy 17% faster),
  // plain 14 against 12.5.
  const std::vector<Sample> crossing = {{32768, 2.0, 2.0, 5.0, 4.0}, {65536, 5.0, 3.5, 9.0, 5.0}};
  const sp::Evidence e = evidence(kCtx, kCtx, crossing);
  check(sp::decide(e, resident, 142359).strata_from == 65536,
        "the copy measured faster from 64K: the 5090's 142,359 moves there");
  check(sp::decide(e, resident, 40000).strata_from == -1,
        "no depth before a fallback of 40,000 where the copy wins: it stands (never later)");
  check(sp::decide(e, resident, kCtx).strata_from == 65536, "a resident trial (fallback the context): 64K");
  // The 10% preference: 27 against 24.6 ms (9.8%) is not enough, against 24.4 (10.7%) it is.
  {
    std::vector<Sample> s = crossing;
    s[1].wide_strata = 24.6 - 18;
    check(sp::decide(evidence(kCtx, kCtx, s), resident, 142359).strata_from == -1,
          "a primary round 9.8% faster through the copy moves nothing");
    s[1].wide_strata = 24.4 - 18;
    check(sp::decide(evidence(kCtx, kCtx, s), resident, 142359).strata_from == 65536,
          "a primary round 10.7% faster through the copy moves the switch");
  }
  // The guard at the depth: the copy 17% faster on the primary width but plain decoding 15% slower through it.
  {
    std::vector<Sample> s = crossing;
    s[1].plain_strata = (9 + 5.0) / 0.85 - 9;
    const sp::Decision d = sp::decide(evidence(kCtx, kCtx, s), resident, 142359);
    check(d.strata_from == -1, "no switch where plain decoding would lose more than 10% (" + d.why + ")");
  }
  // The guard through the interval switched (the audit's case): primary/plain ratios 1.20/1.00 at 32K and 1.20/0.80
  // at 64K under a fallback of 128K.  32K wins alone, but rows from it to 128K would include 64K's plain loss.
  {
    const std::vector<Sample> s = {{32768, 2.0, 2.0, 9.0, 4.5}, {65536, 3.0, 6.0, 9.0, 4.5}};
    const sp::Decision d = sp::decide(evidence(kCtx, kCtx, s), resident, 131072);
    check(d.strata_from == -1, "a shallow win before a deeper measured regression moves nothing (" + d.why + ")");
    // Safe again deeper (plain 1.0 at 64K): 32K's win stands.
    const std::vector<Sample> ok = {{32768, 2.0, 2.0, 9.0, 4.5}, {65536, 3.0, 3.0, 9.0, 4.5}};
    check(sp::decide(evidence(kCtx, kCtx, ok), resident, 131072).strata_from == 32768,
          "a win safe through every deeper depth measured before the fallback: from it");
  }
  // Every primary width: rounds of 4 rows 20% faster through the copy but rounds of 8 only 5%.
  {
    sp::Evidence multi = evidence(kCtx, kCtx, {});
    multi.widths = {{1, 10.0}, {4, 15.0}, {8, 20.0}};
    multi.points = {{64, 1, 1.0, 1.5, 0}, {64, 4, 1.5, 2.0, 0}, {64, 8, 2.0, 3.0, 0},
                    {65536, 1, 3.0, 3.0, 0}, {65536, 4, 6.0, 1.0, 0}, {65536, 8, 9.0, 7.7, 0}};
    check(sp::decide(multi, resident, 142359).strata_from == -1, "a win on one primary width alone moves nothing");
    multi.points.back().strata_ms = 4.0;
    check(sp::decide(multi, resident, 142359).strata_from == 65536, "a win on every primary width moves it");
  }
  // The spread: paired samples 20% apart take the 17% gain away.
  {
    sp::Evidence noisy = e;
    for (sp::Point& q : noisy.points)
      if (q.depth == 65536) q.spread = 0.2;
    check(sp::decide(noisy, resident, 142359).strata_from == -1, "a win inside the samples' spread decides nothing");
  }
  // Exact as fast everywhere: the fallback stands, never later.
  {
    const std::vector<Sample> flat = {{32768, 2.0, 2.0, 5.0, 4.8}, {65536, 3.0, 3.0, 6.0, 5.8}};
    check(sp::decide(evidence(kCtx, kCtx, flat), resident, 50000).strata_from == -1,
          "exact measured as fast: the fallback of 50,000 stands");
  }
  // An incomplete probe decides nothing, even with a win.
  check(sp::decide(evidence(kCtx, kCtx, crossing, false), resident, 142359).strata_from == -1,
        "an incomplete probe decides nothing");
  // The floor: a win at 2,048 is no depth the rule takes; at 8,192 under a fallback of 100,000 it is.
  {
    const std::vector<Sample> early = {{2048, 2.0, 1.0, 9.0, 5.0}};
    check(sp::decide(evidence(kCtx, kCtx, early), resident, 100000).strata_from == -1,
          "no depth before kExactFloor");
    const std::vector<Sample> eight = {{8192, 2.0, 1.0, 9.0, 5.0}};
    check(sp::decide(evidence(kCtx, kCtx, eight), resident, 100000).strata_from == 8192, "8,192 past the floor");
  }
  // The stagings: the device part at 8,192 positions and 10 GB/s, the fallback (artificially) past it.  At 32K,
  // 24,584 positions of 10 KB cross the bus each round (24.6 ms), overlapped at best: exact's 8-row round 24.6 ms
  // against 22 through the copy.  At 1,000 GB/s the bus is free and the copy saves 4.5% only.
  {
    const sp::Placement spilled{kCtx, 8192, 0};
    sp::Evidence s = evidence(kCtx, 8192, {{16384, 1.5, 1.5, 3.0, 3.0}, {32768, 2.0, 2.0, 5.0, 4.0}});
    const sp::Decision d = sp::decide(s, spilled, 65536);
    check(d.strata_from == 32768, "exact over a 10 GB/s bus loses at 32K: from 32K (" + d.why + ")");
    s.stage_gbps = 1000;
    check(sp::decide(s, spilled, 65536).strata_from == -1, "over a fast bus the copy saves too little");
    s.stage_gbps = 0;
    check(sp::decide(s, spilled, 65536).strata_from == -1, "positions past the device part and no rate: undecided");
  }
  // Hosted copies: the copy ring's DMA (each hosted cache's own bytes) at a slow rate takes the copy's win away.
  {
    const sp::Placement hosted{kCtx, kCtx, 8};
    sp::Evidence h = evidence(kCtx, kCtx, crossing);
    h.hosted_copies = 8;
    h.hosted_bytes = 8 * 576;  // 8 caches' codes and grids a position: 6 s a round at 64K over 0.05 GB/s
    h.copy_gbps = 0.05;
    check(sp::decide(h, hosted, 142359).strata_from == -1, "a slow copy ring takes the copy's win away");
  }
  // Evidence that cannot answer.
  {
    sp::Evidence u = e;
    u.widths[1].round_ms = 0;
    check(sp::decide(u, resident, 142359).strata_from == -1, "a primary round not timed: undecided");
    check(sp::decide(e, {kCtx / 2, kCtx / 2, 0}, 100000).strata_from == -1, "another context's evidence");
    // The evidence reads to 64K + 8: a device part before that is another placement's, any past it the same.
    check(sp::reach(e) == 65536 + 8, "the evidence's reach: its deepest depth and widest rows");
    check(sp::decide(e, {kCtx, 32768, 0}, 142359).strata_from == -1, "a device part before the reach: another's");
    check(sp::decide(e, {kCtx, 65536 + 8, 0}, 142359).strata_from == 65536 &&
              sp::decide(e, {kCtx, kCtx - 1024, 0}, 142359).strata_from == 65536,
          "a device part past every position measured: the same evidence");
    check(sp::decide(e, {kCtx, kCtx, 2}, 142359).strata_from == -1, "another number of hosted copies' evidence");
    sp::Evidence missing = e;
    missing.points.erase(std::remove_if(missing.points.begin(), missing.points.end(),
                                        [](const sp::Point& q) { return q.depth == 65536 && q.rows == 8; }),
                         missing.points.end());
    check(sp::decide(missing, resident, 142359).strata_from == -1, "a width unmeasured at a depth: undecided");
    sp::Evidence none = e;
    none.visits = 0;
    check(sp::decide(none, resident, 142359).strata_from == -1, "no visit reads a copy: undecided");
  }
  // Plain decoding alone (no drafter): plain is the primary width.
  {
    sp::Evidence plain = e;
    plain.widths.resize(1);
    plain.points.erase(std::remove_if(plain.points.begin(), plain.points.end(),
                                      [](const sp::Point& q) { return q.rows != 1; }),
                       plain.points.end());
    // 64K plain: 14 against 12.5 ms, 12% faster through the copy.
    check(sp::decide(plain, resident, 142359).strata_from == 65536, "plain decoding's own round decides alone");
  }
}

// An RTX 5090's records of one placement (Inkling-2-Mini Q4_K_XL, 262,144 positions all on the GPU, CUDA_MODULE_LOADING=
// EAGER): their deep points within 1% of one another, but the first load after two minutes of GPU idle timed round_at
// (41) with paired samples 30% and 132% apart, against 5% in the next load.  Taken as a ratio, that spread cut every
// depth's: 139,264 measured instead of 65,536.  As time (a few tenths of a millisecond on a 10 ms round) it moves
// nothing: 65,536 from both.
sp::Evidence rtx5090(double short_plain_spread, double short_wide_spread) {
  sp::Evidence e;
  e.ctx = e.device_positions = e.staged_from = 262144;
  e.visits = 8;
  e.exact_bytes = 16896;
  e.stage_gbps = 19.5, e.copy_gbps = 17.6;
  e.round_at = 41;
  e.widths = {{1, 4.6634796758492785}, {8, 10.12376300493876}};
  e.points = {{41, 1, 0.07744, 0.26278, short_plain_spread},  {41, 8, 0.12237, 0.27802, short_wide_spread},
              {139264, 1, 2.63450, 1.51347, 0.0857},          {139264, 8, 25.62086, 2.12634, 0.0121},
              {131072, 1, 2.48627, 1.50298, 0.0779},          {131072, 8, 24.12275, 2.11571, 0.0021},
              {65536, 1, 1.29510, 1.12384, 0.0885},           {65536, 8, 12.16422, 1.32198, 0.0331},
              {32768, 1, 0.68070, 0.83034, 0.0852},           {32768, 8, 6.15027, 1.01888, 0.0285}};
  e.complete = true;
  return e;
}

void short_depth_jitter() {
  const sp::Placement at{262144, 262144, 0};
  const sp::Decision cold = sp::decide(rtx5090(0.30038, 1.31944), at, 140279);
  const sp::Decision warm = sp::decide(rtx5090(0.05488, 0.04727), at, 140258);
  check(cold.strata_from == 65536, "round_at's jitter 0.3 and 1.32 (a GPU waking from idle): 65,536 (" + cold.why + ")");
  check(warm.strata_from == 65536, "round_at's jitter 0.05: 65,536, the same switch (" + warm.why + ")");
  // A deep point that is itself noisy keeps the rule conservative: 64K's samples 90% apart, the switch later, at the
  // next depth the copy still wins at (128K), never past the fallback.
  sp::Evidence noisy = rtx5090(0.30038, 1.31944);
  for (sp::Point& q : noisy.points)
    if (q.depth == 65536) q.spread = 0.9;
  const sp::Decision deep = sp::decide(noisy, at, 140279);
  check(deep.strata_from == 131072, "64K's own samples 90% apart: from 128K, not 64K (" + deep.why + ")");
}

void validity() {
  const std::vector<int> rows{1, 8}, depths{64, 32768, 65536};
  const sp::Evidence e = evidence(262144, 262144, {{32768, 2.0, 2.0, 5.0, 4.0}, {65536, 5.0, 3.5, 9.0, 5.0}});
  std::string why;
  check(sp::valid(e, rows, depths, &why), "a complete probe's evidence is valid (" + why + ")");
  check(!sp::valid(e, {1, 4}, depths, &why) && !sp::valid(e, {1}, depths, &why) && !sp::valid(e, {1, 8, 16}, depths, &why),
        "other widths: not valid");
  check(!sp::valid(e, rows, {64, 32768}, &why) && !sp::valid(e, rows, {64, 32768, 65536, 131072}, &why) &&
            !sp::valid(e, rows, {128, 32768, 65536}, &why),
        "another schedule: not valid");
  sp::Evidence twice = e;
  twice.points[3] = twice.points[2];
  check(!sp::valid(twice, rows, depths, &why), "a point twice (another missing): not valid");
  sp::Evidence past = e;
  past.ctx = 65536 + 4;
  check(!sp::valid(past, rows, depths, &why), "a point whose rows pass the context: not valid");
  sp::Evidence negative = e;
  negative.points[0].exact_ms = -1;
  check(!sp::valid(negative, rows, depths, &why), "a negative time: not valid");
  check(!sp::valid(e, {8, 8}, {64, 32768, 65536}, &why), "a width twice: not valid");
  sp::Evidence zero = e;
  zero.points[3].strata_ms = 0;
  check(!sp::valid(zero, rows, depths, &why), "a zero time (no event the probe takes): not valid");
  zero = e;
  zero.points[0].exact_ms = 0;
  check(!sp::valid(zero, rows, depths, &why), "a zero exact time: not valid");
}

sp::Key key_of(const std::string& gpu = "RTX 5090", long long ctx = 262144) {
  sp::Key k;
  k.add("gpu", gpu).add("uuid", "00112233445566778899aabbccddeeff").add("driver", 13000).add("ctx", ctx);
  return k;
}

void keys() {
  check(key_of().text() == key_of().text() && key_of().hash() == key_of().hash(), "the same fields, the same key");
  check(key_of().text().rfind("version=" + std::to_string(sp::kVersion) + ";", 0) == 0, "the version first");
  check(key_of("RTX 4090").hash() != key_of().hash() && key_of("RTX 5090", 131072).hash() != key_of().hash(),
        "another device or context, another record");
  sp::Key odd;
  odd.add("name", "a;b=c\nd");
  check(odd.text().find("a_b_c_d") != std::string::npos, "separators in a value stay out of the key's syntax");
  // Every option the kernels or stagings depend on names its own record: exact attention's dispatch among them.
  const auto with = [](auto set) {
    sp::Options o;
    set(o);
    sp::Key k = key_of();
    sp::add_options(&k, o);
    return k.text();
  };
  const std::string base = with([](sp::Options&) {});
  check(with([](sp::Options& o) { o.rows_attention = true; }) != base &&
            with([](sp::Options& o) { o.rows_attention_from = 4096; }) != base &&
            with([](sp::Options& o) { o.rows_attention_parts = 2; }) != base &&
            with([](sp::Options& o) { o.rows_attention_q8 = true; }) != base,
        "rows_attention, rows_attention_from, rows_attention_parts and rows_attention_q: each its own record");
  check(with([](sp::Options& o) { o.attn_round_lean = true; }) != base &&
            with([](sp::Options& o) { o.attn_round_ctas = 48; }) != base &&
            with([](sp::Options& o) { o.attn_round_far = 128; }) != base &&
            with([](sp::Options& o) { o.pdl = true; }) != base &&
            with([](sp::Options& o) { o.attn_round_far = 128; }) != with([](sp::Options& o) { o.attn_round_far = 1; }),
        "attn_round_lean, attn_round_ctas, attn_round_far and pdl (a relative attention's exact round kernels): "
        "each its own record");
  check(with([](sp::Options& o) { o.strata_chunk = 64; }) != base &&
            with([](sp::Options& o) { o.stage_blocks = 8; }) != base &&
            with([](sp::Options& o) { o.stage_window = 8192; }) != base &&
            with([](sp::Options& o) { o.pinned_host_mb = 512; }) != base && with([](sp::Options&) {}) == base,
        "the selection's and the stagings' options too; the same options, the same record");
  const std::string path = sp::record_path("dir", key_of());
  check(path.size() > 7 && path.substr(path.size() - 7) == ".strata", "a record's file: <hash>.strata");
}

// The record's key across loads of one placement: an RTX 5090's 1M context loaded again and again has its fallback
// at 140,258 to 142,430 and its device part at 493,568 to 499,712 (both follow the free memory), every depth measured
// below 131,080 positions: one key for them all.  A device part before the depths' reach, other hosted copies,
// another resolution of the placement (a pageable layer, another copy ring) or another option: another key.
sp::Key schedule_key(int fallback, int dev, int hosted = 0, const std::string& resolved = "1048608,R:5t8x2,",
                     const sp::Options& o = {}) {
  const sp::Placement at{1 << 20, dev, hosted};
  sp::Key k;
  k.add("gpu", "RTX 5090").add("driver", 13050);
  sp::add_options(&k, o);
  sp::add_schedule(&k, at, resolved, {1, 8}, 41, sp::schedule(at, fallback, 8, 41));
  return k;
}

// Evidence of that placement on the schedule's depths (41; 128K, 64K, 32K, 16K), the RTX 5090's own times.
sp::Evidence rtx5090_1m(int dev) {
  sp::Evidence e = rtx5090(0.05488, 0.04727);
  e.ctx = 1 << 20;
  e.device_positions = e.staged_from = dev;
  e.points.erase(std::remove_if(e.points.begin(), e.points.end(), [](const sp::Point& q) { return q.depth == 139264; }),
                 e.points.end());
  e.points.push_back({16384, 1, 0.34512, 0.62104, 0.0712});
  e.points.push_back({16384, 8, 3.08811, 0.91043, 0.0244});
  return e;
}

fs::path scratch_dir(const std::string& name);

void schedule_keys() {
  const std::string base = schedule_key(140279, 499712).text();
  check(base.find("fallback") == std::string::npos, "no fallback in the key");
  for (const int fallback : {140279, 140258, 140362, 141127, 142430})
    for (const int dev : {499712, 493568, 1 << 20})
      check(schedule_key(fallback, dev).text() == base,
            "fallback " + std::to_string(fallback) + ", device part " + std::to_string(dev) + ": the same key");
  check(schedule_key(140279, 100000).text() != base && schedule_key(140279, 131072).text() != base &&
            schedule_key(140279, 131080).text() == base,
        "a device part before the reach (131,080): another key; at it, the same");
  check(schedule_key(140279, 499712, 4).text() != base, "other copies in host memory: another key");
  check(schedule_key(140279, 499712, 0, "1048608,R:5ht8x2,").text() != base &&
            schedule_key(140279, 499712, 0, "1048608,R:5pt8x2,").text() != base,
        "another resolution of the placement (a copy hosted, K/V pageable): another key");
  sp::Options rows_attention;
  rows_attention.rows_attention = true;
  check(schedule_key(140279, 499712, 0, "1048608,R:5t8x2,", rows_attention).text() != base,
        "rows_attention: another key");
  check(schedule_key(70000, 499712).text() != base, "a fallback far enough to change the depths: another key");

  // A load stores; the next, its fallback and device part moved, reads the record, measures nothing, and decides
  // with it for its own placement.
  const fs::path dir = scratch_dir("schedule-keys");
  const std::string d = dir.string();
  const std::vector<sp::Width> widths = {{1, 4.6634796758492785}, {8, 10.12376300493876}};
  const std::vector<int> depths = sp::schedule({1 << 20, 499712, 0}, 140279, 8, 41);
  check(sp::store(d, schedule_key(140279, 499712), rtx5090_1m(499712)), "the first load's record stored");
  int probes = 0;
  const sp::ProbeFn none = [&](double, sp::Evidence*, double*, std::string*) { return ++probes, false; };
  const sp::Prepared next =
      sp::prepare(sp::Mode::automatic, d, schedule_key(142430, 493568), widths, depths, sp::kBudgetMs, none);
  check(next.evidence && next.cached && probes == 0 && next.warm_ms == 0,
        "the next load (fallback 142,430, device part 493,568): the record, no probe and no kernel loaded (" +
            next.why + ")");
  if (next.evidence) {
    const sp::Decision at = sp::decide(*next.evidence, {1 << 20, 493568, 0}, 142430);
    check(at.strata_from == 65536, "... deciding for its own placement: 65,536 (" + at.why + ")");
  }
  std::error_code ec;
  fs::remove_all(dir, ec);
}

const std::vector<int> kRows{1, 8}, kDepths{64, 65536, 131072};

sp::Evidence sample_evidence() {
  sp::Evidence e = evidence(262144, 262144, {{65536, 5.0, 3.5, 9.0, 5.0}, {131072, 9.25, 5.125, 17.0, 7.5}});
  e.points[2].spread = 0.0625;
  e.wall_ms = 87.4;
  e.stage_gbps = 27.3;
  e.copy_gbps = 26.9;
  e.hosted_bytes = 1152;
  return e;
}

bool same(const sp::Evidence& a, const sp::Evidence& b) {
  if (a.ctx != b.ctx || a.device_positions != b.device_positions || a.hosted_copies != b.hosted_copies ||
      a.staged_from != b.staged_from || a.visits != b.visits || a.exact_bytes != b.exact_bytes ||
      a.hosted_bytes != b.hosted_bytes || a.stage_gbps != b.stage_gbps || a.copy_gbps != b.copy_gbps ||
      a.round_at != b.round_at || a.complete != b.complete || a.wall_ms != b.wall_ms ||
      a.widths.size() != b.widths.size() || a.points.size() != b.points.size())
    return false;
  for (size_t i = 0; i < a.widths.size(); ++i)
    if (a.widths[i].rows != b.widths[i].rows || a.widths[i].round_ms != b.widths[i].round_ms) return false;
  for (size_t i = 0; i < a.points.size(); ++i) {
    const sp::Point &p = a.points[i], &q = b.points[i];
    if (p.depth != q.depth || p.rows != q.rows || p.exact_ms != q.exact_ms || p.strata_ms != q.strata_ms ||
        p.spread != q.spread)
      return false;
  }
  return true;
}

fs::path scratch_dir(const std::string& name) {
  return fs::temp_directory_path() /
         ("flyx-strata-profile-" + name + "-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
}

int files_in(const fs::path& dir) {
  std::error_code ec;
  int n = 0;
  if (fs::exists(dir, ec))
    for (const auto& f : fs::directory_iterator(dir, ec)) n += f.is_regular_file();
  return n;
}

void records() {
  const sp::Key k = key_of();
  const sp::Evidence e = sample_evidence();
  const std::string text = sp::serialize(k, e);
  sp::Evidence back;
  check(sp::parse(text, k, kRows, kDepths, &back) && same(back, e), "a record reads back as written, every value's bits");
  check(!sp::parse(text, key_of("RTX 4090"), kRows, kDepths, &back), "another key's record: a miss");
  check(!sp::parse(text, k, {1, 4}, kDepths, &back) && !sp::parse(text, k, {1}, kDepths, &back),
        "a record of other widths: a miss");
  check(!sp::parse(text, k, kRows, {64, 65536}, &back), "a record of another schedule: a miss");
  const auto damaged = [&](const std::string& t, const std::string& what) {
    sp::Evidence x = sample_evidence();
    x.ctx = -7;
    check(!sp::parse(t, k, kRows, kDepths, &x) && x.ctx == -7, what + ": a miss, nothing read");
  };
  damaged(text.substr(0, text.size() - 4), "a record cut before its end");
  damaged(text.substr(0, text.size() / 2), "half a record");
  damaged("", "an empty file");
  std::string other = text;
  other.replace(other.find(' ') + 1, std::to_string(sp::kVersion).size(), std::to_string(sp::kVersion + 1));
  damaged(other, "another version's record");
  std::string bad = text;
  bad.replace(bad.find("point 64 1"), 10, "point -64 1");
  damaged(bad, "a negative depth");
  std::string extra = text;
  extra.insert(extra.find("end\n"), "surprise 1\n");
  damaged(extra, "an unknown line");
  std::string nan = text;
  nan.replace(nan.find("gbps ") + 5, 4, "nan ");
  damaged(nan, "a value not finite");
  std::string twice = text;
  twice.insert(twice.find("end\n"), "round_at 64\n");
  damaged(twice, "a field twice");
  std::string lost = text;
  lost.erase(lost.find("complete"), lost.find('\n', lost.find("complete")) - lost.find("complete") + 1);
  damaged(lost, "a field missing");
  std::string point_twice = text;
  const size_t p0 = point_twice.find("point 64 1 ");
  point_twice.insert(p0, point_twice.substr(p0, point_twice.find('\n', p0) - p0 + 1));
  damaged(point_twice, "a point twice");
  std::string big = text;
  big.replace(big.find("point 131072 8"), 14, "point 2147483647 8");
  damaged(big, "a point whose rows overflow past the context");
  std::string partial = text;
  partial.replace(partial.find("complete 1"), 10, "complete 0");
  damaged(partial, "an incomplete probe's record");
  std::string zero = text;
  zero.replace(zero.find("point 64 1 1 1.5"), 16, "point 64 1 0 1.5");
  damaged(zero, "a record with a zero time");

  // The files: written through a file of its own, read back, replaced, and damaged or absent ones as misses.
  const fs::path dir = scratch_dir("records");
  const std::string d = dir.string();
  sp::Evidence got;
  check(!sp::load(d, k, kRows, kDepths, &got), "no directory: a miss");
  check(!sp::load("", k, kRows, kDepths, &got) && !sp::store("", k, e), "no directory named: nothing read or written");
  check(sp::store(d, k, e) && fs::exists(sp::record_path(d, k)), "a record stored where its key names");
  check(sp::load(d, k, kRows, kDepths, &got) && same(got, e), "... and read back");
  sp::Evidence later = e;
  later.points.back().strata_ms = 6.0;
  check(sp::store(d, k, later) && sp::load(d, k, kRows, kDepths, &got) && same(got, later),
        "a record stored again replaces it");
  for (const auto& f : fs::directory_iterator(dir))
    check(f.path().filename().string().find(".tmp.") == std::string::npos, "no file of a write left behind");
  check(files_in(dir) == 1, "one record a key");
  check(!sp::load(d, key_of("RTX 4090"), kRows, kDepths, &got), "another key: a miss");
  {  // A write whose commit would come past its deadline: the file written, not renamed, removed.
    const fs::path late = dir / "late";
    const auto past = std::chrono::steady_clock::now() - std::chrono::milliseconds(1);
    check(!sp::store(late.string(), k, e, past) && files_in(late) == 0,
          "a record committed past its deadline: not written, no file of the write left");
    check(sp::store(late.string(), k, e, std::chrono::steady_clock::now() + std::chrono::seconds(30)) &&
              files_in(late) == 1,
          "... and within it, written");
    std::error_code gone;
    fs::remove_all(late, gone);
  }
  {
    std::ofstream f(fs::path(sp::record_path(d, k)), std::ios::binary | std::ios::trunc);
    f << "flyx-strata-profile " << sp::kVersion << "\ngarbage\n";
  }
  check(!sp::load(d, k, kRows, kDepths, &got), "a damaged record: a miss");
  {
    std::ofstream f(fs::path(sp::record_path(d, k)), std::ios::binary | std::ios::trunc);
    f << std::string(70000, 'x');
  }
  check(!sp::load(d, k, kRows, kDepths, &got), "a file too large to be a record: a miss");
  check(sp::store(d, k, e) && sp::load(d, k, kRows, kDepths, &got) && same(got, e),
        "a damaged record replaced by the next store");
  {
    const fs::path blocked = dir / "a-file";
    std::ofstream(blocked) << "x";
    check(!sp::store((blocked / "sub").string(), k, e), "a directory that cannot be made: false, nothing thrown");
  }
  std::error_code ec;
  fs::remove_all(dir, ec);
}

// What a load keeps: only a complete probe within the time it was given is published and stored; a record that
// is valid stands in for a probe; nothing else reaches the advice or the disk.
void publishing() {
  const sp::Key k = key_of();
  std::vector<sp::Width> widths = {{1, 11.0}, {8, 21.0}};
  int calls = 0;
  sp::Evidence give = sample_evidence();
  bool ok = true;
  const sp::ProbeFn probe = [&](double budget_ms, sp::Evidence* out, double*, std::string* why) {
    ++calls;
    if (!ok) return *why = "the probe failed", false;
    *out = give;
    (void)budget_ms;
    return true;
  };
  const fs::path dir = scratch_dir("publish");
  const std::string d = dir.string();
  auto run = [&](sp::Mode mode, double left = sp::kBudgetMs) {
    return sp::prepare(mode, d, k, widths, kDepths, left, probe);
  };
  // A probe that ran out of time, or did not measure every depth: nothing published, nothing stored.
  give.complete = false;
  sp::Prepared p = run(sp::Mode::automatic);
  check(!p.evidence && calls == 1 && files_in(dir) == 0, "an incomplete probe: no evidence, no record (" + p.why + ")");
  give.complete = true;
  give.wall_ms = sp::kBudgetMs + 30;
  p = run(sp::Mode::automatic);
  check(!p.evidence && calls == 2 && files_in(dir) == 0, "a probe past its deadline: no evidence, no record");
  give.wall_ms = 120;
  p = run(sp::Mode::automatic, 100);
  check(!p.evidence && calls == 3 && files_in(dir) == 0, "a probe past the time left this load: no evidence");
  p = run(sp::Mode::automatic, 0);
  check(!p.evidence && calls == 3, "no time left this load: no probe");
  ok = false;
  p = run(sp::Mode::automatic);
  check(!p.evidence && calls == 4 && files_in(dir) == 0, "a probe that measured nothing: no evidence");
  ok = true;
  sp::Evidence short_only = sample_evidence();
  short_only.points.resize(2);  // the short depth alone
  std::swap(give, short_only);
  p = run(sp::Mode::automatic);
  check(!p.evidence && calls == 5 && files_in(dir) == 0, "a probe of the short depth alone: no evidence, no record");
  std::swap(give, short_only);
  // nocache: measured, used, neither read nor written.
  p = run(sp::Mode::nocache);
  check(p.evidence && !p.cached && calls == 6 && files_in(dir) == 0, "nocache: measured and used, no record written");
  // auto: measured and stored; the next load reads it in place of a probe, its rounds this load's.
  p = run(sp::Mode::automatic);
  check(p.evidence && !p.cached && calls == 7 && files_in(dir) == 1, "auto: measured, used and stored");
  widths = {{1, 12.5}, {8, 22.5}};
  p = run(sp::Mode::automatic);
  check(p.evidence && p.cached && calls == 7 && p.evidence->widths[0].round_ms == 12.5 &&
            p.evidence->widths[1].round_ms == 22.5,
        "a record of an earlier load: no probe, its rounds re-priced with this load's");
  p = run(sp::Mode::nocache);
  check(p.evidence && !p.cached && calls == 8, "nocache: the record not read");
  // A record of other widths is a miss.
  widths = {{1, 12.5}, {4, 16.0}};
  p = sp::prepare(sp::Mode::automatic, d, k, widths, kDepths, sp::kBudgetMs, probe);
  check(calls == 9 && !p.evidence, "a record of other widths: a miss (then the probe, of the widths it measures)");
  // The load's time is one deadline: the probe gets what the lookup left, and a call that ran past the time it was
  // given (the probe's own report notwithstanding) publishes nothing.
  {
    double given = -1;
    const sp::ProbeFn slow = [&](double budget_ms, sp::Evidence* out, double*, std::string*) {
      given = budget_ms;
      std::this_thread::sleep_for(std::chrono::milliseconds(60));
      *out = sample_evidence();
      out->wall_ms = 1;  // what it says it took
      return true;
    };
    std::error_code ec;
    fs::remove_all(dir, ec);
    widths = {{1, 12.5}, {8, 22.5}};
    p = sp::prepare(sp::Mode::automatic, d, k, widths, kDepths, 40, slow);
    check(!p.evidence && given > 0 && given <= 40 && files_in(dir) == 0,
          "a probe that ran past the load's time left: no evidence, no record (" + p.why + ")");
    p = sp::prepare(sp::Mode::automatic, d, k, widths, kDepths, -1, slow);
    check(!p.evidence && files_in(dir) == 0, "no time left: neither lookup nor probe used");
    // A probe that returns just inside the time it was given: what follows it (the checks, the record's write and
    // rename) is inside the deadline too, or neither the evidence is used nor the record kept; never one without
    // the other.
    for (int i = 0; i < 4; ++i) {
      std::error_code clear;
      fs::remove_all(dir, clear);
      const sp::ProbeFn edge = [&](double budget_ms, sp::Evidence* out, double*, std::string*) {
        std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(std::max(0.0, budget_ms - 1.5)));
        *out = sample_evidence();
        out->wall_ms = 1;
        return true;
      };
      const auto t0 = std::chrono::steady_clock::now();
      p = sp::prepare(sp::Mode::automatic, d, k, widths, kDepths, 30, edge);
      const double took = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      check(bool(p.evidence) == (files_in(dir) == 1) && (!p.evidence || took < 30 + 5),
            "at the deadline's edge (" + std::to_string(took) + " ms of 30): the evidence used only with its record");
    }
  }
  // A probe's kernels' first launches (CUDA's lazy loading of their modules: 481-489 ms on an RTX 5090, driver
  // 620.70.10) come before its measurement and are no part of its time: 500 ms of them, then 20 ms measuring, inside
  // the 250 ms budget, the evidence used and stored; the next load reads the record and runs no probe, so loads no
  // kernel.  A measurement past the budget after them is still past it: no evidence, no record.
  {
    std::error_code clear;
    fs::remove_all(dir, clear);
    widths = {{1, 12.5}, {8, 22.5}};
    double given = -1;
    const auto warmed_probe = [&](int warm_ms, int measure_ms) {
      return sp::ProbeFn([&given, warm_ms, measure_ms](double budget_ms, sp::Evidence* out, double* warm,
                                                       std::string*) {
        given = budget_ms;
        const auto t0 = std::chrono::steady_clock::now();
        std::this_thread::sleep_for(std::chrono::milliseconds(warm_ms));
        *warm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::this_thread::sleep_for(std::chrono::milliseconds(measure_ms));
        *out = sample_evidence();
        out->wall_ms = measure_ms;
        return true;
      });
    };
    const auto t0 = std::chrono::steady_clock::now();
    p = sp::prepare(sp::Mode::automatic, d, k, widths, kDepths, sp::kBudgetMs, warmed_probe(500, 20));
    const double took = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    check(p.evidence && !p.cached && p.warm_ms >= 500 && took >= 520 && given > 0 && given <= sp::kBudgetMs &&
              files_in(dir) == 1,
          "500 ms of first launches, then 20 ms measuring: used and stored, " + std::to_string(int(p.warm_ms)) +
              " ms of the call's " + std::to_string(int(took)) + " outside the budget (" + p.why + ")");
    if (p.evidence) {
      // The sample's copy ring (1,152 bytes a position at 26.9 GB/s) takes 64K's win: from 128K.
      const sp::Decision at = sp::decide(*p.evidence, {262144, 262144, 0}, 142359);
      check(at.strata_from == 131072, "... deciding as the evidence says: 131,072 (" + at.why + ")");
    }
    int again = 0;
    const sp::ProbeFn counted = [&](double, sp::Evidence*, double*, std::string*) { return ++again, false; };
    p = sp::prepare(sp::Mode::automatic, d, k, widths, kDepths, sp::kBudgetMs, counted);
    check(p.evidence && p.cached && again == 0 && p.warm_ms == 0,
          "the next load: the record, no probe run, nothing loaded");
    fs::remove_all(dir, clear);
    p = sp::prepare(sp::Mode::automatic, d, k, widths, kDepths, 40, warmed_probe(100, 60));
    check(!p.evidence && p.warm_ms >= 100 && files_in(dir) == 0,
          "100 ms of first launches, then 60 ms measuring against 40: no evidence, no record (" + p.why + ")");
  }
  // A probe whose deep samples disagree widely (an RTX 5090's first load after its files left the page cache: the
  // copy 30-50% slow, pairs 25-42% apart) decides its own load but is not kept; the next load measures again, and a
  // quiet probe is kept.
  {
    std::error_code clear;
    fs::remove_all(dir, clear);
    int probes = 0;
    double deep_spread = 0.35;
    const sp::ProbeFn noisy = [&](double, sp::Evidence* out, double*, std::string*) {
      ++probes;
      *out = sample_evidence();
      for (sp::Point& q : out->points)
        if (q.depth != out->round_at) q.spread = std::max(q.spread, deep_spread);
      out->wall_ms = 10;
      return true;
    };
    p = sp::prepare(sp::Mode::automatic, d, k, widths, kDepths, sp::kBudgetMs, noisy);
    check(p.evidence && !p.cached && files_in(dir) == 0 && p.why.find("not kept") != std::string::npos,
          "deep pairs 35% apart: used this load, not kept (" + p.why + ")");
    p = sp::prepare(sp::Mode::automatic, d, k, widths, kDepths, sp::kBudgetMs, noisy);
    check(probes == 2 && p.evidence && !p.cached, "... so the next load measures again");
    deep_spread = 0.09;
    p = sp::prepare(sp::Mode::automatic, d, k, widths, kDepths, sp::kBudgetMs, noisy);
    check(probes == 3 && p.evidence && files_in(dir) == 1 && p.why == "measured",
          "a quiet probe (pairs 9% apart): kept");
    fs::remove_all(dir, clear);
  }
  // A probe that throws: no evidence, nothing escapes.
  const sp::ProbeFn thrower = [](double, sp::Evidence*, double*, std::string*) -> bool {
    throw std::runtime_error("boom");
  };
  p = sp::prepare(sp::Mode::nocache, d, k, widths, kDepths, sp::kBudgetMs, thrower);
  check(!p.evidence && p.why.find("boom") != std::string::npos, "a probe that throws: no evidence, said why");
  std::error_code ec;
  fs::remove_all(dir, ec);
}

}  // namespace

int main() {
  modes();
  schedules();
  rule();
  short_depth_jitter();
  validity();
  keys();
  schedule_keys();
  records();
  publishing();
  return flyx::test::finish("strata_profile_test");
}
