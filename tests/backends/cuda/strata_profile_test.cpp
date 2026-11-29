// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// FLYX_KV_AUTO's measured switch, host side (backends/cuda/runtime/strata_profile.h): the rule that turns a probe's
// measurements into a switch (the 10% preference for exact attention, the guard on every width, the stagings' and
// hosted copies' DMA priced serial and overlapped, the spread, the floor, an incomplete probe), the depths a probe
// takes for a placement, and the records a later load reads (their key, a round trip, damaged, stale or another key's
// records as misses, the write through a file of its own).  Option strata_profile's spellings.
#include "backends/cuda/runtime/strata_profile.h"
#include "tests/common/check.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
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
  // No calibration, a switch at its floor or a context too short: nothing to measure.
  check(sp::schedule({262144, 262144, 0}, 142359, 8, 0).empty(), "no depth without a timed round");
  check(sp::schedule({1 << 20, 2048, 13}, 4096, 4, 64).empty(), "no depth with the switch at its floor");
  check(sp::schedule({8192, 8192, 0}, 8192, 8, 64).empty(), "no depth in a context with no deep one");
  // An RTX 5090 resident long context: the short depth first, then the deep ones nearest the fallback, the deepest
  // the rows fit before the context's end among them.
  const std::vector<int> resident = sp::schedule({262144, 262144, 0}, 142359, 8, 64);
  check(resident == std::vector<int>({64, 131072, 261120, 65536, 32768}),
        "resident 262,144: 64 then 128K, the last 1,024 the rows fit, 64K, 32K");
  // A spilled 1M context, its device part 24,576 (the fallback there): the depths about it.
  const std::vector<int> spilled = sp::schedule({1 << 20, 24576, 4}, 24576, 4, 64);
  check(spilled == std::vector<int>({64, 32768, 16384, 65536, 8192}), "spilled 1M: 32K, 16K, 64K and 8K about D");
  for (const auto& s : {resident, spilled}) {
    check(int(s.size()) <= 1 + sp::kMaxDepths, "at most kMaxDepths deep depths");
    for (size_t i = 1; i < s.size(); ++i) check(s[i] >= 8192, "deep depths from 8192");
  }
  check(sp::schedule({262144, 262144, 0}, 142359, 16, 64)[2] == 261120 &&
            sp::schedule({300000, 300000, 0}, 290000, 8, 64)[1] == 299008,
        "the deepest depth leaves the rows room before the context's end, in whole 1,024s");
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
  e.device_positions = dev;
  e.visits = 8;
  e.exact_bytes = 1e4;  // 10 KB a position over the round's visits
  e.copy_bytes = 576;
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
  // 32K: an 8-row round 23 against 22 ms through the copy (exact holds); 64K: 27 against 23 (the copy 17% faster),
  // plain 14 against 12.5 (no width slower through it).
  const std::vector<Sample> crossing = {{32768, 2.0, 2.0, 5.0, 4.0}, {65536, 5.0, 3.5, 9.0, 5.0}};
  const sp::Evidence e = evidence(kCtx, kCtx, crossing);
  check(sp::decide(e, resident, 142359).strata_from == 65536,
        "a fallback past the measured crossing (the 5090's 142,359) moves to the first depth the copy wins at");
  check(sp::decide(e, resident, 40000).strata_from == 40000, "a fallback inside the bracket [32K, 64K] stays");
  check(sp::decide(e, resident, 20000).strata_from == 32768,
        "a fallback before the deepest depth exact holds at moves to it");
  // The 10% preference: 27 against 24.6 ms (9.8%) is not enough, against 24.4 (10.7%) it is.
  {
    std::vector<Sample> s = crossing;
    s[1].wide_strata = 24.6 - 18;
    check(sp::decide(evidence(kCtx, kCtx, s), resident, 142359).strata_from != 65536,
          "a primary round 9.8% faster through the copy does not move the switch there");
    s[1].wide_strata = 24.4 - 18;
    check(sp::decide(evidence(kCtx, kCtx, s), resident, 142359).strata_from == 65536,
          "a primary round 10.7% faster through the copy does");
  }
  // The guard on every width: the copy 17% faster on the primary width but plain decoding 15% slower through it.
  {
    std::vector<Sample> s = crossing;
    s[1].plain_strata = (9 + 5.0) / 0.85 - 9;
    const sp::Decision d = sp::decide(evidence(kCtx, kCtx, s), resident, 142359);
    check(d.strata_from == -1, "no switch where plain decoding would lose more than 10% (" + d.why + ")");
  }
  // The spread: paired samples 20% apart take the 17% gain away.
  {
    sp::Evidence noisy = e;
    for (sp::Point& q : noisy.points)
      if (q.depth == 65536) q.spread = 0.2;
    check(sp::decide(noisy, resident, 142359).strata_from == -1, "a win inside the samples' spread decides nothing");
  }
  // Exact holding at every depth of a complete probe: the switch at the deepest of them or the fallback's, later.
  {
    const std::vector<Sample> flat = {{32768, 2.0, 2.0, 5.0, 4.8}, {65536, 3.0, 3.0, 6.0, 5.8}};
    check(sp::decide(evidence(kCtx, kCtx, flat), resident, 50000).strata_from == 65536,
          "exact measured as fast to 64K moves a fallback of 50,000 there");
    check(sp::decide(evidence(kCtx, kCtx, flat), resident, 142359).strata_from == 142359,
          "... and keeps a later one");
    check(sp::decide(evidence(kCtx, kCtx, flat, false), resident, 50000).strata_from == -1,
          "an incomplete probe (the deadline) with no win decides nothing: the fallback stands");
    check(sp::decide(evidence(65536 + 8, 65536 + 8, flat), {65536 + 8, 65536 + 8, 0}, 65536 + 8).strata_from ==
              65536 + 8,
          "exact holding to the context's end: every position exact (the context)");
  }
  // An incomplete probe that saw the copy win still decides (the depths measured bracket the crossing).
  check(sp::decide(evidence(kCtx, kCtx, crossing, false), resident, 142359).strata_from == 65536,
        "an incomplete probe with a win decides");
  // The floor: the copy winning at the first deep depth, no depth exact holds at.
  {
    const std::vector<Sample> early = {{8192, 2.0, 1.0, 9.0, 5.0}};
    check(sp::decide(evidence(kCtx, kCtx, early), resident, 4096).strata_from == sp::kExactFloor,
          "never before kExactFloor");
  }
  // The stagings: the same attention with the device part at 8,192 positions and 10 GB/s.  At 32K, 24,584 positions
  // of 10 KB cross the bus each round (24.6 ms), overlapped at best: exact's 8-row round 24.6 ms against 22 through
  // the copy, which wins.  At 16K the bus's 8.2 ms may be hidden or not (21 or 29.2 ms against 21): undecided, so the
  // fallback, the device part, stays.  At 1,000 GB/s exact holds at both: the switch moves past the device part.
  {
    const sp::Placement spilled{kCtx, 8192, 0};
    sp::Evidence s = evidence(kCtx, 8192, {{16384, 1.5, 1.5, 3.0, 3.0}, {32768, 2.0, 2.0, 5.0, 4.0}});
    const sp::Decision d = sp::decide(s, spilled, 8192);
    check(d.strata_from == 8192, "the copy wins at 32K over a 10 GB/s bus, 16K undecided: the device part (" + d.why +
                                     ")");
    s.stage_gbps = 1000;
    check(sp::decide(s, spilled, 8192).strata_from == 32768,
          "exact over a fast bus measured as fast to 32K: the switch past the device part");
    s.stage_gbps = 0;
    check(sp::decide(s, spilled, 8192).strata_from == -1, "positions past the device part and no rate: undecided");
  }
  // Hosted copies: the copy ring's DMA at a slow rate makes the copy lose where its attention alone wins.
  {
    const sp::Placement hosted{kCtx, kCtx, 8};
    sp::Evidence h = evidence(kCtx, kCtx, crossing);
    h.hosted_copies = 8;
    h.copy_gbps = 0.05;  // 8 copies of 64K positions x 576 B over 0.05 GB/s: 6 s a round
    const sp::Decision d = sp::decide(h, hosted, 142359);
    check(d.strata_from != 65536, "a slow copy ring takes the copy's win away (" + d.why + ")");
  }
  // What the evidence cannot answer.
  {
    sp::Evidence u = e;
    u.widths[0].round_ms = 0;
    check(sp::decide(u, resident, 142359).strata_from == -1, "no calibrated plain round: undecided");
    check(sp::decide(e, {kCtx / 2, kCtx / 2, 0}, 100000).strata_from == -1, "another context's evidence: undecided");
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
  const std::string path = sp::record_path("dir", key_of());
  check(path.size() > 7 && path.substr(path.size() - 7) == ".strata", "a record's file: <hash>.strata");
}

sp::Evidence sample_evidence() {
  sp::Evidence e = evidence(262144, 262144, {{65536, 5.0, 3.5, 9.0, 5.0}, {131072, 9.25, 5.125, 17.0, 7.5}});
  e.points[2].spread = 0.0625;
  e.wall_ms = 87.4;
  e.stage_gbps = 27.3;
  e.copy_gbps = 26.9;
  return e;
}

bool same(const sp::Evidence& a, const sp::Evidence& b) {
  if (a.ctx != b.ctx || a.device_positions != b.device_positions || a.hosted_copies != b.hosted_copies ||
      a.visits != b.visits || a.exact_bytes != b.exact_bytes || a.copy_bytes != b.copy_bytes ||
      a.stage_gbps != b.stage_gbps || a.copy_gbps != b.copy_gbps || a.round_at != b.round_at ||
      a.complete != b.complete || a.wall_ms != b.wall_ms || a.widths.size() != b.widths.size() ||
      a.points.size() != b.points.size())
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

void records() {
  const sp::Key k = key_of();
  const sp::Evidence e = sample_evidence();
  const std::string text = sp::serialize(k, e);
  sp::Evidence back;
  check(sp::parse(text, k, &back) && same(back, e), "a record reads back as written, every value's bits");
  check(!sp::parse(text, key_of("RTX 4090"), &back), "another key's record: a miss");
  const auto damaged = [&](const std::string& t, const std::string& what) {
    sp::Evidence x = sample_evidence();
    x.ctx = -7;
    check(!sp::parse(t, k, &x) && x.ctx == -7, what + ": a miss, nothing read");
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

  // The files: written through a file of its own, read back, replaced, and damaged or absent ones as misses.
  const fs::path dir = fs::temp_directory_path() /
                       ("flyx-strata-profile-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  const std::string d = dir.string();
  sp::Evidence got;
  check(!sp::load(d, k, &got), "no directory: a miss");
  check(!sp::load("", k, &got) && !sp::store("", k, e), "no directory named: nothing read or written");
  check(sp::store(d, k, e) && fs::exists(sp::record_path(d, k)), "a record stored where its key names");
  check(sp::load(d, k, &got) && same(got, e), "... and read back");
  sp::Evidence later = e;
  later.points.back().strata_ms = 6.0;
  check(sp::store(d, k, later) && sp::load(d, k, &got) && same(got, later), "a record stored again replaces it");
  int files = 0;
  for (const auto& f : fs::directory_iterator(dir)) {
    ++files;
    check(f.path().filename().string().find(".tmp.") == std::string::npos, "no file of a write left behind");
  }
  check(files == 1, "one record a key");
  check(!sp::load(d, key_of("RTX 4090"), &got), "another key: a miss");
  {
    std::ofstream f(fs::path(sp::record_path(d, k)), std::ios::binary | std::ios::trunc);
    f << "flyx-strata-profile " << sp::kVersion << "\ngarbage\n";
  }
  check(!sp::load(d, k, &got), "a damaged record: a miss");
  {
    std::ofstream f(fs::path(sp::record_path(d, k)), std::ios::binary | std::ios::trunc);
    f << std::string(70000, 'x');
  }
  check(!sp::load(d, k, &got), "a file too large to be a record: a miss");
  check(sp::store(d, k, e) && sp::load(d, k, &got) && same(got, e), "a damaged record replaced by the next store");
  {
    const fs::path blocked = dir / "a-file";
    std::ofstream(blocked) << "x";
    check(!sp::store((blocked / "sub").string(), k, e), "a directory that cannot be made: false, nothing thrown");
  }
  std::error_code ec;
  fs::remove_all(dir, ec);
}

}  // namespace

int main() {
  modes();
  schedules();
  rule();
  keys();
  records();
  return flyx::test::finish("strata_profile_test");
}
