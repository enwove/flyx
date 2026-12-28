// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Tests for the runs a streamed piece spends on the device (core/plan/piece_runs.h) and the byte sets they are made of
// (core/plan/byte_spans.h): random pieces against a model that keeps one flag a byte and merges runs one pair at a
// time, from scratch after each, and the cases the rules are there for.
#include <algorithm>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "core/plan/byte_spans.h"
#include "core/plan/piece_runs.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;
using plan::ByteSpan;
using plan::ByteSpans;
using plan::PieceRun;
using plan::PieceRuns;
using plan::PieceUse;
using plan::SubUseRange;

namespace {

constexpr size_t kBytes = 48;
using Flags = std::vector<bool>;  // one a byte

using Rng = std::mt19937;
int pick(Rng& rng, int lo, int hi) { return lo + int(rng() % uint32_t(hi - lo + 1)); }
bool chance(Rng& rng, int percent) { return pick(rng, 1, 100) <= percent; }

void set(Flags& f, uint64_t begin, uint64_t end) {
  for (uint64_t b = begin; b < end; ++b) f[size_t(b)] = true;
}
Flags flags_of(const ByteSpans& spans) {
  Flags f(kBytes, false);
  for (const ByteSpan& s : spans) set(f, s.first, s.second);
  return f;
}
bool sorted_and_apart(const ByteSpans& spans) {
  for (size_t i = 0; i < spans.size(); ++i) {
    if (spans[i].first >= spans[i].second || (i > 0 && spans[i].first <= spans[i - 1].second)) return false;
  }
  return true;
}
ByteSpan random_span(Rng& rng) {
  const uint64_t begin = uint64_t(pick(rng, 0, kBytes));
  return {begin, uint64_t(pick(rng, int(begin), int(kBytes)))};
}

void test_byte_spans_match_a_flag_a_byte() {
  Rng rng(1);
  int wrong = 0;
  for (int round = 0; round < 3000; ++round) {
    ByteSpans a, b;
    Flags fa(kBytes, false), fb(kBytes, false);
    for (int i = pick(rng, 0, 6); i > 0; --i) {
      const ByteSpan s = random_span(rng);
      plan::add_span(a, s.first, s.second);
      set(fa, s.first, s.second);
    }
    for (int i = pick(rng, 0, 6); i > 0; --i) {
      const ByteSpan s = random_span(rng);
      Flags added(kBytes, false);
      set(added, s.first, s.second);
      plan::add_span_outside(b, s.first, s.second, a);
      for (size_t x = 0; x < kBytes; ++x) fb[x] = fb[x] || (added[x] && !fa[x]);
    }
    const ByteSpans left = plan::spans_outside(a, b);
    Flags fl(kBytes, false);
    for (size_t x = 0; x < kBytes; ++x) fl[x] = fa[x] && !fb[x];
    wrong += flags_of(a) != fa || flags_of(b) != fb || flags_of(left) != fl;
    wrong += !sorted_and_apart(a) || !sorted_and_apart(b) || !sorted_and_apart(left);
  }
  check(wrong == 0, "byte sets hold what was added, sorted and apart (" + std::to_string(wrong) + " wrong)");
}

// One use of a piece as the test writes it: its ranges, one or several.
struct Use {
  int step = 0;
  std::vector<SubUseRange> ranges;
};

// The uses as the walk's index hands them over: hulls, and the ranges themselves where there are several.
// The index refers to the ranges of `uses`, which must outlive it: a temporary list does not compile.
std::vector<PieceUse> index_of(std::vector<Use>&& uses) = delete;
std::vector<PieceUse> index_of(const std::vector<Use>& uses) {
  std::vector<PieceUse> out;
  for (const Use& u : uses) {
    PieceUse p;
    p.step = u.step;
    for (const SubUseRange& r : u.ranges) {
      if (r.r_end > r.r_begin) {
        const bool first = p.read_end == p.read_begin;
        p.read_begin = first ? r.r_begin : std::min(p.read_begin, r.r_begin);
        p.read_end = first ? r.r_end : std::max(p.read_end, r.r_end);
      }
      if (r.has_write) {
        p.write_begin = p.has_write ? std::min(p.write_begin, r.w_begin) : r.w_begin;
        p.write_end = p.has_write ? std::max(p.write_end, r.w_end) : r.w_end;
        p.has_write = true;
      }
    }
    if (u.ranges.size() > 1) p.sub_ranges = u.ranges;
    out.push_back(p);
  }
  return out;
}

// What a run moves, a flag a byte.
struct SlowRun {
  size_t first = 0, end = 0;  // uses
  uint64_t begin = 0, bytes = 0, padding = 0;
  Flags pulls, allocates, writes;
  bool writes_any = false;
};

struct Model {
  const interfaces::ResourceObject& object;
  const std::vector<PieceUse>& uses;
  int pull_ahead;

  Flags prior() const {
    Flags f(kBytes, false);
    for (const auto& [begin, end] : object.prior_host_valid) set(f, begin, std::min<uint64_t>(end, kBytes));
    return f;
  }

  SlowRun run(size_t first, size_t end, const Flags& host, bool is_first) const {
    SlowRun r;
    r.first = first;
    r.end = end;
    r.pulls = r.allocates = r.writes = Flags(kBytes, false);
    // Without planes the piece is its hull: read as one range, written as one.
    std::vector<SubUseRange> ranges;
    bool planes = false, any_read = false;
    uint64_t read_end = 0, first_write = kBytes, write_begin = kBytes, write_end = 0;
    for (size_t i = first; i < end; ++i) {
      const PieceUse& u = uses[i];
      planes = planes || !u.sub_ranges.empty();
      if (u.sub_ranges.empty()) ranges.push_back({u.read_begin, u.read_end, u.has_write, u.write_begin, u.write_end});
      ranges.insert(ranges.end(), u.sub_ranges.begin(), u.sub_ranges.end());
      if (u.read_end > u.read_begin) {
        r.begin = any_read ? std::min(r.begin, u.read_begin) : u.read_begin;
        read_end = std::max(read_end, u.read_end);
        any_read = true;
      }
      if (u.has_write) {
        if (!r.writes_any) first_write = u.write_begin;
        r.writes_any = true;
        write_begin = std::min(write_begin, u.write_begin);
        write_end = std::max(write_end, u.write_end);
      }
    }
    r.bytes = any_read ? read_end - r.begin : 0;
    Flags read(kBytes, false), unwritten_read(kBytes, false);
    if (planes) {
      for (const SubUseRange& s : ranges) {
        for (uint64_t b = s.r_begin; b < s.r_end; ++b) {
          read[size_t(b)] = true;
          const bool own = s.has_write && b >= s.w_begin && b < s.w_end;
          if (!own && !r.writes[size_t(b)]) unwritten_read[size_t(b)] = true;
        }
        if (s.has_write) set(r.writes, s.w_begin, s.w_end);
      }
    } else {
      set(read, r.begin, r.begin + r.bytes);
      set(unwritten_read, r.begin, std::min(first_write, r.begin + r.bytes));
      if (r.writes_any) set(r.writes, write_begin, write_end);
    }
    const bool only_kept_rows = planes && is_first && !object.prior_host_valid.empty();
    for (size_t b = 0; b < kBytes; ++b) {
      r.pulls[b] = read[b] && (unwritten_read[b] || (host[b] && !(only_kept_rows && r.writes[b])));
      r.allocates[b] = read[b] && !r.pulls[b];
      r.padding += b >= r.begin && b < r.begin + r.bytes && !read[b];
    }
    return r;
  }

  // The runs whose ends are given, each after what the ones before it left on the host.
  std::vector<SlowRun> runs(const std::vector<size_t>& ends, Flags& host) const {
    std::vector<SlowRun> out;
    host = prior();
    for (size_t k = 0; k < ends.size(); ++k) {
      out.push_back(run(k == 0 ? 0 : ends[k - 1], ends[k], host, k == 0));
      const SlowRun& r = out.back();
      for (size_t b = 0; b < kBytes; ++b) {
        host[b] = host[b] || r.pulls[b] || (r.writes[b] && (object.persistent || ends[k] < uses.size()));
      }
    }
    return out;
  }

  std::vector<SlowRun> solve(bool hold, Flags& host) const {
    std::vector<size_t> ends;
    std::vector<SlowRun> out;
    for (size_t i = 0; i < uses.size(); ++i) {
      if (i + 1 < uses.size() && (hold || uses[i + 1].step == uses[i].step + 1)) continue;
      ends.push_back(i + 1);
      for (;;) {
        out = runs(ends, host);
        if (ends.size() == 1) break;
        const bool pulls = std::count(out.back().pulls.begin(), out.back().pulls.end(), true) > 0;
        const int end_before = uses[ends[ends.size() - 2] - 1].step;
        if (!pulls || uses[out.back().first].step - pull_ahead > end_before) break;
        ends.erase(ends.end() - 2);
      }
    }
    return out;
  }
};

std::vector<Use> random_uses(Rng& rng) {
  std::vector<Use> uses;
  const bool growing = chance(rng, 50), planes = chance(rng, 40);
  uint64_t seen = uint64_t(pick(rng, 0, 6));
  int step = pick(rng, 0, 3);
  for (int i = pick(rng, 1, 9); i > 0; --i) {
    Use u;
    u.step = step;
    step += chance(rng, 50) ? 1 : pick(rng, 2, 7);
    if (growing) {
      // Rows appended to one plane, or to two that each hold half of the object.
      const uint64_t cap = planes ? kBytes / 2 : kBytes, grown = std::min(cap, seen + uint64_t(pick(rng, 0, 5)));
      const uint64_t from = chance(rng, 80) ? 0 : seen / 2;
      for (uint64_t base = 0; base < kBytes; base += cap) {
        u.ranges.push_back({base + from, base + grown, grown > seen, base + seen, base + grown});
      }
      seen = chance(rng, 90) ? grown : seen / 2;
    } else {
      for (int k = planes ? pick(rng, 1, 3) : 1; k > 0; --k) {
        const ByteSpan read = random_span(rng), written = random_span(rng);
        const bool writes = chance(rng, 45);
        u.ranges.push_back({read.first, read.second, writes, writes ? written.first : 0, writes ? written.second : 0});
      }
    }
    uses.push_back(std::move(u));
  }
  return uses;
}

void test_runs_match_the_model() {
  Rng rng(2);
  int wrong = 0, merged = 0, several = 0, padded = 0, ahead_kept = 0;
  for (int round = 0; round < 20000; ++round) {
    const std::vector<Use> uses = random_uses(rng);
    const std::vector<PieceUse> indexed = index_of(uses);
    interfaces::ResourceObject o;
    o.bytes = kBytes;
    o.persistent = chance(rng, 70);
    for (int i = chance(rng, 50) ? pick(rng, 1, 3) : 0; i > 0; --i) {
      const ByteSpan s = random_span(rng);
      o.prior_host_valid.push_back({s.first, s.second + uint64_t(pick(rng, 0, 4))});
    }
    const bool hold = chance(rng, 15);
    const int pull_ahead = pick(rng, 1, 6);
    const PieceRuns got = plan::plan_piece_runs(o, indexed, hold, pull_ahead);
    Flags host;
    const std::vector<SlowRun> want = Model{o, indexed, pull_ahead}.solve(hold, host);

    bool same = got.runs.size() == want.size() && flags_of(got.host_valid) == host && sorted_and_apart(got.host_valid);
    for (size_t k = 0; same && k < want.size(); ++k) {
      const PieceRun& g = got.runs[k];
      const SlowRun& w = want[k];
      const bool back = w.writes_any && (o.persistent || k + 1 < want.size());
      same = g.first == indexed[w.first].step && g.last == indexed[w.end - 1].step && g.begin == w.begin &&
             g.bytes == w.bytes && g.padding == w.padding && flags_of(g.pulls) == w.pulls &&
             flags_of(g.allocates) == w.allocates && g.writes_back == back &&
             flags_of(g.write_backs) == (back ? w.writes : Flags(kBytes, false)) && sorted_and_apart(g.pulls) &&
             sorted_and_apart(g.allocates);
      padded += w.padding > 0;
      ahead_kept += k > 0 && g.first - pull_ahead <= got.runs[k - 1].last;
    }
    wrong += !same;
    size_t stretches = 1;
    for (size_t i = 1; i < indexed.size(); ++i) stretches += indexed[i].step != indexed[i - 1].step + 1;
    merged += !hold && got.runs.size() < stretches;
    several += got.runs.size() > 1;
  }
  check(wrong == 0, "every piece's runs are the model's (" + std::to_string(wrong) + " wrong)");
  check(merged > 1000 && several > 1000 && padded > 1000 && ahead_kept > 100,
        "the cases merge runs (" + std::to_string(merged) + "), keep several (" + std::to_string(several) +
            "), have padding (" + std::to_string(padded) + ") and runs that need no pull close behind another (" +
            std::to_string(ahead_kept) + ")");
}

interfaces::ResourceObject state(uint64_t bytes) {
  interfaces::ResourceObject o;
  o.bytes = bytes;
  o.persistent = true;
  return o;
}

// K/V growing from nothing is made on the device: the first run copies nothing in, the next only what is there by then.
void test_growing_state_pulls_only_what_the_host_holds() {
  const std::vector<Use> uses = {{0, {{0, 8, true, 0, 8}}}, {5, {{0, 16, true, 8, 16}}}};
  const PieceRuns r = plan::plan_piece_runs(state(kBytes), index_of(uses), false, 1);
  check(r.runs.size() == 2, "two visits far apart are two runs");
  if (r.runs.size() != 2) return;
  check(r.runs[0].pulls.empty() && r.runs[0].allocates == ByteSpans{{0, 8}} && r.runs[0].writes_back,
        "the first run makes its rows on the device and writes them back");
  check(r.runs[1].pulls == ByteSpans{{0, 8}} && r.runs[1].allocates == ByteSpans{{8, 16}},
        "the second copies the first's rows in and makes its own");
  check(r.host_valid == ByteSpans{{0, 16}}, "both are on the host after the pass");
}

// A pull is issued pull_ahead steps early: across the end of the run before, the piece stays on the device instead.
void test_a_pull_that_would_cross_keeps_the_piece() {
  const std::vector<Use> list = {{0, {{0, 8, true, 0, 8}}}, {3, {{0, 8, false, 0, 0}}}};
  const std::vector<PieceUse> uses = index_of(list);
  check(plan::plan_piece_runs(state(kBytes), uses, false, 2).runs.size() == 2, "two steps ahead of step 3 is after 0");
  const PieceRuns held = plan::plan_piece_runs(state(kBytes), uses, false, 3);
  check(held.runs.size() == 1 && held.runs[0].first == 0 && held.runs[0].last == 3 && held.runs[0].pulls.empty(),
        "three steps ahead is step 0 itself: one run, nothing copied in");
}

// Two planes written far apart: the gap between them is reserved, never copied or allocated.
void test_the_gap_between_planes_is_padding() {
  const std::vector<Use> uses = {{0, {{0, 4, true, 0, 4}, {24, 28, true, 24, 28}}}};
  const PieceRuns r = plan::plan_piece_runs(state(kBytes), index_of(uses), false, 1);
  check(r.runs.size() == 1 && r.runs[0].bytes == 28 && r.runs[0].padding == 20 &&
            r.runs[0].allocates == ByteSpans{{0, 4}, {24, 28}} && r.runs[0].write_backs == r.runs[0].allocates,
        "28 bytes in one range, 20 of them padding");
}

}  // namespace

int main() {
  test_byte_spans_match_a_flag_a_byte();
  test_runs_match_the_model();
  test_growing_state_pulls_only_what_the_host_holds();
  test_a_pull_that_would_cross_keeps_the_piece();
  test_the_gap_between_planes_is_padding();
  return flyx::test::finish("piece_runs_test");
}
