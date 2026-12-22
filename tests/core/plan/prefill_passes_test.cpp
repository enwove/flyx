// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The unified prefill pass list (core/plan/prefill_passes.h): absolute positions, cuts kept or ending a pass, seq_limits
// read only where needed, explicit and backend caps, a fresh prefill's long passes and the passes from any position
// that follow them (FreshPasses), the cover checked whole, the schedule's epoch, the pass projection keeping the source
// walk, and the same passes as the unified prefill's own split before it was shared (pure CPU, no CUDA).
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "core/plan/prefill_passes.h"
#include "core/plan/unified_planner.h"
#include "flyx/backend_abi.h"

namespace {

using namespace flyx;
using namespace flyx::plan;
using interfaces::ManifestOrder;

int g_checks = 0;
int g_fails = 0;

void check_impl(bool ok, const char* expr, int line) {
  ++g_checks;
  if (!ok) {
    ++g_fails;
    std::fprintf(stderr, "FAIL prefill_passes_test.cpp:%d: %s\n", line, expr);
  }
}

#define CHECK(expr) check_impl(!!(expr), #expr, __LINE__)

HandPlanShape shape(int rows, int pass_rows, ManifestOrder order = ManifestOrder::pass_by_pass, int sub = 0) {
  HandPlanShape s;
  s.rows = rows;
  s.pass_rows = pass_rows;
  s.order = order;
  s.sub_rows = sub;
  return s;
}

PrefillPassInputs inputs(int64_t begin, int64_t end, int align = 1, int base = 0) {
  PrefillPassInputs in;
  in.begin = begin;
  in.end = end;
  in.align = align;
  in.base_chunk = base;
  return in;
}

// FreshPasses as Generation::fresh_passes() makes them at alignment 1: passes of `width` rows, restarting at
// `restarts` (a backend that keeps no state inside a pass: the prompt's cuts).
FreshPasses fresh_of(int64_t n, int width, std::initializer_list<int64_t> restarts = {}) {
  FreshPasses f;
  f.n = n;
  f.width = width > FLYX_MAX_ROWS ? width : 0;
  for (const int64_t at : restarts) CHECK(f.add_restart(at));
  return f;
}

struct Counted {
  int reads = 0;
  PrefillPassLimits limits{INT32_MAX, INT32_MAX};
  PrefillPassLimitsReader reader() {
    return [this] {
      ++reads;
      return limits;
    };
  }
};

std::vector<PrefillPass> all(const PrefillPassSplit& s) {
  std::vector<PrefillPass> out;
  PrefillPassCursor c = s.start();
  PrefillPass p;
  while (s.next(&c, &p)) out.push_back(p);
  return out;
}

// The one cut a pass crosses (-1: none; -2: several).
int64_t crossed(const PrefillPass& p) { return p.crossed.count == 0 ? -1 : p.crossed.count == 1 ? p.crossed.at[0] : -2; }

std::vector<int> rows_of(const std::vector<PrefillPass>& ps) {
  std::vector<int> r;
  for (const auto& p : ps) r.push_back(p.rows);
  return r;
}

std::vector<int64_t> pos_of(const std::vector<PrefillPass>& ps) {
  std::vector<int64_t> r;
  for (const auto& p : ps) r.push_back(p.pos);
  return r;
}

bool make_ok(const PrefillPassInputs& in, const HandPlanShape& sh, PrefillPassSplit* s,
             const PrefillPassLimitsReader& rd = {}) {
  std::string err;
  const PrefillSplitStatus st = PrefillPassSplit::make(in, sh, rd, s, &err);
  if (st != PrefillSplitStatus::ok) std::fprintf(stderr, "  split refused: %s\n", err.c_str());
  return st == PrefillSplitStatus::ok;
}

// 10,000 rows, 4,096-row passes, a cut at 3,000 the backend cannot keep (alignment 1): [3000, 4096, 2904].
void test_cut_3000() {
  for (const bool fresh : {false, true}) {
    PrefillPassInputs in = inputs(0, 10000, 1, 4096);
    CHECK(in.add_cut(3000));
    if (fresh) in.fresh = fresh_of(10000, 4096, {3000});  // from 3,000 passes longer than a round's: 4,096, 2,904
    Counted lim;
    PrefillPassSplit s;
    CHECK(make_ok(in, shape(10000, 4096), &s, lim.reader()));
    const auto ps = all(s);
    CHECK((rows_of(ps) == std::vector<int>{3000, 4096, 2904}));
    CHECK((pos_of(ps) == std::vector<int64_t>{0, 3000, 7096}));
    CHECK(s.passes() == 3 && s.planned_pass() == 4096 && s.width() == 4096);
    CHECK(ps.size() == 3 && ps[0].narrowed && !ps[1].narrowed && ps[2].narrowed);
    CHECK(ps.size() == 3 && !ps[0].last && !ps[1].last && ps[2].last);
    CHECK(ps.size() == 3 && crossed(ps[0]) < 0 && crossed(ps[1]) < 0 && crossed(ps[2]) < 0);
    CHECK(ps.size() == 3 && ps[0].index == 0 && ps[2].index == 2);
    CHECK(lim.reads == 0);  // no pass wider than the base pass, no cut the backend could keep
    CHECK(s.first().rows == 3000 && s.first().pos == 0);
  }
}

// A 32K continuation of 64K tokens: every pass at its absolute position.
void test_continuation_64k() {
  PrefillPassSplit s;
  CHECK(make_ok(inputs(65536, 98304, 1, 8192), shape(32768, 8192), &s));
  const auto ps = all(s);
  CHECK((pos_of(ps) == std::vector<int64_t>{65536, 73728, 81920, 90112}));
  CHECK((rows_of(ps) == std::vector<int>{8192, 8192, 8192, 8192}));
  CHECK(!ps.empty() && ps.back().last && ps.back().end() == 98304);
  // One pass of every remaining row (pass_rows 0): the plan's own width, not narrowed.
  PrefillPassSplit one;
  Counted lim;
  CHECK(make_ok(inputs(65536, 98304, 1, 4096), shape(32768, 0), &one, lim.reader()));
  const auto po = all(one);
  CHECK(po.size() == 1 && po[0].pos == 65536 && po[0].rows == 32768 && !po[0].narrowed && po[0].last);
  CHECK(lim.reads == 1);  // 32,768 rows past the 4,096-row base pass: seq_limits' max_rows bounds it
}

// A cut inside a pass: kept (the pass crosses it, state snapshotted) or ending the pass.
void test_crossed_cut() {
  // A lone cut and prefill_snapshot: kept within max_snap_lag.
  {
    PrefillPassInputs in = inputs(0, 8192, 16, 4096);
    in.prefill_snapshot = true;
    CHECK(in.add_cut(992));
    Counted lim;
    PrefillPassSplit s;
    CHECK(make_ok(in, shape(8192, 4096), &s, lim.reader()));
    const auto ps = all(s);
    CHECK((rows_of(ps) == std::vector<int>{4096, 4096}));
    CHECK(ps.size() == 2 && crossed(ps[0]) == 992 && crossed(ps[1]) < 0);
    CHECK(lim.reads == 1);
    // Further back than max_snap_lag: the pass ends at the cut.
    lim.limits.max_snap_lag = 100;
    lim.reads = 0;
    CHECK(make_ok(in, shape(8192, 4096), &s, lim.reader()));
    const auto pl = all(s);
    CHECK((rows_of(pl) == std::vector<int>{992, 4096, 3104}));
    CHECK(pl.size() == 3 && crossed(pl[0]) < 0 && pl[0].narrowed);
    CHECK(lim.reads == 1);
    // No reader and none carried: refused before anything binds.
    std::string err;
    PrefillPassSplit none;
    CHECK(PrefillPassSplit::make(in, shape(8192, 4096), {}, &none, &err) == PrefillSplitStatus::needs_limits);
    CHECK(!err.empty());
    // Carried limits: no reader needed.
    in.limits = PrefillPassLimits{INT32_MAX, INT32_MAX};
    CHECK(make_ok(in, shape(8192, 4096), &none));
    CHECK(all(none).size() == 2);
  }
  // Two cuts in one pass: the first, not alone and not on the pass's last aligned row, ends it; the second is kept.
  {
    PrefillPassInputs in = inputs(0, 8192, 16, 4096);
    in.prefill_snapshot = true;
    CHECK(in.add_cut(992));
    CHECK(in.add_cut(2000));
    PrefillPassSplit s;
    Counted lim;
    CHECK(make_ok(in, shape(8192, 4096), &s, lim.reader()));
    const auto ps = all(s);
    CHECK((rows_of(ps) == std::vector<int>{992, 4096, 3104}));
    CHECK(ps.size() == 3 && crossed(ps[0]) < 0 && crossed(ps[1]) == 2000);
    CHECK(lim.reads == 1);  // once for the whole split, however many passes need them
  }
  // Without prefill_snapshot, a cut on the pass's last aligned row is kept; a shorter lag ends the pass there.
  {
    PrefillPassInputs in = inputs(0, 4100, 16, 4096);
    CHECK(in.add_cut(4096));
    PrefillPassSplit s;
    Counted lim;
    CHECK(make_ok(in, shape(4100, 0), &s, lim.reader()));
    auto ps = all(s);
    CHECK(ps.size() == 1 && ps[0].rows == 4100 && crossed(ps[0]) == 4096);
    lim.limits.max_snap_lag = 2;
    CHECK(make_ok(in, shape(4100, 0), &s, lim.reader()));
    ps = all(s);
    CHECK((rows_of(ps) == std::vector<int>{4096, 4}));
    // Alignment 1 without prefill_snapshot: no cut is kept, and seq_limits are not read for it (the pass is within the
    // base pass).
    PrefillPassInputs a1 = inputs(0, 4100, 1, 8192);
    CHECK(a1.add_cut(4096));
    lim.reads = 0;
    CHECK(make_ok(a1, shape(4100, 0), &s, lim.reader()));
    CHECK((rows_of(all(s)) == std::vector<int>{4096, 4}));
    CHECK(lim.reads == 0);
    // With it, a lone cut anywhere, as far back as the session keeps one; not at all where it keeps none (0).
    a1.prefill_snapshot = true;
    lim.limits.max_snap_lag = 4;
    CHECK(make_ok(a1, shape(4100, 0), &s, lim.reader()));
    ps = all(s);
    CHECK(ps.size() == 1 && ps[0].rows == 4100 && crossed(ps[0]) == 4096);
    for (const int lag : {3, 0}) {
      lim.limits.max_snap_lag = lag;
      CHECK(make_ok(a1, shape(4100, 0), &s, lim.reader()));
      ps = all(s);
      CHECK((rows_of(ps) == std::vector<int>{4096, 4}) && crossed(ps[0]) < 0 && crossed(ps[1]) < 0);
    }
    PrefillPassInputs a2 = inputs(0, 4100, 1, 8192);  // two in one pass: it ends at the first
    a2.prefill_snapshot = true;
    CHECK(a2.add_cut(301) && a2.add_cut(4093));
    lim.limits.max_snap_lag = 4096;
    CHECK(make_ok(a2, shape(4100, 0), &s, lim.reader()));
    ps = all(s);
    CHECK((rows_of(ps) == std::vector<int>{301, 3799}) && crossed(ps[0]) < 0 && crossed(ps[1]) == 4093);
  }
}

// A backend that still holds the state at any position behind a pass's end (keeps_any): every cut in reach is kept, and
// no pass is a round's rows or fewer for a cut's sake.
void test_every_cut_kept() {
  constexpr int kLong = FLYX_MAX_ROWS + 1;
  auto of = [](int64_t begin, int64_t n, std::initializer_list<int64_t> cuts, int base, int lag) {
    PrefillPassInputs in = inputs(begin, n, 1, base);
    in.prefill_snapshot = in.keeps_any = true;
    in.fresh = fresh_of(n, base);
    in.limits = PrefillPassLimits{INT32_MAX, lag};
    for (const int64_t c : cuts) CHECK(in.add_cut(c));
    PrefillPassSplit s;
    CHECK(make_ok(in, shape(int(n - begin), 0), &s));
    return all(s);
  };
  auto ps = of(0, 4100, {301, 4093}, 8192, 8192);
  CHECK((rows_of(ps) == std::vector<int>{4100}) && ps[0].crossed.count == 2 && ps[0].crossed.at[0] == 301 &&
        ps[0].crossed.at[1] == 4093);
  // Out of reach of the pass's end, a cut ends the pass; the next one is kept inside the pass after it.
  ps = of(0, 4100, {301, 4093}, 8192, 2048);
  CHECK((rows_of(ps) == std::vector<int>{301, 3799}) && crossed(ps[0]) < 0 && crossed(ps[1]) == 4093);
  // Not where the pass up to it would be a round's rows or fewer.
  ps = of(290, 4100, {301, 4093}, 8192, 2048);
  CHECK((rows_of(ps) == std::vector<int>{3810}) && crossed(ps[0]) == 4093);

  std::mt19937 rng(20261221);
  for (int iter = 0; iter < 20000; ++iter) {
    const int n = kLong + int(rng() % 9000), begin = int(rng() % uint32_t(n - FLYX_MAX_ROWS));
    const int base = 33 + int(rng() % 4096), lag = FLYX_MAX_ROWS + int(rng() % 4096);
    PrefillPassInputs in = inputs(begin, n, 1, base);
    in.prefill_snapshot = in.keeps_any = true;
    in.fresh = fresh_of(n, base);
    in.limits = PrefillPassLimits{INT32_MAX, lag};
    std::vector<int64_t> cuts;
    for (int k = int(rng() % 5); k > 0; --k) cuts.push_back(begin + 1 + int64_t(rng() % uint32_t(n - begin)));
    std::sort(cuts.begin(), cuts.end());
    std::erase_if(cuts, [&](int64_t c) { return !in.add_cut(c); });
    PrefillPassSplit s;
    CHECK(make_ok(in, shape(n - begin, base), &s));
    bool ok = true;
    for (const PrefillPass& p : all(s)) {
      ok = ok && p.rows > FLYX_MAX_ROWS && p.rows <= base;
      std::vector<int64_t> want;
      for (const int64_t c : cuts)
        if (c > p.pos && c < p.end() && p.end() - c <= lag) want.push_back(c);
        else if (c > p.pos && c < p.end()) ok = ok && (c - p.pos <= FLYX_MAX_ROWS || n - c < kLong);
      ok = ok && std::equal(want.begin(), want.end(), p.crossed.all().begin(), p.crossed.all().end());
    }
    if (!ok) std::fprintf(stderr, "  n=%d begin=%d base=%d lag=%d cuts=%zu\n", n, begin, base, lag, cuts.size());
    CHECK(ok);
  }
}

// The last pass of a round's rows or fewer, and a layer-major pass narrower than its sub-batch running pass-major.
void test_short_tail() {
  PrefillPassInputs in = inputs(0, 4100, 1, 4096);
  CHECK(in.add_cut(4096));
  in.fresh = fresh_of(4100, 4096, {4096});  // the fresh prefill's own last pass is 4 rows, after a cut
  PrefillPassSplit s;
  CHECK(make_ok(in, shape(4100, 4096, ManifestOrder::layer_by_layer, 1024), &s));
  auto ps = all(s);
  CHECK((rows_of(ps) == std::vector<int>{4096, 4}));
  CHECK(ps.size() == 2 && ps[0].order == ManifestOrder::layer_by_layer && ps[0].sub_rows == 1024);
  CHECK(ps.size() == 2 && ps[1].order == ManifestOrder::pass_by_pass && ps[1].sub_rows == 0 && ps[1].last);
  const HandPlanShape tail = prefill_pass_shape(ps[1]);
  CHECK(tail.rows == 4 && tail.pass_rows == 4 && tail.order == ManifestOrder::pass_by_pass && tail.sub_rows == 0);
  // Without the cut, every pass of the fresh prefill is longer than a round's rows: [4083, 17].
  PrefillPassInputs whole = inputs(0, 4100, 1, 4096);
  whole.fresh = fresh_of(4100, 4096);
  CHECK(whole.fresh.round_tail() < 0 && make_ok(whole, shape(4100, 4096), &s));
  CHECK((rows_of(all(s)) == std::vector<int>{4083, 17}));

  // From inside it, no pass is a round's rows or fewer: [4096, 14] becomes [4093, 17] (first_long_pass).
  PrefillPassInputs fl = inputs(4140, 8250, 1, 4096);
  fl.fresh = fresh_of(8250, 4096);
  CHECK(fl.fresh.long_end(4140) == 8250 && fl.fresh.runs_from(4140));
  CHECK(make_ok(fl, shape(4110, 4096), &s));
  ps = all(s);
  CHECK((rows_of(ps) == std::vector<int>{4093, 17}));
  CHECK((pos_of(ps) == std::vector<int64_t>{4140, 8233}));
  CHECK(first_long_pass(4110, 4096) == 4093);
  // One whose last pass is a round's rows or fewer (a cut 8 rows before the end): the long passes end where that pass
  // starts, and it is run alone.
  PrefillPassInputs rt = inputs(4140, 8200, 1, 4096);
  CHECK(rt.add_cut(8192));
  rt.fresh = fresh_of(8200, 4096, {8192});
  CHECK(rt.fresh.round_tail() == 8192 && rt.fresh.long_end(4140) == 8192);
  CHECK(make_ok(rt, shape(4060, 4096), &s));
  CHECK((rows_of(all(s)) == std::vector<int>{4052, 8}));

  PrefillPassInputs plain = fl;
  plain.fresh = {};
  CHECK(make_ok(plain, shape(4110, 4096), &s));
  CHECK((rows_of(all(s)) == std::vector<int>{4096, 14}));
}

// first_long_pass against every split: for each width of 17 to 160 rows and up to 700 rows, it gives a first pass
// exactly where some passes of 17 rows to a width each hold the rows, one that leaves rows such passes still hold, and
// the longest such pass.
void test_first_long_pass() {
  const int least = FLYX_MAX_ROWS + 1, most_rows = 700;
  int wrong = 0;
  for (int width = least; width <= 160; ++width) {
    std::vector<char> fits(size_t(most_rows) + 1, 0);  // fits[r]: r rows go in such passes (0 rows: none needed)
    fits[0] = 1;
    for (int r = least; r <= most_rows; ++r)
      for (int p = least; p <= std::min(width, r) && !fits[size_t(r)]; ++p) fits[size_t(r)] = fits[size_t(r - p)];
    for (int r = 0; r <= most_rows; ++r) {
      int longest = 0;
      for (int p = least; p <= std::min(width, r); ++p)
        if (fits[size_t(r - p)]) longest = p;
      if (first_long_pass(r, width) != (r > 0 && fits[size_t(r)] ? longest : 0) && wrong++ == 0)
        std::fprintf(stderr, "  %d rows in passes of %d: %d, not %d\n", r, width, first_long_pass(r, width), longest);
    }
  }
  CHECK(wrong == 0);
  CHECK(first_long_pass(33, 32) == 0 && first_long_pass(65, 32) == 31 && first_long_pass(34, 32) == 17);
  CHECK(first_long_pass(140, 128) == 123 && first_long_pass(16, 128) == 0 && first_long_pass(40, 16) == 0);
}

// Whether `rows` rows split into passes each of more than a round's rows and at most `width`.
bool splits_long(int rows, int width) {
  std::vector<char> can(size_t(rows) + 1, 0);
  can[0] = 1;
  for (int r = 1; r <= rows; ++r)
    for (int p = FLYX_MAX_ROWS + 1; p <= std::min(r, width) && !can[size_t(r)]; ++p)
      can[size_t(r)] = can[size_t(r - p)];
  return can[size_t(rows)] != 0;
}

// FreshPasses against every split, for prompts of up to 140 rows, widths of 17 to 80 and up to two restarts.  The rows
// its fresh prefill computes in a round's pass are those of a stretch that splits into no passes longer than a round's
// rows within the width, its grid's last pass (or the whole stretch, of a round's rows or fewer).  runs_from(pos) holds
// exactly where passes from pos, none over a restart and none wider than the width, can give each row its class; and
// where it holds, the split's own passes from pos do, at the map's width and wider (joined passes), and none crosses a
// restart.
void test_fresh_passes_every_split() {
  std::mt19937 rng(20261222);
  int positions = 0, served = 0;
  for (int iter = 0; iter < 4000; ++iter) {
    const int n = 1 + int(rng() % 140), width = FLYX_MAX_ROWS + 1 + int(rng() % 64);
    FreshPasses f;
    f.n = n;
    f.width = width;
    std::vector<int64_t> at;
    for (int k = int(rng() % 3); k > 0; --k) at.push_back(1 + int64_t(rng() % uint32_t(n)));
    std::sort(at.begin(), at.end());
    for (const int64_t a : at) f.add_restart(a);
    std::vector<int64_t> bounds = {0};
    for (int i = 0; i < f.restarts; ++i) bounds.push_back(f.restart[size_t(i)]);
    bounds.push_back(n);
    std::vector<char> round(size_t(n), 0);
    for (size_t i = 0; i + 1 < bounds.size(); ++i) {
      const int s = int(bounds[i]), e = int(bounds[i + 1]);
      if (splits_long(e - s, width)) continue;
      for (int r = s + (e - s - 1) / width * width; r < e; ++r) round[size_t(r)] = 1;
      CHECK(e - (s + (e - s - 1) / width * width) <= FLYX_MAX_ROWS);
    }
    int64_t first = n;
    for (int r = n - 1; r >= 0; --r)
      if (round[size_t(r)]) first = r;
    CHECK(f.first_round(0) == first);
    for (int r = 0; r < n; ++r) CHECK((r >= f.long_end(r)) == (round[size_t(r)] != 0));
    CHECK(f.round_tail() == (n > 0 && round[size_t(n - 1)] ? f.long_end(n - 1) : -1));
    // Whether passes from each position, none over a restart, give every row its class: from the end back.
    std::vector<int> rounds_before(size_t(n) + 1, 0);
    for (int r = 0; r < n; ++r) rounds_before[size_t(r) + 1] = rounds_before[size_t(r)] + round[size_t(r)];
    std::vector<char> reaches(size_t(n) + 1, 0);
    reaches[size_t(n)] = 1;
    for (int a = n - 1; a >= 0; --a) {
      const int64_t stop = std::min<int64_t>(f.stretch_end(a), a + std::max(width, FLYX_MAX_ROWS));
      for (int64_t b = a + 1; b <= stop && !reaches[size_t(a)]; ++b) {
        const int in_round = rounds_before[size_t(b)] - rounds_before[size_t(a)];
        const bool same = b - a <= FLYX_MAX_ROWS ? in_round == b - a : in_round == 0;
        reaches[size_t(a)] = same && reaches[size_t(b)];
      }
    }
    for (int pos = 0; pos <= n; ++pos) {
      ++positions;
      CHECK(f.runs_from(pos) == (reaches[size_t(pos)] != 0));
      if (!f.runs_from(pos) || pos == n) continue;
      ++served;
      for (const int split_width : {width, width * 3}) {
        PrefillPassInputs in = inputs(pos, n, 1, width);
        in.fresh = f;
        in.limits = PrefillPassLimits{INT32_MAX, 0};
        for (const int64_t a : at)
          if (a > pos) in.add_cut(a);
        PrefillPassSplit s;
        CHECK(make_ok(in, shape(n - pos, split_width), &s));
        bool ok = true;
        for (const PrefillPass& p : all(s)) {
          ok = ok && p.end() <= f.stretch_end(p.pos);
          for (int64_t r = p.pos; r < p.end(); ++r) ok = ok && (round[size_t(r)] != 0) == (p.rows <= FLYX_MAX_ROWS);
        }
        if (!ok)
          std::fprintf(stderr, "  n=%d width=%d pos=%d split=%d restarts=%d\n", n, width, pos, split_width, f.restarts);
        CHECK(ok);
      }
    }
  }
  CHECK(positions > 100000 && served > positions / 4);
  // A rollback 10 rows before a cut whose fresh pass is 40 rows long would run those 10 as a round: it goes back to 17
  // rows before it.
  const FreshPasses two = fresh_of(145, 64, {100, 140});
  CHECK(!two.runs_from(130) && two.runs_from(123) && two.runs_from(100) && two.runs_from(142));
  CHECK(two.first_round(0) == 140 && two.round_tail() == 140 && two.long_end(130) == 140);
  // Two cuts 5 rows apart: those rows a round's, the prompt's last pass not.
  const FreshPasses near = fresh_of(200, 64, {120, 125});
  CHECK(near.first_round(0) == 120 && near.long_end(122) == 120 && near.runs_from(122) && near.round_tail() < 0);
  // Passes of 20 rows: 50 split into none longer than a round's; the grid's last 10 are a round's.
  const FreshPasses by20 = fresh_of(50, 20);
  CHECK(by20.round_tail() == 40 && !by20.runs_from(35) && by20.runs_from(23) && !by20.runs_from(24));
  const FreshPasses none = fresh_of(50, 16, {30});
  CHECK(none.width == 0 && none.round_tail() < 0 && none.first_round(0) == 50 && none.runs_from(35));
}

// --prefill-chunk and seq_limits' max_rows (read only past the base pass).
void test_explicit_and_backend_caps() {
  Counted lim;
  PrefillPassSplit s;
  PrefillPassInputs ex = inputs(0, 10000);
  ex.explicit_chunk = 2048;  // no load base: the explicit chunk stands for it
  CHECK(make_ok(ex, shape(10000, 8192), &s, lim.reader()));
  auto ps = all(s);
  CHECK((rows_of(ps) == std::vector<int>{2048, 2048, 2048, 2048, 1808}));
  CHECK(ps.size() == 5 && ps[0].narrowed && s.width() == 2048 && s.planned_pass() == 8192);
  CHECK(lim.reads == 0);

  lim.limits.max_rows = 8192;
  CHECK(make_ok(inputs(0, 20000, 1, 4096), shape(20000, 16384), &s, lim.reader()));
  CHECK(s.width() == 8192 && lim.reads == 1);
  CHECK((rows_of(all(s)) == std::vector<int>{8192, 8192, 3616}));

  lim.limits.max_rows = 2048;  // below the base pass: the base pass stands
  CHECK(make_ok(inputs(0, 20000, 1, 4096), shape(20000, 16384), &s, lim.reader()));
  CHECK(s.width() == 4096);

  PrefillPassInputs both = inputs(0, 20000, 1, 4096);
  both.explicit_chunk = 12000;
  lim.limits.max_rows = 8192;
  CHECK(make_ok(both, shape(20000, 16384), &s, lim.reader()));
  CHECK(s.width() == 8192);

  std::string err;
  CHECK(PrefillPassSplit::make(inputs(0, 20000, 1, 4096), shape(20000, 16384), {}, &s, &err) ==
        PrefillSplitStatus::needs_limits);

  // layer_by_layer whose sub_rows already fit seq_limits' max_rows keeps its full pass width (e.g. 32K in 1 pass
  // of 4K sub-batches under a 16K launch cap); when sub_rows exceeds max_rows, max_rows still caps the pass.
  lim.limits.max_rows = 16384;
  lim.reads = 0;
  CHECK(make_ok(inputs(0, 32768, 1, 256), shape(32768, 0, ManifestOrder::layer_by_layer, 4096), &s, lim.reader()));
  CHECK(s.width() == 32768 && s.passes() == 1 && lim.reads == 1);
  {
    const auto p32 = all(s);
    CHECK(p32.size() == 1 && p32[0].rows == 32768 && p32[0].order == ManifestOrder::layer_by_layer &&
          p32[0].sub_rows == 4096);
  }
  lim.limits.max_rows = 2048;
  CHECK(make_ok(inputs(0, 32768, 1, 256), shape(32768, 0, ManifestOrder::layer_by_layer, 4096), &s, lim.reader()));
  CHECK(s.width() == 2048);
  {
    const auto p_cap = all(s);
    CHECK(p_cap.size() == 16 && p_cap[0].rows == 2048 && p_cap[0].order == ManifestOrder::pass_by_pass &&
          p_cap[0].sub_rows == 0);
  }

  // Unaligned follow-up start (pos % align != 0, align > 1): layer_by_layer cannot run multi-slice aligned manifests,
  // so max_rows caps the pass width and unaligned passes run pass_by_pass; aligned starts keep layer_by_layer.
  lim.limits.max_rows = 16384;
  CHECK(make_ok(inputs(8001, 8001 + 7571, 64, 256), shape(7571, 7571, ManifestOrder::layer_by_layer, 4096), &s,
                lim.reader()));
  {
    const auto pu = all(s);
    CHECK(pu.size() == 1 && pu[0].rows == 7571 && pu[0].order == ManifestOrder::pass_by_pass && pu[0].sub_rows == 0);
  }
  CHECK(make_ok(inputs(91750, 91750 + 34350, 64, 256), shape(34350, 34350, ManifestOrder::layer_by_layer, 16384), &s,
                lim.reader()));
  {
    const auto pu34 = all(s);
    CHECK(s.width() == 16384 && pu34.size() == 3 && pu34[0].rows == 16384 &&
          pu34[0].order == ManifestOrder::pass_by_pass && pu34[0].sub_rows == 0);
  }
  CHECK(make_ok(inputs(8000, 8000 + 34350, 64, 256), shape(34350, 34350, ManifestOrder::layer_by_layer, 16384), &s,
                lim.reader()));
  {
    const auto pa34 = all(s);
    CHECK(s.width() == 34350 && pa34.size() == 1 && pa34[0].order == ManifestOrder::layer_by_layer &&
          pa34[0].sub_rows == 16384);
  }
}

// A sliding-window model's planned passes as wide as its window or wider: seq_limits' max_rows on a CUDA session is
// no longer the ring's room past the window (256 rows at the default rows_cap) where the plan's pass ring takes the
// cache, only the backend's launch rows, so a 2048-window model's 2048-row passes and a 4096-window model's 4096-row
// ones run as planned; the old bound narrowed both to the base pass.
void test_window_model_widths() {
  constexpr int kLaunchRows = 65535;  // the CUDA backend's prefill_launch_rows ceiling
  constexpr int kRingRoom = 256;      // a window ring's room past its window at rows_cap 256 (window_ring_slots)
  for (const int window : {2048, 4096}) {
    Counted lim;
    PrefillPassSplit s;
    lim.limits = PrefillPassLimits{kLaunchRows, kRingRoom};
    CHECK(make_ok(inputs(0, 3 * window + 100, 1, 256), shape(3 * window + 100, window), &s, lim.reader()));
    CHECK(s.width() == window && lim.reads == 1);
    CHECK((rows_of(all(s)) == std::vector<int>{window, window, window, 100}));
    lim.limits = PrefillPassLimits{kRingRoom, kRingRoom};
    CHECK(make_ok(inputs(0, 3 * window + 100, 1, 256), shape(3 * window + 100, window), &s, lim.reader()));
    CHECK(s.width() == 256);
  }
}

// The cover is refused before anything binds.
void test_refusals() {
  PrefillPassSplit s;
  std::string err;
  CHECK(PrefillPassSplit::make(inputs(100, 100), shape(1, 1), {}, &s, &err) == PrefillSplitStatus::invalid);
  CHECK(PrefillPassSplit::make(inputs(0, int64_t(INT_MAX) + 2), shape(1, 1), {}, &s, &err) ==
        PrefillSplitStatus::invalid);
  const int64_t top = std::numeric_limits<int64_t>::max();
  CHECK(PrefillPassSplit::make(inputs(top - 100, top - 1), shape(99, 64), {}, &s, &err) ==
        PrefillSplitStatus::invalid);
  PrefillPassInputs in = inputs(1000, 5000);
  CHECK(!in.add_cut(1000));  // at the first row: nothing to cut
  CHECK(!in.add_cut(5000));
  CHECK(in.add_cut(2000));
  CHECK(!in.add_cut(1500));  // out of order
  for (int i = 1; i < PrefillPassInputs::kMaxCuts; ++i) CHECK(in.add_cut(2000 + i * 500));
  CHECK(!in.add_cut(4500));  // full
  in.cut_count = PrefillPassInputs::kMaxCuts + 1;
  CHECK(PrefillPassSplit::make(in, shape(4000, 1024), {}, &s, &err) == PrefillSplitStatus::invalid);
  PrefillPassInputs neg = inputs(0, 100);
  neg.align = 0;
  CHECK(PrefillPassSplit::make(neg, shape(100, 0), {}, &s, &err) == PrefillSplitStatus::invalid);
}

// The schedule runs on its solve only at its own position and the bound state it was prepared at.
void test_schedule_epoch() {
  PrefillPassSplit split;
  PrefillPassInputs in = inputs(0, 10000, 1, 4096);
  CHECK(in.add_cut(3000));
  CHECK(make_ok(in, shape(10000, 4096), &split));
  PrefillPassSchedule sched;
  CHECK(!sched.serves(0, 0));
  sched.begin(split);
  PrefillPass p;
  CHECK(sched.next(&p) && p.pos == 0 && p.rows == 3000);  // the first pass, the one the solve bound
  sched.epoch = 7;
  CHECK(sched.serves(3000, 7));
  CHECK(!sched.serves(3000, 8));  // another publish moved the bound state: recompute the remaining prompt
  CHECK(!sched.serves(2999, 7));  // the prefill stands elsewhere
  CHECK(sched.next(&p) && p.pos == 3000 && p.rows == 4096);
  CHECK(sched.next(&p) && p.pos == 7096 && p.rows == 2904 && p.last);
  CHECK(!sched.serves(10000, 7));  // every pass ran
  CHECK(!sched.next(&p));
  // After a recompute at 3,000 (epoch 8): the new solve's passes start there.
  PrefillPassInputs rest = inputs(3000, 10000, 1, 4096);
  PrefillPassSplit again;
  CHECK(make_ok(rest, shape(7000, 4096), &again));
  sched.clear();
  CHECK(!sched.split);
  sched.begin(again);
  sched.epoch = 8;
  CHECK(sched.serves(3000, 8));
  CHECK(sched.next(&p) && p.pos == 3000 && p.rows == 4096 && p.index == 0);
}

// The pass's plan keeps the source walk whole; only the shape changes (the allocator's shape-change signal: the pass's
// manifest request no longer equals the source's manifest_req).
void test_projection_keeps_source_walk() {
  UnifiedPlan solved;
  solved.ok = true;
  solved.cache_hit = true;
  solved.layout_hash = 0xABCD;
  solved.shape = shape(10000, 4096, ManifestOrder::layer_by_layer, 1024);
  solved.walk_plan.keep = {Keep::resident, Keep::streamed, Keep::host_read};
  solved.walk_plan.host_pageable = {0, 1, 0};
  solved.walk_plan.pull_ahead = 3;
  solved.walk_result.h2d_total = 12345;
  solved.manifest = std::make_shared<const interfaces::ResourceManifest>();
  solved.manifest_req.rows = 4096;
  solved.manifest_req.pass_rows = 4096;
  solved.manifest_req.pos_begin = 0;
  solved.resident_keys = {1, 2};

  PrefillPassInputs in = inputs(0, 10000, 1, 4096);
  CHECK(in.add_cut(3000));
  PrefillPassSplit s;
  CHECK(make_ok(in, solved.shape, &s));
  const auto ps = all(s);
  CHECK(ps.size() == 3);
  if (ps.size() != 3) return;
  const UnifiedPlan p0 = project_prefill_pass(solved, ps[0]);
  CHECK(!p0.cache_hit && p0.ok);
  CHECK(p0.shape.rows == 3000 && p0.shape.pass_rows == 3000);
  CHECK(p0.shape.order == ManifestOrder::layer_by_layer && p0.shape.sub_rows == 1024);
  CHECK(p0.walk_plan.keep == solved.walk_plan.keep);
  CHECK(p0.walk_plan.host_pageable == solved.walk_plan.host_pageable && p0.walk_plan.pull_ahead == 3);
  CHECK(p0.walk_result.h2d_total == 12345);
  CHECK(p0.manifest == solved.manifest && p0.layout_hash == 0xABCD);
  CHECK(p0.manifest_req.rows == 4096 && p0.manifest_req.pos_begin == 0);  // the source walk's request
  CHECK(p0.resident_keys == solved.resident_keys);
  const UnifiedPlan p2 = project_prefill_pass(solved, ps[2]);
  CHECK(p2.shape.rows == 2904 && p2.walk_plan.keep.size() == 3);
}

// ---- The unified prefill's own split before it was shared (Generation::unified_prepare_prefill_pass): its pass
// widths at the solve, and each pass's crossed cut at execution, with the fresh prefill's long passes (FreshPasses).
// The shared split must give the same passes.
struct OldPass {
  int rows = 0;
  int crossed = -1;
};

std::vector<OldPass> old_unified(int pos0, int n, const std::vector<int>& cuts, int align, bool snapshot,
                                 int explicit_chunk, int prefill_base, FreshPasses fresh, flyx_seq_limits lim,
                                 const HandPlanShape& sh, bool* read_limits) {
  *read_limits = false;
  auto get_limits = [&]() -> const flyx_seq_limits& {
    *read_limits = true;
    return lim;
  };
  const int remaining = std::max(1, n - pos0);
  const int planned_pass = (sh.pass_rows > 0 && sh.pass_rows < remaining) ? sh.pass_rows : remaining;
  const int base_cap = prefill_base > 0 ? prefill_base : explicit_chunk;
  int capped_pass = std::max(1, planned_pass);
  if (explicit_chunk > 0) capped_pass = std::min(capped_pass, explicit_chunk);
  if (base_cap > 0 && capped_pass > base_cap) {
    const int max_r = get_limits().max_rows;
    const bool aligned_lbl_start = align <= 1 || (pos0 % align) == 0;
    const bool lbl_sub_fits = aligned_lbl_start && sh.order == ManifestOrder::layer_by_layer && sh.sub_rows > 0 &&
                              sh.sub_rows < capped_pass && max_r > 0 && sh.sub_rows <= max_r;
    if (max_r > 0 && !lbl_sub_fits) capped_pass = std::max(base_cap, std::min(capped_pass, max_r));
  }
  std::vector<int> passes;
  int cur = pos0;
  size_t cidx = 0;
  while (cur < n) {
    int step_end = std::min(n, cur + capped_pass);
    // As far as the fresh prefill's passes are longer than a round's rows, so are these; a cut that would end one
    // shorter is passed over.
    const int long_end = int(fresh.long_end(cur));
    const bool long_rows = fresh.width > FLYX_MAX_ROWS && cur < long_end;
    if (long_rows)
      if (const int rows = first_long_pass(long_end - cur, capped_pass)) step_end = cur + rows;
    while (cidx < cuts.size() && cuts[cidx] <= cur) ++cidx;
    for (size_t i = cidx; i < cuts.size() && cuts[i] < step_end; ++i) {
      const int c = cuts[i];
      const bool alone = i + 1 >= cuts.size() || cuts[i + 1] >= step_end;
      const bool kept = c == step_end / align * align || (snapshot && alone);
      if (kept && step_end - c <= get_limits().max_snap_lag) continue;
      if (long_rows && (c - cur <= FLYX_MAX_ROWS || first_long_pass(long_end - c, capped_pass) == 0)) continue;
      step_end = c;
      break;
    }
    if (step_end <= cur) step_end = std::min(n, cur + std::max(align, 1));
    passes.push_back(step_end - cur);
    cur = step_end;
  }
  std::vector<OldPass> out;
  int pos = pos0;
  size_t cut = 0;
  for (const int rows : passes) {
    while (cut < cuts.size() && cuts[cut] <= pos) ++cut;
    const int end = pos + rows;
    int crossed = -1;
    for (size_t i = cut; i < cuts.size() && cuts[i] < end; ++i) {
      const bool alone = i + 1 >= cuts.size() || cuts[i + 1] >= end;
      const bool kept = cuts[i] == end / align * align || (snapshot && alone);
      if (kept && end - cuts[i] <= get_limits().max_snap_lag) crossed = crossed < 0 ? cuts[i] : -2;
    }
    out.push_back({rows, crossed});
    pos = end;
  }
  return out;
}

void test_same_passes_as_old_unified_split() {
  std::mt19937 rng(20261211);
  auto pick = [&](std::initializer_list<int> v) { return *(v.begin() + rng() % v.size()); };
  int compared = 0;
  for (int iter = 0; iter < 20000; ++iter) {
    const int n = 1 + int(rng() % 70000);
    const int reused = int(rng() % uint32_t(n));
    const int align = pick({1, 1, 16, 64});
    const bool snapshot = rng() % 2 == 0;
    const int explicit_chunk = pick({0, 0, 512, 2048, 3000});
    const int base = pick({0, 1024, 4096});
    flyx_seq_limits lim{pick({INT32_MAX, 2048, 8192, 0}), pick({INT32_MAX, 0, 100, 5000}), 0};
    // admit(): checkpoints past the reused state, aligned down, at most the last two; fresh_passes() from those past 0,
    // its passes restarting at them where the backend keeps no state inside a pass.
    std::vector<int> raw;
    for (int k = int(rng() % 4); k > 0; --k) raw.push_back(int(rng() % uint32_t(n + 1)));
    auto last_two = [&](int from) {
      std::vector<int> out;
      for (int at : raw) {
        at = at / align * align;
        if (at > from && at < n) out.push_back(at);
      }
      std::sort(out.begin(), out.end());
      out.erase(std::unique(out.begin(), out.end()), out.end());
      if (out.size() > 2) out.erase(out.begin(), out.end() - 2);
      return out;
    };
    const std::vector<int> cuts = last_two(reused);
    FreshPasses fresh;
    fresh.n = n;
    if (align == 1 && base > FLYX_MAX_ROWS) {  // base: prefill_base
      fresh.width = base;
      if ((snapshot ? lim.max_snap_lag : 0) <= 0)
        for (const int at : last_two(0)) CHECK(fresh.add_restart(at));
    }
    const int remaining = n - reused;
    const HandPlanShape sh =
        shape(remaining, pick({0, 512, 1000, 4096, 8192, 16384}),
              rng() % 2 ? ManifestOrder::layer_by_layer : ManifestOrder::pass_by_pass, pick({0, 256, 1024, 9000}));

    bool old_read = false;
    const std::vector<OldPass> old =
        old_unified(reused, n, cuts, align, snapshot, explicit_chunk, base, fresh, lim, sh, &old_read);

    PrefillPassInputs in = inputs(reused, n, align, base);
    in.explicit_chunk = explicit_chunk;
    in.prefill_snapshot = snapshot;
    in.fresh = fresh;
    for (int c : cuts) CHECK(in.add_cut(c));
    Counted counted;
    counted.limits = {lim.max_rows, lim.max_snap_lag};
    PrefillPassSplit s;
    if (!make_ok(in, sh, &s, counted.reader())) {
      CHECK(false);
      continue;
    }
    const auto ps = all(s);
    bool same = ps.size() == old.size() && s.passes() == int(ps.size());
    int64_t pos = reused;
    for (size_t i = 0; same && i < ps.size(); ++i) {
      same = ps[i].rows == old[i].rows && crossed(ps[i]) == old[i].crossed && ps[i].pos == pos &&
             ps[i].index == int(i) && ps[i].last == (i + 1 == ps.size());
      // Every later pass ran under the old projection's shape (unified_pass_plan): lbl below its sub-batch or at an
      // unaligned start (align > 1) is pbp.
      const bool aligned_cur = align <= 1 || (pos % align) == 0;
      const bool lbl = aligned_cur && sh.order == ManifestOrder::layer_by_layer && sh.sub_rows > 0 &&
                       sh.sub_rows < ps[i].rows;
      same = same && ps[i].order == (lbl ? ManifestOrder::layer_by_layer : sh.order == ManifestOrder::layer_by_layer
                                                                               ? ManifestOrder::pass_by_pass
                                                                               : sh.order);
      pos += ps[i].rows;
    }
    same = same && pos == n;
    if (!same) {
      std::fprintf(stderr, "  differs: n=%d reused=%d align=%d snap=%d explicit=%d base=%d pass=%d cuts=%zu\n", n,
                   reused, align, int(snapshot), explicit_chunk, base, sh.pass_rows, cuts.size());
    }
    CHECK(same);
    CHECK(counted.reads <= 1);
    CHECK((counted.reads == 1) == old_read);  // seq_limits read exactly where the old split read them
    ++compared;
  }
  CHECK(compared == 20000);
}

}  // namespace

int main() {
  test_cut_3000();
  test_continuation_64k();
  test_crossed_cut();
  test_every_cut_kept();
  test_short_tail();
  test_first_long_pass();
  test_fresh_passes_every_split();
  test_explicit_and_backend_caps();
  test_window_model_widths();
  test_refusals();
  test_schedule_epoch();
  test_projection_keeps_source_walk();
  test_same_passes_as_old_unified_split();
  std::printf("prefill_passes_test: %d checks, %d failures\n", g_checks, g_fails);
  return g_fails == 0 ? 0 : 1;
}
