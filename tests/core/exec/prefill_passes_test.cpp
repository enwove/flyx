// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The prefill passes a prompt runs (core/exec/prefill_passes.h): cut by the backend's rows a pass within the caller's
// --prefill-chunk, every row gets the bits the caller's split gives it (numerics.md: K, modelled below) and every cut
// its checkpoint, a crossed one no further back from its pass's end than the session's rings keep (snap_lag, below
// the backend's rows too); on prompts of 1..16 rows past a multiple of the backend's rows and of the caller's (3968
// and 4096), from the start, from checkpoints and from a decoded position, past long_from (warm passes longer than a
// round's rows), and in passes the load widened (base's joined).  Then the engine's passes through a stub backend (the
// reference backend with an alignment of 32 and rows of its own): the passes the planner gives and the reads they are
// told of (prefill_reads), the tokens of passes of --prefill-chunk.  With the CUDA backend and an EAGLE-4 drafter of a
// sliding window: its drafts those of every position's context where it leaves out what no draft reads.  And on the
// CUDA backend, passes of its rows (option prefill_rows) against passes of --prefill-chunk, bit for bit, and none of
// its own beside adapters.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "backends/common/snapshot_format.h"
#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/exec/prefill_passes.h"
#include "core/session/session.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

extern "C" void flyx_test_delegate(const flyx_backend_api*);

namespace {

uint64_t mix(uint64_t h, uint64_t v) {
  h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
  return h * 0xbf58476d1ce4e5b9ull;
}

// What numerics.md's K says each row of [c.from, c.n) computes in these passes: a pass of FLYX_MAX_ROWS rows or fewer
// computes its rows as a round, each from the state before it; a longer one as a pass, the same wherever it ends, and
// one that starts at a multiple of the alignment as a longer pass over its rows (gdn_chunk: the chunks at multiples
// of it), so a start off the alignment is part of the bits of the rows before the next multiple alone.
std::vector<uint64_t> row_bits(const std::vector<PrefillPass>& passes, const PassCuts& c) {
  std::vector<uint64_t> bits;
  uint64_t state = mix(1, uint64_t(c.from));  // the state the sequence holds at from
  for (const PrefillPass& p : passes) {
    const bool round = p.end - p.begin <= FLYX_MAX_ROWS;
    const int chunk_end = (p.begin / c.align + 1) * c.align;  // the first chunk's end
    for (int j = p.begin; j < p.end; ++j) {
      const int64_t start = !round && p.begin % c.align && j < chunk_end ? p.begin : -1;
      bits.push_back(state = mix(mix(mix(state, uint64_t(j)), round), uint64_t(start)));
    }
  }
  return bits;
}

std::string describe(const PassCuts& c) {
  std::string s = "from " + std::to_string(c.from) + " n " + std::to_string(c.n) + " align " +
                  std::to_string(c.align) + " chunk " + std::to_string(c.chunk) + " rows " + std::to_string(c.rows) +
                  (c.snapshot ? " snapshot" : "") + " cuts";
  for (int x : c.cuts) s += " " + std::to_string(x);
  return s;
}

std::string describe(const std::vector<PrefillPass>& passes) {
  std::string s;
  for (const PrefillPass& p : passes)
    s += " [" + std::to_string(p.begin) + "," + std::to_string(p.end) +
         (p.crossed >= 0 ? " x" + std::to_string(p.crossed) : "") + ")";
  return s;
}

// The passes of one prompt: they cover it in order, none longer than the caller's rows, each after the first at a
// multiple of the alignment; the caller's passes of a round's rows exactly, no others of so few rows, the rest at most
// the backend's rows; every row the caller's split's bits; every cut a pass's end or a cut a pass crosses as the
// engine lets it (prefill_snapshot's, alone in the pass, or the last multiple of the alignment it crosses), no further
// back from the pass's end than snap_lag.
int g_cases = 0, g_bad = 0;
void check_case(const PassCuts& c) {
  ++g_cases;
  const std::vector<PrefillPass> caller = caller_passes(c), ours = prefill_passes(c);
  auto fail = [&](const std::string& what) {
    if (++g_bad <= 20)
      check(false, what + ": " + describe(c) + "; caller's" + describe(caller) + "; ours" + describe(ours));
  };
  bool cover = !ours.empty() && ours.front().begin == c.from && ours.back().end == c.n;
  for (size_t i = 0; i < ours.size(); ++i) {
    const PrefillPass& p = ours[i];
    cover = cover && p.end > p.begin && (i + 1 == ours.size() || ours[i + 1].begin == p.end);
    if (p.end - p.begin > c.chunk) return fail("a pass longer than --prefill-chunk");
    if (i > 0 && p.begin % c.align) return fail("a pass after the first starts off the alignment");
    if (p.end - p.begin > std::min(c.rows, c.chunk)) return fail("a pass longer than the backend's rows");
  }
  if (!cover) return fail("the passes do not cover the prompt in order");
  std::vector<std::pair<int, int>> short_caller, short_ours;
  for (const PrefillPass& p : caller)
    if (p.end - p.begin <= FLYX_MAX_ROWS) short_caller.push_back({p.begin, p.end});
  for (const PrefillPass& p : ours)
    if (p.end - p.begin <= FLYX_MAX_ROWS) short_ours.push_back({p.begin, p.end});
  if (short_caller != short_ours) return fail("passes of a round's rows differ from the caller's");
  if (row_bits(ours, c) != row_bits(caller, c)) return fail("a row's bits differ from the caller's split's");
  for (int cut : c.cuts) {
    bool kept = false;
    for (const PrefillPass& p : ours) kept = kept || p.end == cut || p.crossed == cut;
    if (!kept) return fail("cut " + std::to_string(cut) + " has no checkpoint");
  }
  for (const PrefillPass& p : ours) {
    if (p.crossed < 0) continue;
    bool alone = true;
    for (int cut : c.cuts) alone = alone && (cut == p.crossed || cut <= p.begin || cut >= p.end);
    if (!(c.align > 1 && p.crossed > p.begin && p.crossed < p.end &&
          (p.crossed == p.end / c.align * c.align || (c.snapshot && alone))))
      return fail("a cut crossed where the backend keeps no state");
    if (p.end - p.crossed > c.snap_lag) return fail("a cut crossed further back from its pass's end than snap_lag");
  }
}

void test_planner() {
  // Long prompts in passes of the backend's rows: 200,000 tokens in passes of 3968 within 4096, the last 1600.
  PassCuts c;
  c.n = 200000;
  c.align = 32;
  c.chunk = 4096;
  c.rows = 3968;
  c.snapshot = true;
  std::vector<PrefillPass> p = prefill_passes(c);
  bool whole = p.size() == 51;
  for (size_t i = 0; whole && i < 50; ++i) whole = p[i].end - p[i].begin == 3968;
  check(whole && p.back().begin == 198400, "200,000 rows: 50 passes of 3968 and one of 1600 (" +
                                               std::to_string(p.size()) + " passes)");
  // Past a last cut 8 rows before the end (a chat's generation prompt), crossed by the last pass.
  c.cuts = {(c.n - 8) / 32 * 32};
  p = prefill_passes(c);
  check(p.size() == 51 && p.back().crossed == c.cuts[0] && p[49].end == 198400,
        "the cut before a chat's generation prompt crossed by the last pass of 1600");
  // 1..16 rows past a multiple of 3968: the last pass of 3968 gives 32 rows to the one after it.
  c.cuts.clear();
  c.n = 3 * 3968 + 5;
  p = prefill_passes(c);
  check(p.size() == 4 && p[2].end == 3 * 3968 - 32 && p[3].end - p[3].begin == 37,
        "a tail of 5 rows past 3 x 3968: the pass before it ends 32 rows earlier");
  // The caller's last pass of 16 rows or fewer stays a round.
  c.n = 3 * 4096 + 9;
  p = prefill_passes(c);
  check(p.size() == 5 && p.back().begin == 3 * 4096 && p.back().end == c.n,
        "the caller's last pass of 9 rows stays as it is");

  // Every prompt of 1..16 rows (and a few more) past 0..3 multiples of 3968 and of 4096, from the start, from
  // checkpoints (multiples of the alignment) and from a decoded position, with no cut, one or two.
  std::vector<int> tails;
  for (int r = 1; r <= 16; ++r) tails.push_back(r);
  for (int r : {17, 31, 32, 33, 48, 1600}) tails.push_back(r);
  uint64_t seed = 12345;
  auto next = [&](int below) {
    seed = mix(seed, 7);
    return int(seed % uint64_t(below));
  };
  for (int align : {32, 1})
    for (int mod : {3968, 4096})
      for (int k = 0; k <= 3; ++k)
        for (int r : tails) {
          const int n = k * mod + r;
          std::vector<int> froms = {0, 64, 100, 3968, 4096, 4100, 2 * 3968, 2 * 4096, n - 1, n - 16, n - 17, n - 40};
          for (int from : froms) {
            if (from < 0 || from >= n) continue;
            const int lo = from / align * align + align, hi = (n - 1) / align * align;  // cuts in (from, n)
            std::vector<std::vector<int>> cut_sets = {{}};
            auto cut_at = [&](int x) { return x / align * align; };
            for (int x : {n - 8, n - 40, from + 32, from + 3968, k * 4096 - 32, k * 3968 + 32, k * 4096 + 16})
              if (cut_at(x) >= lo && cut_at(x) <= hi) cut_sets.push_back({cut_at(x)});
            if (hi - lo >= align) cut_sets.push_back({hi - align, hi});
            if (hi >= lo) {
              const int a = cut_at(lo + next(hi - lo + 1)), b = cut_at(lo + next(hi - lo + 1));
              if (a != b) cut_sets.push_back({std::min(a, b), std::max(a, b)});
            }
            for (const std::vector<int>& cuts : cut_sets)
              for (bool snapshot : {true, false}) {
                PassCuts pc;
                pc.from = from;
                pc.n = n;
                pc.align = align;
                pc.chunk = 4096;
                pc.rows = 3968;
                pc.snapshot = snapshot;
                pc.cuts = cuts;
                check_case(pc);
                if (snapshot)  // rings that keep a crossed cut's window fewer rows back than the backend's rows
                  for (int lag : {1408, 512}) {
                    PassCuts near = pc;
                    near.snap_lag = lag;
                    check_case(near);
                  }
                if (k == 1 && snapshot && cuts.empty()) {  // rows at their least, and none of the backend's own
                  pc.rows = min_prefill_rows(align);
                  check_case(pc);
                  pc.rows = pc.chunk;
                  check_case(pc);
                }
              }
          }
        }
  check(g_bad == 0, std::to_string(g_cases) + " prompts' passes: every row the caller's split's bits, every cut " +
                       "kept, none further back than snap_lag (" + std::to_string(g_bad) + " not)");

  // From a state past the fresh prefill's last cut, where its last pass has more than a round's rows (long_from, at
  // alignment 1: Session's round tails), the caller's passes are of more than FLYX_MAX_ROWS rows, the first as long as
  // the rest allow (first_long_pass), and cut again by the backend's rows: none of a round's rows, every row the
  // caller's split's bits.  4100 rows from 4100: 4083 and 17 rows, run as 3968 and 132 (on the chunk's grid 4096 and a
  // round of 4).
  int warm_bad = 0;
  const int cases_before = g_cases, bad_before = g_bad;
  for (int n : {4100, 4096 + 17, 4096 + 33, 2 * 3968 + 5, 8200, 12345})
    for (int from : {0, 1, 100, 4000, 4084, 4100, n - 17, n - 33, n - 40})
      for (int rows : {3968, 4096}) {
        if (from < 0 || from >= n) continue;
        PassCuts pc;
        pc.from = from;
        pc.n = n;
        pc.align = 1;
        pc.chunk = 4096;
        pc.rows = rows;
        pc.long_from = 0;
        check_case(pc);
        if (first_long_pass(n - from, pc.chunk) == 0) continue;
        for (const std::vector<PrefillPass>& ps : {caller_passes(pc), prefill_passes(pc)})
          for (const PrefillPass& p : ps)
            if (p.end - p.begin <= FLYX_MAX_ROWS && warm_bad++ == 0)
              check(false, "a pass of a round's rows past long_from: " + describe(pc) + describe(ps));
      }
  PassCuts warm;
  warm.from = 4100;
  warm.n = 8200;
  warm.align = 1;
  warm.chunk = 4096;
  warm.rows = 3968;
  warm.long_from = 0;
  const std::vector<PrefillPass> wc = caller_passes(warm), wp = prefill_passes(warm);
  warm.long_from = -1;
  const std::vector<PrefillPass> grid = caller_passes(warm);
  check(warm_bad == 0 && g_bad == bad_before && wc.size() == 2 && wc[0].end == 8183 && wp.size() == 2 &&
            wp[0].end == 8068 && grid.size() == 2 && grid[1].end - grid[1].begin == 4,
        std::to_string(g_cases - cases_before) + " warm prompts past long_from: passes of more than a round's rows, " +
            "every row the caller's split's bits;" + describe(wc) + " run as" + describe(wp));

  // Passes the load widened (Engine::widen_prefill: its 1024-row passes joined up to 4096, PassCuts::base): the
  // caller's split ends where Engine::prefill_end does, keeps the 1024-row grid's passes of a round's rows and every
  // row its bits, and the backend's rows cut the joined runs again as any.
  auto joined_end = [](int pos, int n, int next_cut) { return caller_pass_end(pos, n, 1, 4096, 1024, next_cut); };
  check(joined_end(0, 2049, 2049) == 2048 && joined_end(2048, 2049, 2049) == 2049 &&
            joined_end(0, 2897, 2897) == 2897 && joined_end(0, 3000, 1032) == 1024 && joined_end(0, 3000, 2000) == 2048,
        "joined passes end where the 1024-row passes leave a round's rows, and before a cut past the first");
  const int joined_cases = g_cases, joined_bad = g_bad;
  int grid_bad = 0;
  for (int align : {32, 1})
    for (int n : {1024 + 5, 2049, 2064, 2065, 2897, 4096 + 9, 3 * 1024 + 16, 5000, 9000, 12345})
      for (int from : {0, 64, 1024, 2048, n - 17, n - 1})
        for (int rows : {3968, min_prefill_rows(align)}) {
          if (from < 0 || from >= n) continue;
          const int mid = ((from + n) / 2) / align * align;
          std::vector<std::vector<int>> cut_sets = {{}};
          if (mid > from && mid < n) cut_sets.push_back({mid});
          for (const std::vector<int>& cuts : cut_sets) {
            PassCuts pc;
            pc.from = from;
            pc.n = n;
            pc.align = align;
            pc.chunk = 4096;
            pc.base = 1024;
            pc.rows = rows;
            pc.snapshot = true;
            pc.cuts = cuts;
            check_case(pc);
            PassCuts grid = pc;
            grid.chunk = 1024;
            grid.base = 0;
            if (row_bits(caller_passes(pc), pc) != row_bits(caller_passes(grid), grid) && grid_bad++ == 0)
              check(false, "joined passes give rows other bits than the 1024-row passes: " + describe(pc));
          }
        }
  check(grid_bad == 0 && g_bad == joined_bad, std::to_string(g_cases - joined_cases) +
                                                  " prompts in joined passes: every row the 1024-row passes' bits");
}

// The reads passes of [from, n) are told of where a client's cache breakpoints `marks` keep checkpoints, as
// Generation::plan_reads finds them (anchor_at): the start of each pass past `from` that holds one, and the end.
std::vector<int> mark_reads(const std::vector<PrefillPass>& passes, const std::vector<int>& marks, int from, int n) {
  std::vector<int> reads = {n};
  for (const PrefillPass& p : passes)
    for (int m : marks)
      if (p.begin > from && m >= p.begin && m < p.end) reads.push_back(p.begin);
  std::sort(reads.begin(), reads.end());
  reads.erase(std::unique(reads.begin(), reads.end()), reads.end());
  return reads;
}

// A prefill loan's passes (Engine::begin_prefill_loan: the caller's split at the loan's width, whole base passes
// joined, cut again by the backend's rows within it) and the passes it leaves when it yields between two of them
// (Generation::prefill): where the backend ran the loan's passes as they are, the session's own passes from the
// yield's position; where its rows cut them, what is left of them cut again by the session's rows (cut_runs), the
// runs ending at the reads the loan's passes were told of (PassCuts::reads).  Every row the bits the session's own
// passes give it from the start, every cut kept, none of the passes after the yield longer than the session's rows,
// and, with cache breakpoints a third of the way in and 7 rows past twice the loan's width, no checkpoint after the
// yield before the read its last pass was told of; and a crossed cut further back from its pass's end than the
// session's rings keep (snap_lag) ends the pass there, and no pass, the loan's or one after a yield, runs further past
// a cut it crosses than that (a loan's 3968 rows a pass where the rings keep 1024).
void test_loans() {
  PassCuts lag;
  lag.n = 4096;
  lag.align = 32;
  lag.chunk = 4096;
  lag.rows = 4096;
  lag.snapshot = true;
  lag.cuts = {64};
  const std::vector<PrefillPass> far = caller_passes(lag);
  lag.snap_lag = 512;
  const std::vector<PrefillPass> near = caller_passes(lag);
  check(far.size() == 1 && far[0].crossed == 64 && near.size() == 2 && near[0].end == 64 && near[1].crossed < 0,
        "a cut 4032 rows before its pass's end crossed, and with snap_lag 512 the pass ends at it:" + describe(far) +
            " and" + describe(near));
  int cases = 0, bad = 0, yields = 0, lag_bad = 0;
  for (int align : {32, 1})
    for (const int own : {1024, 4096})  // the session's passes: the load's own, or the load's widened from 1024
      for (const int wide : {8192, 16384})
        for (const int wide_rows : {wide, 3968, min_prefill_rows(align)})
          for (const int own_rows : {own, 992, min_prefill_rows(align)})
            for (int n : {3 * 1024 + 9, 2 * 4096 + 16, 9000, 20000 + 5, 20000 + 17})
              for (int from : {0, 100, 1024})
                for (bool cut : {false, true}) {
                  PassCuts mine;  // the session's own passes
                  mine.from = from;
                  mine.n = n;
                  mine.align = align;
                  mine.chunk = own;
                  mine.base = 1024;
                  mine.rows = own_rows;
                  mine.snapshot = true;
                  mine.snap_lag = own;
                  const int at = ((from + n) / 2) / align * align;
                  if (cut && at > from && at < n) mine.cuts = {at};
                  PassCuts loan = mine;
                  loan.chunk = wide;
                  loan.rows = wide_rows;
                  const bool recut = wide_rows < wide;
                  if (recut && own_rows < min_prefill_rows(align)) continue;  // no such loan (begin_prefill_loan)
                  ++cases;
                  const std::vector<PrefillPass> want = caller_passes(mine), loaned = prefill_passes(loan);
                  auto lag_kept = [&](const std::vector<PrefillPass>& ps) {
                    for (const PrefillPass& p : ps)
                      if (p.crossed >= 0 && p.end - p.crossed > mine.snap_lag) return false;
                    return true;
                  };
                  if (!lag_kept(loaned) && lag_bad++ < 5)
                    check(false, "a loan's pass runs further past the cut it crosses than snap_lag: " + describe(loan) +
                                     "; loaned" + describe(loaned));
                  const std::vector<uint64_t> want_bits = row_bits(want, mine);
                  const std::vector<int> marks = {from + (n - from) / 3 + 5, from / align * align + 2 * wide + 7};
                  const std::vector<int> told = mark_reads(loaned, marks, from, n);
                  std::vector<std::pair<int, int>> short_want;
                  for (const PrefillPass& p : want)
                    if (p.end - p.begin <= FLYX_MAX_ROWS) short_want.push_back({p.begin, p.end});
                  for (size_t y = 1; y < loaned.size(); ++y) {  // a yield after loaned[y - 1]: the first and last few
                    if (y > 3 && y + 3 < loaned.size() && y % 5) continue;
                    ++yields;
                    PassCuts after = mine;
                    after.from = loaned[y].begin;
                    after.cuts.clear();
                    for (int x : mine.cuts)
                      if (x > after.from) after.cuts.push_back(x);
                    after.reads.assign(std::upper_bound(told.begin(), told.end(), after.from), told.end());
                    const int read = *std::upper_bound(told.begin(), told.end(), loaned[y - 1].begin);
                    std::vector<PrefillPass> ran(loaned.begin(), loaned.begin() + std::ptrdiff_t(y));
                    const std::vector<PrefillPass> left(loaned.begin() + std::ptrdiff_t(y), loaned.end());
                    const std::vector<PrefillPass> rest = recut ? cut_runs(left, after) : prefill_passes(after);
                    if (!lag_kept(rest) && lag_bad++ < 5)
                      check(false, "a pass after a yield runs further past the cut it crosses than snap_lag: " +
                                       describe(after) + "; rest" + describe(rest));
                    const std::vector<int> now = mark_reads(rest, marks, from, n);
                    const bool early = *std::lower_bound(now.begin(), now.end(), after.from) < read;
                    bool fits = !rest.empty() && rest.front().begin == after.from && rest.back().end == n;
                    for (size_t i = 0; i < rest.size(); ++i)
                      fits = fits && rest[i].end > rest[i].begin && rest[i].end - rest[i].begin <= own_rows &&
                             (i + 1 == rest.size() || rest[i + 1].begin == rest[i].end);
                    ran.insert(ran.end(), rest.begin(), rest.end());
                    std::vector<std::pair<int, int>> short_ran;
                    for (const PrefillPass& p : ran)
                      if (p.end - p.begin <= FLYX_MAX_ROWS) short_ran.push_back({p.begin, p.end});
                    bool kept = true;
                    for (int x : mine.cuts) {
                      bool k = false;
                      for (const PrefillPass& p : ran) k = k || p.end == x || p.crossed == x;
                      kept = kept && k;
                    }
                    if ((!fits || short_ran != short_want || row_bits(ran, mine) != want_bits || !kept || early) &&
                        bad++ < 5)
                      check(false, "a loan of " + std::to_string(wide) + " rows (" + std::to_string(wide_rows) +
                                       " a pass) yielding at " + std::to_string(after.from) + " (its last pass told " +
                                       "of a read at " + std::to_string(read) + "): " + describe(mine) + "; loaned" +
                                       describe(loaned) + "; ran" + describe(ran));
                  }
                }
  check(lag_bad == 0, std::to_string(cases) + " loans: no pass, theirs or one after a yield, further past a cut it " +
                          "crosses than snap_lag (" + std::to_string(lag_bad) + " not)");
  check(bad == 0, std::to_string(cases) + " loans, " + std::to_string(yields) + " yields between their passes: every " +
                      "row the session's own passes' bits, every cut kept, the passes left within its rows, no " +
                      "checkpoint before the read the loan's last pass was told of");
}

// ---- the engine's passes through a stub backend ---------------------------------------------------------------

const flyx_backend_api* g_cpu = nullptr;
int g_rows = 0;                         // the stub's rows a pass (0: the caller's)
std::vector<int> g_lengths;             // the passes' rows, as the engine runs them
int32_t align_32(flyx_bmodel*) { return 32; }
int32_t stub_rows(flyx_bmodel*, int32_t most) { return g_rows ? std::min(g_rows, most) : most; }
std::vector<int> g_reads;               // the read each pass was told of (prefill_reads), as the engine gives it
int g_reach = 0;                        // what the stub's prefill_reads says: how far back a read reaches (0: none)
int record_prefill(flyx_plan* p, flyx_seq* s, const int32_t* t, int32_t n, const flyx_gen_params* g) {
  g_lengths.push_back(n);
  return g_cpu->prefill(p, s, t, n, g);
}
int record_reads(flyx_seq*, int32_t pos) {
  g_reads.push_back(pos);
  return g_reach;
}
bool g_replay = true;  // the stub's replay_head: the reference's, else one that holds no prompt end's head
int stub_replay(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
  return g_replay ? g_cpu->replay_head(p, s, g) : g ? 1 : 0;
}

std::unique_ptr<Engine> stub_engine(const char* model, int rows, std::string* err) {
  static flyx_backend_api stub;
  stub = *g_cpu;
  stub.prefill_align = align_32;
  stub.prefill_rows = stub_rows;
  stub.prefill = record_prefill;
  stub.prefill_reads = record_reads;
  stub.replay_head = stub_replay;
  flyx_test_delegate(&stub);
  g_rows = rows;
  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 1024;
  eo.speculative = false;
  eo.prefill_chunk = 128;
  auto e = std::make_unique<Engine>();
  if (!e->load(model, eo, err)) return nullptr;
  return e;
}

void test_engine(const char* model) {
  std::string err;
  auto ours = stub_engine(model, 96, &err);
  check(ours != nullptr, "an engine on the stub backend's rows of 96 within passes of 128: " + err);
  auto caller = stub_engine(model, 0, &err);
  check(caller != nullptr, "the engine of passes of 128: " + err);
  if (!ours || !caller) return;
  check(ours->prefill_chunk() == 128 && ours->prefill_rows() == 96 && caller->prefill_rows() == 128,
        "the engine takes the backend's rows within the caller's");
  {
    std::string why;
    const bool refused =
        !stub_engine(model, 100, &why) && why.find("prefill_rows(128) gave 100 rows") != std::string::npos;
    check(refused, "rows off the alignment refuse the load: " + why);
  }
  const std::vector<int32_t> base = ours->tokenizer().encode("one two three four five six seven eight nine ten ");
  int mismatched = 0, runs = 0, restored = 0, checkpointed = 0;
  // Prompts of 1..16 rows past 0..3 multiples of 96 and of 128 with a checkpoint at their middle, each prefilled
  // fresh; then extended past its reply by 1..16 rows past a multiple of 32 (from a decoded position); then the first
  // prompt again, edited just past that checkpoint (from the checkpoint), on the same new sessions.
  for (int mod : {96, 128})
    for (int k = 0; k <= 3; ++k)
      for (int r : {1, 16}) {
        Session s_ours(ours.get()), s_caller(caller.get());
        if (!s_ours.init(&err) || !s_caller.init(&err)) return check(false, "sessions: " + err);
        std::vector<int32_t> first;
        for (int i = 0; i < k * mod + r; ++i) first.push_back(base[size_t(i) % base.size()]);
        const int middle = int(first.size()) / 2 / 32 * 32;
        checkpointed += middle > 0;
        std::vector<int32_t> prompt = first;
        for (int turn = 0; turn < 3; ++turn) {
          std::vector<int32_t> tokens[2];
          int reused[2] = {0, 0};
          std::vector<int> lengths[2], reads;
          Session* sessions[2] = {&s_ours, &s_caller};
          for (int e = 0; e < 2; ++e) {
            g_lengths.clear();
            g_reads.clear();
            GenerateRequest rq;
            rq.prompt = prompt;
            if (turn == 0) rq.checkpoints = {middle};
            rq.max_new_tokens = 3;
            rq.ignore_eos = true;
            GenerateResult res;
            const int rc = generate(*sessions[e], rq,
                                    [&](std::string_view, const int32_t* t, int nt) {
                                      tokens[e].insert(tokens[e].end(), t, t + nt);
                                      return true;
                                    },
                                    &res, &err);
            if (rc != 0) check(false, "generate: " + err);
            reused[e] = res.usage.reused_tokens;
            lengths[e] = g_lengths;
            if (e == 0) reads = g_reads;
          }
          PassCuts pc;
          pc.from = reused[0];
          pc.n = int(prompt.size());
          pc.align = 32;
          pc.chunk = 128;
          pc.rows = 96;
          if (turn == 0 && middle > pc.from && middle < pc.n) pc.cuts = {middle};
          // Each pass told of the first place past its start where a later step reads: a cut it ends at or
          // crosses, the end's checkpoint (the last multiple of the alignment) or the prompt's end.
          std::vector<int> want, want_reads, at = pc.cuts;
          at.push_back(pc.n / 32 * 32);
          at.push_back(pc.n);
          std::sort(at.begin(), at.end());
          for (const PrefillPass& p : prefill_passes(pc)) {
            want.push_back(p.end - p.begin);
            want_reads.push_back(*std::upper_bound(at.begin(), at.end(), p.begin));
          }
          ++runs;
          restored += turn == 2 && middle > 0 && reused[0] == middle;
          if (lengths[0] != want || reads != want_reads || tokens[0] != tokens[1] || reused[0] != reused[1]) {
            if (++mismatched <= 5)
              check(false, "a prompt of " + std::to_string(prompt.size()) + " tokens from " +
                               std::to_string(reused[0]) + ": the planner's passes, their reads and the caller's "
                               "tokens");
          }
          if (turn == 0) {  // the conversation so far and more of the base
            prompt = sessions[0]->tokens();
            const int more = 32 - int(prompt.size()) % 32 + r;
            for (int i = 0; i < more; ++i) prompt.push_back(base[size_t(i) % base.size()]);
          } else if (turn == 1) {  // the first prompt, another token just past its checkpoint
            prompt = first;
            if (middle + 1 < int(prompt.size())) prompt[size_t(middle) + 1] = prompt[size_t(middle) + 1] == base[0]
                                                                                  ? base[1] : base[0];
          }
        }
      }
  check(restored == checkpointed, std::to_string(restored) + " of " + std::to_string(checkpointed) +
                                     " edited prompts restored at their checkpoint");
  check(mismatched == 0, std::to_string(runs) + " prompts on the engine: the planner's passes and the reads they are "
                                                "told of, the tokens and the reuse of passes of --prefill-chunk");

  // A prompt only prefilled, of a multiple of the alignment: the state the last pass starts from is kept for a prompt
  // edited near its end, so the passes before it are told of a read there.  Asked again, the prompt's end serves it
  // (replay_head: no pass, no read); where the backend holds no prompt end's head, it starts from the last pass's
  // start.
  int asked = 0, told = 0, whole = 0, again = 0;
  for (bool replay : {true, false}) {
    g_replay = replay;
    for (int mod : {96, 128})
      for (int k = 1; k <= 3; ++k) {
        Session s(ours.get());
        if (!s.init(&err)) return check(false, "session: " + err);
        std::vector<int32_t> prompt;
        for (int i = 0; i < k * mod + 32; ++i) prompt.push_back(base[size_t(i) % base.size()]);
        int last = -1;
        for (int run = 0; run < 2; ++run) {
          g_reads.clear();
          GenerateRequest rq;
          rq.prompt = prompt;
          rq.prefill_only = true;
          GenerateResult res;
          if (generate(s, rq, [](std::string_view, const int32_t*, int) { return true; }, &res, &err) != 0)
            check(false, "generate: " + err);
          if (run == 1) {
            if (replay) whole += res.usage.reused_tokens == int(prompt.size()) && g_reads.empty();
            else again += res.usage.reused_tokens == last;
            continue;
          }
          PassCuts pc;
          pc.from = res.usage.reused_tokens;
          pc.n = int(prompt.size());
          pc.align = 32;
          pc.chunk = 128;
          pc.rows = 96;
          const std::vector<PrefillPass> passes = prefill_passes(pc);
          std::vector<int> at = {pc.n};
          if (passes.back().begin > pc.from) at.insert(at.begin(), passes.back().begin);
          std::vector<int> want_reads;
          for (const PrefillPass& p : passes) want_reads.push_back(*std::upper_bound(at.begin(), at.end(), p.begin));
          ++asked;
          told += g_reads == want_reads;
          last = passes.back().begin;
        }
      }
  }
  g_replay = true;
  check(told == asked && whole == asked / 2 && again == asked / 2,
        std::to_string(asked) + " prompts only prefilled: the passes told of the last one's start (" +
            std::to_string(told) + "); asked again, the end's state replayed (" + std::to_string(whole) +
            "), without the end's head from the last pass's start (" + std::to_string(again) + ")");
}

// A request on `s` its tokens, reused tokens and finish; stopped (cancelled) as the pass ending at `stop` ends, where
// stop > 0.
struct Ran {
  std::vector<int32_t> tokens;
  int reused = -1, finish = 0;
};
Ran run_request(Session& s, const std::vector<int32_t>& prompt, const std::vector<int32_t>& checkpoints, int stop,
                int new_tokens, std::vector<flyx_round_result>* trace = nullptr) {
  Ran out;
  std::string err;
  std::atomic<bool> cancel{false};
  GenerateRequest rq;
  rq.prompt = prompt;
  rq.checkpoints = checkpoints;
  rq.max_new_tokens = new_tokens;
  rq.ignore_eos = true;
  rq.cancel = &cancel;
  rq.on_prefill = [&](int done, int) {
    if (stop > 0 && done == stop) cancel = true;
  };
  GenerateResult res;
  s.trace = trace;
  const int rc = generate(s, rq,
                          [&](std::string_view, const int32_t* t, int nt) {
                            out.tokens.insert(out.tokens.end(), t, t + nt);
                            return true;
                          },
                          &res, &err);
  s.trace = nullptr;
  if (rc != 0) check(false, "generate: " + err);
  out.reused = res.usage.reused_tokens;
  out.finish = res.usage.finish_reason;
  return out;
}

// A prefill stopped between passes (the request cancelled as a pass ends) off any read, past the checkpoint at a
// message boundary: the same prompt again continues the live state there, and so does a prompt ending 96 tokens past
// it, whose first read reaches back no further than it.  A prompt ending a token past it, whose first read reaches
// back before it and comes before the read the last pass was told of, continues it too where prefill_reads says the
// passes leave nothing out; where they may (a reach of 64), it restores the checkpoint instead (Session::live_reads).
// Every request's tokens those of a fresh prefill.
void test_stopped(const char* model) {
  std::string err;
  auto e = stub_engine(model, 96, &err);
  check(e != nullptr, "an engine on the stub backend's rows of 96 within passes of 128: " + err);
  if (!e) return;
  const std::vector<int32_t> base = e->tokenizer().encode("one two three four five six seven eight nine ten ");
  std::vector<int32_t> prompt;
  for (int i = 0; i < 700; ++i) prompt.push_back(base[size_t(i) % base.size()]);
  const int mark = 160;
  PassCuts pc;
  pc.n = int(prompt.size());
  pc.align = 32;
  pc.chunk = 128;
  pc.rows = 96;
  pc.cuts = {mark};
  const std::vector<int> reads = {mark, pc.n / 32 * 32, pc.n};
  int stop = -1;  // the end of the first pass from the checkpoint on, no read and a multiple of 32 before the next one
  for (const PrefillPass& p : prefill_passes(pc))
    if (stop < 0 && p.begin >= mark && p.end + 32 < reads[1]) stop = p.end;
  check(stop > mark, "a pass ends past the checkpoint at " + std::to_string(mark) + " before the prompt's end (" +
                         std::to_string(stop) + ")");
  if (stop <= mark) return;
  struct Next {
    const char* what;
    std::vector<int32_t> prompt, checkpoints;
    bool restores;  // where the passes may leave something out
  };
  const Next next[3] = {{"the same prompt again", prompt, {mark}, false},
                        {"a prompt ending 96 tokens past it", {prompt.begin(), prompt.begin() + stop + 96}, {}, false},
                        {"a prompt ending a token past it", {prompt.begin(), prompt.begin() + stop + 1}, {}, true}};
  std::vector<int32_t> want[3];
  for (int i = 0; i < 3; ++i) {
    Session s(e.get());
    if (!s.init(&err)) return check(false, "session: " + err);
    want[i] = run_request(s, next[i].prompt, next[i].checkpoints, 0, 3).tokens;
  }
  for (int reach : {64, 0}) {
    g_reach = reach;
    const std::string how = reach ? "passes that may leave something out" : "passes that leave nothing out";
    for (int i = 0; i < 3; ++i) {
      Session s(e.get());
      if (!s.init(&err)) return check(false, "session: " + err);
      const Ran a = run_request(s, prompt, {mark}, stop, 3);
      const int reads_from = reach ? std::min(stop + reach, reads[1]) : 0;
      check(a.finish == FLYX_FINISH_CANCEL && a.tokens.empty() && s.state_pos() == stop &&
                s.live_reads() == reads_from,
            how + ": a prefill stopped at " + std::to_string(stop) + " (at " + std::to_string(s.state_pos()) +
                ", read from " + std::to_string(s.live_reads()) + ")");
      const Ran b = run_request(s, next[i].prompt, next[i].checkpoints, 0, 3);
      const int from = reach && next[i].restores ? mark : stop;
      check(b.reused == from && b.tokens == want[i],
            how + ", stopped at " + std::to_string(stop) + ": " + next[i].what + " from " + std::to_string(from) +
                " (" + std::to_string(b.reused) + "), the tokens of a fresh prefill");
    }
  }
  g_reach = 0;
}

// ---- EAGLE-4's context left out where nothing reads it ----------------------------------------------------------

const flyx_backend_api* g_cuda = nullptr;
bool g_past_end = false;  // past_end_reads: a read past the prompt's end, wherever the engine says one is
int32_t past_end_reads(flyx_seq* s, int32_t pos) { return g_cuda->prefill_reads(s, g_past_end ? 1 << 30 : pos); }

// The CUDA backend leaves out the EAGLE-4 context no draft reads (prefill_reads): its rounds' drafts and tokens equal
// those of the context of every position (the same backend through a stub without prefill_reads), after a fresh
// prefill, with the session continued, and from a checkpoint the prefill kept, its drafts reading the window there
// too; each engine's its own again.  Told of a read past the prompt's end, it leaves out the whole context: other
// drafts, the same tokens.
void test_drafter_reads(const char* model) {
  std::string err;
  static flyx_backend_api every, past_end;
  every = *g_cuda;
  every.prefill_reads = nullptr;
  past_end = *g_cuda;
  past_end.prefill_reads = past_end_reads;
  auto engine = [&](const flyx_backend_api* through) {
    if (through) flyx_test_delegate(through);
    EngineOptions eo;
    eo.backend = through ? "test-host-kv" : "cuda";
    eo.max_ctx = 2048;
    eo.speculative = true;
    eo.drafter = "eagle4";
    eo.width = 7;
    eo.lookup = false;
    eo.adaptive = false;
    eo.prefill_chunk = 64;
    auto e = std::make_unique<Engine>();
    return e->load(model, eo, &err) ? std::move(e) : nullptr;
  };
  auto left_out = engine(nullptr), every_row = engine(&every), told_past_end = engine(&past_end);
  check(left_out && every_row && told_past_end,
        "EAGLE-4 on the CUDA backend with prefill_reads, through a stub without and one of reads past the end: " + err);
  if (!left_out || !every_row || !told_past_end) return;
  std::vector<int32_t> prompt;
  while (prompt.size() < 1000) {
    const auto ids = left_out->tokenizer().encode("In the beginning the engine was fast, and the drafter read its "
                                                  "window of the context: one, two, three, four, five. ");
    prompt.insert(prompt.end(), ids.begin(), ids.end());
  }
  prompt.resize(1000);
  const int keep = 512;
  // The first round of a and b that differ in its tokens or drafts (the entries a round fills), and how; "" where none
  // does.  Not their confidence: its softmax adds the candidates up in the order a block's atomics leave them.
  auto first_difference = [](const std::vector<flyx_round_result>& a, const std::vector<flyx_round_result>& b) {
    if (a.size() != b.size()) return std::to_string(a.size()) + " rounds against " + std::to_string(b.size());
    for (size_t i = 0; i < a.size(); ++i) {
      const flyx_round_result &x = a[i], &y = b[i];
      const char* how = x.n_tokens != y.n_tokens || x.n_accepted != y.n_accepted || x.n_drafts != y.n_drafts
                            ? "its counts"
                        : std::memcmp(x.tokens, y.tokens, size_t(x.n_tokens) * sizeof(int32_t)) ? "its tokens"
                        : std::memcmp(x.drafts, y.drafts, size_t(x.n_drafts) * sizeof(int32_t)) ? "its drafts"
                                                                                                 : nullptr;
      if (how) {
        std::string d = "round " + std::to_string(i) + " differs in " + how + ":";
        for (int j = 0; j < x.n_drafts && j < y.n_drafts; ++j)
          d += " " + std::to_string(x.drafts[j]) + "/" + std::to_string(y.drafts[j]);
        return d;
      }
    }
    return std::string();
  };
  auto run = [&](Session* (&sessions)[2], const std::vector<int32_t>& p, const std::vector<int32_t>& checkpoints,
                 int at_least, const std::string& what) {
    std::vector<flyx_round_result> trace[2];
    int reused[2] = {0, 0}, drafts = 0;
    for (int e = 0; e < 2; ++e) {
      GenerateRequest rq;
      rq.prompt = p;
      rq.checkpoints = checkpoints;
      rq.max_new_tokens = 48;
      rq.ignore_eos = true;
      GenerateResult res;
      sessions[e]->trace = &trace[e];
      if (generate(*sessions[e], rq, [](std::string_view, const int32_t*, int) { return true; }, &res, &err) != 0)
        check(false, "generate: " + err);
      sessions[e]->trace = nullptr;
      reused[e] = res.usage.reused_tokens;
    }
    for (const flyx_round_result& r : trace[0]) drafts += r.n_drafts;
    const std::string differs = first_difference(trace[0], trace[1]);
    check(differs.empty() && reused[0] == reused[1] && reused[0] >= at_least && drafts > 0,
          what + ": " + std::to_string(trace[0].size()) + " rounds' " + std::to_string(drafts) + " drafts and tokens " +
              "those of every position's context (" + std::to_string(reused[0]) + " and " +
              std::to_string(reused[1]) + " tokens reused" + (differs.empty() ? "" : "; " + differs) + ")");
  };
  for (Engine* e : {every_row.get(), left_out.get()}) {  // each engine's rounds those of its own again
    Session s0(e), s1(e);
    if (!s0.init(&err) || !s1.init(&err)) return check(false, "sessions: " + err);
    Session* sessions[2] = {&s0, &s1};
    run(sessions, prompt, {keep}, 0, std::string(e == left_out.get() ? "with" : "without") +
                                         " prefill_reads, twice on new sessions");
  }
  {
    Session s0(left_out.get()), s1(every_row.get());
    if (!s0.init(&err) || !s1.init(&err)) return check(false, "sessions: " + err);
    Session* sessions[2] = {&s0, &s1};
    run(sessions, prompt, {keep}, 0, "1,000 tokens in passes of 64, a checkpoint at 512");
    std::vector<int32_t> more = s0.tokens();
    more.insert(more.end(), prompt.begin(), prompt.begin() + 100);
    run(sessions, more, {}, int(prompt.size()), "the conversation continued by 100 tokens");
  }
  Session s0(left_out.get()), s1(every_row.get());
  if (!s0.init(&err) || !s1.init(&err)) return check(false, "sessions: " + err);
  Session* sessions[2] = {&s0, &s1};
  run(sessions, prompt, {keep}, 0, "again on new sessions");
  std::vector<int32_t> edited = prompt;
  edited[size_t(keep) + 1] = edited[size_t(keep) + 1] == prompt[0] ? prompt[1] : prompt[0];
  run(sessions, edited, {}, keep, "edited past the checkpoint at 512");
  {  // the drafts after it reading the window the checkpoint kept
    Session t0(left_out.get()), t1(every_row.get());
    if (!t0.init(&err) || !t1.init(&err)) return check(false, "sessions: " + err);
    Session* near[2] = {&t0, &t1};
    run(near, prompt, {keep}, 0, "1,000 tokens on new sessions, a checkpoint at 512");
    run(near, std::vector<int32_t>(edited.begin(), edited.begin() + keep + 2), {}, keep,
        "edited past the checkpoint at 512, 2 tokens on");
  }
  // A prefill stopped between passes (cancelled at 448, past a checkpoint at 256; its passes from there, told of the
  // read at 512, whose drafts read from 488, kept none of their context): the same prompt again continues it on both
  // engines, and so does a prompt ending at 480, whose drafts read from 456, their drafts reading what the passes after
  // it keep.  A prompt ending at 460, whose drafts read from 436, restores the checkpoint at 256 instead where
  // prefill_reads left the context out, and continues the live state where every position's is there: the same drafts
  // and tokens either way.
  for (int again = 0; again < 3; ++again) {
    Session t0(left_out.get()), t1(every_row.get());
    if (!t0.init(&err) || !t1.init(&err)) return check(false, "sessions: " + err);
    Session* stopped[2] = {&t0, &t1};
    const std::vector<int32_t> checkpoints = {256, keep};
    bool at = true;
    for (Session* s : stopped) {
      const Ran a = run_request(*s, prompt, checkpoints, 448, 48);
      at = at && a.finish == FLYX_FINISH_CANCEL && s->state_pos() == 448;
    }
    check(at, "1,000 tokens with checkpoints at 256 and 512 stopped at 448 on both engines");
    const int ends = again == 1 ? 460 : again == 2 ? 480 : int(prompt.size());
    const std::vector<int32_t> p(prompt.begin(), prompt.begin() + ends);
    std::vector<flyx_round_result> trace[2];
    Ran b[2];
    for (int e = 0; e < 2; ++e)
      b[e] = run_request(*stopped[e], p, again ? std::vector<int32_t>{} : checkpoints, 0, 48, &trace[e]);
    int drafts = 0;
    for (const flyx_round_result& r : trace[0]) drafts += r.n_drafts;
    const std::string differs = first_difference(trace[0], trace[1]);
    const int want = again == 1 ? 256 : 448;
    check(differs.empty() && !b[0].tokens.empty() && b[0].tokens == b[1].tokens && drafts > 0 &&
              b[0].reused == want && b[1].reused == 448,
          (again ? "a prompt ending at " + std::to_string(ends) : std::string("the same prompt again")) +
              " after the prefill stopped at " +
              "448: " + std::to_string(trace[0].size()) + " rounds' " + std::to_string(drafts) + " drafts and " +
              "tokens those of every position's context, from " + std::to_string(want) + " (" +
              std::to_string(b[0].reused) + ") and 448 (" + std::to_string(b[1].reused) + ")" +
              (differs.empty() ? "" : "; " + differs));
  }

  // Told of a read past the prompt's end, the backend leaves out every pass's context, its rings holding what another
  // prompt of as many tokens before it wrote: the drafts are not every position's context's, the tokens are.
  Session u0(told_past_end.get()), u1(every_row.get());
  if (!u0.init(&err) || !u1.init(&err)) return check(false, "sessions: " + err);
  std::vector<int32_t> other = prompt;
  std::reverse(other.begin(), other.end());
  std::vector<int32_t> tokens[2], drafts[2];
  Session* told[2] = {&u0, &u1};
  for (int e = 0; e < 2; ++e)
    for (int turn = 0; turn < 2; ++turn) {
      std::vector<flyx_round_result> trace;
      GenerateRequest rq;
      rq.prompt = turn ? prompt : other;
      rq.max_new_tokens = 48;
      rq.ignore_eos = true;
      GenerateResult res;
      g_past_end = turn == 1;
      told[e]->trace = &trace;
      const int rc = generate(*told[e], rq,
                              [&](std::string_view, const int32_t* t, int nt) {
                                if (turn) tokens[e].insert(tokens[e].end(), t, t + nt);
                                return true;
                              },
                              &res, &err);
      told[e]->trace = nullptr;
      g_past_end = false;
      if (rc != 0) check(false, "generate: " + err);
      if (turn)
        for (const flyx_round_result& r : trace) drafts[e].insert(drafts[e].end(), r.drafts, r.drafts + r.n_drafts);
    }
  check(!tokens[0].empty() && tokens[0] == tokens[1] && drafts[0] != drafts[1],
        "told of a read past the prompt's end: " + std::to_string(drafts[0].size()) + " drafts, not those of every "
        "position's context, and the same " + std::to_string(tokens[0].size()) + " tokens");
}

// ---- a read past the state a pass keeps for checkpoint() -------------------------------------------------------

// A pass told of a read past the state it keeps for checkpoint() (prefill_snapshot's multiple of the alignment, or the
// last one it crosses) takes the EAGLE-4 drafter's context in from what that state's own reads reach: a restore or a
// snapshot load of the kept state reads from there, its first draft's window before it and the hidden row it starts
// from.  The tiny Qwen3.5 of GDN heads of 128 (the chunked recurrence: an alignment of 32 where the GPU runs it) with
// the EAGLE-4 drafter of a window of 24 (tiny_gdn128_eagle4_window.flyx): told of a read half a window past the kept
// state, of one near the pass's end and of one past the prompt's end, the kept state's snapshot is byte for byte that
// of a pass told of the read at the kept state itself (what the engine tells such a pass: its checkpoints are among
// its reads), each session having run another prompt and rewound to the start, so that the context a pass leaves out
// holds the same bytes in each.  Nothing to check where the alignment is 1: no pass keeps a state inside it.
void test_reads_past_kept_state(const std::string& model) {
  EngineOptions eo;
  eo.backend = "cuda";
  eo.max_ctx = 512;
  eo.speculative = true;
  eo.drafter = "eagle4";
  eo.width = 7;
  eo.lookup = false;
  eo.adaptive = false;
  eo.prefill_chunk = 256;
  Engine e;
  std::string err;
  if (!e.load(model, eo, &err)) return check(false, "tiny_gdn128_eagle4_window.flyx: " + err);
  const auto* api = e.api();
  const int align = e.prefill_align();
  if (align <= 1 || !api->prefill_snapshot || !api->prefill_reads) {
    std::printf("  a read past the kept state: no state kept inside a pass (alignment %d), nothing to check\n", align);
    return;
  }
  std::vector<int32_t> p;
  while (int(p.size()) < 3 * align + 5) {
    const auto ids = e.tokenizer().encode("In the beginning the engine was fast, and the drafter read its window. ");
    p.insert(p.end(), ids.begin(), ids.end());
  }
  p.resize(size_t(3 * align + 5));
  const std::vector<int32_t> other(p.rbegin(), p.rend());
  const int n = int(p.size()), c = align;
  flyx_plan* plan = e.prefill_plan();
  int reach = 0;
  {
    Session s(&e);
    if (!s.init(&err)) return check(false, "session: " + err);
    reach = api->prefill_reads(s.seq(), n);
  }
  if (reach <= 0) return check(false, "a read past the kept state: the drafter leaves no context out (" +
                                          std::to_string(reach) + ")");
  auto kept = [&](int32_t reads, std::vector<uint8_t>* out) {
    Session s(&e);
    if (!s.init(&err)) return false;
    flyx_seq* seq = s.seq();
    uint64_t bytes = 0;
    const bool ok = api->prefill(plan, seq, other.data(), n, nullptr) == 0 && api->rewind(seq, 0, 0) == 1 &&
                    api->prefill_snapshot(seq, c) == 0 && api->prefill_reads(seq, reads) == reach &&
                    api->prefill(plan, seq, p.data(), n, nullptr) == 0 && api->checkpoint(seq, 0) == c &&
                    api->snapshot_bytes(seq, 0, 0, &bytes) == 0;
    if (!ok) return false;
    out->resize(size_t(std::max<uint64_t>(4096, bytes)));
    void* q = out->data();
    flyx_host_pieces pieces{&q, 1, 0, out->size()};
    return api->snapshot_save(seq, 0, 0, &pieces, bytes) == c && (out->resize(size_t(bytes)), true);
  };
  std::vector<uint8_t> want;
  const bool ok = kept(c, &want);
  check(ok, "a read past the kept state: a pass told of the read at " + std::to_string(c) + " keeps the state there (" +
                api->last_error() + ")");
  for (const int32_t reads : {c + reach / 2, n - 5, int32_t(1) << 30}) {
    std::vector<uint8_t> got;
    check(ok && kept(reads, &got) && got == want,
          "a read past the kept state at " + std::to_string(c) + " (a window of " + std::to_string(reach) +
              "): told of a read at " + std::to_string(reads) + " of " + std::to_string(n) + ", every byte of the "
              "kept state's snapshot that of a pass told of the read there");
  }
}

// ---- the GPU's passes of its rows, bit for bit ------------------------------------------------------------------

int record_cuda_prefill(flyx_plan* p, flyx_seq* s, const int32_t* t, int32_t n, const flyx_gen_params* g) {
  g_lengths.push_back(n);
  return g_cuda->prefill(p, s, t, n, g);
}
int32_t forced_rows(flyx_bmodel*, int32_t most) { return std::min(96, most); }

// A session after a request: the request's tokens and reuse, the last round's logits (backend option head_cert=0)
// and the snapshot of each checkpoint the backend holds, by its position (one the session dropped and one it took
// later may hold the same position: neither then), its head apart where it holds one (split_head).
struct SeqBits {
  std::vector<int32_t> tokens;
  int reused = -1;
  std::vector<float> logits;
  std::map<int, std::vector<uint8_t>> snapshots;
  std::map<int, std::vector<uint8_t>> heads;
  std::vector<int> twice;
};

// The head a snapshot holds (kSnapshotHasHead: the post-norm pre-head vector at its position, its last `head_bytes`)
// taken off it, its header then that of the snapshot without it.  A checkpoint at a pass's end holds that head, one
// inside a pass (prefill_snapshot) none, and passes of the backend's rows end where a longer pass crosses a cut.
std::vector<uint8_t> split_head(std::vector<uint8_t>* b, size_t head_bytes) {
  flyx::backends::SnapshotHeader h;
  if (b->size() < sizeof h + head_bytes) return {};
  std::memcpy(&h, b->data(), sizeof h);
  if (!(h.flags & flyx::backends::kSnapshotHasHead)) return {};
  std::vector<uint8_t> head(b->begin() + (b->size() - head_bytes), b->end());
  b->resize(b->size() - head_bytes);
  h.flags &= ~flyx::backends::kSnapshotHasHead;
  h.bytes -= head_bytes;
  std::memcpy(b->data(), &h, sizeof h);
  return head;
}

// The first token only: the logits are the prefill's last row's.
SeqBits request_bits(Session& s, const std::vector<int32_t>& prompt, const std::vector<int32_t>& checkpoints) {
  SeqBits out;
  std::string err;
  GenerateRequest rq;
  rq.prompt = prompt;
  rq.checkpoints = checkpoints;
  rq.max_new_tokens = 1;
  rq.ignore_eos = true;
  GenerateResult res;
  if (generate(s, rq,
               [&](std::string_view, const int32_t* t, int nt) {
                 out.tokens.insert(out.tokens.end(), t, t + nt);
                 return true;
               },
               &res, &err) != 0)
    check(false, "generate: " + err);
  out.reused = res.usage.reused_tokens;
  const flyx_backend_api* api = s.engine()->api();
  out.logits.resize(size_t(s.engine()->model().desc().vocab));
  if (api->logits(s.seq(), 0, out.logits.data()) != 0) out.logits.clear();
  for (int slot = 0; slot < FLYX_CHECKPOINTS; ++slot) {
    uint64_t bytes = 0;
    if (api->snapshot_bytes(s.seq(), slot, 0, &bytes) != 0) continue;
    std::vector<uint8_t> b(size_t(std::max<uint64_t>(bytes, 4096)));
    void* at = b.data();
    const flyx_host_pieces dst{&at, 1, 0, b.size()};
    const int pos = api->snapshot_save(s.seq(), slot, 0, &dst, bytes);
    b.resize(size_t(bytes));
    if (pos < 0) continue;
    // (the CUDA backend's head: `hidden` floats)
    std::vector<uint8_t> head = split_head(&b, size_t(s.engine()->model().desc().hidden) * sizeof(float));
    if (!out.snapshots.emplace(pos, std::move(b)).second) out.twice.push_back(pos);
    else if (!head.empty()) out.heads[pos] = std::move(head);
  }
  for (int pos : out.twice) {
    out.snapshots.erase(pos);
    out.heads.erase(pos);
  }
  return out;
}

// What differs between two sessions' bits after the same request ("" where nothing does): the tokens, the reuse, the
// logits, a checkpoint at a cut either lacks, or the snapshot of a checkpoint both hold (its head where both hold one).
std::string bits_differ(const SeqBits& a, const SeqBits& b, const std::vector<int>& cuts) {
  if (a.tokens != b.tokens || a.tokens.empty()) return "the tokens";
  if (a.reused != b.reused) return "the reuse (" + std::to_string(a.reused) + ", " + std::to_string(b.reused) + ")";
  if (a.logits.empty() || a.logits.size() != b.logits.size() ||
      std::memcmp(a.logits.data(), b.logits.data(), a.logits.size() * sizeof(float)))
    return "the logits";
  auto holds = [](const SeqBits& x, int pos) {
    return x.snapshots.count(pos) || std::find(x.twice.begin(), x.twice.end(), pos) != x.twice.end();
  };
  for (int cut : cuts)
    if (!holds(a, cut) || !holds(b, cut)) return "a checkpoint at the cut " + std::to_string(cut);
  int both = 0;
  for (const auto& [pos, bytes] : a.snapshots) {
    const auto it = b.snapshots.find(pos);
    if (it == b.snapshots.end()) continue;
    ++both;
    if (it->second != bytes) return "the snapshot at " + std::to_string(pos);
    const auto ha = a.heads.find(pos), hb = b.heads.find(pos);
    if (ha != a.heads.end() && hb != b.heads.end() && ha->second != hb->second)
      return "the head of the snapshot at " + std::to_string(pos);
  }
  return both ? "" : "no checkpoint in common";
}

// An engine of tiny models on the CUDA backend in passes of 256 rows at most, without drafters, every row of the head
// scored (head_cert=0), through a stub where one is given; null with *err where it does not load.
std::unique_ptr<Engine> cuda_engine(const char* model, const flyx_backend_api* through, const char* adapter,
                                    const std::string& opts, std::string* err) {
  if (through) flyx_test_delegate(through);
  EngineOptions eo;
  eo.backend = through ? "test-host-kv" : "cuda";
  eo.max_ctx = 2048;
  eo.speculative = false;
  eo.drafter = "none";
  eo.lookup = false;
  eo.kv_method = "exact";
  eo.prefill_chunk = 256;
  eo.lora_file = adapter;
  eo.backend_options = "head_cert=0" + opts;
  auto e = std::make_unique<Engine>();
  return e->load(model, eo, err) ? std::move(e) : nullptr;
}

// Prompts of 1..48 rows past 1..3 multiples of 96 (the backend's rows below) and of 256 (the caller's).
std::vector<std::vector<int32_t>> bit_prompts(Engine* e) {
  const std::vector<int32_t> base = e->tokenizer().encode("one two three four five six seven eight nine ten ");
  std::vector<std::vector<int32_t>> prompts;
  for (int mod : {96, 256})
    for (int k = 1; k <= 3; ++k)
      for (int r = 1; r <= 48; ++r) {
        std::vector<int32_t> p;
        for (int i = 0; i < k * mod + r; ++i) p.push_back(base[size_t(i) % base.size()]);
        prompts.push_back(p);
      }
  return prompts;
}

const flyx_backend_api* recorded_cuda() {
  static flyx_backend_api recorded;
  recorded = *g_cuda;
  recorded.prefill = record_cuda_prefill;
  return &recorded;
}

// The CUDA backend's passes of its own rows give every row the bits of passes of --prefill-chunk: option
// prefill_rows=96 within passes of 256, through a stub that records the passes, against passes of 256
// (tiny_gdn128.flyx: the chunked GDN recurrence, an alignment of 32 on the GPUs that take it; tiny.flyx: the float32
// one, of 1).  For each prompt a fresh prefill with a checkpoint at its middle, the conversation continued from the
// position its first token left (off the alignment) and the prompt edited past the checkpoint (restored there): the
// passes the planner gives, the tokens, reuse and logits, and every checkpoint's snapshot, byte for byte (its head,
// which only a checkpoint at a pass's end holds, where both hold one).
void test_cuda_bits(const char* model, const std::string& name) {
  std::string err;
  auto cut = cuda_engine(model, recorded_cuda(), "", ",prefill_rows=96", &err);
  auto whole = cut ? cuda_engine(model, nullptr, "", "", &err) : nullptr;
  check(cut && whole, name + " on the CUDA backend, with prefill_rows=96 and without, in passes of 256: " + err);
  if (!cut || !whole) return;
  const int align = cut->prefill_align();
  check(cut->prefill_rows() == 96 && whole->prefill_rows() == 256,
        name + ": the backend's rows (option prefill_rows) within the caller's, an alignment of " +
            std::to_string(align) + " (" + std::to_string(cut->prefill_rows()) + ")");
  const std::vector<int32_t> base = cut->tokenizer().encode("one two three four five six seven eight nine ten ");
  const std::vector<std::vector<int32_t>> prompts = bit_prompts(cut.get());
  const char* turns[3] = {"a fresh prefill", "continued from its first token", "edited past its checkpoint"};
  int runs[3] = {0, 0, 0}, bad[3] = {0, 0, 0}, unplanned = 0, restored = 0;
  for (const std::vector<int32_t>& first : prompts) {
    Session s_cut(cut.get()), s_whole(whole.get());
    if (!s_cut.init(&err) || !s_whole.init(&err)) return check(false, "sessions: " + err);
    const int middle = int(first.size()) / 2 / 32 * 32;
    std::vector<int32_t> prompt = first;
    for (int turn = 0; turn < 3; ++turn) {
      std::vector<int32_t> checkpoints;
      if (turn == 0) checkpoints = {middle};
      g_lengths.clear();
      const SeqBits a = request_bits(s_cut, prompt, checkpoints);
      const std::vector<int> lengths = g_lengths;
      const SeqBits b = request_bits(s_whole, prompt, checkpoints);
      PassCuts pc;
      pc.from = a.reused;
      pc.n = int(prompt.size());
      pc.align = align;
      pc.chunk = 256;
      pc.rows = 96;
      pc.snapshot = true;
      if (turn == 0 && middle > pc.from && middle < pc.n) pc.cuts = {middle};
      std::vector<int> want;
      for (const PrefillPass& p : prefill_passes(pc)) want.push_back(p.end - p.begin);
      if (lengths != want && ++unplanned <= 3)
        check(false, name + ", " + turns[turn] + " of " + std::to_string(prompt.size()) + " tokens from " +
                         std::to_string(pc.from) + ": the planner's passes" + describe(prefill_passes(pc)));
      const std::string differs = bits_differ(a, b, pc.cuts);
      ++runs[turn];
      if (!differs.empty() && ++bad[turn] <= 3)
        check(false, name + ", " + turns[turn] + " of " + std::to_string(prompt.size()) + " tokens from " +
                         std::to_string(pc.from) + ": " + differs + " differ");
      restored += turn == 2 && a.reused == middle && middle > 0;
      if (turn == 0) {  // the conversation so far and 1..48 rows past 64 past the next multiple of 32
        prompt = s_cut.tokens();
        const int more = 32 - int(prompt.size()) % 32 + 65 + int(first.size()) % 48;
        for (int i = 0; i < more; ++i) prompt.push_back(base[size_t(i) % base.size()]);
      } else if (turn == 1) {  // the first prompt, another token just past its checkpoint
        prompt = first;
        prompt[size_t(middle) + 1] = prompt[size_t(middle) + 1] == base[0] ? base[1] : base[0];
      }
    }
  }
  check(unplanned == 0, name + ": " + std::to_string(runs[0] + runs[1] + runs[2]) +
                            " requests with prefill_rows=96, the passes the planner gives");
  for (int turn = 0; turn < 3; ++turn)
    check(bad[turn] == 0, name + ": " + std::to_string(runs[turn]) + " prompts, " + turns[turn] +
                              ": passes of 96 within 256 the tokens, reuse, logits and snapshots of passes of 256, " +
                              "byte for byte");
  check(restored == runs[2], name + ": " + std::to_string(restored) + " of " + std::to_string(runs[2]) +
                                 " edited prompts restored at their checkpoint");
}

// Beside adapters (tiny.flyx's peft_qwen35) the CUDA backend names no rows of its own, option prefill_rows or not.
// Made to (a stub of 96 rows within 256), exactly the prompts whose passes of 256 have one of more than 128 rows give
// other bits: an adapter's first product is lora_down_rows' up to 128 rows a pass and gemm's past them.
void test_cuda_adapters(const char* model, const char* lora) {
  std::string err;
  static flyx_backend_api forced;
  forced = *recorded_cuda();
  forced.prefill_rows = forced_rows;
  auto adapted = cuda_engine(model, recorded_cuda(), lora, ",prefill_rows=96", &err);
  auto whole = adapted ? cuda_engine(model, nullptr, lora, "", &err) : nullptr;
  auto made = whole ? cuda_engine(model, &forced, lora, "", &err) : nullptr;
  check(adapted && whole && made, "tiny.flyx with its adapters (peft_qwen35) on the CUDA backend: " + err);
  if (!adapted || !whole || !made) return;
  check(adapted->prefill_rows() == 256 && made->prefill_rows() == 96,
        "beside adapters the backend names no rows of its own, prefill_rows=96 or not (" +
            std::to_string(adapted->prefill_rows()) + ")");
  const std::vector<std::vector<int32_t>> prompts = bit_prompts(whole.get());
  int expected = 0, other = 0, same = 0;
  for (const std::vector<int32_t>& first : prompts) {
    Session s_made(made.get()), s_whole(whole.get());
    if (!s_made.init(&err) || !s_whole.init(&err)) return check(false, "sessions: " + err);
    const int middle = int(first.size()) / 2 / 32 * 32;
    const SeqBits a = request_bits(s_made, first, {middle}), b = request_bits(s_whole, first, {middle});
    PassCuts pc;
    pc.n = int(first.size());
    pc.align = whole->prefill_align();
    pc.chunk = 256;
    pc.snapshot = true;
    pc.cuts = {middle};
    bool past_128 = false;
    for (const PrefillPass& p : caller_passes(pc)) past_128 = past_128 || p.end - p.begin > 128;
    const bool differs = !bits_differ(a, b, pc.cuts).empty();
    expected += differs == past_128;
    other += differs;
    same += !differs;
  }
  check(expected == int(prompts.size()) && other > 0 && same > 0,
        "beside adapters, passes of 96 made: " + std::to_string(other) + " prompts with other bits, " +
            std::to_string(same) + " the same, " + std::to_string(expected) + " of " +
            std::to_string(prompts.size()) + " as a pass of more than 128 rows in passes of 256 says");
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  test_planner();
  test_loans();
  std::unique_ptr<os::DynLib> cpu_lib, cuda_lib;
  flyx_device_info device{};
  std::string err;
  EngineOptions probe;
  if (argc >= 2) {
    probe.backend = "cpu_ref";
    if (!open_backend(probe, &cpu_lib, &g_cpu, &device, &err)) {
      std::fprintf(stderr, "%s\n", err.c_str());
      return 1;
    }
    test_engine(argv[1]);
    test_stopped(argv[1]);
  }
  if (argc == 6 && std::string(argv[2]) == "cuda") {
    probe.backend = "cuda";
    if (!open_backend(probe, &cuda_lib, &g_cuda, &device, &err)) {
      std::fprintf(stderr, "%s\n", err.c_str());
      return 1;
    }
    test_drafter_reads(argv[3]);
    const std::filesystem::path assets = std::filesystem::path(argv[4]).parent_path();
    test_reads_past_kept_state((assets / "tiny_gdn128_eagle4_window.flyx").string());
    test_cuda_bits(argv[4], "tiny_gdn128.flyx");
    test_cuda_bits(argv[1], "tiny.flyx");
    test_cuda_adapters(argv[1], argv[5]);
  }
  return flyx::test::finish("prefill_passes_test");
}
