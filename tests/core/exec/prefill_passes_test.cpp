// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The prefill passes a prompt runs (core/exec/prefill_passes.h): cut by the backend's rows a pass within the caller's
// --prefill-chunk, every row gets the bits the caller's split gives it (numerics.md: K, modelled below) and every cut
// its checkpoint; on prompts of 1..16 rows past a multiple of the backend's rows and of the caller's (3968 and 4096),
// from the start, from checkpoints and from a decoded position, past long_from (warm passes longer than a round's
// rows), and in passes the load widened (base's joined).  Then the engine's passes through a stub backend (the
// reference backend with an alignment of 32 and rows of its own): the passes the planner gives, the tokens of passes of
// --prefill-chunk.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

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
// engine lets it (prefill_snapshot's, alone in the pass, or the last multiple of the alignment it crosses).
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
                       "kept (" + std::to_string(g_bad) + " not)");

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

// A prefill loan's passes (Engine::begin_prefill_loan: the caller's split at the loan's width, whole base passes
// joined, cut again by the backend's rows within it) and the passes it leaves when it yields between two of them
// (Generation::prefill): where the backend ran the loan's passes as they are, the session's own passes from the
// yield's position; where its rows cut them, what is left of them cut again by the session's rows (cut_runs).  Every
// row the bits the session's own passes give it from the start, every cut kept, none of the passes after the yield
// longer than the session's rows; and a crossed cut further back from its pass's end than the session's rings keep
// (snap_lag) ends the pass there.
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
  int cases = 0, bad = 0, yields = 0;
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
                  const std::vector<uint64_t> want_bits = row_bits(want, mine);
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
                    std::vector<PrefillPass> ran(loaned.begin(), loaned.begin() + std::ptrdiff_t(y));
                    const std::vector<PrefillPass> left(loaned.begin() + std::ptrdiff_t(y), loaned.end());
                    const std::vector<PrefillPass> rest = recut ? cut_runs(left, after) : prefill_passes(after);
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
                    if ((!fits || short_ran != short_want || row_bits(ran, mine) != want_bits || !kept) &&
                        bad++ < 5)
                      check(false, "a loan of " + std::to_string(wide) + " rows (" + std::to_string(wide_rows) +
                                       " a pass) yielding at " + std::to_string(after.from) + ": " + describe(mine) +
                                       "; loaned" + describe(loaned) + "; ran" + describe(ran));
                  }
                }
  check(bad == 0, std::to_string(cases) + " loans, " + std::to_string(yields) + " yields between their passes: every " +
                      "row the session's own passes' bits, every cut kept, the passes left within its rows");
}

// ---- the engine's passes through a stub backend ---------------------------------------------------------------

const flyx_backend_api* g_cpu = nullptr;
int g_rows = 0;                         // the stub's rows a pass (0: the caller's)
std::vector<int> g_lengths;             // the passes' rows, as the engine runs them
int32_t align_32(flyx_bmodel*) { return 32; }
int32_t stub_rows(flyx_bmodel*, int32_t most) { return g_rows ? std::min(g_rows, most) : most; }
int record_prefill(flyx_plan* p, flyx_seq* s, const int32_t* t, int32_t n, const flyx_gen_params* g) {
  g_lengths.push_back(n);
  return g_cpu->prefill(p, s, t, n, g);
}

std::unique_ptr<Engine> stub_engine(const char* model, int rows, std::string* err) {
  static flyx_backend_api stub;
  stub = *g_cpu;
  stub.prefill_align = align_32;
  stub.prefill_rows = stub_rows;
  stub.prefill = record_prefill;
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
          std::vector<int> lengths[2];
          Session* sessions[2] = {&s_ours, &s_caller};
          for (int e = 0; e < 2; ++e) {
            g_lengths.clear();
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
          }
          PassCuts pc;
          pc.from = reused[0];
          pc.n = int(prompt.size());
          pc.align = 32;
          pc.chunk = 128;
          pc.rows = 96;
          if (turn == 0 && middle > pc.from && middle < pc.n) pc.cuts = {middle};
          std::vector<int> want;
          for (const PrefillPass& p : prefill_passes(pc)) want.push_back(p.end - p.begin);
          ++runs;
          restored += turn == 2 && middle > 0 && reused[0] == middle;
          if (lengths[0] != want || tokens[0] != tokens[1] || reused[0] != reused[1]) {
            if (++mismatched <= 5)
              check(false, "a prompt of " + std::to_string(prompt.size()) + " tokens from " +
                               std::to_string(reused[0]) + ": the planner's passes and the caller's tokens");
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
  check(mismatched == 0, std::to_string(runs) + " prompts on the engine: the planner's passes, the tokens and the "
                                                "reuse of passes of --prefill-chunk");
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  test_planner();
  test_loans();
  if (argc == 2) {
    EngineOptions probe;
    probe.backend = "cpu_ref";
    std::unique_ptr<os::DynLib> lib;
    flyx_device_info device{};
    std::string err;
    if (!open_backend(probe, &lib, &g_cpu, &device, &err)) {
      std::fprintf(stderr, "%s\n", err.c_str());
      return 1;
    }
    test_engine(argv[1]);
  }
  return flyx::test::finish("prefill_passes_test");
}
