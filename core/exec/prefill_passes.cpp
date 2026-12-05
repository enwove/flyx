// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/prefill_passes.h"

#include <algorithm>

#include "flyx/backend_abi.h"

namespace flyx {

namespace {

bool round_rows(const PrefillPass& p) { return p.end - p.begin <= FLYX_MAX_ROWS; }

// [begin, end), a run of the caller's passes of more than FLYX_MAX_ROWS rows: passes of c.rows from the multiple of
// c.align at or before begin.  Where the last would have FLYX_MAX_ROWS rows or fewer, the one before ends the fewest
// whole multiples of the alignment earlier that give it more.  A pass that starts at a multiple of the alignment, or
// where the caller's starts, and has more than FLYX_MAX_ROWS rows gives its rows the bits of the caller's longer pass
// over them (numerics.md: K).
void cut_run(int begin, int end, int crossed, const PassCuts& c, std::vector<PrefillPass>* out) {
  const int back = (FLYX_MAX_ROWS + c.align - 1) / c.align * c.align;
  for (int pos = begin; pos < end;) {
    int to = pos / c.align * c.align + c.rows;
    if (to >= end) to = end;
    else if (end - to <= FLYX_MAX_ROWS) to -= back;
    out->push_back({pos, to, crossed > pos && crossed < to ? crossed : -1});
    pos = to;
  }
}

}  // namespace

int min_prefill_rows(int align) { return 2 * (FLYX_MAX_ROWS + align); }

int caller_pass_end(int pos, int n, int align, int chunk, int base, int next_cut) {
  const int start = pos / align * align;
  const int limit = start + std::min(chunk, n - start);
  if (base <= 0 || base >= chunk) return limit;
  int end = start + std::min(base, n - start);
  while (end - pos > FLYX_MAX_ROWS && end < limit && end < next_cut) {
    const int next = end + std::min(base, n - end);
    if (next > limit || std::min(next, next_cut) - end <= FLYX_MAX_ROWS) break;
    end = next;
  }
  return end;
}

int first_long_pass(int64_t rows, int chunk) {
  // k passes of least to chunk rows each hold k * least to k * chunk rows.  The fewest that can hold `rows`,
  // k = ceil(rows / chunk), hold them where k * least <= rows (more passes need more rows); the first then takes all
  // but the least the other k - 1 need, up to a chunk.
  const int64_t least = FLYX_MAX_ROWS + 1, k = chunk > 0 ? (rows + chunk - 1) / chunk : 0;
  if (rows < least || chunk < least || k * least > rows) return 0;
  return static_cast<int>(std::min<int64_t>(chunk, rows - (k - 1) * least));
}

std::vector<PrefillPass> caller_passes(const PassCuts& c) {
  std::vector<PrefillPass> out;
  size_t cut = 0;
  for (int pos = c.from; pos < c.n;) {
    while (cut < c.cuts.size() && c.cuts[cut] <= pos) ++cut;
    PrefillPass p{pos, caller_pass_end(pos, c.n, c.align, c.chunk, c.base, cut < c.cuts.size() ? c.cuts[cut] : c.n),
                  -1};
    // A cut the pass crosses needs no pass of its own where the backend keeps the state there: the last multiple of
    // the alignment the pass crosses, or any one where it takes prefill_snapshot, the cut alone in the pass, no
    // further back from the pass's end than snap_lag; else the pass ends at it (one kept state a pass).
    if (cut < c.cuts.size() && c.cuts[cut] < p.end) {
      const int at = c.cuts[cut];
      const bool alone = cut + 1 >= c.cuts.size() || c.cuts[cut + 1] >= p.end;
      if (c.align > 1 && (at == p.end / c.align * c.align || (c.snapshot && alone)) && p.end - at <= c.snap_lag)
        p.crossed = at;
      else
        p.end = at;
    }
    if (c.long_from >= 0 && pos >= c.long_from)
      if (const int rows = first_long_pass(c.n - pos, c.chunk)) p.end = pos + rows;
    out.push_back(p);
    pos = p.end;
  }
  return out;
}

std::vector<PrefillPass> cut_runs(const std::vector<PrefillPass>& passes, const PassCuts& c) {
  std::vector<PrefillPass> out;
  for (size_t i = 0; i < passes.size();) {
    if (round_rows(passes[i])) {
      out.push_back(passes[i++]);
      continue;
    }
    // The run: the passes of more rows up to one that ends at a cut or at a read, and before a second that crosses a
    // cut (a pass keeps one state inside it); up to the one that crosses a cut where a pass of c.rows could run further
    // past it than c.snap_lag (the session's rings keep its window no further back), so that the pass cut again over
    // it ends no later than the caller's.  Each of its cuts then lies at the end of a pass cut again, or alone inside
    // one no further back from its end than c.snap_lag, and the read it ends at at the end of its last pass.
    size_t j = i;
    int crossed = passes[i].crossed;
    auto ends_run = [&](int at) {
      return std::binary_search(c.cuts.begin(), c.cuts.end(), at) ||
             std::binary_search(c.reads.begin(), c.reads.end(), at);
    };
    while (j + 1 < passes.size() && !ends_run(passes[j].end) && !round_rows(passes[j + 1]) &&
           !(crossed >= 0 && (passes[j + 1].crossed >= 0 || c.rows > c.snap_lag)))
      if (passes[++j].crossed >= 0) crossed = passes[j].crossed;
    cut_run(passes[i].begin, passes[j].end, crossed, c, &out);
    i = j + 1;
  }
  return out;
}

std::vector<PrefillPass> prefill_passes(const PassCuts& c) {
  std::vector<PrefillPass> caller = caller_passes(c);
  return c.rows >= c.chunk ? caller : cut_runs(caller, c);
}

}  // namespace flyx
