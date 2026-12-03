// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Where a prompt's prefill passes begin and end (numerics.md: K).  The caller's split: passes of `chunk` rows from
// the multiple of the backend's alignment at or before the first position (where the load widened its passes,
// `base`'s joined up to `chunk`: caller_pass_end), each ended at a checkpoint position (a cut) it does not cross; from
// a position at or past `long_from`, passes of more than FLYX_MAX_ROWS rows, the first as long as the rest allow
// (first_long_pass: a warm prompt's passes long where its fresh prefill's are).  The passes
// run: that split's passes of FLYX_MAX_ROWS rows or fewer (a round's kernels compute them) and its ends at cuts as
// they are; between them, runs of longer passes cut again by the backend's rows (flyx_backend_api::prefill_rows), each
// run's last pass of more than FLYX_MAX_ROWS rows.  Every row then has the bits the caller's split gives it, whatever
// rows the backend asks for, and every cut a checkpoint.
#pragma once

#include <cstdint>
#include <vector>

namespace flyx {

struct PrefillPass {
  int begin = 0, end = 0;
  int crossed = -1;  // a cut inside the pass whose state the backend keeps for checkpoint(), or -1
};

struct PassCuts {
  int from = 0, n = 0;        // the positions to prefill, [from, n)
  int align = 1;              // flyx_backend_api::prefill_align
  int chunk = 1;              // the caller's rows a pass: a multiple of align
  int base = 0;               // the load's own rows a pass whose whole passes join up to chunk (Engine::prefill_base);
                              // 0 or chunk: none joined
  int rows = 1;               // the backend's: chunk, or a multiple of align at least min_prefill_rows(align)
  bool snapshot = false;      // the backend keeps a state inside a pass where asked (prefill_snapshot)
  std::vector<int> cuts;      // ascending multiples of align inside (from, n), at most two
  int long_from = -1;         // the caller's passes from here on of more than FLYX_MAX_ROWS rows where they can be
                              // (first_long_pass): the fresh prefill's last cut where its last pass has that many
                              // (Generation; Session's round tails), -1: none
  int snap_lag = INT32_MAX;   // the most rows a pass runs past a cut it crosses (flyx_seq_limits::max_snap_lag: the
                              // session's window rings keep the state there no further back); a pass whose cut lies
                              // further back ends at it, and a run cut again by more rows than this ends with the pass
                              // that crosses it (cut_runs)
  std::vector<int> reads;     // ascending: where passes run before `from` were told a later step reads (prefill_reads);
                              // a run of longer passes ends at one as at a cut (cut_runs), so the passes a loan's yield
                              // leaves (Generation::prefill) take no checkpoint before the read the last was told of
};

// The rows of the first of passes, each of more than a round's rows and at most `chunk`, that prefill `rows` rows:
// as many as it can take while the rest still go in such passes, 0 where no such passes can (numerics.md: K).
int first_long_pass(int64_t rows, int chunk);

// Where the caller's pass from `pos` of a prompt of `n` rows ends, before the next cut (`next_cut`, n where none):
// `chunk` rows from the multiple of `align` at or before pos; where the load widened its passes from `base` rows
// (0: not), whole passes of `base` joined up to that, its passes of a round's rows or fewer kept (each tail a cut or
// the prompt's end leaves on base's grid: their bits a round's, numerics.md: K) and a cut inside the last joined one.
int caller_pass_end(int pos, int n, int align, int chunk, int base, int next_cut);

// The fewest rows a pass of the backend's may have: a run's last pass then has more than FLYX_MAX_ROWS rows, and the
// one before it too.
int min_prefill_rows(int align);
// The caller's split (rows unused).
std::vector<PrefillPass> caller_passes(const PassCuts& c);
// `passes`, a split of consecutive positions (the caller's, or the passes prefill_passes gives from one of their ends
// on), each run of its passes of more than FLYX_MAX_ROWS rows cut again by c.rows (c.align, c.cuts, c.reads,
// c.snap_lag; the rest unused): its passes of FLYX_MAX_ROWS rows or fewer, its ends at cuts and at reads and its
// crossed cuts kept, each no further back from its pass's end than c.snap_lag.  Every row keeps the bits `passes` give
// it, so the passes a prefill loan left when it ended between two of them run in the session's own rows
// (Generation::prefill).
std::vector<PrefillPass> cut_runs(const std::vector<PrefillPass>& passes, const PassCuts& c);
// The passes the engine runs: caller_passes, cut_runs.
std::vector<PrefillPass> prefill_passes(const PassCuts& c);

}  // namespace flyx
