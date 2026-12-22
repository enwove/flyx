// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Prefill pass list: definitions. See prefill_passes.h.
#include "core/plan/prefill_passes.h"

#include <algorithm>
#include <climits>
#include <limits>
#include <utility>

#include "core/plan/unified_planner.h"
#include "flyx/backend_abi.h"

namespace flyx::plan {
namespace {

bool refuse(std::string* err, const char* why) {
  if (err) *err = why;
  return false;
}

bool check_inputs(const PrefillPassInputs& in, std::string* err) {
  if (in.begin < 0 || in.end <= in.begin) return refuse(err, "prefill passes: no rows to split");
  if (in.end - in.begin > INT_MAX) return refuse(err, "prefill passes: more remaining rows than a pass can count");
  if (in.end > std::numeric_limits<int64_t>::max() - INT_MAX) return refuse(err, "prefill passes: positions overflow");
  if (in.align < 1 || in.explicit_chunk < 0 || in.base_chunk < 0)
    return refuse(err, "prefill passes: negative alignment or chunk");
  if (in.cut_count < 0 || in.cut_count > PrefillPassInputs::kMaxCuts)
    return refuse(err, "prefill passes: cut count out of range");
  for (int i = 0; i < in.cut_count; ++i) {
    if (in.cuts[size_t(i)] <= in.begin || in.cuts[size_t(i)] >= in.end)
      return refuse(err, "prefill passes: a cut outside the remaining rows");
    if (i > 0 && in.cuts[size_t(i)] <= in.cuts[size_t(i - 1)]) return refuse(err, "prefill passes: cuts not ascending");
  }
  return true;
}

// Whether the backend keeps the state at cut `ci` inside a pass ending at `end` (before max_snap_lag).
bool keepable(const PrefillPassInputs& in, int ci, int64_t end) {
  const int64_t c = in.cuts[size_t(ci)];
  const bool alone = ci + 1 >= in.cut_count || in.cuts[size_t(ci + 1)] >= end;
  return (c < end && c == end / in.align * in.align) || (in.prefill_snapshot && (alone || in.keeps_any));
}

}  // namespace

int first_long_pass(int64_t rows, int width) {
  // k passes of least to width rows each hold k * least to k * width rows.  The fewest that can hold `rows`,
  // k = ceil(rows / width), hold them where k * least <= rows (more passes need more rows); the first then takes all
  // but the least the other k - 1 need, up to a width.
  const int64_t least = FLYX_MAX_ROWS + 1, k = width > 0 ? (rows + width - 1) / width : 0;
  if (rows < least || width < least || k * least > rows) return 0;
  return static_cast<int>(std::min<int64_t>(width, rows - (k - 1) * least));
}

bool FreshPasses::add_restart(int64_t at) {
  if (restarts >= kMaxRestarts || at <= 0 || at >= n || (restarts > 0 && at <= restart[size_t(restarts - 1)]))
    return false;
  restart[size_t(restarts++)] = at;
  return true;
}

int64_t FreshPasses::stretch_start(int64_t pos) const {
  int64_t start = 0;
  for (int i = 0; i < restarts && restart[size_t(i)] <= pos; ++i) start = restart[size_t(i)];
  return start;
}

int64_t FreshPasses::stretch_end(int64_t pos) const {
  for (int i = 0; i < restarts; ++i)
    if (restart[size_t(i)] > pos) return restart[size_t(i)];
  return n;
}

int64_t FreshPasses::long_end(int64_t pos) const {
  const int64_t start = stretch_start(pos), end = stretch_end(pos);
  if (width <= FLYX_MAX_ROWS || first_long_pass(end - start, width) > 0) return end;
  // The width's grid: where its rows do not split into longer passes, its last pass has a round's rows or fewer.
  return start + (end - start - 1) / width * width;
}

int64_t FreshPasses::first_round(int64_t from) const {
  for (int64_t at = std::max<int64_t>(from, 0); at < n; at = stretch_end(at))
    if (const int64_t round = std::max(at, long_end(at)); round < stretch_end(at)) return round;
  return n;
}

int64_t FreshPasses::round_tail() const {
  const int64_t last = n > 0 ? long_end(n - 1) : n;
  return last < n ? last : -1;
}

bool FreshPasses::runs_from(int64_t pos) const {
  if (width <= FLYX_MAX_ROWS || pos <= 0 || pos >= n) return true;
  // From a stretch's start its passes are the fresh prefill's own; inside its last pass of a round's rows, one pass of
  // fewer rows.  Between, the rows up to that pass need passes longer than a round's rows of their own.
  const int64_t long_rows_end = long_end(pos);
  return pos == stretch_start(pos) || pos >= long_rows_end || first_long_pass(long_rows_end - pos, width) > 0;
}

bool PrefillPassInputs::add_cut(int64_t at) {
  if (cut_count >= kMaxCuts || at <= begin || at >= end) return false;
  if (cut_count > 0 && at <= cuts[size_t(cut_count - 1)]) return false;
  cuts[size_t(cut_count++)] = at;
  return true;
}

PrefillSplitStatus end_prefill_pass(const PrefillPassInputs& in, int64_t pos, int width, int64_t* end,
                                    PrefillCuts* crossed) {
  int64_t to = *end;
  // As far as a fresh prefill of the prompt runs in passes longer than a round's rows, so do these passes, every one.
  const int64_t long_end = in.fresh.long_end(pos);
  const bool long_passes = in.fresh.width > FLYX_MAX_ROWS && pos < long_end;
  if (long_passes)
    if (const int rows = first_long_pass(long_end - pos, width)) to = pos + rows;
  int first = 0;
  while (first < in.cut_count && in.cuts[size_t(first)] <= pos) ++first;
  // A cut the pass would cross ends it there, unless the backend keeps the state at the cut.
  for (int i = first; i < in.cut_count && in.cuts[size_t(i)] < to; ++i) {
    const int64_t c = in.cuts[size_t(i)];
    if (keepable(in, i, to)) {
      if (!in.limits) return PrefillSplitStatus::needs_limits;
      if (to - c <= in.limits->max_snap_lag) continue;
    }
    if (long_passes && (c - pos <= FLYX_MAX_ROWS || first_long_pass(long_end - c, width) == 0)) continue;
    to = c;
    break;
  }
  PrefillCuts kept;
  for (int i = first; i < in.cut_count && in.cuts[size_t(i)] < to; ++i) {
    if (!keepable(in, i, to)) continue;
    if (!in.limits) return PrefillSplitStatus::needs_limits;
    if (to - in.cuts[size_t(i)] <= in.limits->max_snap_lag) kept.at[size_t(kept.count++)] = in.cuts[size_t(i)];
  }
  *end = to;
  *crossed = kept;
  return PrefillSplitStatus::ok;
}

PrefillSplitStatus PrefillPassSplit::step(const PrefillPassCursor& at, PrefillPass* out,
                                          PrefillPassCursor* after) const {
  const PrefillPassInputs& in = in_;
  const int64_t cur = at.pos;
  int64_t end = std::min(in.end, cur + width_);
  PrefillCuts crossed;
  if (const PrefillSplitStatus st = end_prefill_pass(in, cur, width_, &end, &crossed); st != PrefillSplitStatus::ok)
    return st;
  if (end <= cur) return PrefillSplitStatus::invalid;

  PrefillPass p;
  p.index = at.index;
  p.pos = cur;
  p.rows = int(end - cur);
  p.order = planned_.order;
  p.sub_rows = planned_.sub_rows;
  const bool unaligned_lbl = in.align > 1 && (cur % in.align) != 0;
  if (p.order == interfaces::ManifestOrder::layer_by_layer &&
      (p.sub_rows <= 0 || p.sub_rows >= p.rows || unaligned_lbl)) {
    p.order = interfaces::ManifestOrder::pass_by_pass;  // one sub-batch a visit, or unaligned start
    p.sub_rows = 0;
  }
  p.crossed = crossed;
  p.last = end == in.end;
  p.narrowed = p.rows < planned_pass_;
  *out = p;
  *after = {end, at.index + 1};
  return PrefillSplitStatus::ok;
}

PrefillSplitStatus PrefillPassSplit::make(PrefillPassInputs in, const HandPlanShape& planned,
                                          const PrefillPassLimitsReader& read_limits, PrefillPassSplit* out,
                                          std::string* err) {
  if (!check_inputs(in, err)) return PrefillSplitStatus::invalid;
  bool read = false;
  auto need_limits = [&]() {
    if (in.limits) return true;
    if (!read_limits || read) return false;
    read = true;
    in.limits = read_limits();
    return true;
  };

  const int remaining = int(in.end - in.begin);
  const int planned_pass = (planned.pass_rows > 0 && planned.pass_rows < remaining) ? planned.pass_rows : remaining;
  const int base = in.base_chunk > 0 ? in.base_chunk : in.explicit_chunk;
  int width = std::max(1, planned_pass);
  if (in.explicit_chunk > 0) width = std::min(width, in.explicit_chunk);
  // seq_limits' max_rows bounds the rows one kernel/cache-ring launch touches (pass width for pass_by_pass,
  // sub_rows for layer_by_layer). A layer_by_layer pass whose sub-batches already fit max_rows keeps its full
  // pass width instead of being split back down to max_rows.
  if (base > 0 && width > base) {
    if (!need_limits()) {
      if (err) *err = "prefill passes: a pass wider than the base pass needs seq_limits";
      return PrefillSplitStatus::needs_limits;
    }
    const bool aligned_lbl_start = in.align <= 1 || (in.begin % in.align) == 0;
    const bool lbl_sub_fits = aligned_lbl_start && planned.order == interfaces::ManifestOrder::layer_by_layer &&
                              planned.sub_rows > 0 && planned.sub_rows < width &&
                              in.limits->max_rows > 0 && planned.sub_rows <= in.limits->max_rows;
    if (in.limits->max_rows > 0 && !lbl_sub_fits) {
      width = std::max(base, std::min(width, in.limits->max_rows));
    }
  }

  PrefillPassSplit s;
  s.planned_ = planned;
  s.planned_pass_ = planned_pass;
  s.width_ = width;
  // The whole cover, once: a step needing seq_limits reads them and is taken again (steps that did not need them are
  // the same with them).
  PrefillPassCursor at = {in.begin, 0};
  s.in_ = in;
  PrefillPass p;
  while (at.pos < in.end) {
    PrefillPassCursor after;
    PrefillSplitStatus st = s.step(at, &p, &after);
    if (st == PrefillSplitStatus::needs_limits) {
      if (!need_limits()) {
        if (err) *err = "prefill passes: a crossed cut needs seq_limits";
        return PrefillSplitStatus::needs_limits;
      }
      s.in_.limits = in.limits;
      st = s.step(at, &p, &after);
    }
    if (st != PrefillSplitStatus::ok || after.pos <= at.pos || after.pos > in.end) {
      if (err) *err = "prefill passes: the passes do not cover the remaining rows";
      return PrefillSplitStatus::invalid;
    }
    at = after;
  }
  if (!p.last || at.pos != in.end) {
    if (err) *err = "prefill passes: the passes do not end at the prompt's end";
    return PrefillSplitStatus::invalid;
  }
  s.passes_ = at.index;
  *out = std::move(s);
  return PrefillSplitStatus::ok;
}

bool PrefillPassSplit::next(PrefillPassCursor* cursor, PrefillPass* out) const {
  if (!cursor || cursor->pos >= in_.end || cursor->index >= passes_) return false;
  PrefillPassCursor after;
  // make() walked this cover with the same inputs: a step here never needs seq_limits it did not read.
  if (step(*cursor, out, &after) != PrefillSplitStatus::ok) return false;
  *cursor = after;
  return true;
}

PrefillPass PrefillPassSplit::first() const {
  PrefillPassCursor c = start();
  PrefillPass p;
  (void)next(&c, &p);
  return p;
}

HandPlanShape prefill_pass_shape(const PrefillPass& pass) {
  HandPlanShape s;
  s.rows = pass.rows;
  s.pass_rows = pass.rows;
  s.order = pass.order;
  s.sub_rows = pass.sub_rows;
  return s;
}

UnifiedPlan project_prefill_pass(const UnifiedPlan& solved, const PrefillPass& pass) {
  UnifiedPlan cp = solved;
  cp.cache_hit = false;
  cp.shape = prefill_pass_shape(pass);
  return cp;
}

}  // namespace flyx::plan
