// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Prefill pass list: definitions. See prefill_passes.h.
#include "core/plan/prefill_passes.h"

#include <algorithm>
#include <climits>
#include <limits>
#include <utility>

#include "core/plan/unified_planner.h"
#include "core/session/session.h"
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
  return in.align > 1 && (c == end / in.align * in.align || (in.prefill_snapshot && alone));
}

}  // namespace

bool PrefillPassInputs::add_cut(int64_t at) {
  if (cut_count >= kMaxCuts || at <= begin || at >= end) return false;
  if (cut_count > 0 && at <= cuts[size_t(cut_count - 1)]) return false;
  cuts[size_t(cut_count++)] = at;
  return true;
}

PrefillSplitStatus PrefillPassSplit::step(const PrefillPassCursor& at, PrefillPass* out,
                                          PrefillPassCursor* after) const {
  const PrefillPassInputs& in = in_;
  const int64_t cur = at.pos;
  int ci = at.cut;
  while (ci < in.cut_count && in.cuts[size_t(ci)] <= cur) ++ci;
  int64_t end = std::min(in.end, cur + width_);
  if (ci < in.cut_count && in.cuts[size_t(ci)] < end) {
    // A cut the pass would cross ends it there, unless the backend keeps the state at the cut.
    const int64_t c = in.cuts[size_t(ci)];
    if (!keepable(in, ci, end)) {
      end = c;
    } else {
      if (!in.limits) return PrefillSplitStatus::needs_limits;
      if (end - c > in.limits->max_snap_lag) end = c;
    }
  }
  if (in.fresh_last >= 0 && in.end - in.fresh_last > FLYX_MAX_ROWS && cur >= in.fresh_cut) {
    if (const int rows = Session::first_long_pass(in.end - cur, width_)) end = std::min(end, cur + rows);
  }
  if (end <= cur) return PrefillSplitStatus::invalid;
  int64_t crossed = -1;
  if (ci < in.cut_count && in.cuts[size_t(ci)] < end && keepable(in, ci, end)) {
    if (!in.limits) return PrefillSplitStatus::needs_limits;
    if (end - in.cuts[size_t(ci)] <= in.limits->max_snap_lag) crossed = in.cuts[size_t(ci)];
  }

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
  *after = {end, ci, at.index + 1};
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
  PrefillPassCursor at = {in.begin, 0, 0};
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
