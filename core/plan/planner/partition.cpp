// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/planner/planner.h"

#include "core/session/session.h"
namespace flyx::plan {
using namespace interfaces;
using Status = SplitStatus;
bool PassInputs::add_cut(int64_t at) {
  if (cut_count < 0 || cut_count >= kMaxCuts || at <= begin || at >= end || (cut_count && cuts[cut_count - 1] >= at))
    return false;
  cuts[cut_count++] = at;
  return true;
}
Status PassSplit::make(PassInputs in, const Shape& shape, const PassLimitsReader& read, PassSplit* out,
                       std::string* err) {
  auto invalid = [&](Status s) {
    if (err) *err = s == Status::invalid ? "invalid pass range" : "pass requires backend limits";
    return s;
  };
  if (!out || in.begin < 0 || in.end <= in.begin || in.end - in.begin > INT_MAX || in.end > INT64_MAX - INT_MAX ||
      in.explicit_chunk < 0 || in.base_chunk < 0 || in.align < 1 || in.cut_count < 0 || in.cut_count > in.kMaxCuts)
    return invalid(Status::invalid);
  for (int i = 0; i < in.cut_count; ++i)
    if (in.cuts[i] <= (i ? in.cuts[i - 1] : in.begin) || in.cuts[i] >= in.end) return invalid(Status::invalid);
  PassSplit split;
  split.in_ = in;
  split.planned_ = shape;
  auto& limits = split.in_.limits;
  auto fetch = [&]() {
    if (!limits && read) limits = read();
    return limits.has_value();
  };
  int remaining = int(in.end - in.begin);
  split.planned_pass_ = shape.pass_rows > 0 ? std::min(shape.pass_rows, remaining) : remaining;
  auto& width = split.width_;
  width = split.planned_pass_;
  if (in.explicit_chunk > 0) width = std::min(width, in.explicit_chunk);
  int base = in.base_chunk > 0 ? in.base_chunk : in.explicit_chunk;
  if (base > 0 && base < width) {
    if (!fetch()) return invalid(Status::needs_limits);
    int cap = limits->max_rows;
    bool fits = in.begin % in.align == 0 && shape.order == ManifestOrder::layer_by_layer && shape.sub_rows > 0 &&
                shape.sub_rows <= cap;
    if (cap > 0 && !fits) width = std::clamp(cap, base, width);
  }
  auto c = split.start();
  while (c.pos < in.end) {
    RowPass item;
    auto status = split.step(c, &item, &c);
    if (status == Status::needs_limits && fetch()) continue;
    if (status != Status::ok) return invalid(status);
  }
  split.passes_ = c.index;
  *out = std::move(split);
  return Status::ok;
}
Status PassSplit::step(const PassCursor& at, RowPass* out, PassCursor* after) const {
  const auto& x = in_;
  if (!out || !after || at.pos < x.begin || at.pos >= x.end || at.cut < 0 || at.cut > x.cut_count ||
      at.index < 0 || at.index == INT_MAX || (at.cut && x.cuts[at.cut - 1] > at.pos))
    return Status::invalid;
  int i = at.cut;
  while (i < x.cut_count && x.cuts[i] <= at.pos) ++i;
  auto end = at.pos + std::min<int64_t>(width_, x.end - at.pos);
  int64_t cut = i < x.cut_count ? x.cuts[i] : x.end;
  auto captures = [&](int64_t stop) {
    return x.align > 1 &&
           (stop - stop % x.align == cut || (x.prefill_snapshot && (i + 1 >= x.cut_count || x.cuts[i + 1] >= stop)));
  };
  if (cut < end) {
    if (captures(end) && !x.limits) return Status::needs_limits;
    if (!captures(end) || end - cut > x.limits->max_snap_lag) end = cut;
  }
  if (x.fresh_last >= 0 && at.pos >= x.fresh_cut && x.end - x.fresh_last > FLYX_MAX_ROWS)
    if (int span = Session::first_long_pass(x.end - at.pos, width_)) end = std::min(end, at.pos + span);
  int rows = int(end - at.pos);
  int sub = planned_.sub_rows;
  bool layered = at.pos % x.align == 0 && planned_.order == ManifestOrder::layer_by_layer && sub > 0 && sub < rows;
  *out = {at.index,
          at.pos,
          rows,
          layered ? ManifestOrder::layer_by_layer : ManifestOrder::pass_by_pass,
          layered ? sub : 0,
          cut < end && captures(end) ? cut : -1,
          end == x.end,
          rows < planned_pass_};
  *after = {end, i, at.index + 1};
  return Status::ok;
}
bool PassSplit::next(PassCursor* c, RowPass* out) const { return c && step(*c, out, c) == Status::ok; }
RowPass PassSplit::first() const {
  auto c = start();
  RowPass p;
  next(&c, &p);
  return p;
}
Shape pass_shape(const RowPass& p) { return {p.rows, p.order, p.sub_rows, p.rows}; }
Plan project_pass(const Plan& p, const RowPass& step) {
  auto out = p;
  out.shape = pass_shape(step);
  out.cache_hit = false;
  return out;
}
bool PassSchedule::serves(int64_t pos, uint64_t live) const {
  return split && epoch == live && cursor.pos == pos && cursor.pos < split->inputs().end;
}
void PassSchedule::begin(PassSplit s) {
  cursor = s.start();
  split = std::move(s);
}
void PassSchedule::clear() { *this = {}; }
}  // namespace flyx::plan
