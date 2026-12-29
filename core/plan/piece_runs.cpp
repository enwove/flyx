// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/piece_runs.h"

#include <algorithm>
#include <utility>

namespace flyx::plan {
namespace {

using interfaces::ResourceObject;

// What consecutive uses of a piece read and write, taken as one stay on the device.
struct Touched {
  bool reads = false, writes = false;
  ByteSpan read, write;        // the hulls of what they read and write
  uint64_t first_write = 0;    // where the first use that writes begins to write
  // Some step uses the piece in several ranges (FP8 K/V: values and scales).  Then the ranges below say what is
  // touched, and what lies between them never moves; without, the hulls are all there is.
  bool planes = false;
  ByteSpans read_spans, written_spans;
  ByteSpans read_before_written;  // the bytes read before any of these uses wrote them
};

void widen(bool& any, ByteSpan& hull, uint64_t begin, uint64_t end) {
  hull = any ? ByteSpan{std::min(hull.first, begin), std::max(hull.second, end)} : ByteSpan{begin, end};
  any = true;
}

void touch_plane(Touched& t, const SubUseRange& r) {
  if (r.r_end > r.r_begin) {
    add_span(t.read_spans, r.r_begin, r.r_end);
    // The use reads first, but not what it writes itself.
    if (!r.has_write) {
      add_span_outside(t.read_before_written, r.r_begin, r.r_end, t.written_spans);
    } else {
      add_span_outside(t.read_before_written, r.r_begin, std::min(r.r_end, r.w_begin), t.written_spans);
      add_span_outside(t.read_before_written, std::max(r.r_begin, r.w_end), r.r_end, t.written_spans);
    }
  }
  if (r.has_write) add_span(t.written_spans, r.w_begin, r.w_end);
}

Touched touched_by(std::span<const PieceUse> uses) {
  Touched t;
  for (const PieceUse& u : uses) {
    t.planes = t.planes || !u.sub_ranges.empty();
    if (u.read_end > u.read_begin) widen(t.reads, t.read, u.read_begin, u.read_end);
    if (u.has_write) {
      if (!t.writes) t.first_write = u.write_begin;
      widen(t.writes, t.write, u.write_begin, u.write_end);
    }
  }
  if (!t.planes) {
    if (t.writes) t.written_spans = {t.write};
    return t;
  }
  for (const PieceUse& u : uses) {
    if (u.sub_ranges.empty()) touch_plane(t, {u.read_begin, u.read_end, u.has_write, u.write_begin, u.write_end});
    for (const SubUseRange& r : u.sub_ranges) touch_plane(t, r);
  }
  return t;
}

// What a run pulls: the bytes it reads that the host holds, and those it reads before it writes them.
// `keep_own_writes`: of the host's bytes only those the run does not write.
ByteSpans pulls_of(const Touched& t, const ByteSpans& host_valid, bool keep_own_writes) {
  ByteSpans pulls;
  if (!t.reads) return pulls;
  if (!t.planes) {
    for (const ByteSpan& v : host_valid) {
      add_span(pulls, std::max(v.first, t.read.first), std::min(v.second, t.read.second));
    }
    add_span(pulls, t.read.first, t.writes ? std::min(t.first_write, t.read.second) : t.read.second);
    return pulls;
  }
  static const ByteSpans kNone;
  for (const ByteSpan& v : host_valid) {
    for (const ByteSpan& rd : t.read_spans) {
      const uint64_t begin = std::max(v.first, rd.first), end = std::min(v.second, rd.second);
      if (begin < end) add_span_outside(pulls, begin, end, keep_own_writes ? t.written_spans : kNone);
    }
  }
  for (const ByteSpan& r : t.read_before_written) add_span(pulls, r.first, r.second);
  return pulls;
}

class RunPlanner {
 public:
  RunPlanner(const ResourceObject& object, std::span<const PieceUse> uses, int pull_ahead)
      : object_(object), uses_(uses), pull_ahead_(pull_ahead) {
    for (const auto& [begin, end] : object.prior_host_valid) {
      add_span(host_before_, begin, std::min(end, object.bytes));
    }
  }

  PieceRuns plan(bool hold) {
    for (size_t first = 0; first < uses_.size();) {
      size_t end = first + 1;
      while (end < uses_.size() && (hold || uses_[end].step == uses_[end - 1].step + 1)) ++end;
      take(first, end);
      first = end;
    }
    PieceRuns out;
    out.runs.reserve(runs_.size());
    for (size_t k = 0; k < runs_.size(); ++k) out.runs.push_back(finish(std::move(runs_[k]), k + 1 < runs_.size()));
    out.host_valid = std::move(host_after_);
    return out;
  }

 private:
  // A run as decided so far: the uses [first, end).
  struct Run {
    size_t first = 0, end = 0;
    Touched touched;
    ByteSpans pulls;
    ByteSpans added;  // the host's bytes after it that it did not hold before
  };

  int first_step(const Run& r) const { return uses_[r.first].step; }
  int last_step(const Run& r) const { return uses_[r.end - 1].step; }
  // Whether a run from `step` on must issue its pull while `before` is still on the device.  The earlier run's binding
  // is released, and its write-back enqueued, only at its last step's end: a pull issued by then would bind the piece
  // twice and could read host bytes not yet written back.
  bool crosses(int step, const Run& before) const { return step - pull_ahead_ <= last_step(before); }

  // Adds the next stretch of uses: a run of its own, or the last run's continuation where it pulls anything (one that
  // only writes, or reads what it made itself, never does) and the pull would cross.  Delaying just the pull is not an
  // option: the executor waits positionally at the fixed pull_ahead.
  void take(size_t first, size_t end) {
    Run next{first, end, touched_by(uses_.subspan(first, end - first)), {}, {}};
    if (runs_.empty()) {
      next.pulls = pulls_into(next, 0);
      runs_.push_back(std::move(next));
    } else {
      next.pulls = pulls_of(next.touched, host_after_, false);
      const bool crossable = crosses(first_step(next), runs_.back());
      if (crossable && !next.pulls.empty()) {
        extend_last(end);
      } else {
        if (!crossable) merge_floor_ = runs_.size();
        host_before_ = std::move(host_after_);
        runs_.push_back(std::move(next));
      }
    }
    Run& last = runs_.back();
    host_after_ = host_before_;
    for (const ByteSpan& p : last.pulls) add_span(host_after_, p.first, p.second);
    if (object_.persistent || end < uses_.size()) {
      for (const ByteSpan& w : last.touched.written_spans) add_span(host_after_, w.first, w.second);
    }
    last.added = spans_outside(host_after_, host_before_);
  }

  // The last run goes on to the uses before `end`.  That can make a run that pulled nothing pull (one writing only new
  // bytes, then a reader of older ones), across its own predecessor's end: then those merge too, and so on down until
  // the last run pulls nothing or may pull where it does.  Whether two runs' boundary is crossable never changes while
  // both exist (only the last run grows, at its end), so nothing merges past merge_floor_.  Nothing below a run changes
  // while it exists either: the host's bytes before a run are those before the run after it less what it added.
  void extend_last(size_t end) {
    for (;;) {
      Run& last = runs_.back();
      last.end = end;
      last.touched = touched_by(uses_.subspan(last.first, end - last.first));
      const size_t at = runs_.size() - 1;
      last.pulls = pulls_into(last, at);
      if (last.pulls.empty() || at == merge_floor_) return;
      runs_.pop_back();
      host_before_ = spans_outside(host_before_, runs_.back().added);
    }
  }

  // The pulls of run number `at`.  The first run's writes replace what they cover of the rows valid before the pass (a
  // ring's wrapped slots): it pulls only the rest, never a row the pass writes.
  ByteSpans pulls_into(const Run& run, size_t at) const {
    return pulls_of(run.touched, host_before_, at == 0 && !object_.prior_host_valid.empty());
  }

  PieceRun finish(Run run, bool read_later) const {
    PieceRun out;
    out.first = first_step(run);
    out.last = last_step(run);
    out.begin = run.touched.read.first;
    out.bytes = run.touched.read.second - run.touched.read.first;
    // The arena reserves one linear span, but only touched bytes are acquired.  An allocate piece declares a possible
    // write: bridging gaps between ring segments would make untouched bytes dirty, including the tail between newly
    // written scales and the previous ring slots.
    if (!run.touched.planes) {
      add_span_outside(out.allocates, out.begin, out.begin + out.bytes, run.pulls);
    } else {
      out.padding = out.bytes;
      for (const ByteSpan& r : run.touched.read_spans) {
        add_span_outside(out.allocates, r.first, r.second, run.pulls);
        out.padding -= r.second - r.first;
      }
    }
    out.pulls = std::move(run.pulls);
    out.writes_back = run.touched.writes && (object_.persistent || read_later);
    if (out.writes_back) out.write_backs = std::move(run.touched.written_spans);
    return out;
  }

  const ResourceObject& object_;
  const std::span<const PieceUse> uses_;
  const int pull_ahead_;
  std::vector<Run> runs_;
  size_t merge_floor_ = 0;  // the latest run whose pull does not cross the end of the one before it
  // The host's valid bytes before and after the last run.
  ByteSpans host_before_, host_after_;
};

}  // namespace

PieceRuns plan_piece_runs(const ResourceObject& object, std::span<const PieceUse> uses, bool hold, int pull_ahead) {
  return RunPlanner(object, uses, pull_ahead).plan(hold);
}

}  // namespace flyx::plan
