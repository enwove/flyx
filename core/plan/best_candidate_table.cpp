// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L3 best-candidate lookup table (2D offload): definitions. See best_candidate_table.h.
#include "core/plan/best_candidate_table.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace flyx::plan {
namespace {

// One candidate's exact offline evaluations: each evaluated prompt length
// with ITS exact whole_ms, authorization, estimates, and quote. Nothing is
// ever interpolated between evaluations, extrapolated past them, or carried
// across prompt lengths.
struct ExactModel {
  std::string candidate_id;
  struct Point {
    int rows = 0;
    double whole = 0;
    bool authorized = false;
    bool has_estimates = true;
    uint64_t quote_epoch = 0;
    std::string quote_id;
    Placement prefill;
    Placement decode;
    int rows_per_pass = 0;
    // Proven-piece coverage (-1: an exact evaluated point, valid only at rows).
    int piece_lo = -1;
    int piece_hi = -1;
    double piece_base = 0;
    double piece_per_row = 0;
  };
  std::vector<Point> points;  // sorted by rows
};

// Exact winner data carried into a table entry.
struct WinData {
  double cost = 0;
  bool auth = false;
  bool est = true;
  uint64_t quote_epoch = 0;
  std::string quote_id;
  Placement prefill;
  Placement decode;
  int rows_per_pass = 0;
  double fixed_ms = 0;    // informational: reproduces the envelope on the interval
  double per_row_ms = 0;  // informational
  // What established this win (for interval compression, never carried over).
  int source = -1;  // point or piece index inside the candidate
};

// Exact cost of one candidate at integer r: valid only where an evaluation
// or a covering proven piece exists. Ties across a candidate's own pieces
// keep the earliest piece in input order.
bool model_cost_at(const ExactModel& m, int r, WinData* w) {
  bool found = false;
  WinData best;
  int best_source = -1;
  for (size_t i = 0; i < m.points.size(); ++i) {
    const auto& p = m.points[i];
    double cost = 0;
    bool ok = false;
    if (p.piece_lo < 0) {
      if (p.rows == r) {
        cost = p.whole;
        ok = true;
      }
    } else if (p.piece_lo <= r && r <= p.piece_hi) {
      cost = p.piece_base + p.piece_per_row * double(r);
      ok = true;
    }
    if (!ok || !std::isfinite(cost)) continue;
    if (!found || cost < best.cost) {
      found = true;
      best_source = int(i);
      best.cost = cost;
      best.auth = p.authorized;
      best.est = p.has_estimates;
      best.quote_epoch = p.quote_epoch;
      best.quote_id = p.quote_id;
      best.prefill = p.prefill;
      best.decode = p.decode;
      best.rows_per_pass = p.rows_per_pass;
      best.fixed_ms = p.piece_lo < 0 ? p.whole : p.piece_base;
      best.per_row_ms = p.piece_lo < 0 ? 0 : p.piece_per_row;
    }
  }
  if (!found) return false;
  *w = best;
  w->source = best_source;
  return true;
}

struct IntervalWin {
  int lo = 0, hi = 0;
  int cand = -1;
  int source = -1;
  bool auth = false;
  bool est = true;
  WinData data;
};

// Exact lower envelope over [lo, hi]: every integer r evaluates every
// candidate valid there, so every strict interior winner survives. Exact
// ties keep the earliest candidate in input order (deterministic).
std::vector<IntervalWin> lower_envelope(const std::vector<ExactModel>& models, int lo, int hi) {
  struct Winner {
    int cand = -1;
    WinData data;
  };
  std::vector<Winner> winners;
  winners.reserve(size_t(hi - lo + 1));
  for (int r = lo; r <= hi; ++r) {
    Winner w;
    for (size_t i = 0; i < models.size(); ++i) {
      WinData d;
      if (!model_cost_at(models[i], r, &d)) continue;
      if (w.cand < 0 || d.cost < w.data.cost ||
          (d.cost == w.data.cost && models[i].candidate_id < models[size_t(w.cand)].candidate_id)) {
        w.cand = int(i);
        w.data = d;
      }
    }
    if (w.cand < 0) {
      winners.push_back({-1, {}});
      continue;  // uncovered: pick refuses here, never extrapolates
    }
    winners.push_back(w);
  }
  // Compress into maximal exact winner intervals (same winner, same source,
  // same authorization and estimates).
  std::vector<IntervalWin> intervals;
  for (int r = lo; r <= hi; ++r) {
    const Winner& w = winners[size_t(r - lo)];
    if (w.cand < 0) continue;
    if (!intervals.empty() && intervals.back().cand == w.cand && intervals.back().source == w.data.source &&
        intervals.back().auth == w.data.auth && intervals.back().est == w.data.est) {
      intervals.back().hi = r;
    } else {
      IntervalWin iv;
      iv.lo = r;
      iv.hi = r;
      iv.cand = w.cand;
      iv.source = w.data.source;
      iv.auth = w.data.auth;
      iv.est = w.data.est;
      iv.data = w.data;
      intervals.push_back(iv);
    }
  }
  return intervals;
}

struct RawBucket {
  int lo = 0, hi = 0;
};

void subdivide_buckets(std::vector<RawBucket>* raw, const std::vector<IntervalWin>& intervals) {
  auto pieces_in = [&](int lo, int hi) {
    int n = 0;
    for (const auto& iv : intervals) {
      if (iv.hi >= lo && iv.lo <= hi) n++;
    }
    return n;
  };
  // Subdivide UNTIL every bucket holds at most 4 exact pieces.
  for (size_t i = 0; i < raw->size(); ++i) {
    while (pieces_in((*raw)[i].lo, (*raw)[i].hi) > 4 && (*raw)[i].lo < (*raw)[i].hi) {
      const int mid = (*raw)[i].lo + ((*raw)[i].hi - (*raw)[i].lo) / 2;
      raw->push_back({mid + 1, (*raw)[i].hi});
      (*raw)[i].hi = mid;
    }
  }
  std::sort(raw->begin(), raw->end(), [](const RawBucket& a, const RawBucket& b) { return a.lo < b.lo; });
}

BestCandidateTable assemble_table(const std::vector<ExactModel>& models, const std::vector<IntervalWin>& intervals,
                                  const RankInputs& in, int bucket_rows, int min_prompt_rows, int max_prompt_rows,
                                  uint64_t epoch) {
  BestCandidateTable t;
  t.speed_table_version = in.speed.version;
  t.has_current_placement = in.has_current_placement;
  t.current_placement = in.current_placement;
  t.request_work = in.request_work;
  t.speed_limits = in.speed_limits;
  t.cpu_threads = in.cpu_threads;
  t.min_prompt_rows = min_prompt_rows;
  t.max_prompt_rows = max_prompt_rows;
  t.bucket_rows = std::max(1, bucket_rows);
  t.quote_epoch = epoch;
  if (intervals.empty()) {
    t.valid = false;
    return t;
  }
  std::vector<RawBucket> raw;
  for (int lo = min_prompt_rows; lo <= max_prompt_rows; lo += t.bucket_rows) {
    raw.push_back({lo, std::min(lo + t.bucket_rows - 1, max_prompt_rows)});
  }
  subdivide_buckets(&raw, intervals);
  for (const auto& rb : raw) {
    BestCandidateTable::Bucket bucket;
    bucket.prompt_lo = rb.lo;
    bucket.prompt_hi = rb.hi;
    for (const auto& iv : intervals) {
      if (iv.hi < rb.lo || iv.lo > rb.hi) continue;
      const ExactModel& m = models[size_t(iv.cand)];
      BestCandidateTable::Entry e;
      e.candidate_id = m.candidate_id;
      e.quote_epoch = iv.data.quote_epoch;
      e.quote_id = iv.data.quote_id;
      e.prefill = iv.data.prefill;
      e.decode = iv.data.decode;
      e.rows_per_pass = iv.data.rows_per_pass;
      e.fixed_ms = iv.data.fixed_ms;
      e.per_row_ms = iv.data.per_row_ms;
      e.prompt_lo = std::max(iv.lo, rb.lo);
      e.prompt_hi = std::min(iv.hi, rb.hi);
      e.has_estimates = iv.est;
      e.authorized_for_execution = iv.auth;
      bucket.entries.push_back(std::move(e));
    }
    if (bucket.entries.size() > 4) {
      t.valid = false;  // subdivision failed to bound the bucket: never serve a partial envelope
      return t;
    }
    t.buckets.push_back(std::move(bucket));
  }
  t.valid = !t.buckets.empty();
  return t;
}

}  // namespace

BestCandidateTable build_best_candidate_table_runs(const std::vector<RankedRun>& runs, const RankInputs& in,
                                                  int bucket_rows) {
  BestCandidateTable t;
  if (runs.empty()) {
    t.valid = false;
    return t;
  }
  // The quote epoch binds every executed edge: one table per epoch. EVERY
  // entry entering the table must share the EXACT same quote_epoch > 0, and
  // every quote_id must be non-empty (distinct per-run quote_ids are kept
  // per evaluation): mixed epochs or epoch == 0 invalidate the table.
  // Each run is bound to its originating input key (cpu_threads, hardware,
  // speed version, gates, workload remainder, current placement) and quote
  // authority at ranking time: mismatched runs are refused rather than
  // relabeled with the builder's key.
  uint64_t epoch = 0;
  bool first = true;
  int min_prompt_rows = 0, max_prompt_rows = 0;
  bool have_rows = false;
  for (const auto& run : runs) {
    if (run.prompt_rows < 0) {
      t.valid = false;
      return t;
    }
    // Verify the run's originating key against the builder's inputs (except
    // prompt_rows, which is per-run). A mismatch invalidates the table.
    if (run.cpu_threads != in.cpu_threads || run.speed_table_version != in.speed.version ||
        !(run.speed_limits == in.speed_limits) || run.has_current_placement != in.has_current_placement ||
        (run.has_current_placement && !(run.current_placement == in.current_placement)) ||
        !(run.request_work.reused_prefix == in.request_work.reused_prefix &&
          run.request_work.remaining_decode_tokens == in.request_work.remaining_decode_tokens &&
          run.request_work.decode_rows == in.request_work.decode_rows &&
          run.request_work.tokens_per_round == in.request_work.tokens_per_round)) {
      t.valid = false;
      return t;
    }
    if (!have_rows) {
      min_prompt_rows = max_prompt_rows = run.prompt_rows;
      have_rows = true;
    } else {
      min_prompt_rows = std::min(min_prompt_rows, run.prompt_rows);
      max_prompt_rows = std::max(max_prompt_rows, run.prompt_rows);
    }
    for (const auto& c : run.ranked) {
      if (c.quote_epoch == 0 || c.quote_id.empty()) {
        t.valid = false;
        return t;
      }
      // Verify the ranked candidate's own originating key matches both the run
      // and the builder inputs (prevents relabeling via RankedRun).
      if (c.cpu_threads <= 0 || c.cpu_threads != run.cpu_threads || c.speed_table_version != run.speed_table_version ||
          !(c.speed_limits == run.speed_limits) || c.has_current_placement != run.has_current_placement ||
          (c.has_current_placement && !(c.current_placement == run.current_placement)) ||
          !(c.request_work.prompt_rows == run.prompt_rows &&
            c.request_work.reused_prefix == run.request_work.reused_prefix &&
            c.request_work.remaining_decode_tokens == run.request_work.remaining_decode_tokens &&
            c.request_work.decode_rows == run.request_work.decode_rows &&
            c.request_work.tokens_per_round == run.request_work.tokens_per_round)) {
        t.valid = false;
        return t;
      }
      if (first) {
        epoch = c.quote_epoch;
        first = false;
      } else if (c.quote_epoch != epoch) {
        t.valid = false;
        return t;
      }
    }
  }
  if (first) {
    t.valid = false;
    return t;
  }
  // Exact evaluations only: one point per (candidate, run) at the run's own
  // prompt_rows, with that run's own quote_id, authorization, and estimates.
  // Nothing interpolates between runs; unevaluated lengths stay uncovered
  // and pick refuses them.
  std::vector<ExactModel> models;
  auto model_for = [&](const std::string& id) -> ExactModel* {
    for (auto& m : models) {
      if (m.candidate_id == id) return &m;
    }
    return nullptr;
  };
  for (const auto& run : runs) {
    for (const auto& c : run.ranked) {
      if (!c.whole_ms || !c.prefill_ms) continue;
      if (!std::isfinite(*c.whole_ms)) continue;
      ExactModel* m = model_for(c.candidate_id);
      if (!m) {
        models.push_back({});
        m = &models.back();
        m->candidate_id = c.candidate_id;
      }
      ExactModel::Point p;
      p.rows = run.prompt_rows;
      p.whole = *c.whole_ms;
      p.authorized = c.authorized_for_execution;
      p.has_estimates = c.has_estimates;
      p.quote_epoch = c.quote_epoch;
      p.quote_id = c.quote_id;
      p.prefill = c.prefill;
      p.decode = c.decode;
      p.rows_per_pass = c.rows_per_pass;
      p.piece_lo = -1;
      // One point per run per candidate (cheapest whole_ms wins a rerun).
      bool dup = false;
      for (auto& q : m->points) {
        if (q.rows == p.rows) {
          dup = true;
          if (p.whole < q.whole) q = p;
          break;
        }
      }
      if (!dup) m->points.push_back(p);
    }
  }
  if (models.empty()) {
    t.valid = false;
    return t;
  }
  for (auto& m : models) {
    std::stable_sort(m.points.begin(), m.points.end(),
                     [](const ExactModel::Point& a, const ExactModel::Point& b) { return a.rows < b.rows; });
  }
  const std::vector<IntervalWin> intervals = lower_envelope(models, min_prompt_rows, max_prompt_rows);
  return assemble_table(models, intervals, in, bucket_rows, min_prompt_rows, max_prompt_rows, epoch);
}

BestCandidateTable build_best_candidate_table(const std::vector<OffloadCandidate>& ranked, const RankInputs& in,
                                              int bucket_rows) {
  // Read the originating key directly from the ranked results (never relabel
  // from `in`): build_best_candidate_table_runs then verifies both the
  // candidates' originating keys and `in` and refuses any mismatch.
  if (ranked.empty()) {
    BestCandidateTable t;
    t.valid = false;
    return t;
  }
  RankedRun run;
  run.prompt_rows = ranked.front().request_work.prompt_rows;
  run.ranked = ranked;
  run.cpu_threads = ranked.front().cpu_threads;
  run.speed_table_version = ranked.front().speed_table_version;
  run.speed_limits = ranked.front().speed_limits;
  run.request_work = ranked.front().request_work;
  run.current_placement = ranked.front().current_placement;
  run.has_current_placement = ranked.front().has_current_placement;
  return build_best_candidate_table_runs({run}, in, bucket_rows);
}

BestCandidateTable build_best_candidate_table_pieces(const std::vector<CandidateCostPiece>& pieces,
                                                     const RankInputs& in, int bucket_rows, int min_prompt_rows,
                                                     int max_prompt_rows) {
  BestCandidateTable t;
  if (pieces.empty() || max_prompt_rows < min_prompt_rows || min_prompt_rows < 0) {
    t.valid = false;
    return t;
  }
  // Uniform epoch across every piece; every quote_id non-empty. Each piece is
  // bound to its originating input key at ranking time: mismatched pieces are
  // refused rather than relabeled.
  uint64_t epoch = 0;
  bool first = true;
  for (const auto& pc : pieces) {
    if (pc.quote_epoch == 0 || pc.quote_id.empty() || pc.prompt_hi < pc.prompt_lo) {
      t.valid = false;
      return t;
    }
    if (pc.cpu_threads != in.cpu_threads || pc.speed_table_version != in.speed.version ||
        !(pc.speed_limits == in.speed_limits) || pc.has_current_placement != in.has_current_placement ||
        (pc.has_current_placement && !(pc.current_placement == in.current_placement)) ||
        !(pc.request_work.reused_prefix == in.request_work.reused_prefix &&
          pc.request_work.remaining_decode_tokens == in.request_work.remaining_decode_tokens &&
          pc.request_work.decode_rows == in.request_work.decode_rows &&
          pc.request_work.tokens_per_round == in.request_work.tokens_per_round)) {
      t.valid = false;
      return t;
    }
    if (first) {
      epoch = pc.quote_epoch;
      first = false;
    } else if (pc.quote_epoch != epoch) {
      t.valid = false;
      return t;
    }
  }
  // Each proven linear piece covers exactly its own [prompt_lo, prompt_hi]:
  // never extrapolated, never dropped, never bleeding authorization.
  std::vector<ExactModel> models;
  auto model_for = [&](const std::string& id) -> ExactModel* {
    for (auto& m : models) {
      if (m.candidate_id == id) return &m;
    }
    return nullptr;
  };
  for (const auto& pc : pieces) {
    ExactModel* m = model_for(pc.candidate_id);
    if (!m) {
      models.push_back({});
      m = &models.back();
      m->candidate_id = pc.candidate_id;
    }
    ExactModel::Point p;
    p.rows = pc.prompt_lo;
    p.whole = pc.base_ms + pc.per_row_ms * double(pc.prompt_lo);
    p.authorized = pc.authorized_for_execution;
    p.has_estimates = pc.has_estimates;
    p.quote_epoch = pc.quote_epoch;
    p.quote_id = pc.quote_id;
    p.prefill = pc.prefill;
    p.decode = pc.decode;
    p.rows_per_pass = pc.rows_per_pass;
    p.piece_lo = pc.prompt_lo;
    p.piece_hi = pc.prompt_hi;
    p.piece_base = pc.base_ms;
    p.piece_per_row = pc.per_row_ms;
    m->points.push_back(p);
  }
  for (auto& m : models) {
    std::stable_sort(m.points.begin(), m.points.end(),
                     [](const ExactModel::Point& a, const ExactModel::Point& b) { return a.rows < b.rows; });
  }
  const std::vector<IntervalWin> intervals = lower_envelope(models, min_prompt_rows, max_prompt_rows);
  return assemble_table(models, intervals, in, bucket_rows, min_prompt_rows, max_prompt_rows, epoch);
}
PickResult pick_candidate(const BestCandidateTable& table, const PickQuery& q) noexcept {
  PickResult out;
  out.steps_taken = 1;
  if (!table.valid) {
    out.reason = "empty table";
    return out;
  }
  // The full key: speed version, hardware (uniform rates), epoch,
  // cpu_threads, placement, workload remainder, ALL THREE gates, and the
  // exact prompt range. A lower floor, a different pool/hardware, or an
  // out-of-range prompt never reuses the table. Fixed steps, no allocation.
  if (q.speed_table_version != table.speed_table_version) {
    out.reason = "stale speed table version";
    return out;
  }
  out.steps_taken++;
  if (q.quote_epoch != table.quote_epoch) {
    out.reason = "stale quote epoch";
    return out;
  }
  out.steps_taken++;
  if (q.cpu_threads != table.cpu_threads) {
    out.reason = "cpu_threads changed";
    return out;
  }
  out.steps_taken++;
  if (q.has_current_placement != table.has_current_placement) {
    out.reason = "current placement changed";
    return out;
  }
  out.steps_taken++;
  if (q.has_current_placement && !(q.current_placement == table.current_placement)) {
    out.reason = "current placement changed";
    return out;
  }
  out.steps_taken++;
  if (!(q.request_work.reused_prefix == table.request_work.reused_prefix &&
        q.request_work.remaining_decode_tokens == table.request_work.remaining_decode_tokens &&
        q.request_work.decode_rows == table.request_work.decode_rows &&
        q.request_work.tokens_per_round == table.request_work.tokens_per_round)) {
    out.reason = "workload changed";
    return out;
  }
  out.steps_taken++;
  if (!(q.speed_limits == table.speed_limits)) {
    out.reason = "gates changed";
    return out;
  }
  out.steps_taken++;
  if (table.buckets.empty() || q.request_work.prompt_rows < table.min_prompt_rows ||
      q.request_work.prompt_rows > table.max_prompt_rows) {
    out.reason = "prompt_rows outside table range";
    return out;
  }
  // Binary search over the bucket partition: bounded, no full scan.
  size_t lo = 0, hi = table.buckets.size();
  int found = -1;
  while (lo < hi) {
    out.steps_taken++;
    if (out.steps_taken > kPickMaxSteps) {
      out.reason = "lookup step bound exceeded";
      return out;
    }
    const size_t mid = lo + (hi - lo) / 2;
    const auto& b = table.buckets[mid];
    if (q.request_work.prompt_rows < b.prompt_lo) {
      hi = mid;
    } else if (q.request_work.prompt_rows > b.prompt_hi) {
      lo = mid + 1;
    } else {
      found = int(mid);
      break;
    }
  }
  if (found < 0) {
    out.reason = "no bucket for this workload";
    return out;
  }
  const auto& bucket = table.buckets[size_t(found)];
  int best = -1;
  for (size_t i = 0; i < bucket.entries.size(); ++i) {
    const auto& e = bucket.entries[i];
    out.steps_taken++;
    if (out.steps_taken > kPickMaxSteps) {
      out.reason = "lookup step bound exceeded";
      out.bucket = -1;
      out.entry = -1;
      return out;
    }
    if (e.prompt_lo <= q.request_work.prompt_rows && q.request_work.prompt_rows <= e.prompt_hi) {
      best = int(i);
      break;
    }
  }
  if (best < 0) {
    out.reason = "no bucket for this workload";
    return out;
  }
  out.valid = true;
  out.reason = "";
  out.bucket = found;
  out.entry = best;
  out.quote_epoch = bucket.entries[size_t(best)].quote_epoch;
  out.quote_id = bucket.entries[size_t(best)].quote_id;
  return out;
}

const BestCandidateTable::Entry* picked_candidate(const BestCandidateTable& table, const PickResult& r) noexcept {
  if (!r.valid || r.bucket < 0 || r.entry < 0) return nullptr;
  if (size_t(r.bucket) >= table.buckets.size()) return nullptr;
  const auto& bucket = table.buckets[size_t(r.bucket)];
  if (size_t(r.entry) >= bucket.entries.size()) return nullptr;
  return &bucket.entries[size_t(r.entry)];
}
}  // namespace flyx::plan
