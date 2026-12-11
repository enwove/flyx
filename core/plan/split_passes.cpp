// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pass splitting (2D offload): definitions. See split_passes.h.
#include "core/plan/split_passes.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "core/session/session.h"
#include "flyx/backend_abi.h"

namespace flyx::plan {

int effective_width(int width, const PassRules& rules) {
  int w = width;
  if (rules.max_rows > 0) w = std::min(w, rules.max_rows);
  return w;
}

PassRules explicit_workspace_rules(PassRules rules, int width) {
  rules.max_rows = width;
  rules.base_chunk = width;
  return rules;
}

int base_prefill_end(int pos, int total_end, int width, int next_cut, const PassRules& rules) {
  const int w = effective_width(width, rules);
  if (w <= 0 || pos < 0 || pos >= total_end) return pos;
  const int align = std::max(1, rules.align);
  const int start = (pos / align) * align;
  int limit = start + std::min(w, total_end - start);
  if (limit <= pos) limit = pos + std::min(w, total_end - pos);
  if (rules.base_chunk <= 0) return limit;
  // Cap base_chunk by effective width so Class-K preservation never exceeds max_rows.
  const int base = std::min(rules.base_chunk, w);
  int end = std::min(limit, start + std::min(base, total_end - start));
  if (end <= pos) end = std::min(limit, pos + std::min(base, total_end - pos));
  const int cut_bound = next_cut > pos ? std::min(next_cut, total_end) : total_end;
  // Class-K short-tail preservation on the base grid: never strand a
  // FLYX_MAX_ROWS-or-fewer tail where a longer pass still fits the width.
  while (end - pos > FLYX_MAX_ROWS && end < limit && end < cut_bound) {
    const int next = end + std::min(base, total_end - end);
    if (next <= end || next > limit || std::min(next, cut_bound) - end <= FLYX_MAX_ROWS) break;
    end = next;
  }
  return end;
}

PassStep next_prefill_pass(int pos, int total_end, int width, const PassRules& rules,
                           std::span<const int> cuts, bool has_prefill_snapshot) {
  PassStep step;
  const int align = std::max(1, rules.align);
  step.start = pos >= 0 ? (pos / align) * align : 0;
  step.end = pos;
  const int w = effective_width(width, rules);
  if (w <= 0 || pos < 0 || pos >= total_end) return step;

  size_t ci = 0;
  while (ci < cuts.size() && cuts[ci] <= pos) ++ci;
  const int next_cut = (ci < cuts.size()) ? cuts[ci] : total_end;
  int end = base_prefill_end(pos, total_end, width, next_cut, rules);

  int crossed = -1;
  bool uncrossed_cut = false;
  if (ci < cuts.size() && cuts[ci] < end) {
    const int c = cuts[ci];
    const bool alone = (ci + 1 >= cuts.size()) || (cuts[ci + 1] >= end);
    const bool kept = align > 1 && (c == (end / align) * align || (has_prefill_snapshot && alone));
    if (kept && rules.max_snap_lag > 0 && end - c <= rules.max_snap_lag) {
      crossed = c;
    } else {
      end = c;
      uncrossed_cut = true;
    }
  }

  // Long-pass region past the fresh prefill's last cut (Generation::prefill /
  // Session::first_long_pass): each pass longer than FLYX_MAX_ROWS too, capped
  // by effective width and any uncrossed cut.
  if (!uncrossed_cut && rules.fresh_last >= 0 && total_end - rules.fresh_last > FLYX_MAX_ROWS &&
      pos >= rules.fresh_cut) {
    if (const int first = Session::first_long_pass(int64_t(total_end) - pos, w)) {
      end = std::min(total_end, pos + std::min(first, w));
      if (crossed >= 0) {
        const bool still_alone = (ci + 1 >= cuts.size()) || (cuts[ci + 1] >= end);
        const bool still_kept =
            align > 1 && (crossed == (end / align) * align || (has_prefill_snapshot && still_alone));
        if (!(still_kept && rules.max_snap_lag > 0 && end - crossed <= rules.max_snap_lag)) {
          end = crossed;
          crossed = -1;
        }
      }
    }
  }

  if (rules.max_rows > 0 && end - pos > rules.max_rows) {
    end = pos + rules.max_rows;
    if (crossed >= end) crossed = -1;
  }
  step.end = end;
  step.crossed = crossed;
  return step;
}

SplitPassBranchPoints split_passes_branch_points(int rows_max, int64_t ctx_max, int width, const PassRules& rules) {
  SplitPassBranchPoints out;
  const int w = effective_width(width, rules);
  if (w <= 0 || rows_max < 1) return out;

  auto add_row = [&](int r) {
    if (r >= 1 && r <= rows_max) out.row_edges.push_back(r);
  };
  auto add_ctx = [&](int64_t c) {
    if (c >= 0 && c <= ctx_max) out.ctx_edges.push_back(c);
  };

  // Hard max_rows cap boundary.
  if (rules.max_rows > 0 && rules.max_rows <= rows_max) {
    add_row(rules.max_rows);
    add_row(rules.max_rows + 1);
  }

  // Pass-count boundaries at k*w + 1 (where a short tail pass starts for w > 1).
  // For w == 1 every pass has exact width 1 so appending passes never introduces
  // a new pass width or breaks pass-wise monotonicity.
  if (w > 1) {
    for (int64_t k = 1; k * int64_t(w) <= int64_t(rows_max) && k <= 2048; ++k) {
      const int kw = int(k * int64_t(w));
      add_row(kw + 1);
    }
  }

  // Class-K base_chunk short-tail preservation: when a tail grows past
  // FLYX_MAX_ROWS, two passes collapse into one (non-pass-wise-monotone:
  // e.g. [2048, 16] -> [2065] at r = 2065). Report every merge edge.
  if (rules.base_chunk > 0 && w > rules.base_chunk) {
    const int base = rules.base_chunk;
    for (int base_sum = base; base_sum < w && base_sum <= rows_max; base_sum += base) {
      for (int64_t k = 0; k <= 2048; ++k) {
        const int64_t r_tail = k * int64_t(w) + int64_t(base_sum) + 1;
        const int64_t r_merge = k * int64_t(w) + int64_t(base_sum) + FLYX_MAX_ROWS + 1;
        if (r_tail > int64_t(rows_max)) break;
        add_row(int(r_tail));
        if (r_merge <= int64_t(rows_max)) add_row(int(r_merge));
      }
    }
  }

  // Long-pass region (fresh_passes / first_long_pass):
  // - At k = 2, first_long_pass activates at max(w + 1, 2*(FLYX_MAX_ROWS + 1)).
  //   Example: width = 32, fresh_last = 0 -> 33 splits [32, 1], 34 splits [17, 17],
  //   so 34 is reported as an edge! After 34, balanced splits grow pass by pass
  //   ([17,17], [18,17], ..., [32,32]) until the next pass count k = 3 at 2*w + 1 = 65
  //   ([31, 17, 17]), where passes shrink again -> edge at 65, 97, ...
  if (rules.fresh_last >= 0) {
    add_ctx(int64_t(rules.fresh_cut));
    add_ctx(int64_t(rules.fresh_cut) + 1);
    add_ctx(int64_t(rules.fresh_last));
    add_ctx(int64_t(rules.fresh_last) + 1);
    add_ctx(int64_t(rules.fresh_last) + FLYX_MAX_ROWS + 1);
    // Shifted fresh_cut for later passes landing at/past fresh_cut.
    if (rules.fresh_cut > 0) {
      for (int64_t i = 1; i <= 64; ++i) {
        const int64_t sc = int64_t(rules.fresh_cut) - i * int64_t(w);
        if (sc < 0) break;
        add_ctx(sc);
        add_ctx(sc + 1);
      }
    }
    if (w >= FLYX_MAX_ROWS + 1) {
      for (int64_t k = 2; k <= 2048; ++k) {
        const int64_t enter_k = (k - 1) * int64_t(w) + 1;
        const int64_t min_long_k = k * int64_t(FLYX_MAX_ROWS + 1);
        const int64_t jump = std::max(enter_k, min_long_k);
        if (enter_k > int64_t(rows_max)) break;
        add_row(int(enter_k));
        if (jump <= int64_t(rows_max)) add_row(int(jump));
      }
    }
  }

  // Alignment boundaries on context_length.
  if (rules.align > 1 && ctx_max / rules.align <= 2048) {
    for (int64_t c = 0; c <= ctx_max; c += rules.align) add_ctx(c);
  }

  std::sort(out.row_edges.begin(), out.row_edges.end());
  out.row_edges.erase(std::unique(out.row_edges.begin(), out.row_edges.end()), out.row_edges.end());
  std::sort(out.ctx_edges.begin(), out.ctx_edges.end());
  out.ctx_edges.erase(std::unique(out.ctx_edges.begin(), out.ctx_edges.end()), out.ctx_edges.end());
  return out;
}

PassList split_passes(int context_pos, int rows, int width, const PassRules& rules) {
  PassList out;
  if (rows <= 0 || width <= 0 || context_pos < 0) return out;
  if (effective_width(width, rules) <= 0) return out;
  const int end_span = context_pos + rows;
  int pos = context_pos;
  while (pos < end_span) {
    const PassStep step = next_prefill_pass(pos, end_span, width, rules);
    if (step.end <= pos) return PassList{};  // degenerate rules: refuse, never loop
    out.passes.push_back(PassShape{pos, step.end - pos});
    pos = step.end;
  }
  return out;
}

void split_passes_into(const WorkKey& key, const OffloadPlan& plan, const PassRules& rules,
                       std::vector<PassShape>& out, SessionKvState session_kv) {
  out.clear();
  if (key.rows <= 0) return;
  if (key.kind == BatchKind::single) {
    const int64_t filled = session_kv.get(key.session).filled;
    if (filled < 0 || filled > std::numeric_limits<int>::max() - key.rows) return;
    const int width = plan.rows_per_pass;
    if (width <= 0 || effective_width(width, rules) <= 0) return;
    const int context_pos = int(filled);
    const int end_span = context_pos + key.rows;
    int pos = context_pos;
    while (pos < end_span) {
      const PassStep step = next_prefill_pass(pos, end_span, width, rules);
      if (step.end <= pos) {
        out.clear();
        return;  // degenerate rules: refuse, never loop
      }
      PassShape p;
      p.context_pos = pos;
      p.rows = step.end - pos;
      p.phase = WorkPhase::prefill;
      out.push_back(p);
      pos = step.end;
    }
    return;
  }
  // fused_decode: a fused decode launch runs ALL R rows in ONE launch.
  // Refuse any candidate whose effective width < R (never split across
  // multiple passes and never synthesize a rounded mean context).
  const int w = effective_width(plan.rows_per_pass, rules);
  if (w < key.rows || key.rows > FLYX_MAX_ROWS || key.requests.empty()) {
    return;
  }
  PassShape p;
  p.context_pos = 0;
  p.rows = key.rows;
  p.phase = WorkPhase::decode;
  p.requests = key.requests;
  p.session_kv = session_kv;
  out.push_back(p);
}

PassList split_passes(const WorkKey& key, const OffloadPlan& plan, const PassRules& rules,
                      SessionKvState session_kv) {
  PassList out;
  split_passes_into(key, plan, rules, out.passes, session_kv);
  return out;
}

void split_passes_compressed_into(const WorkKey& key, int plan_width, const SplitInput& input,
                                  CompressedSplit& out, SessionKvState session_kv) {
  out.clear();
  if (key.rows <= 0) return;
  const int w = effective_width(plan_width, input.rules);
  if (w <= 0) return;
  if (key.kind == BatchKind::fused_decode) {
    if (w < key.rows || key.rows > FLYX_MAX_ROWS || key.requests.empty()) return;
    SplitRun run;
    run.start_context = 0;
    run.width = key.rows;
    run.count = 1;
    run.group_id = 0;
    run.phase = WorkPhase::decode;
    run.is_full_width = (key.rows == w);
    run.requests = key.requests;
    run.session_kv = session_kv;
    out.runs.push_back(run);
    out.total_passes = 1;
    out.total_rows = key.rows;
    out.effective_w = w;
    out.valid = true;
    return;
  }
  const int64_t filled = session_kv.get(key.session).filled;
  if (filled < 0 || filled > std::numeric_limits<int>::max() - key.rows) {
    return;
  }
  if (input.decode_round) {
    if (w < key.rows) return;
    out.runs.push_back({int(filled), key.rows, 1, 0, WorkPhase::decode, key.rows == w, {}});
    out.total_passes = 1;
    out.total_rows = key.rows;
    out.effective_w = w;
    out.valid = true;
    return;
  }
  const int align = std::max(1, input.rules.align);
  const int context_pos = int(filled);
  const int end_span = context_pos + key.rows;
  const bool long_pass_active =
      (input.rules.fresh_last >= 0) && (end_span - input.rules.fresh_last > FLYX_MAX_ROWS);

  auto append_run = [&](int start_c, int width, int count, int group_id, bool full_w) {
    if (count <= 0 || width <= 0) return;
    if (full_w && !out.runs.empty()) {
      auto& prev = out.runs.back();
      if (prev.is_full_width && prev.width == width && prev.group_id == group_id &&
          prev.start_context + prev.count * prev.width == start_c) {
        prev.count += count;
        out.total_passes += count;
        out.total_rows += count * width;
        return;
      }
    }
    SplitRun r;
    r.start_context = start_c;
    r.width = width;
    r.count = count;
    r.group_id = group_id;
    r.phase = WorkPhase::prefill;
    r.is_full_width = full_w;
    out.runs.push_back(r);
    out.total_passes += count;
    out.total_rows += count * width;
  };

  size_t ci = 0;
  int pos = context_pos;
  int group_id = 0;
  while (pos < end_span) {
    while (ci < input.cuts.size() && input.cuts[ci] <= pos) ++ci;
    const int next_cut = (ci < input.cuts.size()) ? input.cuts[ci] : end_span;
    const PassStep step =
        next_prefill_pass(pos, end_span, plan_width, input.rules, input.cuts, input.has_prefill_snapshot);
    if (step.end <= pos) {
      out.clear();
      return;
    }
    const int step_w = step.end - pos;
    const bool stopped_at_cut = (ci < input.cuts.size() && step.end == input.cuts[ci] && step.crossed < 0);

    // O(1) fast-forward for contiguous full-width runs when mathematically guaranteed
    // identical to iterating next_prefill_pass step-by-step.
    if (step_w == w && step.crossed < 0 && !stopped_at_cut && (pos % align == 0) && (w % align == 0)) {
      int safe_end = std::min(end_span, next_cut);
      bool can_ff = true;
      if (long_pass_active) {
        if (pos < input.rules.fresh_cut) {
          safe_end = std::min(safe_end, input.rules.fresh_cut);
        } else {
          const int least = FLYX_MAX_ROWS + 1;
          if (w > least) {
            const int diff = w - least;
            const int k_safe = 1 + ((w - 1) + diff - 1) / diff;
            const int rem_floor = (k_safe - 1) * w + 1;
            const int max_last_start = end_span - rem_floor;
            if (max_last_start >= pos) {
              safe_end = std::min(safe_end, max_last_start + w);
            } else {
              can_ff = false;
            }
          } else if (w == least && ((end_span - pos) % w == 0)) {
            // Every remaining pass is exact width w == least.
          } else {
            can_ff = false;
          }
        }
      }
      // If base_chunk > 0 and next_cut < end_span, base_prefill_end stops merging
      // across cut_bound; guarantee every fast-forwarded pass satisfies p + w <= safe_end.
      if (can_ff && safe_end - pos >= w) {
        int n_full = (safe_end - pos) / w;
        // Never absorb the final pass if next_cut == safe_end and an uncrossed cut lands
        // right at the pass end (handle that final pass normally so group_id increments).
        if (n_full > 1 && ci < input.cuts.size() && pos + n_full * w == input.cuts[ci]) {
          --n_full;
        }
        if (n_full >= 1) {
          append_run(pos, w, n_full, group_id, /*full_w=*/true);
          pos += n_full * w;
          continue;
        }
      }
    }

    append_run(pos, step_w, 1, group_id, /*full_w=*/(step_w == w));
    pos = step.end;
    if (stopped_at_cut) {
      ++group_id;
    }
  }
  out.effective_w = w;
  out.valid = (out.total_rows == key.rows);
  if (input.isolate_last_pass && !out.runs.empty() && out.runs.back().count > 1) {
    auto tail = out.runs.back();
    tail.start_context += (--out.runs.back().count) * tail.width;
    tail.count = 1;
    out.runs.push_back(tail);
  }
}

void expand_compressed_split_into(const CompressedSplit& split, std::vector<PassShape>& out) {
  out.clear();
  if (!split.valid) return;
  for (const auto& run : split.runs) {
    for (int i = 0; i < run.count; ++i) {
      PassShape p;
      p.context_pos = run.requests.empty() ? (run.start_context + i * run.width) : 0;
      p.rows = run.width;
      p.phase = run.phase;
      p.group_id = run.group_id;
      p.requests = run.requests;
      p.session_kv = run.session_kv;
      out.push_back(p);
    }
  }
}

}  // namespace flyx::plan
