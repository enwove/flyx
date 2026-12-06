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

PassList split_passes(const WorkKey& key, const OffloadPlan& plan, const PassRules& rules) {
  if (key.rows <= 0) return PassList{};
  if (key.kind == BatchKind::single) {
    if (key.context_length < 0 || key.context_length > std::numeric_limits<int>::max()) return PassList{};
    return split_passes(int(key.context_length), key.rows, plan.rows_per_pass, rules);
  }
  // fused_decode: split R rows directly and carry exact attention_work A when
  // the launch runs in one pass (the normal FLYX_MAX_ROWS decode launch case),
  // or distribute A across split passes when max_rows/width forces >1 pass.
  const int approx_ctx =
      std::max(0, int(std::llround(key.attention_work / double(key.rows) - double(key.rows + 1) / 2.0)));
  PassList list = split_passes(approx_ctx, key.rows, plan.rows_per_pass, rules);
  if (list.passes.empty()) return list;
  for (auto& p : list.passes) p.phase = WorkPhase::decode;
  if (list.passes.size() == 1) {
    list.passes[0].attention_work = key.attention_work;
  } else {
    double rem_a = key.attention_work;
    for (size_t i = 0; i < list.passes.size(); ++i) {
      if (i + 1 == list.passes.size()) {
        list.passes[i].attention_work = std::max(0.0, rem_a);
      } else {
        const double share = key.attention_work * (double(list.passes[i].rows) / double(key.rows));
        list.passes[i].attention_work = share;
        rem_a -= share;
      }
    }
  }
  return list;
}

}  // namespace flyx::plan
