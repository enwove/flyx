// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pass splitting (2D offload): definitions. See split_passes.h.
#include "core/plan/split_passes.h"

#include <algorithm>
#include <cmath>

#include "core/session/session.h"
#include "flyx/backend_abi.h"

namespace flyx::plan {

PassList split_passes(int context_pos, int rows, int width, const PassRules& rules) {
  PassList out;
  if (rows <= 0 || width <= 0 || context_pos < 0) return out;
  int w = width;
  if (rules.max_rows > 0) w = std::min(w, rules.max_rows);
  if (w <= 0) return out;
  const int end_span = context_pos + rows;
  int pos = context_pos;
  while (pos < end_span) {
    const int left = end_span - pos;
    // Base pass: at most the plan width from here.
    int end = pos + std::min(w, left);
    // Class-K short-tail preservation on the base grid (mirrors
    // Engine::prefill_end: never strand a FLYX_MAX_ROWS-or-fewer tail where a
    // longer pass still fits the width).
    if (rules.base_chunk > 0) {
      const int base = rules.base_chunk;
      const int limit = end;
      end = pos + std::min(base, left);
      while (end - pos > FLYX_MAX_ROWS && end < limit) {
        const int next = end + std::min(base, end_span - end);
        if (next > limit || next - end <= FLYX_MAX_ROWS) break;
        end = next;
      }
    }
    // Long-pass region past the fresh prefill's last cut (mirrors
    // Generation::prefill: each pass longer than a round's rows too, the first
    // as long as the rest allow).
    if (rules.fresh_last >= 0 && end_span - rules.fresh_last > FLYX_MAX_ROWS && pos >= rules.fresh_cut) {
      if (const int first = Session::first_long_pass(int64_t(end_span) - pos, w)) end = pos + first;
    }
    if (end <= pos) return PassList{};  // degenerate rules: refuse, never loop
    out.passes.push_back(PassShape{pos, end - pos});
    pos = end;
  }
  return out;
}

PassList split_passes(const WorkKey& key, const OffloadPlan& plan, const PassRules& rules) {
  if (key.rows <= 0) return PassList{};
  int context = 0;
  if (key.kind == BatchKind::single) {
    // A = r*c + r(r+1)/2 exactly, so c recovers exactly (llround guards fp).
    context = int(std::llround(key.attention_work / double(key.rows) - double(key.rows + 1) / 2.0));
    if (context < 0) return PassList{};
  } else {
    // Rows-weighted mean context: boundaries depend only on R and width.
    context = int(std::llround(key.attention_work / double(key.rows) - double(key.rows + 1) / 2.0));
    if (context < 0) context = 0;
  }
  return split_passes(context, key.rows, plan.rows_per_pass, rules);
}

}  // namespace flyx::plan
