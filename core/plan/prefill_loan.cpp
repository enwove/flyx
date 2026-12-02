// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/prefill_loan.h"

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <unordered_map>

namespace flyx::plan {

namespace {

double effective_link_rate(const LoanRates& rates) {
  return rates.link_bytes_per_ms > 0 ? rates.link_bytes_per_ms : kDefaultLinkBytesPerMs;
}

double prefill_time_ms(const LoanRequest& req, int chunk, const PlanPoint& p, double link_rate) {
  const int c = std::max(1, chunk);
  double ms = prefill_link_bytes(req.shape, c, p, req.from, req.to) / link_rate;
  if (req.streamed_bytes > 0) {
    const int passes = (req.to - req.from + c - 1) / c;
    ms += double(passes) * req.streamed_bytes / link_rate;
  }
  if (req.pass_compute && !req.pass_compute->empty()) {
    for (int at = req.from; at < req.to;) {
      const int end = std::min(req.to, at + c);
      ms += req.pass_compute->at(end - at);
      at = end;
    }
  }
  return ms;
}

int align_up_int(int v, int step) {
  if (step <= 1) return v;
  const int64_t r = (int64_t(v) + step - 1) / step * step;
  return r > INT32_MAX ? INT32_MAX : int(r);
}

std::vector<int> candidate_widths(int rem, int base_chunk, int align, int max_rows) {
  const int64_t l = std::lcm<int64_t>(base_chunk, std::max(1, align));
  if (l <= 0 || l > max_rows) return {};
  const int step = int(l);
  const int max_step = max_rows / step * step;
  if (max_step <= base_chunk) return {};
  const int top = std::min(max_step, align_up_int(rem, step));
  if (top <= base_chunk) return {};

  std::vector<int> widths;
  auto add = [&](int w) {
    if (w > base_chunk && w <= max_step) widths.push_back(w);
  };

  // Exact minimum-workspace widths for small pass counts k so the planner evaluates every pass-count plateau cleanly.
  for (int k = 1; k <= 16; ++k) {
    const int need = (rem + k - 1) / k;
    add(std::min(max_step, align_up_int(need, step)));
  }
  for (int k : {20, 24, 32, 48, 64, 96, 128}) {
    const int need = (rem + k - 1) / k;
    add(std::min(max_step, align_up_int(need, step)));
  }

  // Geometric multiples of step (2x, 3x, 4x, 6x, 8x, ...) for smooth OOM backoff on very long prompts.
  for (int64_t m = 2; m * step <= top; m *= 2) {
    add(int(m * step));
    if (m * 3 / 2 * step <= top) add(int(m * 3 / 2 * step));
  }
  add(top);

  std::sort(widths.begin(), widths.end());
  widths.erase(std::unique(widths.begin(), widths.end()), widths.end());
  return widths;
}

}  // namespace

double loan_lend_ms(uint64_t bytes, const LoanRates& rates) {
  if (bytes == 0) return 0.0;
  const double rate = rates.lend_bytes_per_ms > 0 ? rates.lend_bytes_per_ms : effective_link_rate(rates);
  return std::max(0.0, rates.lend_fixed_ms) + double(bytes) / rate;
}

double loan_return_ms(uint64_t bytes, const LoanRates& rates) {
  if (bytes == 0) return 0.0;
  const double rate = rates.return_bytes_per_ms > 0 ? rates.return_bytes_per_ms : effective_link_rate(rates);
  return std::max(0.0, rates.return_fixed_ms) + double(bytes) / rate;
}

double loan_alloc_free_ms(uint64_t ws_bytes, const LoanRates& rates) {
  if (ws_bytes == 0) return 0.0;
  const double alloc_ms = std::max(0.0, rates.alloc_fixed_ms) +
                          (rates.alloc_bytes_per_ms > 0 ? double(ws_bytes) / rates.alloc_bytes_per_ms : 0.0);
  return alloc_ms + std::max(0.0, rates.free_ms);
}

LoanChoice plan_prefill_loan(const LoanRequest& req) {
  LoanChoice out;
  const int rem = req.to - req.from;
  if (rem <= 0 || req.base_chunk <= 0) {
    out.why = "nothing to prefill";
    return out;
  }
  if (rem <= req.base_chunk) {
    out.why = "prompt fits in one base pass";
    return out;
  }
  if (req.max_rows <= req.base_chunk) {
    out.why = "backend max_prefill_rows does not exceed base pass width";
    return out;
  }
  if (!req.weights_at || !req.workspace_at) {
    out.why = "missing memory estimators";
    return out;
  }

  const double link_rate = effective_link_rate(req.rates);
  out.base_ms = prefill_time_ms(req, req.base_chunk, req.base_point, link_rate);
  if (out.base_ms <= 0.0) {
    out.why = "base prefill moves no bytes over the link";
    return out;
  }

  const std::vector<int> widths = candidate_widths(rem, req.base_chunk, req.align, req.max_rows);
  if (widths.empty()) {
    out.why = "no wider aligned pass width fits within backend max_prefill_rows";
    return out;
  }

  std::unordered_map<int, std::optional<std::pair<uint64_t, uint64_t>>> weight_cache;
  auto weights_at = [&](int e) -> const std::optional<std::pair<uint64_t, uint64_t>>& {
    auto [it, inserted] = weight_cache.emplace(e, std::nullopt);
    if (inserted) it->second = req.weights_at(e);
    return it->second;
  };

  const int base_experts = std::max(0, req.base_point.experts);
  const auto& base_w = weights_at(base_experts);
  if (!base_w) {
    out.why = "cannot estimate weights at base expert residency";
    return out;
  }

  std::vector<LoanCandidate> feasible;
  feasible.reserve(widths.size());
  bool saw_vram_short = false;
  bool saw_host_short = false;

  for (int w : widths) {
    const uint64_t ws_bytes = req.workspace_at(w);
    if (ws_bytes == 0) continue;
    const uint64_t need_vram = ws_bytes > req.free_vram ? ws_bytes - req.free_vram : 0;

    int loan_experts = base_experts;
    uint64_t lend_bytes = 0;
    uint64_t host_bytes = 0;
    if (need_vram > 0) {
      if (base_experts == 0) {
        saw_vram_short = true;
        continue;
      }
      const auto& zero_w = weights_at(0);
      if (!zero_w || base_w->first <= zero_w->first || base_w->first - zero_w->first < need_vram) {
        saw_vram_short = true;
        continue;
      }
      // Binary search for the largest expert count in [0, base_experts - 1] that frees at least need_vram.
      int lo = 0, hi = base_experts - 1, best_e = 0;
      uint64_t best_freed = base_w->first - zero_w->first;
      uint64_t best_host = zero_w->second > base_w->second ? zero_w->second - base_w->second : 0;
      while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        const auto& mw = weights_at(mid);
        if (mw && base_w->first >= mw->first && base_w->first - mw->first >= need_vram) {
          best_e = mid;
          best_freed = base_w->first - mw->first;
          best_host = mw->second > base_w->second ? mw->second - base_w->second : 0;
          lo = mid + 1;
        } else {
          hi = mid - 1;
        }
      }
      loan_experts = best_e;
      lend_bytes = best_freed;
      host_bytes = best_host;
      if (host_bytes > req.host_free) {
        saw_host_short = true;
        continue;
      }
    }

    PlanPoint loan_point = req.base_point;
    loan_point.experts = loan_experts;

    LoanCandidate c;
    c.rows = w;
    c.experts = loan_experts;
    c.lend_bytes = lend_bytes;
    c.host_bytes = host_bytes;
    c.ws_bytes = ws_bytes;
    c.prefill_ms = prefill_time_ms(req, w, loan_point, link_rate);
    c.lend_ms = loan_lend_ms(lend_bytes, req.rates);
    c.return_ms = loan_return_ms(lend_bytes, req.rates);
    c.alloc_free_ms = loan_alloc_free_ms(ws_bytes, req.rates);
    c.total_ms = c.prefill_ms + c.lend_ms + c.return_ms + c.alloc_free_ms;
    feasible.push_back(c);
  }

  if (feasible.empty()) {
    if (saw_host_short && !saw_vram_short)
      out.why = "no wider pass fits in host memory headroom";
    else if (saw_vram_short && saw_host_short)
      out.why = "no wider pass fits in device VRAM and host memory headroom";
    else
      out.why = "no wider pass fits in available device memory even with all experts lent";
    return out;
  }

  double best_ms = feasible[0].total_ms;
  for (const auto& c : feasible) best_ms = std::min(best_ms, c.total_ms);

  const double threshold = out.base_ms * (1.0 - kJointTie);
  if (best_ms >= threshold) {
    char buf[200];
    std::snprintf(buf, sizeof buf, "best loan %.1f ms does not beat base %.1f ms by %.1f%%", best_ms, out.base_ms,
                  kJointTie * 100.0);
    out.why = buf;
    return out;
  }

  // Within kJointTie of the cheapest candidate, prefer keeping the most resident experts (lending fewest pages),
  // then smallest temporary workspace, then narrowest width.
  const double tie_cap = best_ms * (1.0 + kJointTie);
  const LoanCandidate* winner = nullptr;
  for (const auto& c : feasible) {
    if (c.total_ms > tie_cap) continue;
    if (!winner || c.experts > winner->experts ||
        (c.experts == winner->experts && c.ws_bytes < winner->ws_bytes) ||
        (c.experts == winner->experts && c.ws_bytes == winner->ws_bytes && c.rows < winner->rows) ||
        (c.experts == winner->experts && c.ws_bytes == winner->ws_bytes && c.rows == winner->rows &&
         c.total_ms < winner->total_ms)) {
      winner = &c;
    }
  }

  out.go = true;
  out.rows = winner->rows;
  out.experts = winner->experts;
  out.lend_bytes = winner->lend_bytes;
  out.ws_bytes = winner->ws_bytes;
  out.loan_ms = winner->total_ms;
  out.gain_ms = out.base_ms - winner->total_ms;

  // Populate OOM backoff list: chosen winner first, then strictly smaller-workspace beneficial candidates sorted by
  // total_ms ascending (tie-breaking by most experts, smallest workspace).
  out.candidates.push_back(*winner);
  std::vector<LoanCandidate> backoff;
  for (const auto& c : feasible) {
    if (c.total_ms < threshold && c.ws_bytes < winner->ws_bytes) backoff.push_back(c);
  }
  std::sort(backoff.begin(), backoff.end(), [](const LoanCandidate& a, const LoanCandidate& b) {
    if (a.total_ms != b.total_ms) return a.total_ms < b.total_ms;
    if (a.experts != b.experts) return a.experts > b.experts;
    return a.ws_bytes < b.ws_bytes;
  });
  out.candidates.insert(out.candidates.end(), backoff.begin(), backoff.end());

  char buf[256];
  std::snprintf(buf, sizeof buf,
                "widen %d -> %d rows, lend %d -> %d experts (%.2f GB ws, %.2f GB lent): %.0f ms -> %.0f ms "
                "(prefill %.0f + lend %.0f + return %.0f + alloc/free %.0f, saves %.0f ms)",
                req.base_chunk, winner->rows, base_experts, winner->experts, double(winner->ws_bytes) / 1e9,
                double(winner->lend_bytes) / 1e9, out.base_ms, winner->total_ms, winner->prefill_ms, winner->lend_ms,
                winner->return_ms, winner->alloc_free_ms, out.gain_ms);
  out.why = buf;
  return out;
}

}  // namespace flyx::plan
