// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/prefill_loan.h"

#include <algorithm>
#include <cstdio>
#include <numeric>
#include <unordered_map>

namespace flyx::plan {

namespace {

double link_rate_of(const LinkModel& link) { return link.bytes_per_ms > 0 ? link.bytes_per_ms : kDefaultLinkBytesPerMs; }

double lower_median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0.0 : v[(v.size() - 1) / 2];
}

// The passes of [req.from, req.to) in `chunk` rows at split `p`, each priced by `pass(rows, extra_ms)` (extra_ms: its
// K/V reads in host memory at the link's rate).  nullopt where a pass is not priced.
template <class Pass>
std::optional<double> prefill_time_ms(const LoanRequest& req, int chunk, const PlanPoint& p, double link_rate,
                                      Pass pass) {
  const int c = std::max(1, chunk);
  double ms = 0;
  for (int at = req.from; at < req.to;) {
    const int end = std::min(req.to, at + c);
    const double kv = prefill_link_bytes(req.shape, c, p, at, end) - round_cold_bytes(req.shape, end - at, p.experts);
    const std::optional<double> t = pass(end - at, std::max(0.0, kv) / link_rate);
    if (!t) return std::nullopt;
    ms += *t;
    at = end;
  }
  return ms;
}

}  // namespace

void PassTimes::add(const PassSample& s, bool at_load) {
  if (s.rows <= 0 || !(s.ms > 0)) return;
  if (at_load) {
    load[s.rows].push_back(s);
    return;
  }
  auto& q = recent[s.rows];
  q.push_back(s);
  while (q.size() > kRecentPasses) q.pop_front();
}

std::vector<int> PassTimes::widths() const {
  std::vector<int> w;
  for (const auto& [rows, v] : load)
    if (!v.empty()) w.push_back(rows);
  for (const auto& [rows, q] : recent)
    if (!q.empty()) w.push_back(rows);
  std::sort(w.begin(), w.end());
  w.erase(std::unique(w.begin(), w.end()), w.end());
  return w;
}

std::vector<PassSample> PassTimes::at(int rows) const {
  std::vector<PassSample> v;
  if (const auto it = load.find(rows); it != load.end()) v.insert(v.end(), it->second.begin(), it->second.end());
  if (const auto it = recent.find(rows); it != recent.end()) v.insert(v.end(), it->second.begin(), it->second.end());
  return v;
}

double PassPrice::lower_at(int width, int experts, double extra_ms) const {
  const double link = link_(width, experts) + extra_ms;
  std::vector<double> v;
  for (const PassSample& s : times_.at(width))
    v.push_back(std::max(link, s.ms - std::max(0.0, link_(width, s.experts) - link_(width, experts))));
  return v.empty() ? link : lower_median(std::move(v));
}

double PassPrice::upper_at(int width, int experts, double extra_ms) const {
  const double link = link_(width, experts) + extra_ms;
  std::vector<double> v;
  for (const PassSample& s : times_.at(width)) v.push_back(s.ms + std::max(0.0, link - link_(width, s.experts)));
  return v.empty() ? link : lower_median(std::move(v));
}

double PassPrice::lower(int rows, int experts, double extra_ms) const {
  const double link = link_(rows, experts) + extra_ms;
  const auto above = std::upper_bound(widths_.begin(), widths_.end(), rows);
  if (above == widths_.begin()) return link;
  return std::max(link, lower_at(*std::prev(above), experts, extra_ms));
}

std::optional<double> PassPrice::upper(int rows, int experts, double extra_ms) const {
  if (widths_.empty() || rows > widths_.back()) return std::nullopt;
  const double link = link_(rows, experts) + extra_ms;
  const auto hi = std::lower_bound(widths_.begin(), widths_.end(), rows);
  return std::max(link, upper_at(*hi, experts, extra_ms));
}

std::optional<LendFit> lend_to_fit(int base, uint64_t need,
                                   const std::function<std::optional<std::pair<uint64_t, uint64_t>>(int)>& weights_at) {
  if (base <= 0) return std::nullopt;
  const auto base_w = weights_at(base), zero_w = weights_at(0);
  if (!base_w || !zero_w || base_w->first <= zero_w->first || base_w->first - zero_w->first < need) return std::nullopt;
  // The largest count in [0, base - 1] that frees at least need.
  LendFit fit{0, base_w->first - zero_w->first, zero_w->second > base_w->second ? zero_w->second - base_w->second : 0};
  int lo = 0, hi = base - 1;
  while (lo <= hi) {
    const int mid = lo + (hi - lo) / 2;
    const auto mw = weights_at(mid);
    if (mw && base_w->first >= mw->first && base_w->first - mw->first >= need) {
      fit = {mid, base_w->first - mw->first, mw->second > base_w->second ? mw->second - base_w->second : 0};
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return fit;
}

std::optional<LendFit> lend_to_fit(int base, uint64_t need, const ResidencyBillAt& bill_at) {
  if (base <= 0) return std::nullopt;
  std::optional<LendFit> fit;
  int lo = 0, hi = base - 1;
  while (lo <= hi) {
    const int mid = lo + (hi - lo) / 2;
    const auto bill = bill_at(mid);
    if (!bill) return std::nullopt;
    const uint64_t freed = bill->to_host - std::min(bill->to_host, bill->to_device);
    if (freed >= need) {
      fit = LendFit{mid, freed, bill->to_host, bill->to_device};
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return fit;
}

int residency_seed_step(int base, int high, const ResidencyBillAt& bill_at) {
  if (base > 0) {
    const auto fit = lend_to_fit(base, 1, bill_at);
    return fit ? base - fit->experts : 0;
  }
  int step = 0, lo = 1, hi = high;
  while (lo <= hi) {
    const int mid = lo + (hi - lo) / 2;
    const auto bill = bill_at(mid);
    if (!bill) return 0;
    if (bill->to_device > bill->to_host) {
      step = mid;
      hi = mid - 1;
    } else {
      lo = mid + 1;
    }
  }
  return step;
}

CostLine fit_cost_line(const std::vector<std::pair<double, double>>& points) {
  CostLine line;
  if (points.empty()) return line;
  double n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (const auto& [x, y] : points) {
    n += 1;
    sx += x;
    sy += y;
    sxx += x * x;
    sxy += x * y;
  }
  const double mx = sx / n, my = sy / n, vxx = sxx - n * mx * mx, vxy = sxy - n * mx * my;
  if (points.size() > 1 && vxx > 0) {
    line.ms_per_byte = vxy / vxx;
    line.fixed_ms = my - line.ms_per_byte * mx;
  } else {
    line.fixed_ms = sxx > 0 ? 0 : my;
    line.ms_per_byte = sxx > 0 ? sxy / sxx : 0;
  }
  if (line.ms_per_byte < 0) {
    line.ms_per_byte = 0;
    line.fixed_ms = my;
  } else if (line.fixed_ms < 0) {
    line.fixed_ms = 0;
    line.ms_per_byte = sxx > 0 ? std::max(0.0, sxy / sxx) : 0;
  }
  line.fixed_ms = std::max(0.0, line.fixed_ms);
  return line;
}

double loan_lend_ms(uint64_t bytes, const LinkModel& link) {
  return bytes ? pages_ms(bytes, link, PageWay::shrink) * std::max(1.0, link.switch_scale) : 0.0;
}

double loan_return_ms(uint64_t bytes, const LinkModel& link) {
  return bytes ? pages_ms(bytes, link, PageWay::grow) * std::max(1.0, link.switch_scale) : 0.0;
}

std::vector<int> loan_widths(int rem, int base_chunk, int align, int max_rows) {
  std::vector<int> widths;
  if (rem <= 0 || base_chunk <= 0 || max_rows <= base_chunk) return widths;
  const int64_t step = std::lcm<int64_t>(base_chunk, std::max(1, align));
  const int64_t top = std::min<int64_t>(int64_t(max_rows) / step * step, (int64_t(rem) + step - 1) / step * step);
  for (int64_t w = step; w <= top; w += step)
    if (w > base_chunk) widths.push_back(int(w));
  return widths;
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
    out.why = "the backend's or the session's pass cap does not exceed the base pass width";
    return out;
  }
  if ((!req.weights_at && !req.residency_bill_at) || !req.workspace_at) {
    out.why = "missing memory estimators";
    return out;
  }

  if (!req.workspace.measured) {
    out.why = "the temporary workspace's lowering was never timed";
    return out;
  }
  if (!req.pass_times || req.pass_times->empty()) {
    out.why = "no prompt pass was timed";
    return out;
  }

  const double link_rate = link_rate_of(req.link);
  const PassPrice price(*req.pass_times, [&](int rows, int experts) {
    return (round_cold_bytes(req.shape, rows, experts) + std::max(0.0, req.streamed_bytes)) / link_rate;
  });
  const int base_experts = std::max(0, req.base_point.experts);
  out.base_ms = *prefill_time_ms(req, req.base_chunk, req.base_point, link_rate, [&](int rows, double extra) {
    return std::optional<double>(price.lower(rows, base_experts, extra));
  });

  const std::vector<int> widths = loan_widths(rem, req.base_chunk, req.align, std::min(req.max_rows, price.widest()));
  if (widths.empty()) {
    out.why = price.widest() <= req.base_chunk ? "no pass wider than the base was timed"
                                                : "no wider aligned pass width fits within the pass cap";
    return out;
  }

  std::unordered_map<int, std::optional<std::pair<uint64_t, uint64_t>>> weight_cache;
  auto weights_at = [&](int e) -> const std::optional<std::pair<uint64_t, uint64_t>>& {
    auto [it, inserted] = weight_cache.emplace(e, std::nullopt);
    if (inserted) it->second = req.weights_at(e);
    return it->second;
  };

  if (!req.residency_bill_at && !weights_at(base_experts)) {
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
    uint64_t to_device = 0;
    if (need_vram > 0) {
      if (base_experts == 0) {
        saw_vram_short = true;
        continue;
      }
      const auto fit = req.residency_bill_at ? lend_to_fit(base_experts, need_vram, req.residency_bill_at)
                                             : lend_to_fit(base_experts, need_vram, weights_at);
      if (!fit) {
        saw_vram_short = true;
        continue;
      }
      loan_experts = fit->experts;
      lend_bytes = fit->lend_bytes;
      host_bytes = fit->host_bytes;
      to_device = fit->to_device;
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
    const std::optional<double> wide = prefill_time_ms(req, w, loan_point, link_rate, [&](int rows, double extra) {
      return price.upper(rows, loan_experts, extra);
    });
    if (!wide) continue;
    c.prefill_ms = *wide;
    const uint64_t moved = req.residency_bill_at ? host_bytes : lend_bytes;
    c.lend_ms = loan_lend_ms(moved, req.link) + loan_return_ms(to_device, req.link);
    c.return_ms = loan_return_ms(moved, req.link) + loan_lend_ms(to_device, req.link);
    c.alloc_free_ms = req.workspace.ms(ws_bytes);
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
