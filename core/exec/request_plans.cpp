// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The engine's per-request plans (core/plan/request_plan.h): at a request's boundary, the expert residency and the
// session placement its expected length runs fastest on, moved to where the move pays.
//
// A move, while the request is the only generation and before its request boundary opens (the backend changes
// residency at quiescence alone):
//   1. the session's state to host memory and its sequence released (Session::detach), its room the engine's again;
//   2. the residency (set_expert_residency), the weights' lease and the K/V's host budget following the pages;
//   3. the session placed in the room now left (plan::place_in_room, the session's context and AUTO switch kept) where
//      that prices as the plan did, and its state loaded there (Session::attach).  Else every step undone: the split
//      it left (the weights' bytes no more than before), the layout it left and its state there, the request served
//      on the plan it had.  A session is never left without a sequence while its old layout fits.
// Other sessions are never moved: growing experts takes free device memory alone, so a short request in another
// session never takes a long conversation's copies (a short device is a keep).  Every plan gives the same tokens:
// expert pages and K/V positions read the same bits wherever they are on the mapped path.
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "core/exec/apply_candidate.h"
#include "core/exec/backend_abilities_adapter.h"
#include "core/exec/budget.h"
#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/exec/plans.h"
#include "core/interfaces/atomic_file.h"
#include "core/interfaces/options.h"
#include "core/os/env.h"
#include "core/os/log.h"
#include "core/os/os.h"
#include "core/os/path.h"
#include "core/plan/memory_table.h"
#include "core/plan/offload_plan.h"
#include "core/plan/plan_trace.h"
#include "core/plan/split_passes.h"
#include "core/plan/residency_fitter.h"
#include "core/session/session.h"

namespace flyx {

namespace {

// Hand-picked (docs/design/weight-offload.md, "Per-request plans"): no measurement gives them.
constexpr size_t kRecentRequests = 8;   // the requests a boundary expects the next ones from
constexpr size_t kPlanChanges = 32;     // the changes kept for the telemetry
constexpr double kObserved = 0.3;       // a request's weight in the EWMAs of its figures
constexpr size_t kRefusedMoves = 8;     // the undone or refused moves remembered (plan_refused)
constexpr size_t kRecentMoves = 8;      // the moves' measurements a move's price follows (their lower median)

template <typename ReadRoom, typename ObserveSizing>
std::optional<plan::MemoryNeeded> quote_residency_change(plan::MemoryTable& table, const plan::QuoteRequest& request,
                                                       ReadRoom read_room, ObserveSizing observe_sizing,
                                                       std::string* why) {
  constexpr int kQuoteAttempts = 4;
  for (int attempt = 0; attempt < kQuoteAttempts; ++attempt) {
    const auto before = read_room();
    if (!before) {
      *why = "live resource snapshot unavailable before residency quote";
      return std::nullopt;
    }
    const auto inputs = before->sizing_inputs();
    plan::MemoryTable::ObservedSizing obs;
    obs.candidates.push_back(observe_sizing(inputs));
    table.set_observed_sizing(std::move(obs));
    const auto after = read_room();
    why->clear();
    // Host headroom can tick while sizing. The latest room can use the same observation if its inputs still match.
    // The apply barrier separately sizes and checks the issued bill against live resources before moving pages.
    const bool after_sized = after && before->resource_version == after->resource_version &&
                             inputs == after->sizing_inputs();
    auto quoted = table.memory_needed(request, after_sized ? after : before, why, after_sized ? nullptr : &after);
    if (quoted || why->find("epoch advanced, re-quote required") == std::string::npos) return quoted;
  }
  return std::nullopt;
}

// The load's pass probe's measurements (Engine::time_borrow_passes), kept between loads of a configuration in the strata
// profile cache's directory as the pass compute probe's are: a file a configuration, named by its key's hash, holding
// the key, then a line a timed pass ("pass rows experts ms") and one a temporary plan ("ws rows bytes alloc_ms
// free_ms"), the measured device weights at the splits it visited, the available headroom if the next width ran
// out of room, and an end marker.
// An invalid record is probed again. A valid prefix is extended when another device piece fits.
struct BorrowProbeRecord {
  struct Workspace {
    int rows = 0;
    uint64_t bytes = 0;
    double alloc_ms = 0, free_ms = 0;
  };
  std::vector<plan::PassSample> passes;
  std::vector<Workspace> workspaces;
  std::map<int, uint64_t> weights;
  std::optional<uint64_t> oom_headroom;
};
constexpr size_t kMaxBorrowProbeLines = 64;  // a ladder doubles from the load's pass: tens of widths at most
constexpr size_t kMaxBorrowProbeFileBytes = 64u << 10;
constexpr int kMaxBorrowProbeRows = 1 << 20;
constexpr double kMaxBorrowProbeMs = 600000.0;

std::string key_field(std::string s) {
  for (char& c : s)
    if (c == '\r' || c == '\n' || c == '|') c = ' ';
  return s;
}

std::string plan_cache_path(const std::string& dir, const char* kind, const std::string& key) {
  uint64_t h = 1469598103934665603ull;  // FNV-1a
  for (const char c : key) h = (h ^ uint8_t(c)) * 1099511628211ull;
  char name[48];
  std::snprintf(name, sizeof(name), "/%s-%016llx.txt", kind, static_cast<unsigned long long>(h));
  return dir + name;
}

bool borrow_probe_ms(double ms) { return std::isfinite(ms) && ms >= 0 && ms <= kMaxBorrowProbeMs; }

bool borrow_probe_workspace(uint64_t bytes, uint64_t device_bytes) {
  return bytes <= (device_bytes ? device_bytes : uint64_t(INT64_MAX));
}

std::optional<BorrowProbeRecord> read_borrow_probe(const std::string& dir, const std::string& key, int base, int widest,
                                              int load_experts, uint64_t max_workspace, uint64_t device_bytes) {
  if (dir.empty() || key.empty()) return std::nullopt;
  const auto text = interfaces::read_small_file(os::to_path(plan_cache_path(dir, "loan-passes", key)),
                                                kMaxBorrowProbeFileBytes);
  if (!text) return std::nullopt;
  std::istringstream in(*text);
  std::string line;
  if (!std::getline(in, line)) return std::nullopt;
  if (!line.empty() && line.back() == '\r') line.pop_back();
  if (line != key) return std::nullopt;
  BorrowProbeRecord out;
  size_t lines = 0;
  bool complete = false;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line == "end") {
      complete = true;
      break;
    }
    if (line.empty()) continue;
    if (++lines > kMaxBorrowProbeLines) return std::nullopt;
    std::istringstream ls(line);
    std::string kind, extra;
    if (!(ls >> kind)) return std::nullopt;
    if (kind == "pass") {
      plan::PassSample p;
      if (!(ls >> p.rows >> p.experts >> p.ms) || (ls >> extra)) return std::nullopt;
      const int rows = out.passes.empty() ? base : 2 * out.passes.back().rows;
      const int experts = out.passes.empty() ? load_experts : out.passes.back().experts;
      if (p.rows != rows || p.rows > widest || p.rows > kMaxBorrowProbeRows || p.experts < 0 ||
          p.experts > experts || (p.rows == base && p.experts != experts) || !borrow_probe_ms(p.ms) || !(p.ms > 0))
        return std::nullopt;
      out.passes.push_back(p);
    } else if (kind == "ws") {
      BorrowProbeRecord::Workspace w;
      if (!(ls >> w.rows >> w.bytes >> w.alloc_ms >> w.free_ms) || (ls >> extra)) return std::nullopt;
      const size_t pass = out.workspaces.size() + 1;
      if (pass >= out.passes.size() || w.rows != out.passes[pass].rows || w.bytes > max_workspace ||
          !borrow_probe_ms(w.alloc_ms) || !borrow_probe_ms(w.free_ms))
        return std::nullopt;
      out.workspaces.push_back(w);
    } else if (kind == "weights") {
      int experts = 0;
      uint64_t bytes = 0;
      if (!(ls >> experts >> bytes) || (ls >> extra) || experts < 0 || experts >= load_experts || bytes == 0 ||
          !borrow_probe_workspace(bytes, device_bytes) || !out.weights.emplace(experts, bytes).second)
        return std::nullopt;
    } else if (kind == "oom") {
      uint64_t bytes = 0;
      if (out.oom_headroom || !(ls >> bytes) || (ls >> extra) || !borrow_probe_workspace(bytes, device_bytes))
        return std::nullopt;
      out.oom_headroom = bytes;
    } else {
      return std::nullopt;
    }
  }
  if (!complete || out.passes.size() != out.workspaces.size() + 1 || in.peek() != std::char_traits<char>::eof())
    return std::nullopt;
  if (out.oom_headroom && (out.passes.size() < 2 || 2 * out.passes.back().rows > widest)) return std::nullopt;
  return out;
}

void write_borrow_probe(const std::string& dir, const std::string& key, const BorrowProbeRecord& r,
                      uint64_t device_bytes) {
  if (dir.empty() || key.empty() || r.passes.empty() ||
      r.passes.size() + r.workspaces.size() + r.weights.size() + r.oom_headroom.has_value() > kMaxBorrowProbeLines)
    return;
  std::string body = key + "\n";
  char buf[160];
  for (const auto& p : r.passes) {
    if (p.rows <= 0 || p.rows > kMaxBorrowProbeRows || p.experts < 0 || !borrow_probe_ms(p.ms)) return;
    std::snprintf(buf, sizeof(buf), "pass %d %d %.17g\n", p.rows, p.experts, p.ms);
    body += buf;
  }
  for (const auto& w : r.workspaces) {
    if (w.rows <= 0 || w.rows > kMaxBorrowProbeRows || !borrow_probe_workspace(w.bytes, device_bytes) ||
        !borrow_probe_ms(w.alloc_ms) || !borrow_probe_ms(w.free_ms)) return;
    std::snprintf(buf, sizeof(buf), "ws %d %llu %.17g %.17g\n", w.rows, static_cast<unsigned long long>(w.bytes),
                  w.alloc_ms, w.free_ms);
    body += buf;
  }
  for (const auto& [experts, bytes] : r.weights) {
    if (!borrow_probe_workspace(bytes, device_bytes)) return;
    body += "weights " + std::to_string(experts) + " " + std::to_string(bytes) + "\n";
  }
  if (r.oom_headroom) {
    if (!borrow_probe_workspace(*r.oom_headroom, device_bytes)) return;
    body += "oom " + std::to_string(*r.oom_headroom) + "\n";
  }
  body += "end\n";
  interfaces::write_file_atomic(os::to_path(plan_cache_path(dir, "loan-passes", key)), body);
}

struct ResidencyRates {
  plan::PageRate shrink, grow;
};

struct ResidencySizes {
  uint64_t away = 0, home = 0;
};

bool valid_page_rate(const plan::PageRate& r) {
  return std::isfinite(r.bytes_per_ms) && r.bytes_per_ms > 0 && borrow_probe_ms(r.fixed_ms);
}

std::optional<ResidencyRates> read_residency_rates(const std::string& path, const std::string& key) {
  const auto text = interfaces::read_small_file(os::to_path(path), kMaxBorrowProbeFileBytes);
  if (!text) return std::nullopt;
  std::istringstream in(*text);
  std::string header, end, extra;
  ResidencyRates r;
  if (!std::getline(in, header) || header != key ||
      !(in >> r.shrink.bytes_per_ms >> r.shrink.fixed_ms >> r.grow.bytes_per_ms >> r.grow.fixed_ms >> end) ||
      end != "end" || (in >> extra) || !valid_page_rate(r.shrink) || !valid_page_rate(r.grow))
    return std::nullopt;
  return r;
}

void write_residency_rates(const std::string& path, const std::string& key, const ResidencyRates& r) {
  if (!valid_page_rate(r.shrink) || !valid_page_rate(r.grow)) return;
  char line[256];
  std::snprintf(line, sizeof(line), "\n%.17g %.17g %.17g %.17g\nend\n",
                r.shrink.bytes_per_ms, r.shrink.fixed_ms, r.grow.bytes_per_ms, r.grow.fixed_ms);
  interfaces::write_file_atomic(os::to_path(path), key + line);
}

std::optional<ResidencySizes> read_residency_sizes(const std::string& path, const std::string& key, uint64_t home_bytes,
                                                   uint64_t device_bytes) {
  const auto text = interfaces::read_small_file(os::to_path(path), kMaxBorrowProbeFileBytes);
  if (!text) return std::nullopt;
  std::istringstream in(*text);
  std::string header, end, extra;
  ResidencySizes sizes;
  if (!std::getline(in, header) || header != key || !(in >> sizes.away >> sizes.home >> end) || end != "end" ||
      (in >> extra) || sizes.away == 0 || sizes.away > device_bytes || sizes.home == 0 || sizes.home != home_bytes)
    return std::nullopt;
  return sizes;
}

std::string plan_cache_machine(const flyx_device_info& device, const std::string& backend, const std::string& build,
                               uint32_t abi_version) {
  return "|backend " + key_field(backend) + "|device " + key_field(device.name) + " " +
         std::to_string(device.mem_total) + " sm " + std::to_string(device.sm_major) + "." +
         std::to_string(device.sm_minor) + " sms " + std::to_string(device.sm_count) + "|driver " +
         key_field(os::gpu_driver_version()) + "|abi " + std::to_string(abi_version) + "|build " +
         key_field(build);
}

// The lower median of `samples` (none: 0): one measurement far off, a move another program slowed, does not set it;
// as many as half of the recent ones do.
double lower_median(const std::deque<double>& samples) {
  if (samples.empty()) return 0;
  std::vector<double> v(samples.begin(), samples.end());
  const size_t at = (v.size() - 1) / 2;
  std::nth_element(v.begin(), v.begin() + std::ptrdiff_t(at), v.end());
  return v[at];
}

// The link a move is priced with: a width change's own time beside its pages' where it changes the passes' width
// (plan::switch_ms scales the fixed part by switch_scale, so the width's goes in unscaled), and no sequence relayout
// cost where the move stays in place.
plan::LinkModel priced_move(plan::LinkModel link, bool width, bool in_place = false) {
  if (width) {  // either way's: a width change is lowered however the pages go
    const double w = link.width_ms / std::max(1.0, link.switch_scale);
    link.shrink.fixed_ms += w;
    link.grow.fixed_ms += w;
  }
  if (in_place) link.relayout_ms = 0;
  return link;
}
constexpr int kLeastLearnRounds = 16;   // decode rounds a request needs to teach the cold cost
constexpr size_t kRoundSamples = 16;    // the requests' rounds the cold cost is fitted over

std::string layout_text(int experts, const plan::PlanPoint& p) {
  char s[200];
  std::snprintf(s, sizeof s, "%d experts a layer, %d-row prefill passes, %d exact positions on the GPU, %d copies in "
                "host memory", experts, p.rows, p.device_positions, p.hosted);
  return s;
}

// Track D deleted KeepLentPages (the scope-guard retention of return-page
// device memory) and PrefillBorrow::ws_lease: return-page memory stays reserved
// through the L2 return fence (MemoryTable::return_bytes) plus L4 return_later
// / settle_return, enforced as a quote-bound refusal. Admission never spends
// return space because the fence is part of every move peak, never narrowed
// away: spending it would strand the return with no provable peak.

// Independent plan_facts residency check: CUDA's OffloadRuntime::decode_counts
// leaves plan_facts.resident at 0 on the mapped (path == 1) and hybrid
// (path == 2) paths whenever mapped experts are active. Only treat
// pf.resident as an independent residency observation when plan_facts actually
// populates a resident count (pf.resident > 0, or the CPU cold path path == 3);
// on mapped/hybrid paths with pf.resident == 0, placement must be independently
// distinguished by memory().weights.
bool plan_facts_matches_experts(const flyx_plan_facts& pf, int want_experts, std::string* why,
                                bool* observed_resident = nullptr) {
  if (observed_resident) *observed_resident = false;
  if (pf.choice == 0 && pf.path == 0) return true;
  if (!std::isfinite(pf.resident) || pf.resident < 0.0) {
    if (why) *why = "plan_facts resident experts is invalid";
    return false;
  }
  const bool mapped_resident_unreported = (pf.path == 1 || pf.path == 2) && pf.resident == 0.0;
  if (!mapped_resident_unreported) {
    if (std::abs(pf.resident - double(want_experts)) > 1e-3) {
      if (why) {
        *why = "plan_facts resident experts " + std::to_string(pf.resident) + " != expected " +
               std::to_string(want_experts);
      }
      return false;
    }
    if (observed_resident) *observed_resident = true;
  }
  return true;
}

uint64_t weight_distance(uint64_t a, uint64_t b) {
  return std::max(a, b) - std::min(a, b);
}

bool split_weights_match(uint64_t observed, uint64_t expected, uint64_t granularity, uint64_t separation) {
  // Even a full allocation piece of rounding must stay closer to this split than to its neighbors.
  const uint64_t tolerance = separation > 1 ? std::min(granularity, (separation - 2) / 2) : 0;
  return weight_distance(observed, expected) <= tolerance;
}

template <class F>
struct ScopeExit {
  F run;
  ~ScopeExit() { run(); }
};

}  // namespace

std::optional<std::pair<uint64_t, uint64_t>> Engine::plan_weights_at(int experts) const {
  std::lock_guard<std::mutex> lock(plan_mu_);
  if (const auto it = plan_weights_.find(experts); it != plan_weights_.end()) return it->second;
  flyx_open_options o = dyn_.open;
  o.options = dyn_.open_text.c_str();
  o.gpu_experts_plus_one = flyx_encode_cap(experts);
  flyx_load_estimate e{};
  if (!api_->estimate_load ||
      api_->estimate_load(&model_->desc(), &o, dyn_.estimate_free, dyn_.estimate_total, &e) != 0)
    return std::nullopt;
  // The weights alone: set_expert_residency moves the weights' pages and memory() reports them so.  The runtime floor
  // the estimate adds for a fresh load (5% of the weights on CUDA) followed them here, and a move down was priced 5%
  // more room than it gave: a 32K prompt's move freed 1.191 GB of an estimated 1.251, and the session fit nowhere.
  const std::pair<uint64_t, uint64_t> w{e.weights_bytes, e.offload_pinned_bytes + e.offload_pageable_bytes};
  plan_weights_.emplace(experts, w);
  return w;
}

void Engine::note_weight_bytes(int experts, uint64_t bytes) {
  if (!bytes || !plan_weights_at(experts)) return;
  std::lock_guard<std::mutex> lock(plan_mu_);
  dyn_.measured_weights[experts] = bytes;
}

bool Engine::plan_verify_residency(int experts, const flyx_memory_info& observed, int anchor_experts,
                                   const flyx_memory_info& anchor, std::string* why) const {
  bool reported = false;
  if (api_->plan_facts) {
    flyx_plan_facts facts{};
    if (api_->plan_facts(bm_, &facts) != 0 || !plan_facts_matches_experts(facts, experts, why, &reported))
      return false;
  }
  return plan_verify_residency_weights(experts, observed.weights, anchor_experts, anchor.weights,
                                       std::max(observed.granularity, anchor.granularity), reported);
}

bool Engine::plan_verify_residency_weights(int experts, uint64_t observed, int anchor_experts, uint64_t anchor,
                                           uint64_t granularity, bool reported) const {
  if (experts == anchor_experts && observed == anchor) return true;
  const auto from = plan_weights_at(anchor_experts), to = plan_weights_at(experts);
  if (!from || !to || (experts != anchor_experts && from->first == to->first))
    return (reported || experts == anchor_experts) && observed == anchor;
  const uint64_t delta = weight_distance(from->first, to->first);
  const bool grow = experts > anchor_experts;
  if ((delta && grow != (to->first > from->first)) || (grow ? delta > UINT64_MAX - anchor : delta > anchor))
    return false;
  const uint64_t expected = grow ? anchor + delta : anchor - delta;
  uint64_t separation = delta ? delta : UINT64_MAX;
  for (const int neighbor : {experts - 1, experts + 1}) {
    if (neighbor < 0 || neighbor > dyn_.shape.experts) continue;
    if (const auto adjacent = plan_weights_at(neighbor))
      separation = std::min(separation, weight_distance(adjacent->first, to->first));
  }
  return split_weights_match(observed, expected, granularity, separation == UINT64_MAX ? 0 : separation);
}

void Engine::isolate_plan_residency(std::string reason) {
  // The caller holds the residency lock or is still loading the engine.
  borrow_.tainted = true;
  borrow_.isolated_reason = std::move(reason);
  {
    std::lock_guard<std::mutex> lock(plan_mu_);
    dyn_.experts = -1;
  }
  borrow_.isolated.store(true, std::memory_order_release);
}

uint64_t Engine::shrink_bytes(int from, int to, uint64_t estimate) const {
  std::lock_guard<std::mutex> lock(plan_mu_);
  const auto& measured = dyn_.measured_weights;
  const auto high = measured.find(from), low = measured.find(to);
  if (high != measured.end() && low != measured.end())
    return high->second - std::min(high->second, low->second);
  // Use the largest observed shortfall per expert for the unmeasured part of a shrink.
  double shortfall = 0;
  if (measured.size() < 2) return estimate;
  for (auto hi = std::next(measured.begin()); hi != measured.end(); ++hi) {
    const auto lo = std::prev(hi);
    const auto estimated_lo = plan_weights_.at(lo->first).first, estimated_hi = plan_weights_.at(hi->first).first;
    const uint64_t expected = estimated_hi - std::min(estimated_hi, estimated_lo);
    const uint64_t actual = hi->second - std::min(hi->second, lo->second);
    shortfall = std::max(shortfall, double(expected - std::min(expected, actual)) / (hi->first - lo->first));
  }
  const auto anchor = measured.lower_bound(to);
  if (high != measured.end() && anchor != measured.end() && anchor->first <= from) {
    const uint64_t known = high->second - std::min(high->second, anchor->second);
    const auto modeled = plan_weights_.at(from).first, modeled_anchor = plan_weights_.at(anchor->first).first;
    estimate -= std::min(estimate, modeled - std::min(modeled, modeled_anchor));
    const uint64_t extra = estimate - uint64_t(std::min(double(estimate), std::ceil(shortfall * (anchor->first - to))));
    if (anchor == measured.begin()) return known + extra;
    // Counts between measured splits must also stay within the deeper shrink's observed savings.
    const auto deeper = std::prev(anchor);
    const uint64_t ceiling = high->second - std::min(high->second, deeper->second);
    return known + std::min(extra, ceiling - std::min(known, ceiling));
  }
  return estimate - uint64_t(std::min(double(estimate), std::ceil(shortfall * (from - to))));
}

plan::PlanPoint Engine::plan_point(const plan::SessionPlan& session, int experts) const {
  const flyx_seq_layout& l = session.layout;
  return {experts, std::min(l.device_positions, l.max_ctx), std::min(l.copy_host, session.size.copies),
          session.size.strata_from, prefill_chunk_, double(session.size.qsa_round_bytes),
          double(session.size.qsa_prompt_bytes), l.max_ctx};
}

std::vector<int> Engine::plan_widths() const {
  // A per-request forced width (bench --prompts "prefill_chunk") is the single forced-width path shared with
  // --prefill-chunk: only this width is priced, so the request runs at it through plan_move -> set_pass_rows ->
  // plan::lower_prefill, exactly as the load's forced width does (under FLYX_USE_NEW_PLANNER=1 the request's own
  // pick is held to it and lowered after its moves_before instead: per_request_width_deferred()).
  if (const int forced = per_request_forced_rows_.load(std::memory_order_acquire); forced > 0) return {forced};
  std::vector<int> w;
  if (dyn_.widths && dyn_.base_rows > FLYX_MAX_ROWS)
    for (int r = dyn_.base_rows; r <= std::min(opt_.max_ctx, 4096); r *= 2) w.push_back(r);
  if (std::find(w.begin(), w.end(), prefill_chunk_) == w.end()) w.push_back(prefill_chunk_);
  std::sort(w.begin(), w.end());
  return w;
}

uint64_t Engine::workspace_at(int rows) const {
  if (const auto it = workspace_at_.find(rows); it != workspace_at_.end()) return it->second;
  if (workspace_at_.empty()) return budget_.workspace.bytes();
  if (workspace_at_.size() == 1) {
    const auto& [r, b] = *workspace_at_.begin();
    return uint64_t(double(b) * rows / std::max(1, r));
  }
  // The two measured widths nearest `rows`: below and above it where it lies between, else the two nearest on its side.
  auto hi = workspace_at_.lower_bound(rows);
  if (hi == workspace_at_.begin()) ++hi;
  if (hi == workspace_at_.end()) --hi;
  const auto lo = std::prev(hi);
  const double slope = (double(hi->second) - double(lo->second)) / double(hi->first - lo->first);
  return uint64_t(std::max(0.0, double(lo->second) + slope * double(rows - lo->first)));
}

bool Engine::set_pass_rows(int rows, std::string* err) {
  if (rows == prefill_chunk_) return true;
  ++session_bill_epoch_;
  const int had = prefill_chunk_, base = dyn_.base_rows > 0 ? dyn_.base_rows : prefill_base();
  auto take = [&](flyx_plan* plan, int plan_rows) {
    api_->plan_free(plans_.prefill);
    std::lock_guard lock(plan_mu_);
    plans_.prefill = plan;
    prefill_chunk_ = plan_rows;
    unmerged_chunk_ = plan_rows > base ? base : 0;
  };
  bool changed = false;
  if (flyx_plan* next = nullptr; plan::lower_prefill(api_, bm_, *model_, rows, &next) == 0) {
    take(next, rows);
    changed = true;
    // Narrower: lowered again now that the wider plan is gone, so the shared buffers follow it down.
    if (rows < had)
      if (flyx_plan* again = nullptr; plan::lower_prefill(api_, bm_, *model_, rows, &again) == 0) take(again, rows);
  } else {
    const char* detail = api_->last_error();
    *err = "prefill passes of " + std::to_string(rows) + " rows: " + (detail && *detail ? detail : "refused");
  }
  // The buffers there for the passes the engine runs.  A lowering refused part way can leave the backend without
  // them: the old ones go before the new ones are made, and the device may hold less room than before (a slab a
  // session still maps keeps its pages; pages a move just gave back): a request then copied its tokens to a null
  // buffer, and a session made meanwhile held passes of the backend's floor.  The passes as they are now lowered
  // again, else as they were, else the load's own.
  // Gone: the workspace under the load's own at its passes (the narrowest any plan takes; the workspace counts the
  // multimodal staging too, so it is not 0 without the buffers).
  flyx_memory_info mi{};
  const auto at_load = workspace_at_.find(base);
  const uint64_t least = at_load != workspace_at_.end() ? at_load->second : 1;
  if (api_->memory && api_->memory(bm_, &mi) == 0 && mi.workspace < least) {
    bool made = false;
    for (const int again_rows : {prefill_chunk_, had, base}) {
      flyx_plan* again = nullptr;
      if (plan::lower_prefill(api_, bm_, *model_, again_rows, &again) != 0) continue;
      take(again, again_rows);
      if (err) *err += "; the buffers made again for " + std::to_string(again_rows) + " rows";
      made = true;
      break;
    }
    if (!made) log::error("flyx: prefill passes of %d rows left no prefill buffers, and none could be made again", rows);
    changed = changed && made && prefill_chunk_ == rows;
  }
  // The workspace's lease and the sessions' room follow the buffers.
  if (api_->memory && api_->memory(bm_, &mi) == 0) {
    const uint64_t before = budget_.workspace.bytes();
    std::string why;
    if (mi.workspace != before && !ledger_.resize(&budget_.workspace, mi.workspace, &why, /*past_budget=*/true)) {
      log::warn("flyx: the workspace's lease after prefill passes of %d rows: %s", prefill_chunk_, why.c_str());
      if (err) *err = std::move(why);
      changed = false;
    }
    plan_update_session_room();
    if (mi.workspace >= least) workspace_at_[prefill_chunk_] = mi.workspace;
  }
  // A failed lower or a rollback can leave a different allocation at the same logical width.
  plan::SessionPlan priced;
  if (!session_plan(full_session_.layout, &priced, err)) return false;
  full_session_ = priced;
  budget_.session_bytes = priced.size.device;
  budget_.session_host_bytes = priced.size.host;
  budget_.session_host_mapped = priced.size.host_mapped;
  return changed;
}

bool Engine::apply_per_request_prefill_chunk(int rows, std::string* err) {
  if (rows <= 0 || rows > INT_MAX) {
    if (err) *err = "prefill_chunk_override must be in 1..INT_MAX";
    return false;
  }
  if (plan::user_prefill_width_refused(api_, bm_, opt_.backend_options, rows,
                                       interfaces::PrefillOrder::pass_by_pass, /*explicit_order=*/false, err))
    return false;
  per_request_forced_rows_.store(rows, std::memory_order_release);
  // FLYX_USE_NEW_PLANNER=1: the request's pick is held to this width (pick_step4_unit_plan), and its own moves_before ->
  // lower_prefill_with_plan -> passes -> moves_after lowers the buffers after the experts the pass needs room from
  // have left the device, and the decode residency returns after.  Lowering the width's buffers here, on top of the
  // decode residency, is what OOMs a wide pass, so nothing is lowered now.
  if (per_request_width_deferred()) return true;
  // The default planner: the same lowering --prefill-chunk uses at load (set_pass_rows -> plan::lower_prefill);
  // plan_boundary's plan_widths() is now just this width, so its plan_move (if any) keeps it through the same path.
  std::string why;
  if (!set_pass_rows(rows, &why)) {
    if (err) *err = why.empty() ? "prefill passes of " + std::to_string(rows) + " rows: refused" : why;
    return false;
  }
  return true;
}

bool Engine::restore_prefill_chunk(int saved_rows, std::string* err) {
  per_request_forced_rows_.store(0, std::memory_order_release);
  // Under the new planner nothing is lowered at apply, so the width is the load's and this is a no-op; where
  // plan_boundary's own move did leave another width, it goes back the same way.
  if (saved_rows <= 0 || saved_rows == prefill_chunk_) return true;
  std::string why;
  if (!set_pass_rows(saved_rows, &why)) {
    if (err) *err = why.empty() ? "could not restore prefill passes of " + std::to_string(saved_rows) + " rows" : why;
    return false;
  }
  return true;
}

bool Engine::per_request_width_deferred() const { return plan::use_new_planner() && new_planner_active(); }

std::string Engine::plan_text(const plan::PlanPoint& p) const { return layout_text(p.experts, p); }

uint64_t Engine::plan_epoch() const {
  std::lock_guard<std::mutex> lock(plan_mu_);
  return dyn_.epoch;
}

std::vector<Engine::PlanChange> Engine::plan_changes() const {
  std::lock_guard<std::mutex> lock(plan_mu_);
  return {dyn_.changes.begin(), dyn_.changes.end()};
}

Engine::PlanFacts Engine::plan_facts(const plan::SessionPlan& session) const {
  std::lock_guard<std::mutex> lock(plan_mu_);
  PlanFacts f;
  f.epoch = dyn_.epoch;
  f.experts = dyn_.experts;
  f.layout = session.layout;
  f.copies = session.size.copies;
  f.qsa_round = double(session.size.qsa_round_bytes);
  f.qsa_prompt = double(session.size.qsa_prompt_bytes);
  f.strata_from = session.size.strata_from;
  f.rows = prefill_chunk_;
  return f;
}

bool Engine::plan_follow_weights(uint64_t weights, std::string* why) {
  // What the device holds more (or less) than at load: the lease that much more, the sessions' room that much less,
  // and the experts' pinned pages on the host that much fewer (more), the K/V's host budget up to the load's (down).
  const int64_t more = int64_t(weights) - int64_t(dyn_.weights_at_load);
  const uint64_t lease = uint64_t(std::max<int64_t>(0, int64_t(dyn_.lease_at_load) + more));
  const uint64_t new_host =
      uint64_t(std::clamp<int64_t>(int64_t(dyn_.host_at_load) + more, 0, int64_t(dyn_.host_at_load)));
  host_ledger_.set_budget(new_host);
  host_pageable_budget_ = std::min(dyn_.host_pageable_at_load, new_host);
  const bool fits = ledger_.resize(&budget_.weights, lease, why, /*past_budget=*/true);
  plan_update_session_room();
  return fits;
}

void Engine::plan_update_session_room() {
  const int64_t weights = int64_t(budget_.weights.bytes()) - int64_t(dyn_.lease_at_load);
  const int64_t workspace = int64_t(budget_.workspace.bytes()) - int64_t(dyn_.workspace_at_load);
  budget_.sessions_room = uint64_t(std::max<int64_t>(0, int64_t(dyn_.room_at_load) - weights - workspace));
}

bool Engine::plan_candidate(const plan::SessionPlan& session, bool own_held, int experts, int rows,
                            plan::PlanPoint* point, plan::SessionPlan* placed, uint64_t* room_left, bool keep,
                            bool reallocate, int sized_rows) const {
  const auto now = plan_weights_at(dyn_.experts), w = plan_weights_at(experts);
  if (!now || !w) return false;
  // A sequence for passes wider than its size was taken at holds their rows in its window rings and stagings: a 4,096-
  // row plan on Inkling-2-Mini at 4K kept the 512-row session's bill, then found no room for its new sequence and was
  // undone (1,128 expert pages there and back, a second of the prompt). The kept bill is the session's own; a
  // placement anew or one sized again is seq_size's at the passes lowered now.
  const int sized = keep && !reallocate && sized_rows > 0 ? sized_rows : prefill_chunk_;
  const uint64_t row_growth = rows > sized ? uint64_t(rows - sized) * dyn_.session_row_bytes : 0;
  const uint64_t full_growth = rows > prefill_chunk_ ? uint64_t(rows - prefill_chunk_) * dyn_.session_row_bytes : 0;
  // What a ledger does not hold for others: its budget less their leases, the session's own counted free where it
  // holds it. An unmetered device is handled separately from the host, where zero means no available bytes.
  auto room_of = [](const ResourceLedger& l, uint64_t own) {
    const uint64_t used = l.used(), others = used - std::min(used, own);
    const uint64_t budget = l.budget();
    return budget > others ? budget - others : 0;
  };
  // The room the session would have: that, and what the split and the prefill passes' shared buffers give back or take.
  uint64_t room = ledger_.budget() ? room_of(ledger_, own_held ? session.size.device : 0) : UINT64_MAX / 2;
  // Narrower passes give back the workspace past what they take and what a session's own use keeps (ws_kept_).
  const uint64_t ws_now = budget_.workspace.bytes(),
                 ws = rows == prefill_chunk_ ? ws_now : std::max(workspace_at(rows), std::min(ws_now, ws_kept_));
  const int64_t weights_delta =
      experts < dyn_.experts && w->first <= now->first
          ? -int64_t(shrink_bytes(dyn_.experts, experts, now->first - w->first))
          : int64_t(w->first) - int64_t(now->first) + (w->first > now->first ? int64_t(dyn_.overshoot) : 0);
  const int64_t grows = weights_delta + int64_t(ws) - int64_t(ws_now);
  if (grows > 0) {
    if (uint64_t(grows) >= room) return false;
    room -= uint64_t(grows);
  } else {
    room += uint64_t(-grows);
  }
  // The host memory: the K/V's budget not held for others, less what the split's offloaded weights take more.
  uint64_t host = room_of(host_ledger_, own_held ? session.size.host : 0);
  if (w->second > now->second) {
    const uint64_t more = w->second - now->second;
    if (more >= host) return false;
    host -= more;
  }
  const uint64_t own_unmapped =
      own_held && session.size.host > session.size.host_mapped ? session.size.host - session.size.host_mapped : 0;
  const uint64_t used_unmapped = host_unmapped_in_use();
  const uint64_t other_unmapped = used_unmapped - std::min(used_unmapped, own_unmapped);
  uint64_t host_pg = std::min(host, host_pageable_budget_ > other_unmapped
                                       ? host_pageable_budget_ - other_unmapped
                                       : 0);
  // The ledgers charge every live sequence. Besides the current session, reserve full bills for vacant planned
  // slots and the largest shortfalls for occupied ones, so any of the short sessions can grow within that count.
  const int other_planned = std::max(0, dyn_.planned - 1);
  const int other_live = std::max(0, ledger_.reservations("session") - (own_held ? 1 : 0));
  const int vacant = std::max(0, other_planned - other_live);
  const auto& full = full_session_.size;
  const uint64_t full_device = full.device + full_growth;
  const uint64_t full_pg = full.host - std::min(full.host, full.host_mapped);
  auto keep_room = [&](const ResourceLedger& ledger, uint64_t bill, uint64_t own, uint64_t& left) {
    if (dyn_.planned == 0) return true;
    if (vacant && bill > left / uint64_t(vacant)) return false;
    left -= bill * uint64_t(vacant);
    const uint64_t other_shortfall =
        ledger.shortfall("session", bill, other_planned - vacant, own_held ? std::optional(own) : std::nullopt);
    if (other_shortfall > left) return false;
    left -= other_shortfall;
    // A move that takes room also leaves the current slot able to grow to the load's full layout.
    return grows < 0 || bill <= left;
  };
  if ((ledger_.budget() && !keep_room(ledger_, full_device, session.size.device, room)) ||
      !keep_room(host_ledger_, full.host, session.size.host, host) ||
      !keep_room(pageable_ledger_, full_pg, own_unmapped, host_pg)) return false;
  flyx_seq_layout l{};
  flyx_seq_size sz{};
  if (keep) {
    l = session.layout;
    sz = session.size;
    if (reallocate && api_->seq_size(bm_, &l, &sz) != 0) return false;
    sz.device += row_growth;
    if (room < sz.device || host < sz.host || sz.host_mapped > sz.host || host_pg < sz.host - sz.host_mapped)
      return false;
  } else {
    if (row_growth >= room ||
        !plan::place_in_room(api_, bm_, dyn_.tiers, budget_, room - row_growth, host, &l, &sz, session.layout.max_ctx,
                             session.layout.strata_from, host_pg))
      return false;
    sz.device += row_growth;
  }
  if (qsa_rounds(l) != qsa_rounds(session.layout)) return false;
  placed->layout = l;
  placed->size = sz;
  placed->sizing_epoch = keep && !reallocate ? session.sizing_epoch : session_bill_epoch_;
  *point = plan_point(*placed, experts);
  point->rows = rows;
  *room_left = room > sz.device ? room - sz.device : 0;
  return true;
}

bool Engine::plan_refused(const plan::SessionPlan& session, const plan::PlanPoint& to) const {
  const plan::PlanPoint now = plan_point(session, dyn_.experts);
  const int to_rows = to.rows > 0 ? to.rows : prefill_chunk_;
  const uint64_t available = ledger_.available();
  // The device's free memory within what one expert a layer takes at the split: a room no other split fits in is the
  // same room (a session's lease grown by a few positions, the pages' bytes a little past their estimate).
  const int e = dyn_.experts;
  const auto a = plan_weights_at(e > 0 ? e - 1 : e), b = plan_weights_at(e > 0 ? e : e + 1);
  const uint64_t same = a && b ? (a->first > b->first ? a->first - b->first : b->first - a->first) : 0;
  const uint64_t sessions_host = host_ledger_.used();
  std::lock_guard<std::mutex> lock(plan_mu_);
  for (const DynamicPlans::Refused& r : dyn_.refused) {
    // A move down short of room part way ran out of the host's: the pages going out take host memory, never the
    // device's (on Windows the page-locked budget, which the sessions' checkpoints and staging share).  No split as
    // small either while the engine is at the split and passes it left, for any session and whatever the device has
    // free, until the sessions hold less host memory than then (a session gone gives its pins back).  It was tried
    // again for each new request: a 4K request on Qwen4-35B UD-Q5_K_XL beside another session moved 292, 160 and
    // then 80 pages down and back, 0.2 to 0.6 s each.
    if (r.short_of_room && r.experts < r.from_experts) {
      if (to.experts <= r.experts && to.experts < dyn_.experts && r.from_experts == dyn_.experts &&
          r.from_rows == prefill_chunk_ && sessions_host >= r.sessions_host)
        return true;
      continue;
    }
    const uint64_t apart = r.available > available ? r.available - available : available - r.available;
    // A split the device ran short of part way: none as large either (the device had less room than its ledger, by
    // an amount a refusal does not tell), so a later request tries a smaller one instead of the next large one.
    const bool target = r.short_of_room
                            ? to.experts >= r.experts && to.experts > dyn_.experts
                            : r.experts == to.experts && r.rows == to_rows && r.to_positions == to.device_positions &&
                                  r.to_hosted == to.hosted;
    if (target && r.from_experts == dyn_.experts && r.from_rows == prefill_chunk_ &&
        r.positions == now.device_positions && r.hosted == now.hosted && apart <= same)
      return true;
  }
  return false;
}

bool Engine::plan_fits(const plan::SessionPlan& session, int experts, int rows, bool same_place) const {
  std::lock_guard lock(session_mu_);
  if (!dyn_.on) return false;
  plan::PlanPoint p;
  plan::SessionPlan placed;
  uint64_t room_left = 0;
  return plan_candidate(session, true, experts, rows, &p, &placed, &room_left, same_place);
}

Engine::PlanEstimate Engine::plan_estimate(const PlanQuery& q, const plan::SessionPlan& session) const {
  std::lock_guard lock(session_mu_);
  PlanEstimate e;
  if (!dyn_.on) return e.why = dyn_.off_why, e;
  if (flyx_memory_info mi{}; api_->memory && api_->memory(bm_, &mi) == 0) ws_kept_ = mi.workspace_kept;
  if (q.cpu_path) return e.why = "cold experts on the CPU: the split changes the tokens", e;
  if (q.drafter == PlanQuery::Drafter::kReleased)
    return e.why = "a released drafter's weights are not priced (the engine keeps its drafter)", e;
  plan::RequestSpan span;
  plan::LinkModel link;
  std::deque<plan::RequestSpan> recent;
  int experts = 0;
  plan::MemorySizeCalculator shape;
  const char* reply_from = "";
  bool unbounded = false;
  {
    std::lock_guard<std::mutex> lock(plan_mu_);
    link = dyn_.link;
    recent = dyn_.recent;
    experts = dyn_.experts;
    shape = dyn_.shape;
    span.reused = std::clamp(q.reused, 0, q.prompt);
    span.begin = q.prompt;
    // The reply's length from what is known of it alone: the request's own max_new_tokens where it gives one, else
    // the replies the recorded requests made (their EWMA).  No length is assumed: a guessed 512-token reply priced a
    // fresh server's first requests' decode at a length nothing said they had.  Where neither is known (an OpenAI chat
    // request without max_tokens on a fresh server) the reply is unbounded: priced at its first token, and no plan
    // whose rounds run slower is a candidate.  Its first token alone let a 128K prompt's plan give up experts its reply
    // needs (Inkling-2-Mini: 80 of 99 for 4,096-row passes, every round 11-20% slower).
    if (q.expected_length > 0) {
      span.end = q.expected_length;
      reply_from = "the request's max tokens";
    } else if (dyn_.output_ewma > 0) {
      span.end = q.prompt + int(std::lround(dyn_.output_ewma));
      reply_from = "the recorded replies' EWMA";
    } else {
      span.end = q.prompt;
      unbounded = true;
      reply_from = "no reply length known: unbounded, no plan decoding slower";
    }
    span.end = std::min(std::max(span.end, span.begin), session.layout.max_ctx);
    span.chunk = prefill_chunk_;
    span.rows = q.drafter == PlanQuery::Drafter::kOff ? 1 : std::max(1, int(std::lround(dyn_.rows)));
    span.tokens_per_round = q.drafter == PlanQuery::Drafter::kOff ? 1 : dyn_.tokens_per_round;
  }
  const plan::PlanPoint now = plan_point(session, experts);
  // The splits from the most down, on a grid of about sixteen steps and then around the best of them, each with its
  // prefill passes at the widths the room it leaves holds (plan_widths: whole passes of the load's joined, so every
  // width gives the load's bits): the cheapest by the request's link time, the most experts within a tie, then the
  // passes as they are.  Each is a real placement (seq_size), so the grid keeps a boundary's cost to a few hundred.
  // Fewer experts past one whose session hosts no copy, reads every position below the switch on the GPU and has the
  // widest passes only read more cold experts.
  plan::PassTimes pass_times;
  plan::BorrowRequest borrow_request;
  plan::BorrowChoice borrow;
  if (q.borrow_max_rows > q.borrow_base_rows && q.borrow_base_rows > FLYX_MAX_ROWS) {
    borrow_request = prefill_borrow_request(session, span.reused, span.begin, q.borrow_base_rows, q.borrow_max_rows,
                                       &pass_times);
    borrow = plan::plan_prefill_borrow(borrow_request);
  }
  // Every plan's prompt from the passes the load timed (time_borrow_passes, then the recent requests'), at the bound a
  // borrow's is (measured_request_cost), where they price it: the plan as it is, each permanent one, a borrow and the
  // requests after this one on the same passes.  The link model's prompt (a pass's cold reads and fixed time) gave
  // 4,096-row passes on Inkling-2-Mini at 4K a second of a 1.4 s request where the timed passes save 0.4 s: the plan
  // moved for it (0.6 s), and its decode ran 28% slower after.  Without timed passes, the link model's.
  bool timed = borrow_request.pass_times && !borrow_request.pass_times->empty();
  auto price = [&](const plan::PlanPoint& p, const plan::RequestSpan& s) -> std::optional<plan::RequestCost> {
    if (timed) return plan::measured_request_cost(borrow_request, p, s);
    return plan::request_cost(shape, p, s, link);
  };
  const auto stay = price(now, span);
  if (!stay) timed = false, borrow = {};  // its own passes not timed: none is (a borrow's are wider)
  e.current_cost = e.candidate_cost = stay ? *stay : plan::request_cost(shape, now, span, link);
  if (opt_.verbose)
    log::info("flyx: request plan for a %d-token prompt (%d reused), its reply priced at %d tokens (%s), %zu requests "
              "recorded; where it is %.1f ms (prefill %.1f%s, decode %.1f)",
              span.begin, span.reused, span.end - span.begin, reply_from, recent.size(), e.current_cost.total(),
              e.current_cost.prefill_ms, timed ? " from the timed passes" : " by the link model",
              e.current_cost.decode_ms);
  double best_ms = e.current_cost.total();
  int best = experts, best_rows = prefill_chunk_;
  plan::PlanPoint best_point = now;
  plan::SessionPlan best_session = session;
  uint64_t best_room = 0;
  double best_score = borrow.go ? plan::borrow_request_ms(borrow_request, borrow, span) : best_ms;
  if (borrow.go) {
    e.current_cost.prefill_ms = borrow.borrow_ms;
    if (opt_.verbose)
      log::info("flyx: request plan borrow at %d rows, restoring %d experts: %.1f ms (prefill and return %.1f, decode "
                "%.1f; a move placed anew remakes the sequence in %.1f ms)",
                borrow.rows, experts, best_score, borrow.borrow_ms, e.current_cost.decode_ms, link.relayout_ms);
  }
  bool keep_borrow = borrow.go;
  const auto from = plan_weights_at(experts);
  const std::vector<int> widths = plan_widths();
  std::vector<char> priced(size_t(std::max(0, dyn_.high)) + 1, 0);
  // The session's sequence: the rows its passes hold, and whether this request continues its state.  A sequence made
  // for other rows takes no snapshot of that state (the backend sizes a sliding window's ring by them), so a continued
  // state moves to another placement only at its own sequence's rows; at any width it can stay where it is.  And a
  // session placed anew changes its placement or its rows, never both: a state made after either comes back across it
  // alone (a document's plan that took 2,048-row passes and 8,192 positions on the GPU left its conversation's turns
  // at 94 experts a layer where the load had 114, their decode 20-25% slower).
  const int seq_rows = q.session_rows > 0 ? q.session_rows : prefill_chunk_;
  const bool continues = span.reused > 0;
  auto consider = [&](int n) {  // false: fewer experts than n cannot do better
    if (n < 0 || n > dyn_.high || priced[size_t(n)]) return true;
    priced[size_t(n)] = 1;
    bool ideal = false;
    for (const int rows : widths) {
      plan::PlanPoint p;
      plan::SessionPlan placed;
      uint64_t room_left = 0;
      // In place first (its sequence and state kept: within a tie it stays the choice), then placed anew.
      for (const bool keep : {true, false}) {
        if (keep ? rows > seq_rows : continues && rows != seq_rows) continue;
        const bool same_place = keep || rows != seq_rows;  // placed anew at other rows: where it is
        if (!plan_candidate(session, true, n, rows, &p, &placed, &room_left, same_place, false, seq_rows)) {
          if (opt_.verbose)
            log::info("flyx: request plan candidate %d experts, %d-row passes%s: does not fit", n, rows,
                      keep ? ", in place" : "");
          continue;
        }
        // A move undone from here before (its split, passes and placement: at the split it is at too, a placement
        // whose new sequence took no snapshot of the state, say) is not chosen again.
        const bool moves = n != experts || rows != prefill_chunk_ || p.device_positions != now.device_positions ||
                           p.hosted != now.hosted;
        if (moves && plan_refused(session, p)) {
          if (opt_.verbose) log::info("flyx: request plan candidate %s: undone from here before", plan_text(p).c_str());
          continue;
        }
        if (n == experts && rows == prefill_chunk_) best_room = room_left;
        if (unbounded && !plan::decode_no_slower(shape, span.rows, now, p, span.begin, session.layout.max_ctx,
                                                 link.cold_cost, link.other_cost)) {
          if (opt_.verbose)
            log::info("flyx: request plan candidate %s: its rounds slower, for a reply of unknown length",
                      plan_text(p).c_str());
          continue;
        }
        const auto priced = price(p, span);
        if (!priced) {  // passes wider than the widest timed (each row of which cost no less than the narrower's)
          if (opt_.verbose)
            log::info("flyx: request plan candidate %s: its passes not timed", plan_text(p).c_str());
          continue;
        }
        const plan::RequestCost candidate_cost = *priced;
        const double ms = candidate_cost.total();
        double score = ms;
        if (borrow.go) {
          // The borrow is the executable baseline at this placement. Compare both alternatives with the same
          // overlap bound, including the host reads after the first timed pass.
          if (!moves) continue;
          const auto to = plan_weights_at(n);
          const uint64_t pages = from && to ? std::max(from->first, to->first) - std::min(from->first, to->first) : 0;
          const bool in_place = p.device_positions == now.device_positions && p.hosted == now.hosted &&
                                rows <= seq_rows;
          const uint64_t state = in_place ? 0 : uint64_t(span.reused) * shape.kv_bytes;
          const auto move_link = priced_move(link, rows != prefill_chunk_, in_place);
          const double move = plan::switch_ms(pages, move_link, plan::page_way(experts, n), state);
          // The borrow's price returns its experts before the reply. A plan holding fewer leaves them away after the
          // request, for the next one to bring back or to decode without: priced at its way back, so both end at the
          // load's split (Inkling-2-Mini at 128K kept 80 of 99 experts for 4,096-row passes, saving the borrow's return
          // and costing every later round 20% of its decode).
          const double back = n < experts ? plan::switch_ms(pages, move_link, plan::page_way(n, experts), state) : 0;
          score = candidate_cost.total() + move + back;
        }
        if (opt_.verbose)
          log::info("flyx: request plan candidate %s%s: %.1f ms (best %.1f ms)", plan_text(p).c_str(),
                    keep ? ", in place" : "", score, best_score);
        const bool tie = score <= best_score * (1.0 + plan::kJointTie);
        if (score < best_score * (1.0 - plan::kJointTie) ||
            (!keep_borrow && tie && (n > best || (n == best && rows == prefill_chunk_ && best_rows != prefill_chunk_)))) {
          best_score = std::min(best_score, score);
          best_ms = borrow.go ? ms : std::min(best_ms, ms);
          e.candidate_cost = candidate_cost;
          keep_borrow = false;
          best = n;
          best_rows = rows;
          best_point = p;
          best_session = placed;
          best_room = room_left;
        }
        ideal = ideal || (rows == widths.back() && p.hosted == 0 &&
                          p.device_positions >= std::min(span.end, p.strata_from));
      }
    }
    return !ideal;
  };
  const int step = std::max(1, dyn_.high / 16);
  for (int n = dyn_.high; n >= 0; n -= step)
    if (!consider(n)) break;
  consider(experts);
  for (int n = std::min(dyn_.high, best + step - 1); n > best - step && n >= 0; --n)
    if (!consider(n)) break;
  e.ok = true;
  e.experts = best;
  e.rows = best_rows;
  e.copies_host = best_point.hosted;
  e.copies_gpu = std::max(0, best_session.size.copies - best_point.hosted);
  e.device_positions = best_point.device_positions;
  e.strata_from = best_point.strata_from;
  e.qsa_round = best_point.qsa_round;
  e.qsa_prompt = best_point.qsa_prompt;
  e.room_left = best_room;
  e.gate4 = true;  // mapped experts: every split and placement gives the same tokens
  e.session = best_session;
  e.span = span;
  e.reply_unbounded = unbounded;
  e.request_ms = best_ms;
  if (keep_borrow) {
    e.borrow_rows = borrow.rows;
    e.borrow_experts = borrow.experts;
    e.request_ms = best_score;
    return e;
  }
  const auto to = plan_weights_at(best);
  const uint64_t pages = from && to ? (from->first > to->first ? from->first - to->first : to->first - from->first) : 0;
  const bool moves = best != experts || best_rows != prefill_chunk_ ||
                     best_point.device_positions != now.device_positions || best_point.hosted != now.hosted;
  // In place where the session's placement stays and its sequence holds the passes' rows, and narrower passes free
  // their buffers (a session with copies in host memory keeps the slab it overlays: plan_move would find no room).
  e.in_place = moves && best_point.device_positions == now.device_positions && best_point.hosted == now.hosted &&
               best_rows <= seq_rows;
  const uint64_t state = moves && !e.in_place ? uint64_t(span.reused) * shape.kv_bytes : 0;
  e.state_bytes = state;
  e.link_bytes = pages + 2 * state;
  e.graph_rebuilds = moves && !e.in_place ? 1 : 0;
  const plan::LinkModel move_link = priced_move(link, best_rows != prefill_chunk_, e.in_place);
  // Its pages at the move's measured price, the state out and back at the state's own rate.
  e.switch_ms = moves ? plan::switch_ms(pages, move_link, plan::page_way(experts, best), state) : 0;
  // The way back's pages go the other way (a shrink's back is a grow: each priced at its own way's rate).
  e.back_ms = moves ? plan::switch_ms(pages, move_link, plan::page_way(best, experts), state) : 0;
  if (moves) {
    // The requests after this one as the recorded ones say (their EWMA, the newest first), none where none is
    // recorded: a fresh engine's first request assumed three more like it, and a 4K prompt's 64-token reply moved to
    // 95 of 103 experts for 2,048-row passes it alone did not repay (0.35 s gained, under three times its 0.26 s
    // switch), every round after it 10-17% slower.  This request repays its switch alone or with what the recorded
    // ones gain.
    const std::vector<plan::RequestSpan> past(recent.begin(), recent.end());
    // A later request loses at most a move back where it can come back from the plan: one continuing this request's
    // state only in place where the plan widens the passes (its sequence holds the wider rows), the narrower passes
    // giving back the room the experts take again, less what a session's pool keeps of them (what it keeps now where
    // its copies take less than the buffers, else as much of the wider ones as they take: all of them, priced so).
    // Where it cannot, its loss counts whole: a document's plan that took the experts away for good cost each of its
    // conversation's turns 15-25% of their decode.
    double back_ms = e.back_ms;
    if (best_rows > prefill_chunk_) {
      const uint64_t ws_now = budget_.workspace.bytes(), ws_best = workspace_at(best_rows);
      const uint64_t kept_after = ws_kept_ < ws_now ? ws_kept_ : ws_best;
      const uint64_t returned = ws_best - std::min(ws_best, std::max(ws_now, kept_after));
      const auto w_now = plan_weights_at(experts), w_best = plan_weights_at(best);
      const uint64_t need = w_now && w_best && w_now->first > w_best->first
                                ? w_now->first - w_best->first + dyn_.overshoot
                                : 0;
      if (need > returned + best_room) back_ms = std::numeric_limits<double>::infinity();
    }
    e.back_ms = back_ms;
    // Each priced as this one is (one whose passes the timing does not reach: both plans by the link model).
    e.later_ms = plan::expected_gain(past.data(), int(past.size()), dyn_.policy.ewma, back_ms,
                                     [&](const plan::RequestSpan& s) {
                                       const auto a = price(now, s), b = price(best_point, s);
                                       if (a && b) return a->total() - b->total();
                                       return plan::request_cost(shape, now, s, link).total() -
                                              plan::request_cost(shape, best_point, s, link).total();
                                     });
    e.switch_pays = plan::judge_switch(e.current_cost, e.candidate_cost, pages, plan::page_way(experts, best),
                                       e.later_ms, move_link, dyn_.policy, false, state)
                        .go;
  }
  return e;
}

uint64_t Engine::plan_record(PlanChange change) {
  std::lock_guard<std::mutex> lock(plan_mu_);
  if (dyn_.epoch_boundary != dyn_.boundary || dyn_.epoch == 0) {
    ++dyn_.epoch;
    dyn_.epoch_boundary = dyn_.boundary;
  }
  change.epoch = dyn_.epoch;
  dyn_.changes.push_back(std::move(change));
  while (dyn_.changes.size() > kPlanChanges) dyn_.changes.pop_front();
  return dyn_.epoch;
}

void Engine::plan_refresh_routes() {
  if (!api_->expert_cold_routes || dyn_.shape.experts <= 0) return;
  // Sample decode rounds through the largest pass a borrow can take.
  const int cap = std::max(1, std::min(opt_.max_ctx, backend_max_prefill_rows()));
  std::vector<int> rows;
  std::vector<std::vector<double>> touched;
  for (int r = 1;; r = r > cap / 2 ? cap : r * 2) {
    std::vector<double> t(size_t(dyn_.shape.experts) + 1);
    const int n = api_->expert_cold_routes(bm_, r, t.data(), int(t.size()));
    if (n <= 0) return;  // no mapped experts: uniform routing's
    t.resize(size_t(n));
    rows.push_back(r);
    touched.push_back(std::move(t));
    if (r == cap) break;
  }
  if (opt_.verbose) {
    for (size_t i = 0; i < rows.size(); ++i) {
      if (rows[i] != 1 && rows[i] != 256) continue;
      std::string text;
      const auto& t = touched[i];
      for (size_t k = 0; k < t.size(); ++k)
        if (k % 8 == 0 || int(k) == dyn_.experts || k + 1 == t.size())
          text += " " + std::to_string(k) + ":" + std::to_string(t[k]).substr(0, 7);
      log::info("flyx: request plan: cold experts %d rows route to at n experts a layer (the placement's profile):%s",
                rows[i], text.c_str());
    }
  }
  std::lock_guard<std::mutex> lock(plan_mu_);
  dyn_.shape.cold_rows = std::move(rows);
  dyn_.shape.cold_touched = std::move(touched);
}

bool Engine::plan_seed_link(int seed_step, uint64_t granularity, const flyx_open_options& opened, std::string* err) {
  const double t0 = os::now_ms();
  double rate = 0;
  if (api_->host_copy_rate && api_->host_copy_rate(bm_, &rate) == 0 && rate > 0) {
    dyn_.link.bytes_per_ms = rate;
  } else {
    measure_link_rate();
    if (link_bytes_per_ms_ > 0) dyn_.link.bytes_per_ms = link_bytes_per_ms_;
  }
  const double t1 = os::now_ms();
  // A session's state through host memory and back: the calibration's scratch state, timed as a move takes it.
  if (calib_times_.state_bytes && calib_times_.state_ms > 0) {
    dyn_.link.state_bytes_per_ms = 2.0 * double(calib_times_.state_bytes) / calib_times_.state_ms;
    dyn_.state_rate_samples.push_back(dyn_.link.state_bytes_per_ms);
  }
  // A prompt pass's own time: the calibration's warm pass of its prompt (its rows in one pass, at the load's split),
  // less the cold experts those rows read at the copy rate (the placement's profile; none where every expert is on the
  // device).  Its rows' own compute stays in it: few (64), and the same for every width a request's rows take.
  if (calib_pass_ms_ > 0 && calib_pass_rows_ > 0) {
    const double rate_now = dyn_.link.bytes_per_ms > 0 ? dyn_.link.bytes_per_ms : plan::kDefaultLinkBytesPerMs;
    const double cold = plan::round_cold_bytes(dyn_.shape, calib_pass_rows_, dyn_.experts) / rate_now;
    dyn_.link.pass_ms = std::max(0.0, calib_pass_ms_ - cold);
  }
  // A move's own rates and fixed times: a step down (up at none) and back now, before any session (a change and its
  // way back return every plane's pages, a warm start's placement across layers among them; no token changes), each
  // leg timed apart: the device giving pages to host memory and taking them back cost differently.  A page's
  // relocation is driver work beside its copy, and a split's pages move beyond the estimates' difference: at the copy
  // rate alone a first request's move from 104 experts a layer to 105 was priced 7 ms and took 1.90 s (766 pages).
  // The step (seed_step): past one device piece in every expert plane, whose pages move by whole pieces.
  const std::string profile_dir = os::strata_profile_dir();
  const int e = dyn_.experts;
  const int other = e > 0 ? std::max(0, e - std::max(1, seed_step)) : std::min(dyn_.high, std::max(1, seed_step));
  std::string key, path, growth_key, growth_path;
  std::optional<ResidencyRates> cached;
  std::optional<ResidencySizes> cached_sizes;
  if (interfaces::strata_cache_enabled(profile_dir, opened.options) && std::isfinite(dyn_.link.bytes_per_ms) &&
      dyn_.link.bytes_per_ms > 0) {
    flyx_device_stats stats{};
    std::string link;
    if (device_stats(&stats) && stats.pcie_gen > 0 && stats.pcie_width > 0) {
      link = std::to_string(stats.pcie_gen) + "x" + std::to_string(stats.pcie_width);
    } else {
      // The transfer's order of magnitude in powers of two distinguishes link classes without hashing jitter.
      link = "rate " + std::to_string(std::ilogb(dyn_.link.bytes_per_ms));
    }
    // 3: a split's bytes are its weights alone (plan_weights_at); rates and growth measured against the deltas with
    // the runtime floor in them are 5% off, and are measured again.
    key = "flyx residency seed 3" +
          plan_cache_machine(device_, backend_name_, backend_build_,
                             api_ ? api_->abi_version : FLYX_BACKEND_ABI_VERSION) +
          "|link " + link + "|pages " + std::to_string(granularity) +
          "|os " + key_field(os::os_release()) + "|paged " + std::to_string(os::gpu_memory_paged());
    path = plan_cache_path(profile_dir, "residency-seed", key);
    cached = read_residency_rates(path, key);
    growth_key = key + "|growth 2 files " + std::to_string(files_id_) + " " + std::to_string(e) + " " +
                 std::to_string(other) + "|dense " + std::to_string(opened.gpu_layers_plus_one) +
                 "|opts " + key_field(interfaces::backend_opt_strip_switch(opened.options));
    growth_path = plan_cache_path(profile_dir, "residency-growth", growth_key);
    cached_sizes = read_residency_sizes(growth_path, growth_key, dyn_.weights_at_load, device_.mem_total);
    if (cached_sizes && !plan_verify_residency_weights(other, cached_sizes->away, e, cached_sizes->home, granularity))
      cached_sizes.reset();
  }
  auto record_sizes = [&](ResidencySizes sizes) {
    note_weight_bytes(other, sizes.away);
    note_weight_bytes(e, sizes.home);
    const auto lo = plan_weights_at(std::min(e, other)), hi = plan_weights_at(std::max(e, other));
    if (!lo || !hi || hi->first < lo->first) return;
    const uint64_t a = e > other ? sizes.home : sizes.away, b = e > other ? sizes.away : sizes.home;
    const uint64_t took = a - std::min(a, b);
    dyn_.overshoot = took - std::min(took, hi->first - lo->first);
  };
  double seed_ms = 0;
  if (cached) {
    dyn_.link.shrink = cached->shrink;
    dyn_.link.grow = cached->grow;
  }
  if (cached_sizes) record_sizes(*cached_sizes);
  // A machine's move rates can be shared. Actual weights at the two splits belong to the model's placement.
  if ((!cached || !cached_sizes) && e >= 0 && other >= 0 && other <= dyn_.high && other != e) {
    flyx_memory_info initial{};
    if (api_->memory(bm_, &initial) != 0) {
      if (err) *err = "could not observe the load's split before the residency seed";
      return false;
    }
    flyx_residency_cost down{}, up{};
    const double t_d0 = os::now_ms();
    const int rd = api_->set_expert_residency(bm_, other, &down);
    const double wall_down = os::now_ms() - t_d0;
    flyx_memory_info away{}, home{};
    const bool observed_away = api_->memory(bm_, &away) == 0;
    const bool verified_away = rd == 0 && observed_away && plan_verify_residency(other, away, e, initial);
    // Back at the load's split, as a plan's way back is (plan_move): after a change out that landed, or one that
    // stopped with pages moved; a refusal for a moment (a remap, WDDM) tries the same count again, three times.
    int rb = 0;
    const double t_u0 = os::now_ms();
    if (rd == 0 || down.pages || !observed_away || away.weights != initial.weights)
      for (int tries = 0; tries < 3 && (rb = api_->set_expert_residency(bm_, e, &up)) < 0; ++tries) {
      }
    const double wall_up = os::now_ms() - t_u0;
    seed_ms = wall_down + wall_up;
    const bool observed_home = api_->memory(bm_, &home) == 0;
    if (rb != 0 || !observed_home || home.weights != initial.weights || !plan_verify_residency(e, home, e, initial)) {
      // The pages at no split a count names: the weights' lease, the sessions' room and the host budget follow what
      // the device holds (a lease short of it counted device pages as free), and plans stop.
      if (observed_home) plan_follow_weights(home.weights, nullptr);
      log::warn("flyx: the request plans' residency seed did not come back to %d experts a layer: %s", e,
                api_->last_error() ? api_->last_error() : "refused");
      isolate_plan_residency("residency seed isolated: the way back did not verify the load's split");
      if (err) *err = "the residency seed did not come back to the load's split";
      return false;
    }
    if (verified_away && away.weights && home.weights) {
      record_sizes({away.weights, home.weights});
      if (!growth_path.empty() && home.weights == dyn_.weights_at_load) {
        const std::string body = growth_key + "\n" + std::to_string(away.weights) + " " +
                                 std::to_string(home.weights) + "\nend\n";
        interfaces::write_file_atomic(os::to_path(growth_path), body);
      }
    }
    if (verified_away && !cached) {
      // Each leg's pages at the backend's own time for them, and its call's time beyond that (remaps, publication).
      auto rate_of = [](const flyx_residency_cost& c, double took) {
        plan::PageRate r;
        if (c.bytes > 0 && c.ms > 0) {
          r.bytes_per_ms = double(c.bytes) / c.ms;
          r.fixed_ms = std::max(0.0, took - c.ms);
        }
        return r;
      };
      dyn_.link.shrink = other < e ? rate_of(down, wall_down) : rate_of(up, wall_up);
      dyn_.link.grow = other < e ? rate_of(up, wall_up) : rate_of(down, wall_down);
      if (!path.empty())
        write_residency_rates(path, key, {dyn_.link.shrink, dyn_.link.grow});
    }
  }
  // A width change's own time: a prefill plan of the load's rows lowered twice (a narrower width lowers it again so the
  // buffers follow it down), the buffers as they are; moves then raise it to what theirs take.
  if (dyn_.widths) {
    const double w0 = os::now_ms();
    for (int k = 0; k < 2; ++k)
      if (flyx_plan* p = nullptr; plan::lower_prefill(api_, bm_, *model_, prefill_chunk_, &p) == 0) api_->plan_free(p);
    dyn_.link.width_ms = os::now_ms() - w0;
  }
  // A prefill borrow's passes and temporary plans, timed as a borrow runs them (PassTimes, WorkspaceCost); none where no
  // borrow widens the passes (dyn_.widths: begin_prefill_borrow).
  if (dyn_.widths && !time_borrow_passes(opened)) {
    if (err) *err = "the prefill borrows' pass probe did not come back to the load's split";
    return false;
  }
  if (opt_.verbose)
    log::info("flyx: request plans' link: copies %.1f GB/s (measured in %.0f ms), a move's pages %.1f GB/s and %.0f ms "
              "beside them out, %.1f GB/s and %.0f ms back (a step of %d experts a layer down and back in %.0f ms, up "
              "%.0f MB past its estimate%s), a prompt pass %.1f ms beside its rows and reads (%d rows timed in %.1f ms at "
              "load), a width change %.0f ms",
              dyn_.link.bytes_per_ms / 1e6, t1 - t0, dyn_.link.shrink.bytes_per_ms / 1e6, dyn_.link.shrink.fixed_ms,
              dyn_.link.grow.bytes_per_ms / 1e6, dyn_.link.grow.fixed_ms, std::max(1, seed_step), seed_ms,
              dyn_.overshoot / 1e6, cached ? "; move rates from cache" : "", dyn_.link.pass_ms, calib_pass_rows_,
              calib_pass_ms_, dyn_.link.width_ms);
  return true;
}

bool Engine::plan_boundary(Session& s, const GenerateRequest& req, int reused, std::string* note) {
  note->clear();
  if (std::string iso_why; borrow_isolated(&iso_why)) {
    *note = iso_why;
    return false;
  }
  if (forced_shape_active()) {  // the executor runs the shape it was told: no plan of the engine's own
    *note = "forced shape";
    return false;
  }
  if (unified_loop_available() && !plan::use_new_planner()) {
    return false;
  }
  {
    std::lock_guard<std::mutex> lock(plan_mu_);
    ++dyn_.boundary;
    if (!dyn_.on || !s.seq()) return false;
  }
  // P6: request-boundary shadow (FLYX_USE_NEW_PLANNER only; default path runs
  // nothing here). Builds per-request MemoryNeeded quotes through the single
  // shared concrete MemoryTable with real placement, real max_ctx, real
  // prompt_start/rows/decode span. Telemetry-only: never alters the plan
  // decision, never moves pages, never invents rates or defaults, never
  // copies old_choice. L3 unit pricing (PlanTable::build + pick_offload_plan)
  // lands in Step 4; until then the shadow stops at the L2 byte truth.
  // P6 quotes ONLY the load's normal width (prefill_chunk_), never a borrowed
  // width. One coherent live snapshot (memory, host, pinned, facts, seq,
  // estimate) is captured once outside locks and returned from the shadow
  // backend below.
  if (plan::use_new_planner() && api_ && bm_ && model_) {
    const plan::SessionPlan cur_plan_snapshot = s.plan();
    ShadowSnapshot snap_base;
    plan::LinkModel shadow_link;
    int shadow_experts = -1;
    uint64_t bound_gen = 0;
    {
      std::lock_guard<std::mutex> lock(plan_mu_);
      snap_base = shadow_snapshot_;
      shadow_link = dyn_.link;
      shadow_experts = dyn_.experts;
      bound_gen = shadow_version_.load();
      if (!dyn_.open_text.empty()) {
        snap_base.open_options = dyn_.open;
        snap_base.open_options.options = nullptr;
        snap_base.open_options_text = dyn_.open_text;
      }
    }
    const ShadowSnapshot live_snap = capture_live_shadow_snapshot(
        snap_base, api_, bm_, cur_plan_snapshot.layout,
        shadow_experts >= 0 ? shadow_experts : snap_base.gpu_experts_per_layer, prefill_chunk_,
        budget_.workspace.bytes(), nullptr,
        shadow_link.bytes_per_ms > 0 ? std::optional<double>(shadow_link.bytes_per_ms) : std::nullopt,
        [this]() { return shadow_version_.load(); });
    // P6 quotes ONLY the normal width (never a borrowed width) through the
    // single shared concrete MemoryTable L2 boundary (no ad-hoc adapter).
    if (prefill_chunk_ > 0 && live_snap.valid && live_snap.generation == bound_gen &&
        live_snap.seq_layout.has_value()) {
      const plan::QuoteRequest normal_req =
          make_shadow_quote_request(live_snap, cur_plan_snapshot.layout.strata_from);
      // Coherent current placement from the live sequence for an explicit
      // {0,0} stay; unquoted moves stay nullopt and refuse. kv rows above
      // already match live_snap.seq_size so the id matches new_id.
      plan::MemoryTable shadow_table(make_shadow_observed_sizing(live_snap),
                                     shadow_memory_entries(live_snap),
                                     shadow_memory_size_calculator(live_snap), {},
                                     /*shadow_only=*/true);
      std::string shadow_reason;
      const auto shadow_needed =
          shadow_table.memory_needed(normal_req, make_shadow_available_memory(live_snap), &shadow_reason);
      if (shadow_version_.load() != bound_gen) {
        if (opt_.verbose)
          log::info("flyx: request-boundary new planner shadow: unavailable (generation changed during quote)");
      } else if (shadow_needed && !shadow_needed->candidates.empty()) {
        // L3 unit pricing (PlanTable::build + pick_offload_plan) lands in Step
        // 4; until then the shadow stops at the L2 byte truth (telemetry-only).
        if (opt_.verbose)
          log::info("flyx: request-boundary new planner shadow: %llu L2 candidates quoted (L3 unit pricing pending)",
                    static_cast<unsigned long long>(shadow_needed->candidates.size()));
      } else if (opt_.verbose) {
        log::info("flyx: request-boundary new planner shadow: no quote (%s)", shadow_reason.c_str());
      }
    } else if (opt_.verbose) {
      log::info("flyx: request-boundary new planner shadow: unavailable (unresolved load placement)");
    }
  }
  if (plan::use_new_planner() && new_planner_.initialized) {
    if (deferred_return_fence_bytes_.load(std::memory_order_acquire) > 0) {
      const auto settled = settle_replace_return(generations() > 1);
      if (settled.status == plan::ApplyStatus::isolated) {
        s.discard_after_isolation(settled.reason);
        if (note) *note = settled.reason;
        return false;
      }
    }
    if (note) *note = "new planner defers residency and plan choice to pick_offload_plan";
    return false;
  }
  // The backend route query can wait for an expert residency move by another generation.
  if (generations() != 1) return *note = "kept: other generations run", false;
  plan_refresh_routes();  // the profile the placement ranks by now: the decode rounds' cold routes at every split
  const plan::SessionPlan current = s.plan();
  PlanQuery q;
  q.prompt = static_cast<int>(req.prompt.size());
  q.reused = reused;
  q.session_rows = s.seq_rows();
  if (opt_.prefill_chunk <= 0 && dyn_.widths && prefill_base() > FLYX_MAX_ROWS) {
    std::lock_guard<std::mutex> lock(borrow_mu_);
    // A due borrow return settles first (open_request): no borrow is priced on
    // top of pages still out.
    if (!borrow_return_due() && !borrow_.active.load(std::memory_order_acquire) &&
        !borrow_.owner.load(std::memory_order_acquire)) {
      q.borrow_base_rows = s.pass_rows();
      q.borrow_max_rows = std::min({opt_.max_ctx, backend_max_prefill_rows(), pass_limits(s).max_rows});
    }
  }
  if (req.max_new_tokens > 0) q.expected_length = q.prompt + req.max_new_tokens;
  const double decided = os::now_ms();
  const PlanEstimate est = plan_estimate(q, current);
  const plan::PlanPoint now = plan_point(current, dyn_.experts);
  const double estimate_ms = os::now_ms() - decided;
  if (opt_.verbose) log::info("flyx: request plan estimated in %.1f ms", estimate_ms);
  if (!est.ok) return *note = "kept: " + est.why, false;
  if (est.borrow_rows > 0)
    return *note = "kept: temporary " + std::to_string(est.borrow_rows) + "-row prefill at " +
                   std::to_string(est.borrow_experts) + " experts has the lowest request cost", false;
  if (est.experts == dyn_.experts && est.rows == prefill_chunk_ && est.device_positions == now.device_positions &&
      est.copies_host == now.hosted)
    return *note = "kept: " + plan_text(now) + " is the fastest", false;
  // The session's state goes through host memory as a snapshot (HostBuffer: cudaHostAlloc / new[], never
  // cuMemCreate(HOST)): bound it by both pinned and pageable room so an idle driver pool is never miscounted for it.
  const auto ram = os::host_memory();
  const auto rooms =
      plan::ResidencyFitter::host_rooms(ram, opt_.host_reserved, opt_.ram_reserve, host_keep_profile_);
  const uint64_t host_room = std::min(rooms.pinned, rooms.pageable);
  if (est.state_bytes > host_room)
    return *note = "kept: the session's state (" + gb(est.state_bytes) + ") does not fit in the host memory free (" +
                   gb(host_room) + ")",
           false;
  // The rule again with this request's own figures (plan_estimate's: the recorded requests' gains, a later one the new
  // plan would slow losing at most a move back, where it can come back) and the dwell.
  plan::LinkModel link;
  bool reverses = false;
  const int direction = est.experts > dyn_.experts ? 1 : est.experts < dyn_.experts ? -1 : 0;
  {
    std::lock_guard<std::mutex> lock(plan_mu_);
    link = dyn_.link;
    reverses = direction != 0 && direction == -dyn_.last_direction && dyn_.since_switch < dyn_.policy.dwell;
  }
  const plan::PlanPoint next{est.experts, est.device_positions, est.copies_host, est.strata_from, est.rows,
                             est.qsa_round, est.qsa_prompt, current.layout.max_ctx};
  const uint64_t pages = est.link_bytes - std::min(est.link_bytes, 2 * est.state_bytes);
  const plan::LinkModel priced = priced_move(link, est.rows > 0 && est.rows != prefill_chunk_, est.in_place);
  const plan::SwitchVerdict v = plan::judge_switch(est.current_cost, est.candidate_cost, pages,
                                                   plan::page_way(now.experts, next.experts), est.later_ms, priced,
                                                   dyn_.policy, reverses, est.state_bytes);
  if (!v.go) return *note = "kept " + plan_text(now) + " over " + plan_text(next) + ": " + v.why, false;
  if (opt_.verbose) log::info("flyx: request plan decided in %.1f ms", os::now_ms() - decided);

  PlanChange c;
  if (!plan_move(s, est, req.prompt, v.why, &c)) return *note = "kept: " + c.why, false;
  // Undone (no change recorded): the plan kept, the state back from host memory to prepare again.
  *note = c.epoch ? "moved: " + c.from + " -> " + c.to : "kept: undone: " + c.why;
  if (c.epoch != 0 && plan::use_new_planner()) {
    // Residency actually moved: invalidate bound wall timings and refresh the
    // snapshot placement for the next boundary and PlanShadow.
    const uint64_t next_gen = ++shadow_version_;
    ShadowSnapshot updated;
    {
      std::lock_guard<std::mutex> lock(plan_mu_);
      shadow_snapshot_.generation = next_gen;
      shadow_snapshot_.gpu_experts_per_layer = dyn_.experts;
      shadow_snapshot_.rows_per_pass = prefill_chunk_;
      shadow_snapshot_.wall_timings.clear();
      updated = shadow_snapshot_;
    }
    if (plan_shadow_) plan_shadow_->set_shadow_snapshot(std::move(updated));
  }
  return true;
}

bool Engine::plan_move(Session& s, const PlanEstimate& target, const std::vector<int32_t>& next,
                       const std::string& why, PlanChange* out) {
  *out = {};
  if (plan::use_new_planner() && new_planner_.initialized) {
    const plan::PlanPoint now = plan_point(s.plan(), dyn_.experts);
    NewPlannerReplaceRequest req;
    req.gpu_layers = new_planner_.gpu_layers;
    req.gpu_experts_per_layer = target.experts >= 0 ? target.experts : dyn_.experts;
    req.rows_per_pass = target.rows > 0 ? target.rows : prefill_chunk_;
    req.layout = s.plan().layout;
    req.layout.device_positions = target.device_positions;
    req.layout.copy_host = target.copies_host;
    req.layout.strata_from = target.strata_from;
    req.has_layout = true;
    req.in_place = target.in_place;
    req.move_requested = true;
    req.next_tokens = next;
    req.why = why;
    const double t0 = os::now_ms();
    const NewPlannerReplaceResult r = plan_replace(s, req);
    PlanChange& c = *out;
    c.type = "layout";
    c.from = plan_text(now);
    const plan::PlanPoint landed = s.seq() ? plan_point(s.plan(), dyn_.experts) : now;
    c.to = s.seq() ? plan_text(landed) : "no sequence (" + r.reason + ")";
    c.seconds = (os::now_ms() - t0) / 1000.0;
    c.bytes = r.relayout_bytes;
    c.why = r.reason;
    if (r.status == plan::ApplyStatus::applied) {
      c.epoch = plan_record(c);
      return true;
    }
    return false;
  }
  if (std::string iso_why; borrow_isolated(&iso_why)) return out->why = iso_why, false;
  // A new generation must see either the old plan or the replacement from its first read onward.
  std::lock_guard generation_lock(generations_mu_);
  if (generations() > 1) return out->why = "other generations run", false;
  auto residency_locks = acquire_borrow_session_locks(true);
  if (borrow_.isolated.load(std::memory_order_acquire)) return out->why = borrow_.isolated_reason, false;
  if (borrow_.active.load(std::memory_order_acquire) || borrow_return_due() ||
      deferred_return_fence_bytes_.load(std::memory_order_acquire) > 0)
    return out->why = "a prefill borrow still holds the residency", false;
  if (session_allocations_ > 0) return out->why = "a session allocation is in progress", false;
  if (!dyn_.on || !s.seq()) return out->why = dyn_.on ? "the session has no sequence" : dyn_.off_why, false;
  const plan::PlanPoint now = plan_point(s.plan(), dyn_.experts);
  const int before_experts = dyn_.experts;
  const int rows_before = prefill_chunk_;
  flyx_memory_info held{};
  // A residency change asked first (-1: nothing moves): one the backend refuses now is refused before the session's
  // state goes to host memory and back for nothing.
  if (target.experts != before_experts) {
    flyx_residency_cost probe{};
    if (const int rc = api_->set_expert_residency(bm_, -1, &probe); rc != 0) {
      // Track D: a stopped backend is a per-decision refusal with the old
      // candidate and MemoryTable verified, never a global kill. dyn_ stays
      // on; the next boundary tries the next candidate.
      if (rc < 0) plan_remember_refused(target, before_experts, rows_before, s.plan());  // not asked again from here
      return out->why = rc == 1   ? "the backend refused the residency (a request open)"
                        : rc == 2 ? "the backend's residency stopped moving: refused, dyn stays on"
                                  : std::string("residency: ") + (api_->last_error() ? api_->last_error() : "failed"),
             false;
    }
  }
  if (api_->memory(bm_, &held) != 0 || !plan_verify_residency(before_experts, held, before_experts, held))
    return out->why = "could not independently observe the current residency", false;
  // The move.  Where the session's placement stays and its sequence holds the passes' rows, it stays where it is (in
  // place): residency and passes alone move, the round graphs valid at the pages' addresses, the state not copied.
  // Else its state is saved to host memory first and comes back in a new sequence; a state that cannot go (no host
  // memory for it, its latest exact position inside an image) is the move's refusal before anything moved: each try
  // overwrote a checkpoint and took the state's host memory and gave it back.  Its sequence goes with the save only
  // where the experts coming back need its room, or narrower passes give theirs back (a session's pool keeps the
  // buffers' pages it maps until its sequence goes); else the session keeps it while the pages and the passes move,
  // and releases it only once the room they left holds the new sequence (read then).  Short, the move undoes around a
  // session that never left its sequence.
  const double t0 = os::now_ms();
  std::string err;
  const int seq_rows_before = s.seq_rows();
  const bool in_place = target.in_place && target.device_positions == now.device_positions &&
                        target.copies_host == now.hosted && (target.rows <= 0 || target.rows <= seq_rows_before);
  const bool release_first =
      !in_place && (target.experts > before_experts || (target.rows > 0 && target.rows < prefill_chunk_));
  Session::Parked parked;
  double state_ms = 0;  // the state's legs: out at the save, back at the attach that holds
  if (!in_place) {
    // The state's checkpoint against the host memory free now, by its own size (plan_estimate priced it at the
    // target's K/V a reused position; the checkpoint also holds recurrent state, window K/V and positions past the
    // prompt's reused prefix): HostBuffer pieces, bounded by pinned and pageable room as at admission.
    const auto rooms = plan::ResidencyFitter::host_rooms(os::host_memory(), opt_.host_reserved, opt_.ram_reserve,
                                                         host_keep_profile_);
    const uint64_t host_room = std::min(rooms.pinned, rooms.pageable);
    const bool saved =
        release_first ? s.detach(&parked, &err, host_room) : s.save_state(&parked, &err, host_room);
    state_ms = os::now_ms() - t0;
    if (!saved) {
      plan_remember_refused(target, before_experts, rows_before, s.plan());
      return out->why = err, false;
    }
  }
  const uint64_t weights_before = held.weights;
  double stay_ms = 0;  // the request's price where it is: a move landing short of its plan stays where this is more
  {
    std::lock_guard<std::mutex> lock(plan_mu_);
    stay_ms = plan::request_cost(dyn_.shape, now, target.span, dyn_.link).total();
  }
  if (opt_.verbose) {
    const auto from = plan_weights_at(before_experts), to = plan_weights_at(target.experts);
    const int rows_to = target.rows > 0 ? target.rows : prefill_chunk_;
    log::info("flyx: request plan move from %d experts and %d-row passes to %d and %d: the weights %.3f GB on the device, "
              "%+.3f GB estimated; prefill buffers %.3f GB, %.3f GB estimated; %.3f GB free, the sessions' room %.3f GB; "
              "the session's bill %.3f GB (%d-row sequence)",
              before_experts, prefill_chunk_, target.experts, rows_to, held.weights / 1e9,
              from && to ? (double(to->first) - double(from->first)) / 1e9 : 0.0, held.workspace / 1e9,
              workspace_at(rows_to) / 1e9, ledger_.available() / 1e9, budget_.sessions_room / 1e9,
              (s.seq() ? s.plan() : parked.plan).size.device / 1e9, seq_rows_before);
  }
  flyx_residency_cost cost{};
  int moved_to = before_experts;
  flyx_memory_info last_verified = held;
  bool residency_known = true;
  bool short_of_room = false;  // the device or the lease ran short of the residency part way
  struct ResidencyStep {
    int rc;
    bool observed;
    bool lease_fits;
    bool unchanged;
    flyx_memory_info after;
  };
  auto set_residency = [&](int experts, flyx_residency_cost* c) {
    flyx_memory_info before{}, after{};
    const bool had_before = api_->memory(bm_, &before) == 0;
    const int rc = api_->set_expert_residency(bm_, experts, c);
    const bool observed = api_->memory(bm_, &after) == 0;
    const bool unchanged = had_before && observed && before.weights == after.weights;
    // The weights' lease, the sessions' room and the K/V's host budget follow the pages (from the load's:
    // plan_follow_weights).  A lease past the budget records the pages anyway: the move undoes.
    bool lease_fits = false;
    if (observed) {
      std::string why;
      lease_fits = plan_follow_weights(after.weights, &why);
      if (!lease_fits)
        log::warn("flyx: the weights' lease after a residency change: %s", why.c_str());
    }
    return ResidencyStep{rc, observed, lease_fits, unchanged, after};
  };
  auto set_experts = [&](int experts) {
    std::lock_guard<std::mutex> lock(plan_mu_);
    dyn_.experts = experts;
  };
  std::string residency_note;
  auto isolate = [&] {
    isolate_plan_residency("request plan isolated: the way back did not verify its residency split" + residency_note);
    s.discard_after_isolation(borrow_.isolated_reason);
    log::error("flyx: %s", borrow_.isolated_reason.c_str());
    out->why = borrow_.isolated_reason;
    return false;
  };
  bool residency_ok = true;
  // The prefill passes' width (set_pass_rows): narrower before the residency (their room for the experts coming back),
  // wider after it (in the room the experts leaving gave).
  double width_spent = 0;  // the move's time changing the passes' width
  auto set_rows = [&](int rows) {
    if (rows <= 0 || rows == prefill_chunk_) return true;
    std::string why;
    const double w0 = os::now_ms();
    const bool done = set_pass_rows(rows, &why);
    width_spent += os::now_ms() - w0;
    if (done) return true;
    residency_note += "; " + why;
    return false;
  };
  const bool narrower = target.rows > 0 && target.rows < prefill_chunk_;
  bool rows_ok = !narrower || set_rows(target.rows);
  if (rows_ok && target.experts != before_experts) {
    const ResidencyStep step = set_residency(target.experts, &cost);
    std::string verification_error;
    const bool landed = step.rc == 0 && step.observed && (cost.pages || step.unchanged) &&
                        plan_verify_residency(target.experts, step.after, before_experts, held, &verification_error);
    residency_ok = landed && step.lease_fits;
    residency_known = residency_ok || (step.unchanged && !cost.pages &&
                                      plan_verify_residency(before_experts, step.after, before_experts, held));
    short_of_room = step.rc == FLYX_ERR_OOM || (step.observed && !step.lease_fits);
    if (step.observed && !step.lease_fits) residency_note = "; the weights' lease found no room for the pages";
    if (residency_ok) {
      moved_to = target.experts;
      last_verified = step.after;
      set_experts(moved_to);
    } else if (step.rc == 0) {
      if (!landed) {
        residency_note += "; residency placement not independently distinguished";
        if (!verification_error.empty()) residency_note += ": " + verification_error;
      }
    } else {
      residency_note += step.rc == 1              ? "; the backend refused the residency (a request open)"
                        : step.rc == 2            ? "; the backend's residency stopped moving: refused, dyn stays on"
                        : step.rc == FLYX_ERR_OOM ? std::string("; short of room part way (") +
                                                       (api_->last_error() ? api_->last_error() : "the device or the host") +
                                                       ")"
                                                 : std::string("; residency: ") +
                                                       (api_->last_error() ? api_->last_error() : "failed");
    }
  }
  // The session in the room left now, its context and switch kept, where that prices as the plan did (within the
  // planner's tie): a residency that took more room than its estimate undoes the move, never leaves the session on
  // less than was chosen.
  if (rows_ok && residency_ok && !narrower) {
    const std::string note = residency_note;
    rows_ok = set_rows(target.rows);
    if (!rows_ok && !in_place && s.seq()) {
      if (prefill_chunk_ == target.rows) {
        // Made, their lease past the ledger's budget beside the session's: the placement below reads the room its
        // sequence leaves (its own lease counted free), and releases it only where that holds the new one.
        residency_note = note;
        rows_ok = true;
      } else {
        // Refused by the device beside the session: its sequence's room can be what they take (the plan counted it
        // free).  It goes, and the passes are asked again.
        s.release_sequence();
        residency_note = note;
        rows_ok = set_rows(target.rows);
      }
    }
  }
  if (rows_ok && residency_ok && in_place && (moved_to > before_experts || prefill_chunk_ > rows_before)) {
    plan::PlanPoint p;
    plan::SessionPlan placed;
    uint64_t room_left = 0;
    rows_ok = plan_candidate(s.plan(), true, moved_to, prefill_chunk_, &p, &placed, &room_left, /*keep=*/true);
    if (!rows_ok) residency_note += "; the move leaves too little room for the planned sessions";
  }
  Session::Relayout r;
  bool ok = in_place && residency_ok && rows_ok;
  if (!in_place && residency_ok && rows_ok) {
    plan::PlanPoint p;
    plan::SessionPlan placed;
    uint64_t room_left = 0;
    plan::LinkModel link;
    {
      std::lock_guard<std::mutex> lock(plan_mu_);
      link = dyn_.link;
    }
    // Where the plan kept the session's placement (other rows, a new sequence), there again; else anew in the room.
    const bool same_place = target.device_positions == now.device_positions && target.copies_host == now.hosted &&
                            target.rows > seq_rows_before;
    // The room as the device has it now (the weights' lease following memory(), the buffers' lease theirs), the new
    // sequence's bill as seq_size gives it at the passes as they are; a session still holding its sequence counts its
    // own lease free, what detaching it gives back.  Its state goes only where the new sequence fits.
    const bool own_held = s.seq() != nullptr;
    const plan::SessionPlan& from = own_held ? s.plan() : parked.plan;
    // What the ledger holds for no other: its budget less the other leases (the session's own counted free where it
    // holds its sequence), as plan_candidate reads it.
    auto room_now = [&] {
      const uint64_t used = ledger_.used(), others = used - std::min(used, own_held ? from.size.device : 0);
      return ledger_.budget() > others ? ledger_.budget() - others : 0;
    };
    auto place = [&] {
      return plan_candidate(from, own_held, moved_to, prefill_chunk_, &p, &placed, &room_left, same_place,
                            /*reallocate=*/true);
    };
    bool fits = place();
    auto rounds_no_slower = [&](const plan::PlanPoint& at) {
      return plan::decode_no_slower(dyn_.shape, target.span.rows, now, at, target.span.begin, from.layout.max_ctx,
                                    link.cold_cost, link.other_cost);
    };
    // Short at the plan's placement: fewer experts a layer, by what the room lacks (the estimates' differences are what
    // the pages give back), the placement measured again there, until it fits.  Each step priced before its pages
    // move: none taken that prices no better than staying, the move undone instead.
    while (!fits && same_place && moved_to > 0 && ledger_.budget()) {
      plan::SessionPlan bill;
      std::string why;
      if (!session_plan(from.layout, &bill, &why)) break;
      // The new sequence, and the load's full session the slot can grow to (plan_candidate keeps that room too).
      const uint64_t need = std::max(bill.size.device, dyn_.planned ? full_session_.size.device : 0);
      const uint64_t room = room_now();
      if (need <= room) break;  // refused for the room the other sessions keep, or the host's
      const uint64_t short_by = need - room;
      const auto at = plan_weights_at(moved_to);
      int e = moved_to - 1;
      for (; e > 0; --e)
        if (const auto w = plan_weights_at(e); at && w && at->first > w->first && at->first - w->first >= short_by)
          break;
      const plan::PlanPoint step_at = plan_point(bill, e);
      // A reply of unknown length is priced at its first round alone: a step whose rounds run slower than where the
      // session was is never taken for it (plan_estimate's rule for an unbounded reply), however its prompt prices.
      if (target.reply_unbounded && !rounds_no_slower(step_at)) break;
      if (plan::request_cost(dyn_.shape, step_at, target.span, link).total() >= stay_ms) break;
      flyx_residency_cost step{};
      const ResidencyStep change = set_residency(e, &step);
      cost.pages += step.pages;
      cost.bytes += step.bytes;
      cost.ms += step.ms;
      if (change.rc != 0 || !change.observed || !change.lease_fits || (!step.pages && !change.unchanged) ||
          !plan_verify_residency(e, change.after, moved_to, last_verified)) {
        residency_known = change.unchanged && !step.pages &&
                          plan_verify_residency(moved_to, change.after, moved_to, last_verified);
        short_of_room = short_of_room || change.rc == FLYX_ERR_OOM || (change.observed && !change.lease_fits);
        residency_note += change.rc == 0
                              ? "; fewer experts for the placement: residency or lease did not verify"
                              : std::string("; fewer experts for the placement: ") +
                                    (api_->last_error() ? api_->last_error() : "refused");
        break;
      }
      moved_to = e;
      last_verified = change.after;
      set_experts(moved_to);
      char text[128];
      std::snprintf(text, sizeof text, "; %d experts a layer: the placement was %.3f GB short", e, short_by / 1e9);
      residency_note += text;
      fits = place();
    }
    if (!fits) {
      flyx_memory_info m{};
      api_->memory(bm_, &m);
      const auto est_now = plan_weights_at(moved_to), est_before = plan_weights_at(before_experts);
      plan::SessionPlan bill_now;
      std::string bill_err;
      if (!session_plan(from.layout, &bill_now, &bill_err)) bill_now = from;
      char text[448];
      std::snprintf(text, sizeof text,
                    " (%.3f GB free for it, the sessions' room %.3f GB; the weights %.3f GB on the device, %.3f GB more "
                    "than at %d experts where %.3f GB was estimated; prefill buffers %.3f GB, %.3f GB estimated; the "
                    "session's bill %.3f GB at %d-row passes, %.3f GB at %d)",
                    room_now() / 1e9, budget_.sessions_room / 1e9,
                    m.weights / 1e9, (double(m.weights) - double(weights_before)) / 1e9, before_experts,
                    est_now && est_before ? (double(est_now->first) - double(est_before->first)) / 1e9 : 0.0,
                    m.workspace / 1e9, workspace_at(prefill_chunk_) / 1e9, bill_now.size.device / 1e9, prefill_chunk_,
                    from.size.device / 1e9, seq_rows_before);
      err = std::string("relayout: the session fits nowhere beside the new split") + text;
    } else if (target.reply_unbounded && !rounds_no_slower(p)) {
      err = "relayout: the split left the session's rounds slower than where it was, for a reply of unknown length (" +
            plan_text(p) + ")";
    } else if (const double ms = plan::request_cost(dyn_.shape, p, target.span, link).total();
               ms > target.request_ms * (1.0 + plan::kJointTie) && ms >= stay_ms) {
      char text[128];
      std::snprintf(text, sizeof text, " prices %.0f ms against the plan's %.0f and %.0f where it was", ms,
                    target.request_ms, stay_ms);
      err = "relayout: the split left the session less room than planned (" + plan_text(p) + text + ")";
    } else {
      // Short of the plan but better than where it was: kept (undone it would pay the move back as well).
      if (ms > target.request_ms * (1.0 + plan::kJointTie)) {
        char text[160];
        std::snprintf(text, sizeof text, "; landed short of the plan: %.0f ms against its %.0f, %.0f where it was", ms,
                      target.request_ms, stay_ms);
        residency_note += text;
      }
      s.release_sequence();
      const double a0 = os::now_ms();
      ok = s.attach(placed, parked, next, &r, &err);
      if (ok) state_ms += os::now_ms() - a0;
    }
  }
  bool undone = false;
  // The residency's own refusal (no error past it): residency_note already says it, the change's why says it once.
  const bool refused_by_residency = !ok && err.empty();
  std::string after_note;  // what the way back said past the residency's refusal
  if (!ok) {
    undone = true;
    const std::string refused =
        !err.empty() ? err : residency_note.rfind("; ", 0) == 0 ? residency_note.substr(2) : residency_note;
    if (prefill_chunk_ > rows_before) set_rows(rows_before);  // narrower first: their room for the experts back
    if (moved_to != before_experts || !residency_known) {
      // Use the original observation to verify the way back, even if the forward call moved only part of a split.
      // An OOM or an actual move back that retained excess bytes can try a lower split, which must also verify.
      constexpr int kSameCountTries = 3;
      for (int e = before_experts, tries = 0; e >= 0;) {
        flyx_residency_cost back{};
        const ResidencyStep step = set_residency(e, &back);
        if (step.rc == 0) {
          if (step.observed && step.lease_fits && plan_verify_residency(e, step.after, before_experts, held)) {
            moved_to = e;
            last_verified = step.after;
            residency_known = true;
            set_experts(moved_to);
            break;
          }
          residency_known = false;
          if (!step.observed || step.unchanged || step.after.weights <= weights_before) break;
          --e;
          tries = 0;
          continue;
        }
        residency_known = residency_known && step.unchanged && !back.pages && step.lease_fits &&
                          plan_verify_residency(moved_to, step.after, moved_to, last_verified);
        if (step.rc > 0) break;
        log::warn("flyx: a request plan's way back to %d experts a layer stopped (%u pages moved): %s", e, back.pages,
                  api_->last_error() ? api_->last_error() : "failed");
        if (step.rc == FLYX_ERR_OOM) {
          if (residency_known) break;
          --e;
          tries = 0;
        } else if (++tries >= kSameCountTries) {
          break;
        }
      }
      if (!residency_known) return isolate();
      residency_note += moved_to == before_experts ? "; the split undone"
                                                    : "; the split undone to " + std::to_string(moved_to);
    }
    // The passes back only where the move widened them: narrower ones serve any session (Session::pass_rows), and
    // widening again could find the room the move's pages took still short.
    if (prefill_chunk_ > rows_before) set_rows(rows_before);
    std::string back_err;
    Session::InitFailure failure = Session::InitFailure::kError;
    if (!s.seq()) ok = s.attach(parked.plan, parked, next, &r, &back_err, &failure);
    // The layout it left refused for the device's room: its bill as Session::init prices it now (the passes and the
    // graphs as they are, which a move and its way back can leave above what it was billed when it was made) past
    // what the ledger holds beside the split it is back at.  Fewer experts a layer until that layout fits, each step
    // the device's own (memory(), the lease following it) and the count from the estimate of what the pages give
    // back: the request is served on the layout it had, rather than the session given up.  A device that refused a
    // sequence its ledger had room for (the driver's own room, WDDM's paging) tells no shortfall: one expert a layer
    // fewer, then the layout asked again.  The split's other refusals (the host's room, the backend's) fall to the
    // placement below.
    while (!s.seq() && moved_to > 0 && ledger_.budget()) {
      plan::SessionPlan bill = parked.plan;
      std::string why;
      if (bill.sizing_epoch != session_bill_epoch_ && !session_plan(parked.plan.layout, &bill, &why)) break;
      const uint64_t room = ledger_.available();
      const bool device_refused = failure == Session::InitFailure::kBackendOom;
      if (bill.size.device <= room && !device_refused) break;  // refused for another reason than the device's room
      const uint64_t short_by = bill.size.device > room ? bill.size.device - room : 0;
      const auto at = plan_weights_at(moved_to);
      int e = moved_to - 1;
      for (; e > 0; --e)
        if (const auto w = plan_weights_at(e); at && w && at->first > w->first && at->first - w->first >= short_by)
          break;
      flyx_residency_cost down{};
      const ResidencyStep step = set_residency(e, &down);
      cost.pages += down.pages;
      cost.bytes += down.bytes;
      cost.ms += down.ms;
      if (step.rc != 0 || !step.observed || !step.lease_fits || (!down.pages && !step.unchanged) ||
          !plan_verify_residency(e, step.after, before_experts, held)) {
        if (!step.unchanged || down.pages || !step.lease_fits ||
            !plan_verify_residency(moved_to, step.after, moved_to, last_verified))
          return isolate();
        back_err += "; fewer experts for the layout it left: residency or lease did not verify";
        break;
      }
      moved_to = e;
      last_verified = step.after;
      set_experts(moved_to);
      back_err.clear();
      ok = s.attach(parked.plan, parked, next, &r, &back_err, &failure);
      if (s.seq()) residency_note += "; the layout it left at " + std::to_string(moved_to) + " experts a layer";
    }
    if (!s.seq()) {
      // The layout it left refused too: keep the most of it the room holds now.
      plan::PlanPoint p;
      plan::SessionPlan placed;
      uint64_t room_left = 0;
      if (plan_candidate(parked.plan, false, moved_to, prefill_chunk_, &p, &placed, &room_left))
        ok = s.attach(placed, parked, next, &r, &back_err);
    }
    if (!s.seq()) {
      s.abandon(parked);
      log::error("flyx: a request plan's move left the session no sequence: %s; %s", refused.c_str(),
                 back_err.c_str());
    }
    err = refused + (back_err.empty() ? "" : "; " + back_err);
    if (refused_by_residency) after_note = back_err;
  }
  const double seconds = (os::now_ms() - t0) / 1000;
  // Where it is now, the move it went for: not chosen again from here (plan_refused).
  if (undone && s.seq()) plan_remember_refused(target, moved_to, prefill_chunk_, s.plan(), short_of_room);
  PlanChange& c = *out;
  c.type = "layout";
  c.from = plan_text(now);
  const plan::PlanPoint landed = s.seq() ? plan_point(s.plan(), moved_to) : now;
  c.to = s.seq() ? plan_text(landed) : "no sequence (" + err + ")";
  c.seconds = seconds;
  c.pages = cost.pages;
  c.bytes = cost.bytes + 2 * r.bytes;
  c.why = why + residency_note;
  if (undone) c.why += refused_by_residency ? (after_note.empty() ? "" : "; " + after_note) : "; " + err;
  if (undone && s.seq() && c.to == c.from) {
    // Back on the plan it had: no change recorded (epoch 0), the request served there, its state prepared again.
    log::warn("flyx: request plan move undone in %.2f s (%u expert pages): %s", seconds, c.pages, c.why.c_str());
    return true;
  }
  if (ok && !undone && moved_to == target.experts && moved_to != before_experts) {
    note_weight_bytes(moved_to, last_verified.weights);
    const auto from = plan_weights_at(before_experts), to = plan_weights_at(moved_to);
    if (from && to && last_verified.weights > weights_before && to->first > from->first) {
      const uint64_t took = last_verified.weights - weights_before, estimated = to->first - from->first;
      std::lock_guard<std::mutex> lock(plan_mu_);
      dyn_.overshoot = std::max(dyn_.overshoot, took - std::min(took, estimated));
    }
    if (opt_.verbose)
      log::info("flyx: request plan move: the weights %.3f GB on the device at %d experts (%+.3f GB)",
                last_verified.weights / 1e9, moved_to, (double(last_verified.weights) - double(weights_before)) / 1e9);
  }
  c.epoch = plan_record(c);
  // The pages it planned (the estimates' difference; plan_weights_at takes plan_mu_ itself).
  const auto from = plan_weights_at(before_experts), to = plan_weights_at(moved_to);
  const uint64_t planned =
      from && to ? (from->first > to->first ? from->first - to->first : to->first - from->first) : cost.bytes;
  {
    std::lock_guard<std::mutex> lock(plan_mu_);
    dyn_.since_switch = 0;
    dyn_.last_direction = moved_to > before_experts ? 1 : moved_to < before_experts ? -1 : dyn_.last_direction;
    // What the move took against its price, each part apart: the state's legs as a transfer rate (bytes each way per
    // ms); the residency change, where it planned pages, by the backend's own time for it against those pages at the
    // seed's rate and fixed time; the rest of the move (sequences made again, graphs captured) as relayout_ms; and the
    // most a width change took as width_ms.  All three move medians follow the recent moves (their lower medians), not
    // the worst one took: a move another program slowed (or the WDDM's paging) priced every later one at it for the
    // rest of the load, and plans stopped moving.
    if (width_spent > 0) dyn_.link.width_ms = std::max(dyn_.link.width_ms, width_spent);
    if (ok && !undone && r.bytes && state_ms > 0) {
      dyn_.state_rate_samples.push_back(2.0 * double(r.bytes) / state_ms);
      while (dyn_.state_rate_samples.size() > kRecentMoves) dyn_.state_rate_samples.pop_front();
      dyn_.link.state_bytes_per_ms = lower_median(dyn_.state_rate_samples);
    }
    if (ok && !undone) {
      note_page_price_locked(planned, cost.ms, plan::page_way(before_experts, moved_to));
      if (!in_place) {
        const double rest = std::max(0.0, seconds * 1000 - cost.ms - width_spent - (r.bytes ? state_ms : 0.0));
        if (dyn_.first_relayout_ms < 0) {
          dyn_.first_relayout_ms = rest;
        } else {
          dyn_.relayout_samples.push_back(rest);
          while (dyn_.relayout_samples.size() > kRecentMoves) dyn_.relayout_samples.pop_front();
        }
        dyn_.link.relayout_ms =
            dyn_.relayout_samples.empty() ? dyn_.first_relayout_ms : lower_median(dyn_.relayout_samples);
      }
      if (plan::use_new_planner() && step4_sink_) {
        const double rest_ms =
            in_place ? 0.0 : std::max(0.0, seconds * 1000.0 - cost.ms - width_spent - (r.bytes ? state_ms : 0.0));
        for (auto& sample : exec::make_relayout_live_samples(r.bytes, state_ms, rest_ms)) {
          exec::record_live_sample(*step4_sink_, std::move(sample));
        }
      }
    }
  }
  log::info("flyx: request plan %llu: %s -> %s in %.2f s (%u expert pages, %.2f GB; %s)",
            static_cast<unsigned long long>(c.epoch), c.from.c_str(), c.to.c_str(), seconds, c.pages, c.bytes / 1e9,
            c.why.c_str());
  return true;
}

namespace {

void rebind_p7_layout_ptrs(flyx_seq_layout* layout, const std::vector<int32_t>& dev_pos,
                           const std::vector<int32_t>& copy_host) {
  if (!layout) return;
  layout->device_positions_per_cache = dev_pos.empty() ? nullptr : dev_pos.data();
  layout->n_device_positions = int32_t(dev_pos.size());
  layout->copy_host_per_cache = copy_host.empty() ? nullptr : copy_host.data();
  layout->n_copy_host = int32_t(copy_host.size());
}

bool same_p7_kv_layout(const flyx_seq_layout& a, const std::vector<int32_t>& a_dev_pos,
                       const std::vector<int32_t>& a_copy_host, const flyx_seq_layout& b,
                       const std::vector<int32_t>& b_dev_pos, const std::vector<int32_t>& b_copy_host) {
  return a.max_ctx == b.max_ctx && a.device_positions == b.device_positions && a.copy_host == b.copy_host &&
         a.strata_from == b.strata_from && a.method == b.method && a.method_arg == b.method_arg &&
         a_dev_pos == b_dev_pos && a_copy_host == b_copy_host;
}

bool decode_observed_order(int abi_order, interfaces::PrefillOrder* out) {
  if (abi_order == FLYX_OBSERVED_ORDER_PASS_BY_PASS) {
    *out = interfaces::PrefillOrder::pass_by_pass;
    return true;
  }
  if (abi_order == FLYX_OBSERVED_ORDER_LAYER_BY_LAYER) {
    *out = interfaces::PrefillOrder::layer_by_layer;
    return true;
  }
  return false;
}

bool decode_observed_cold_path(int abi_cold, interfaces::ColdExpertPath* out) {
  if (abi_cold == FLYX_OBSERVED_COLD_GPU_READS_RAM) {
    *out = interfaces::ColdExpertPath::gpu_reads_ram;
    return true;
  }
  if (abi_cold == FLYX_OBSERVED_COLD_GPU_AND_CPU) {
    *out = interfaces::ColdExpertPath::gpu_and_cpu;
    return true;
  }
  if (abi_cold == FLYX_OBSERVED_COLD_CPU) {
    *out = interfaces::ColdExpertPath::cpu;
    return true;
  }
  return false;
}

// Whether two layer lists keep different expert counts on some layer.
bool resident_counts_differ(const std::vector<plan::LayerResidency>& a, const std::vector<plan::LayerResidency>& b) {
  if (a.size() != b.size()) return true;
  for (size_t l = 0; l < a.size(); ++l)
    if (a[l].resident_experts != b[l].resident_experts) return true;
  return false;
}
// Whether the layers that have routed experts keep different counts of them: the one-count model of the weights
// (plan_verify_residency) then does not describe the split, and the per-layer check (opened_expert_split) does.
bool counts_differ_between_layers(const std::vector<plan::LayerResidency>& layers,
                                  const std::vector<Engine::NewPlannerLayerMeta>& meta) {
  int first = -1;
  for (size_t l = 0; l < layers.size() && l < meta.size(); ++l) {
    if (meta[l].n_experts <= 0) continue;
    const int c = std::min(layers[l].resident_experts, meta[l].n_experts);
    if (first < 0) first = c;
    else if (c != first) return true;
  }
  return false;
}

struct ObservedP7State {
  plan::ChosenCandidate candidate;
  int gpu_layers = 0;
  int gpu_experts_per_layer = 0;
};

std::optional<ObservedP7State> read_observed_p7_candidate(
    const flyx_backend_api* api, flyx_bmodel* bm,
    const std::function<bool(flyx_memory_info*)>& verify_split_fn, int fallback_layers, int fallback_experts,
    interfaces::PrefillOrder fallback_order, interfaces::ColdExpertPath fallback_cold, bool own_row_buffers,
    const std::vector<plan::LayerResidency>& expected_layers_res, const flyx_seq_layout& obs_layout,
    int obs_rows, uint64_t last_backend_epoch, uint64_t* observed_backend_epoch_out,
    const std::optional<std::string>& borrow_target = std::nullopt) {
  flyx_memory_info mi{};
  if (!verify_split_fn(&mi)) return std::nullopt;

  int obs_layers = fallback_layers;
  int obs_experts = fallback_experts;
  interfaces::PrefillOrder obs_order = fallback_order;
  interfaces::ColdExpertPath obs_cold = fallback_cold;
  std::vector<int32_t> split;
  bool split_as_named = false;
  if (flyx_backend_has_opened_placement(api)) {
    flyx_opened_placement op{};
    if (api->opened_placement(bm, &op) != 0) return std::nullopt;
    if (!decode_observed_order(op.prefill_order, &obs_order)) return std::nullopt;
    if (!decode_observed_cold_path(op.cold_path, &obs_cold)) return std::nullopt;
    obs_layers = op.gpu_layers;
    if (api->opened_expert_split && !expected_layers_res.empty()) {
      split.resize(expected_layers_res.size());
      if (api->opened_expert_split(bm, split.data(), uint32_t(split.size())) != 0) return std::nullopt;
      split_as_named = std::equal(split.begin(), split.end(), expected_layers_res.begin(),
                                  [](int32_t count, const auto& expected) {
                                    return count == expected.resident_experts;
                                  });
    }
    if (op.gpu_experts_per_layer >= 0) {
      obs_experts = op.gpu_experts_per_layer;
    } else if (!split.empty()) {
      obs_experts = *std::max_element(split.begin(), split.end());
      if (split_as_named && fallback_experts <= obs_experts) obs_experts = fallback_experts;
    }
    if (observed_backend_epoch_out && op.placement_epoch > last_backend_epoch) {
      *observed_backend_epoch_out = op.placement_epoch;
    }
  }

  ObservedP7State state;
  state.gpu_layers = obs_layers;
  state.gpu_experts_per_layer = obs_experts;
  state.candidate.present = true;
  state.candidate.device_bytes = mi.weights;
  const int placement_layers = split_as_named ? int(split.size()) : obs_layers;
  state.candidate.placement =
      plan::make_uniform_plan(std::max(1, placement_layers), obs_layers > 0, obs_experts, obs_rows, obs_cold,
                              obs_order, own_row_buffers);
  // Keep the verified per-layer placement for the next planner lookup. The aggregate in the quote ID
  // only identifies the reservation; after a loan it cannot stand in for the device's split.
  if (split_as_named && state.candidate.placement.layers.size() == split.size()) {
    for (size_t l = 0; l < split.size(); ++l) {
      state.candidate.placement.layers[l].resident_experts = split[l];
      state.candidate.placement.layers[l].dense_on_device = expected_layers_res[l].dense_on_device;
    }
  }
  state.candidate.candidate_id = plan::format_candidate_id(
      obs_layers, obs_experts, obs_layout.device_positions, obs_layout.copy_host,
      obs_layout.strata_from, obs_order, obs_cold, borrow_target, obs_rows);
  return state;
}

bool observed_candidate_matches(const ObservedP7State& obs, int expected_layers, int expected_experts,
                                int expected_rows, interfaces::PrefillOrder expected_order,
                                interfaces::ColdExpertPath expected_cold, const flyx_seq_layout& obs_layout,
                                const flyx_seq_layout& expected_layout, const std::vector<int32_t>& expected_dev_pos,
                                const std::vector<int32_t>& expected_copy_host) {
  if (!obs.candidate.present) return false;
  if (obs.gpu_layers != expected_layers ||
      obs.gpu_experts_per_layer != expected_experts ||
      (expected_rows > 0 && obs.candidate.placement.rows_per_pass != expected_rows) ||
      obs.candidate.placement.order != expected_order ||
      plan::plan_cold_path(obs.candidate.placement) != expected_cold ||
      obs_layout.device_positions != expected_layout.device_positions ||
      obs_layout.copy_host != expected_layout.copy_host ||
      obs_layout.strata_from != expected_layout.strata_from) {
    return false;
  }
  std::vector<int32_t> obs_dev;
  if (obs_layout.n_device_positions > 0 && obs_layout.device_positions_per_cache) {
    obs_dev.assign(obs_layout.device_positions_per_cache,
                   obs_layout.device_positions_per_cache + obs_layout.n_device_positions);
  }
  if (obs_dev != expected_dev_pos) return false;
  std::vector<int32_t> obs_ch;
  if (obs_layout.n_copy_host > 0 && obs_layout.copy_host_per_cache) {
    obs_ch.assign(obs_layout.copy_host_per_cache,
                  obs_layout.copy_host_per_cache + obs_layout.n_copy_host);
  }
  if (obs_ch != expected_copy_host) return false;
  return true;
}

}  // namespace

plan::MemoryTable::ObservedCandidateSizing Engine::new_planner_observe_post_open_sizing(
    const plan::QuoteRequest& q, const plan::MemoryTable::SizingInputs& inputs,
    std::optional<int> prior_layers, std::optional<int> prior_experts, uint64_t prior_ws,
    bool temporary_row_buffers) const {
  plan::MemoryTable::ObservedCandidateSizing obs_c;
  obs_c.request = q;

  auto observe_single = [&](const plan::QuoteRequest& rq,
                            std::optional<plan::MemoryTable::MainModelMemory>* out_main,
                            std::optional<flyx_seq_size>* out_seq,
                            std::optional<uint64_t>* out_ws) {
    flyx_seq_layout q_layout = rq.layout;
    if (q_layout.max_ctx > 0 && q_layout.device_positions >= q_layout.max_ctx) {
      q_layout.device_positions = INT32_MAX;
    }
    std::vector<int32_t> eff_dev_pos;
    if (!rq.device_positions_per_cache.empty()) {
      eff_dev_pos.reserve(rq.device_positions_per_cache.size());
      for (int32_t dp : rq.device_positions_per_cache) {
        eff_dev_pos.push_back((q_layout.max_ctx > 0 && dp >= q_layout.max_ctx) ? INT32_MAX : dp);
      }
      q_layout.n_device_positions = int32_t(eff_dev_pos.size());
      q_layout.device_positions_per_cache = eff_dev_pos.data();
    } else {
      q_layout.n_device_positions = 0;
      q_layout.device_positions_per_cache = nullptr;
    }
    q_layout.n_copy_host = int32_t(rq.copy_host_per_cache.size());
    q_layout.copy_host_per_cache =
        rq.copy_host_per_cache.empty() ? nullptr : rq.copy_host_per_cache.data();
    if (bm_ && api_ && api_->seq_size) {
      flyx_seq_size sz{};
      if (api_->seq_size(bm_, &q_layout, &sz) == 0) {
        if (sz.device_positions == INT32_MAX && q_layout.max_ctx > 0) {
          sz.device_positions = q_layout.max_ctx;
        }
        *out_seq = sz;
      }
    }

    bool have_est = false;
    flyx_load_estimate est{};
    if (api_ && (api_->estimate_load_layout || api_->estimate_load) && inputs.device_total && model_) {
      const auto counts = new_planner_layer_experts(rq.gpu_experts_per_layer, rq.layer_residency,
                                                      new_planner_.max_experts, new_planner_.layer_meta);
      std::string opts_buf;
      flyx_open_options oo = new_planner_build_open_opts(
          rq.gpu_layers, rq.gpu_experts_per_layer, q_layout.max_ctx, rq.cold_path, rq.order,
          new_planner_.tiers, new_planner_.vdev_abi, new_planner_.vquant_abi, new_planner_.dw_abi,
          new_planner_.open_opts_text, &opts_buf, uint64_t{0});
      if (interfaces::ple_table(file_) && oo.ple_placement == FLYX_PLE_AUTO) oo.ple_placement = FLYX_PLE_HOST;
      const uint64_t free_vram = inputs.device_free.value_or(0);
      const uint64_t total_vram = inputs.device_total.value_or(0);
      if (new_planner_.exact_load && api_->estimate_load_layout) {
        const flyx_open_layout_options exact{oo, counts.data(), uint32_t(counts.size())};
        flyx_dense_stream_estimate dse{};
        // An open model's own pins are in the process's pinned budget the room is read from (what is left of it): a layout
        // of this same model is sized against that room plus the pins the model holds, which the backend counts when it
        // is not given the room. Only a model not yet open (pre-open quotes) is sized against the room it is given.
        const bool model_is_open = bm_ != nullptr && !rq.pre_open;
        const int rc =
            new_planner_.pinned_load && inputs.free_pinned_ram_bytes && api_->estimate_load_layout_with_pinned_room &&
                    !model_is_open
                ? api_->estimate_load_layout_with_pinned_room(
                      &model_->desc(), &exact, free_vram, total_vram, *inputs.free_pinned_ram_bytes, &est, &dse)
                : api_->estimate_load_layout(&model_->desc(), &exact, free_vram, total_vram, &est, &dse);
        have_est = (rc == 0);
      } else if (api_->estimate_load) {
        have_est = (api_->estimate_load(&model_->desc(), &oo, free_vram, total_vram, &est) == 0);
      }
    }

    if (have_est) {
      plan::MemoryTable::MainModelMemory m;
      m.device_bytes = est.weights_bytes;
      m.pinned_ram_bytes = est.offload_pinned_bytes;
      m.pageable_ram_bytes = est.offload_pageable_bytes;
      uint64_t cold_exp_bytes = 0;
      if (new_planner_.table && (m.pinned_ram_bytes || m.pageable_ram_bytes)) {
        for (const auto& en : new_planner_.table->entries()) {
          if (en.kind != plan::MemoryEntry::Kind::moe_expert) continue;
          const int layer_cap =
              (en.layer >= 0 && size_t(en.layer) < rq.layer_residency.size())
                  ? rq.layer_residency[size_t(en.layer)].resident_experts
                  : rq.gpu_experts_per_layer;
          if (en.expert >= layer_cap &&
              cold_exp_bytes <= UINT64_MAX - en.bytes) {
            cold_exp_bytes += en.bytes;
          }
        }
      }
      const uint64_t host_sum =
          m.pinned_ram_bytes > UINT64_MAX - m.pageable_ram_bytes ? UINT64_MAX
                                                                 : m.pinned_ram_bytes + m.pageable_ram_bytes;
      m.cold_expert_ram_bytes = std::min(host_sum, cold_exp_bytes);
      const uint64_t host_general = host_sum - m.cold_expert_ram_bytes;
      if (host_general > 0) {
        using Traffic = plan::MemoryNeeded::CandidateQuote::PcieTraffic;
        using Phase = plan::MemoryNeeded::CandidateQuote::Phase;
        using BytesPer = plan::MemoryNeeded::CandidateQuote::BytesPer;
        using CountedBy = plan::MemoryNeeded::CandidateQuote::BytesCountedBy;
        m.main_model_non_expert_prefill_pcie_traffic =
            Traffic{host_general, Phase::prefill, BytesPer::pass, CountedBy::backend_formula, "", true};
        m.main_model_non_expert_decode_pcie_traffic =
            Traffic{host_general, Phase::decode, BytesPer::round, CountedBy::backend_formula, "", true};
      }
      *out_main = std::move(m);
      const uint64_t raw_ws =
          !est.session_bytes
              ? est.min_runtime_bytes
              : est.prefill_fixed_bytes + uint64_t(std::max(0, rq.rows_per_pass)) * est.prefill_row_bytes;
      *out_ws = raw_ws;
    } else if (bm_ && api_ && api_->memory) {
      flyx_memory_info mi{};
      if (api_->memory(bm_, &mi) == 0) {
        plan::MemoryTable::MainModelMemory m;
        m.device_bytes = mi.weights;
        if (rq.gpu_experts_per_layer != plan::plan_min_resident_experts(new_planner_.active.placement)) {
          if (const auto pw = plan_weights_at(rq.gpu_experts_per_layer)) m.device_bytes = pw->first;
        }
        *out_main = std::move(m);
        const uint64_t ws_est = workspace_at(rq.rows_per_pass);
        *out_ws = ws_est > 0 ? ws_est : mi.workspace;
      }
    }
    if (rq.gpu_layers == new_planner_.gpu_layers) {
      if (const auto workspace = exec::query_prefill_workspace(api_, bm_, rq.rows_per_pass, rq.order)) {
        *out_ws = workspace->workspace_bytes;
      }
    }
  };

  std::optional<plan::MemoryTable::MainModelMemory> dst_main;
  std::optional<flyx_seq_size> dst_seq;
  std::optional<uint64_t> dst_ws;
  observe_single(q, &dst_main, &dst_seq, &dst_ws);
  obs_c.main_model_memory = dst_main;
  obs_c.seq_size = dst_seq;
  obs_c.qsa_host_memory_class = plan::observed_qsa_host_memory_class(backend_name_ == "cuda", obs_c.seq_size);
  if (dst_ws.has_value()) {
    if (prior_ws == UINT64_MAX) {
      obs_c.workspace_quote = uint64_t{0};
    } else if ((q.borrow_target.has_value() && (temporary_row_buffers || q.rows_per_pass > prefill_chunk_)) ||
               q.rows_per_pass > prefill_chunk_) {
      // Section 3 loan or wider stay with own_row_buffers (temporary=1):
      // temporary wide row buffers coexist with the shared workspace until freed,
      // so bill the full temporary workspace. A loan that only drops experts, in passes no wider than the shared
      // workspace and with no row buffers of its own, allocates no workspace.
      obs_c.workspace_quote = *dst_ws;
    } else if (q.rows_per_pass == prefill_chunk_) {
      obs_c.workspace_quote = uint64_t{0};
    } else {
      obs_c.workspace_quote = *dst_ws > prior_ws ? *dst_ws - prior_ws : uint64_t{0};
    }
  }
  obs_c.has_qsa_pcie_traffic_counted_by = true;
  plan::MemoryTable::QsaPcieTrafficCountedBy prov;
  prov.decode_counted_by = plan::MemoryNeeded::CandidateQuote::BytesCountedBy::backend_formula;
  prov.prefill_counted_by = plan::MemoryNeeded::CandidateQuote::BytesCountedBy::backend_formula;
  obs_c.qsa_pcie_traffic_counted_by = prov;

  std::optional<plan::MemoryTable::MainModelMemory> src_main;
  std::optional<flyx_seq_size> src_seq;
  std::optional<uint64_t> src_ws;
  bool same_weights_placed = false;
  if (!q.pre_open && q.current_candidate_id.has_value()) {
    plan::QuoteRequest prior_rq = q;
    if (q.source_layout.has_value()) prior_rq.layout = *q.source_layout;
    if (prior_layers.has_value()) prior_rq.gpu_layers = *prior_layers;
    if (prior_experts.has_value()) prior_rq.gpu_experts_per_layer = *prior_experts;
    prior_rq.rows_per_pass = prefill_chunk_ > 0 ? prefill_chunk_ : q.rows_per_pass;
    prior_rq.current_candidate_id = std::nullopt;
    prior_rq.source_layout = std::nullopt;
    prior_rq.layer_residency = new_planner_.layer_residency;
    // An exact load's layers hold their own counts (the one scalar names only the most any of them keeps).
    if (prior_experts.has_value() && !new_planner_.exact_load) {
      for (size_t l = 0; l < prior_rq.layer_residency.size(); ++l) {
        if (l < new_planner_.layer_meta.size() && new_planner_.layer_meta[l].n_experts > 0) {
          prior_rq.layer_residency[l].resident_experts =
              std::clamp(*prior_experts, 0, new_planner_.layer_meta[l].n_experts);
        }
      }
    }
    // item:373: When source_layout is explicitly set with (0, nullptr), keep scalar broadcast;
    // only fall back to new_planner_.kv_{dev_pos,copy_host} when source_layout itself is absent.
    if (q.source_layout.has_value()) {
      if (q.source_layout->n_device_positions > 0 && q.source_layout->device_positions_per_cache) {
        prior_rq.device_positions_per_cache.assign(
            q.source_layout->device_positions_per_cache,
            q.source_layout->device_positions_per_cache + q.source_layout->n_device_positions);
      } else {
        prior_rq.device_positions_per_cache.clear();
      }
      if (q.source_layout->n_copy_host > 0 && q.source_layout->copy_host_per_cache) {
        prior_rq.copy_host_per_cache.assign(
            q.source_layout->copy_host_per_cache,
            q.source_layout->copy_host_per_cache + q.source_layout->n_copy_host);
      } else {
        prior_rq.copy_host_per_cache.clear();
      }
    } else {
      prior_rq.device_positions_per_cache = new_planner_.kv_dev_pos;
      prior_rq.copy_host_per_cache = new_planner_.kv_copy_host;
    }
    observe_single(prior_rq, &src_main, &src_seq, &src_ws);
    obs_c.prior_main_model_memory = src_main;
    obs_c.prior_seq_size = src_seq;
    // Two layouts that put the same experts and dense layers on the device differ in no weight that moves: what their
    // estimates differ by (the row buffers' pieces, the arena's rounding) is not a move's bytes.
    same_weights_placed = prior_rq.gpu_layers == q.gpu_layers &&
                          prior_rq.layer_residency.size() == q.layer_residency.size() &&
                          !q.layer_residency.empty();
    for (size_t l = 0; same_weights_placed && l < q.layer_residency.size(); ++l) {
      same_weights_placed = prior_rq.layer_residency[l].dense_on_device == q.layer_residency[l].dense_on_device &&
                            prior_rq.layer_residency[l].resident_experts == q.layer_residency[l].resident_experts;
    }
  }

  if (dst_main && src_main) {
    const uint64_t d_w = dst_main->device_bytes;
    const uint64_t s_w = src_main->device_bytes;
    obs_c.move_bytes = std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{
        !same_weights_placed && s_w > d_w ? s_w - d_w : uint64_t{0},
        !same_weights_placed && d_w > s_w ? d_w - s_w : uint64_t{0}};
  } else if (dst_main) {
    obs_c.move_bytes = std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{uint64_t{0}, uint64_t{0}};
  }
  return obs_c;
}

Engine::NewPlannerReplaceResult Engine::plan_replace(Session& s, const NewPlannerReplaceRequest& target) {
  NewPlannerReplaceResult out;
  out.active = new_planner_.active;
  out.published_epoch = new_planner_.epoch;
  out.published_quote_id = new_planner_.quote_id;

  auto trace_status = [&](const char* event_type, const std::string& from_cand, const std::string& reason,
                          const std::string& qid, const std::string& cand_id, uint64_t ep) {
    if (opt_.plan_trace_path.empty()) return;
    trace_plan_event(plan::format_plan_status_trace(event_type, from_cand, cand_id, qid, ep, reason));
  };
  auto reject = [&](const std::string& reason, const std::string& qid = "", const std::string& cid = "") {
    out.status = plan::ApplyStatus::rejected;
    out.reason = reason;
    trace_status("plan_refusal", new_planner_.active.candidate_id, reason, qid, cid, new_planner_.epoch);
    return out;
  };

  if (std::string iso_why; borrow_isolated(&iso_why)) {
    s.discard_after_isolation(iso_why);
    out.status = plan::ApplyStatus::isolated;
    out.reason = iso_why;
    out.active = plan::ChosenCandidate{};
    trace_status("plan_isolated", new_planner_.active.candidate_id, iso_why, "", "", new_planner_.epoch);
    return out;
  }
  if (!new_planner_.initialized || !new_planner_.table || !api_ || !bm_) {
    return reject("new-planner placement state not initialized");
  }
  if (!dyn_.on || !s.seq()) {
    return reject(dyn_.on ? "the session has no sequence" : dyn_.off_why);
  }
  if (borrow_.active.load(std::memory_order_acquire) || borrow_return_due() ||
      borrow_.return_fence_bytes.load(std::memory_order_acquire) > 0) {
    return reject("a prefill borrow still holds the residency");
  }
  if (deferred_return_fence_bytes_.load(std::memory_order_acquire) > 0) {
    return reject("a deferred replacement return is already pending; settle it before replacing");
  }

  std::optional<plan::OffloadPlan> table_picked_plan;
  plan::QuoteRef picked_outward_quote;
  if (target.pick_key.has_value()) {
    if (!new_planner_.single_plan_prices || !new_planner_.single_plan_prices->valid) {
      return reject("PlanPrices lookup requested but single_plan_prices is unavailable");
    }
    plan::PickScratch scratch;
    new_planner_.single_plan_prices->init_scratch(scratch);
    const plan::PickedPlan picked = plan::pick_offload_plan(*new_planner_.single_plan_prices, *target.pick_key, scratch, target.pick_session_kv);
    if (!picked.plan) {
      return reject(std::string("PlanPrices lookup refused: ") + plan::no_plan_reason_name(picked.no_plan));
    }
    table_picked_plan = *picked.plan;
    if (picked.outward_quote) picked_outward_quote = *picked.outward_quote;
    out.picked_plan = *picked.plan;

    const int picked_exp = plan::plan_max_resident_experts(*table_picked_plan);
    const auto picked_cold = plan::plan_cold_path(*table_picked_plan);
    if (target.gpu_experts_per_layer >= 0 && target.gpu_experts_per_layer != picked_exp) {
      return reject("conflicting target override: gpu_experts_per_layer=" +
                    std::to_string(target.gpu_experts_per_layer) +
                    " conflicts with picked PlanPrices experts=" + std::to_string(picked_exp));
    }
    if (target.rows_per_pass > 0 && target.rows_per_pass != table_picked_plan->rows_per_pass) {
      return reject("conflicting target override: rows_per_pass=" + std::to_string(target.rows_per_pass) +
                    " conflicts with picked PlanPrices rows_per_pass=" +
                    std::to_string(table_picked_plan->rows_per_pass));
    }
    if (target.has_order && target.order != table_picked_plan->order) {
      return reject("conflicting target override: order conflicts with picked PlanPrices plan");
    }
    if (target.has_cold_path && target.cold_path != picked_cold) {
      return reject("conflicting target override: cold_path conflicts with picked PlanPrices plan");
    }
    if (target.own_row_buffers && !table_picked_plan->own_row_buffers) {
      return reject("conflicting target override: own_row_buffers conflicts with picked PlanPrices plan");
    }
    if (!target.layer_residency.empty()) {
      for (size_t l = 0; l < target.layer_residency.size(); ++l) {
        if (l < new_planner_.layer_meta.size() && new_planner_.layer_meta[l].n_experts > 0) {
          const int layer_e = (l < table_picked_plan->layers.size()) ? table_picked_plan->layers[l].resident_experts
                                                                     : picked_exp;
          const int exp_e = std::clamp(layer_e, 0, new_planner_.layer_meta[l].n_experts);
          if (target.layer_residency[l].resident_experts != exp_e) {
            return reject("conflicting target override: layer_residency experts conflict with picked PlanPrices plan");
          }
        }
      }
    }
  }

  const int cur_layers = new_planner_.gpu_layers;
  const int cur_experts = plan::plan_min_resident_experts(new_planner_.active.placement);
  const int cur_rows = prefill_chunk_ > 0 ? prefill_chunk_ : new_planner_.active.placement.rows_per_pass;
  const uint64_t cur_ws = workspace_at_.count(cur_rows) ? workspace_at_.at(cur_rows) : budget_.workspace.bytes();

  flyx_seq_layout live_session_layout = s.plan().layout;
  if (live_session_layout.max_ctx <= 0) live_session_layout.max_ctx = opt_.max_ctx;
  std::vector<int32_t> live_session_dev_pos;
  std::vector<int32_t> live_session_copy_host;
  if (live_session_layout.n_device_positions > 0 && live_session_layout.device_positions_per_cache) {
    live_session_dev_pos.assign(live_session_layout.device_positions_per_cache,
                                live_session_layout.device_positions_per_cache +
                                    live_session_layout.n_device_positions);
  }
  if (live_session_layout.n_copy_host > 0 && live_session_layout.copy_host_per_cache) {
    live_session_copy_host.assign(live_session_layout.copy_host_per_cache,
                                  live_session_layout.copy_host_per_cache + live_session_layout.n_copy_host);
  }
  rebind_p7_layout_ptrs(&live_session_layout, live_session_dev_pos, live_session_copy_host);

  flyx_seq_layout dest_layout = target.has_layout ? target.layout : live_session_layout;
  std::vector<int32_t> dest_dev_pos;
  std::vector<int32_t> dest_copy_host;
  if (target.has_layout && dest_layout.n_device_positions > 0 && dest_layout.device_positions_per_cache) {
    dest_dev_pos.assign(dest_layout.device_positions_per_cache,
                        dest_layout.device_positions_per_cache + dest_layout.n_device_positions);
  } else if (!target.has_layout) {
    dest_dev_pos = live_session_dev_pos;
  }
  if (target.has_layout && dest_layout.n_copy_host > 0 && dest_layout.copy_host_per_cache) {
    dest_copy_host.assign(dest_layout.copy_host_per_cache,
                          dest_layout.copy_host_per_cache + dest_layout.n_copy_host);
  } else if (!target.has_layout) {
    dest_copy_host = live_session_copy_host;
  }
  if (dest_layout.max_ctx <= 0) dest_layout.max_ctx = opt_.max_ctx;
  rebind_p7_layout_ptrs(&dest_layout, dest_dev_pos, dest_copy_host);

  const int tgt_layers = target.gpu_layers >= 0 ? target.gpu_layers : cur_layers;
  const int tgt_experts =
      target.gpu_experts_per_layer >= 0
          ? target.gpu_experts_per_layer
          : (table_picked_plan ? plan::plan_max_resident_experts(*table_picked_plan) : cur_experts);
  const int tgt_rows = target.rows_per_pass > 0
                           ? target.rows_per_pass
                           : (table_picked_plan ? table_picked_plan->rows_per_pass : cur_rows);
  const interfaces::PrefillOrder tgt_order =
      target.has_order ? target.order
                       : (table_picked_plan ? table_picked_plan->order : new_planner_.active.placement.order);
  const interfaces::ColdExpertPath tgt_cold =
      target.has_cold_path ? target.cold_path
                           : (table_picked_plan ? plan::plan_cold_path(*table_picked_plan)
                                                : plan::plan_cold_path(new_planner_.active.placement));
  const bool tgt_own_row_buffers =
      table_picked_plan ? table_picked_plan->own_row_buffers : target.own_row_buffers;

  std::vector<plan::LayerResidency> tgt_layer_res =
      !target.layer_residency.empty() ? target.layer_residency : new_planner_.layer_residency;
  // A picked plan whose experts differ between layers names each layer's own count; otherwise the one count says it.
  bool tgt_names_each_layer = !target.layer_residency.empty();
  if (target.layer_residency.empty() && table_picked_plan) {
    if (auto per_layer = new_planner_residency_of_plan(*table_picked_plan); !per_layer.empty()) {
      tgt_layer_res = std::move(per_layer);
      tgt_names_each_layer = true;
    }
  }
  const bool layout_is_live =
      same_p7_kv_layout(dest_layout, dest_dev_pos, dest_copy_host, live_session_layout, live_session_dev_pos,
                        live_session_copy_host) &&
      same_p7_kv_layout(dest_layout, dest_dev_pos, dest_copy_host, new_planner_.current_layout,
                        new_planner_.kv_dev_pos, new_planner_.kv_copy_host);
  if (!tgt_names_each_layer && !tgt_layer_res.empty()) {
    for (int l = 0; l < int(tgt_layer_res.size()); ++l) {
      tgt_layer_res[size_t(l)].dense_on_device = (l < tgt_layers);
      if (l < int(new_planner_.layer_meta.size()) && new_planner_.layer_meta[size_t(l)].n_experts > 0) {
        // A layer an exact load kept whole is mapped to none: its experts stay.
        const int n = new_planner_.layer_meta[size_t(l)].n_experts;
        if (!new_planner_layer_experts_fixed(size_t(l))) {
          // A loan only gives experts up: a layer that holds fewer than the target keeps what it holds.
          const int unit = plan::expert_count_on_unit(tgt_experts, n, new_planner_.layer_meta[size_t(l)].expert_quantum);
          tgt_layer_res[size_t(l)].resident_experts =
              target.borrow_target.has_value()
                  ? std::min(new_planner_.layer_residency[size_t(l)].resident_experts, unit)
                  : unit;
        }
      }
      // Each layer keeps the positions its cache has on the device (the layout's per-cache arrays name them, its scalar
      // is their least) unless the destination layout is another one.
      if (!layout_is_live) tgt_layer_res[size_t(l)].kv_device_positions = dest_layout.device_positions;
    }
  }

  if (tgt_layers != cur_layers) {
    return reject("unsupported axis change: in-session replace cannot change gpu_layers (reopen required)");
  }
  if (tgt_order != new_planner_.active.placement.order) {
    return reject("unsupported axis change: in-session replace cannot change prefill_order (reopen required)");
  }
  if (tgt_cold != plan::plan_cold_path(new_planner_.active.placement)) {
    return reject("unsupported axis change: in-session replace cannot change cold_path (reopen required)");
  }
  if (tgt_layer_res.size() != new_planner_.layer_residency.size()) {
    return reject("unsupported axis change: layer_residency count mismatch");
  }
  for (size_t l = 0; l < tgt_layer_res.size(); ++l) {
    if (tgt_layer_res[l].dense_on_device != new_planner_.layer_residency[l].dense_on_device) {
      return reject(
          "unsupported axis change: in-session replace cannot change per-layer dense residency (reopen required)");
    }
  }
  auto same_kv_with_per_layer = [&]() -> bool {
    if (!same_p7_kv_layout(dest_layout, dest_dev_pos, dest_copy_host, live_session_layout, live_session_dev_pos,
                           live_session_copy_host)) {
      return false;
    }
    if (!same_p7_kv_layout(dest_layout, dest_dev_pos, dest_copy_host, new_planner_.current_layout,
                           new_planner_.kv_dev_pos, new_planner_.kv_copy_host)) {
      return false;
    }
    for (size_t l = 0; l < tgt_layer_res.size(); ++l) {
      if (tgt_layer_res[l].kv_device_positions != new_planner_.layer_residency[l].kv_device_positions) {
        return false;
      }
    }
    return true;
  };
  if (target.borrow_target.has_value()) {
    std::string borrow_err;
    if (!plan::check_borrow_target_for_step_b(target.borrow_target, &borrow_err)) {
      return reject(borrow_err);
    }
    if (!target.move_requested) {
      return reject("loan outward move requires move_requested=true");
    }
    // Layer by layer where the open model's layers hold their own counts (one scalar names only the most any keeps).
    bool grows = tgt_experts > cur_experts;
    if (new_planner_.exact_load && tgt_layer_res.size() == new_planner_.layer_residency.size()) {
      grows = false;
      for (size_t l = 0; l < tgt_layer_res.size(); ++l)
        grows = grows || tgt_layer_res[l].resident_experts > new_planner_.layer_residency[l].resident_experts;
    }
    if (grows) {
      return reject("loan outward move cannot grow experts above current residency");
    }
  }
  const bool loan_temp_plan = target.borrow_target.has_value() && tgt_own_row_buffers;

  if (!target.move_requested) {
    if (!target.in_place) {
      return reject("deferred return requires in_place replacement: settle_replace_return cannot relayout KV");
    }
    if (!same_kv_with_per_layer()) {
      return reject("deferred return cannot change KV layout (scalar or per-cache arrays)");
    }
    if (tgt_rows > 0 && s.seq_rows() > 0 && tgt_rows > s.seq_rows()) {
      return reject("deferred return cannot grow pass rows beyond existing sequence rows");
    }
  }
  if (target.in_place) {
    if (!same_kv_with_per_layer()) {
      return reject("in_place replace cannot change KV layout (scalar or per-cache arrays)");
    }
    if (!loan_temp_plan && tgt_rows > 0 && s.seq_rows() > 0 && tgt_rows > s.seq_rows()) {
      return reject("in_place replace cannot grow pass rows beyond existing sequence rows");
    }
  }

  uint64_t eff_return_bytes = target.return_bytes;
  if (target.borrow_target.has_value() && eff_return_bytes == 0) {
    if (const auto w_cur = plan_weights_at(cur_experts), w_tgt = plan_weights_at(tgt_experts);
        w_cur && w_tgt && w_cur->first > w_tgt->first) {
      eff_return_bytes = w_cur->first - w_tgt->first;
    }
    eff_return_bytes = std::max<uint64_t>(eff_return_bytes, 1);
  }

  plan::QuoteRequest qr;
  qr.layout = dest_layout;
  rebind_p7_layout_ptrs(&qr.layout, dest_dev_pos, dest_copy_host);
  qr.source_layout = live_session_layout;
  rebind_p7_layout_ptrs(&*qr.source_layout, live_session_dev_pos, live_session_copy_host);
  qr.current_candidate_id = new_planner_.active.candidate_id;
  qr.gpu_layers = tgt_layers;
  qr.gpu_experts_per_layer = tgt_experts;
  qr.rows_per_pass = tgt_rows;
  qr.kv_full_precision_rows = dest_layout.strata_from;
  qr.order = tgt_order;
  qr.cold_path = tgt_cold;
  qr.borrow_target = target.borrow_target;
  qr.layer_residency = tgt_layer_res;
  qr.device_positions_per_cache = dest_dev_pos;
  qr.copy_host_per_cache = dest_copy_host;
  qr.committed_sessions = 1;
  qr.pre_open = false;
  qr.return_bytes = eff_return_bytes;

  std::string quote_err;
  const auto quoted = quote_residency_change(
      *new_planner_.table, qr, [&] { return new_planner_live_available(new_planner_.has_device_budget); },
      [&](const auto& inputs) {
        return new_planner_observe_post_open_sizing(qr, inputs, cur_layers, cur_experts, cur_ws, tgt_own_row_buffers);
      }, &quote_err);
  if (!quoted || quoted->candidates.empty()) {
    return reject(quote_err.empty() ? "memory_needed refused replacement quote" : quote_err);
  }
  const plan::MemoryNeeded::CandidateQuote q = quoted->candidates.front();
  if (table_picked_plan.has_value()) {
    if (q.gpu_experts_per_layer != plan::plan_max_resident_experts(*table_picked_plan) ||
        q.rows_per_pass != table_picked_plan->rows_per_pass || q.order != table_picked_plan->order ||
        q.cold_path != plan::plan_cold_path(*table_picked_plan) ||
        (picked_outward_quote.valid() && q.candidate_id != picked_outward_quote.candidate_id)) {
      return reject("fresh L2 quote does not match picked PlanPrices plan", q.quote_id, q.candidate_id);
    }
  }

  auto backend_barrier_ok = [&]() -> bool {
    if (borrow_.isolated.load(std::memory_order_acquire) || borrow_.active.load(std::memory_order_acquire) ||
        borrow_return_due() || borrow_.return_fence_bytes.load(std::memory_order_acquire) > 0 ||
        deferred_return_fence_bytes_.load(std::memory_order_acquire) > 0)
      return false;
    if (generations() > 1) return false;
    return true;
  };
  const bool deferred_return_only = !target.move_requested && target.another_request_open && target.return_bytes > 0;
  const bool boundary_barrier =
      deferred_return_only ? (!borrow_.isolated.load(std::memory_order_acquire) &&
                              !borrow_.active.load(std::memory_order_acquire) && !borrow_return_due() &&
                              borrow_.return_fence_bytes.load(std::memory_order_acquire) == 0 &&
                              deferred_return_fence_bytes_.load(std::memory_order_acquire) == 0)
                           : (!target.another_request_open && backend_barrier_ok());

  {
    const auto chk_b = new_planner_live_available(new_planner_.has_device_budget);
    std::optional<plan::MemoryTable::BoundSizing> chk_sizing;
    if (chk_b) {
      chk_sizing = plan::MemoryTable::BoundSizing{
          chk_b->sizing_inputs(),
          new_planner_observe_post_open_sizing(qr, chk_b->sizing_inputs(), cur_layers, cur_experts, cur_ws, tgt_own_row_buffers)};
    }
    const auto chk_a = new_planner_live_available(new_planner_.has_device_budget);
    std::string chk_err;
    const bool chk_ok = new_planner_.table->check_plan(
        q.quote_version, q.quote_id, boundary_barrier, chk_b, &chk_err, /*is_settle=*/false, eff_return_bytes,
        chk_b && chk_b->free_vram_known ? std::optional<uint64_t>(chk_b->free_vram) : std::nullopt,
        chk_b ? chk_b->pinned_host_budget : std::nullopt,
        chk_b ? chk_b->pageable_host_budget : std::nullopt, std::nullopt,
        chk_a ? &chk_a : nullptr, chk_sizing ? &*chk_sizing : nullptr);
    out.checked_before_move = true;
    if (!chk_ok) return reject(chk_err, q.quote_id, q.candidate_id);
  }

  std::lock_guard<std::mutex> generation_lock(generations_mu_);
  BorrowSessionLocks residency_locks = acquire_borrow_session_locks(true);
  if (std::string iso_why; borrow_isolated(&iso_why)) {
    s.discard_after_isolation(iso_why);
    out.status = plan::ApplyStatus::isolated;
    out.reason = iso_why;
    out.active = plan::ChosenCandidate{};
    trace_status("plan_isolated", new_planner_.active.candidate_id, iso_why, q.quote_id, q.candidate_id,
                 new_planner_.epoch);
    return out;
  }
  if (borrow_.active.load(std::memory_order_acquire) || borrow_return_due() ||
      borrow_.return_fence_bytes.load(std::memory_order_acquire) > 0) {
    return reject("a prefill borrow still holds the residency", q.quote_id, q.candidate_id);
  }
  if (new_planner_.deferred_return.has_value() ||
      deferred_return_fence_bytes_.load(std::memory_order_acquire) > 0) {
    return reject("a deferred replacement return is already pending; settle it before replacing", q.quote_id,
                  q.candidate_id);
  }

  const auto need = q.memory_to_reserve(&quote_err);
  if (!need) return reject(quote_err, q.quote_id, q.candidate_id);

  plan::ChosenCandidate desired;
  desired.present = true;
  desired.candidate_id = q.candidate_id;
  desired.device_bytes = q.device_bytes;
  desired.placement = plan::make_uniform_plan(std::max(1, q.gpu_layers), q.gpu_layers > 0, q.gpu_experts_per_layer,
                                              q.rows_per_pass, q.cold_path, q.order, tgt_own_row_buffers);

  plan::MemoryReservation r;
  r.candidate_id = q.candidate_id;
  r.quote_id = q.quote_id;
  r.quote_version = q.quote_version;
  r.device_bytes = need->device_admission;
  r.pinned_ram_bytes = need->pinned;
  r.pageable_ram_bytes = need->pageable;
  r.return_bytes = std::max(eff_return_bytes, need->return_fence);
  r.committed_sessions = 1;
  r.pre_open = false;
  r.valid = true;

  plan::ApplyRequest areq;
  areq.current = new_planner_.active;
  areq.desired = desired;
  areq.reservation = r;
  areq.quote = q;
  areq.current_epoch = q.quote_version;
  areq.move_requested = target.move_requested;
  areq.quiescent = !target.another_request_open && (generations() <= 1);
  areq.another_request_open = target.another_request_open || (generations() > 1);

  flyx_memory_info held_before{};
  if (api_->memory(bm_, &held_before) != 0) {
    return reject("could not independently observe pre-move memory state", q.quote_id, q.candidate_id);
  }
  auto moved_flag = std::make_shared<bool>(false);
  flyx_plan* loan_lowered_plan = nullptr;
  uint64_t next_backend_epoch = new_planner_.last_backend_epoch;
  std::string move_detail;
  double move_state_ms = 0.0;
  double move_residency_ms = 0.0;
  double move_width_ms = 0.0;
  uint32_t moved_pages = 0;
  Session::Relayout relayout_info;
  const double move_started_ms = os::now_ms();

  auto verify_split_state = [&](int exp_cap, const std::vector<plan::LayerResidency>& layers,
                                const flyx_memory_info& ref_mi, int ref_experts, flyx_memory_info* out_mi,
                                std::string* why) -> bool {
    flyx_memory_info mi{};
    if (api_->memory(bm_, &mi) != 0) {
      if (why) *why = "memory() query failed during residency verification";
      return false;
    }
    if (!counts_differ_between_layers(layers, new_planner_.layer_meta) &&
        !counts_differ_between_layers(new_planner_.layer_residency, new_planner_.layer_meta) &&
        !plan_verify_residency(exp_cap, mi, ref_experts, ref_mi, why))
      return false;
    if (!new_planner_verify_expert_split(exp_cap, layers, why)) return false;
    if (out_mi) *out_mi = mi;
    return true;
  };
  auto read_observed = [&](uint64_t* observed_backend_epoch_out) -> std::optional<ObservedP7State> {
    const flyx_seq_layout& live_layout = s.seq() ? s.plan().layout : dest_layout;
    const int obs_rows = loan_temp_plan ? (loan_lowered_plan ? tgt_rows : cur_rows)
                                        : (prefill_chunk_ > 0 ? prefill_chunk_ : tgt_rows);
    auto split_fn = [&](flyx_memory_info* out_mi) {
      return verify_split_state(tgt_experts, tgt_layer_res, held_before, cur_experts, out_mi, nullptr);
    };
    return read_observed_p7_candidate(api_, bm_, split_fn, tgt_layers, tgt_experts, tgt_order, tgt_cold,
                                      tgt_own_row_buffers, tgt_layer_res, live_layout, obs_rows,
                                      new_planner_.last_backend_epoch, observed_backend_epoch_out,
                                      target.borrow_target);
  };

  plan::ApplyBackend backend;
  backend.memory_table = new_planner_.table.get();
  backend.observe_sizing = [&](const plan::QuoteRequest& rq, const plan::MemoryTable::SizingInputs& si) {
    return new_planner_observe_post_open_sizing(rq, si, cur_layers, cur_experts, cur_ws, tgt_own_row_buffers);
  };
  backend.barrier_held = [&]() -> bool {
    return !areq.another_request_open && backend_barrier_ok();
  };
  backend.verify_old = [&]() -> bool {
    return verify_split_state(cur_experts, new_planner_.layer_residency, held_before, cur_experts, nullptr, nullptr);
  };
  backend.verify_new = [&]() -> bool {
    if (!*moved_flag || !s.seq()) return false;
    const auto obs = read_observed(nullptr);
    return obs && observed_candidate_matches(*obs, tgt_layers, tgt_experts, tgt_rows, tgt_order, tgt_cold,
                                             s.plan().layout, dest_layout, dest_dev_pos, dest_copy_host);
  };
  backend.snapshot = [&]() -> std::optional<plan::ApplyBackend::Snapshot> {
    const auto room = new_planner_live_available(new_planner_.has_device_budget);
    flyx_memory_info mi{};
    if (!room || api_->memory(bm_, &mi) != 0) return std::nullopt;
    plan::ApplyBackend::Snapshot snap;
    if (!*moved_flag) {
      if (!verify_split_state(cur_experts, new_planner_.layer_residency, held_before, cur_experts, nullptr,
                              &move_detail))
        return std::nullopt;
      snap.quote_version = q.quote_version;
      snap.quote_id = q.quote_id;
      snap.candidate = new_planner_.active;
      snap.candidate.device_bytes = mi.weights;
    } else {
      const auto observed = read_observed(&next_backend_epoch);
      if (!observed) {
        snap.candidate.present = false;
      } else {
        const uint64_t delta = next_backend_epoch > new_planner_.last_backend_epoch
                                   ? (next_backend_epoch - new_planner_.last_backend_epoch)
                                   : 1;
        snap.quote_version = q.quote_version + std::max<uint64_t>(1, delta);
        snap.quote_id = q.quote_id;
        snap.candidate = observed->candidate;
      }
    }
    snap.device_free = room->free_vram_known ? std::optional<uint64_t>(room->free_vram) : std::nullopt;
    snap.host_pinned_free = room->pinned_host_budget;
    snap.host_pageable_free = room->pageable_host_budget;
    snap.host_total_free = room->total_host_budget;
    snap.committed_sessions = 1;
    snap.resource_version = room->resource_version;
    snap.device_free_before_reserve = room->device_free_before_reserve;
    snap.device_total = room->device_total;
    snap.disk_staging_budget = room->disk_staging_budget;
    snap.free_pinned_ram_bytes = room->free_pinned_ram_bytes;
    return snap;
  };
  backend.move_with_sizing = [&](const plan::MemoryTable::SizingInputs&) -> int {
    const int seq_rows_before = s.seq_rows();
    const bool same_place =
        same_p7_kv_layout(dest_layout, dest_dev_pos, dest_copy_host, live_session_layout, live_session_dev_pos,
                          live_session_copy_host) &&
        same_p7_kv_layout(dest_layout, dest_dev_pos, dest_copy_host, new_planner_.current_layout,
                          new_planner_.kv_dev_pos, new_planner_.kv_copy_host);
    const bool effective_in_place =
        target.in_place && same_place && (loan_temp_plan || tgt_rows <= 0 || tgt_rows <= seq_rows_before);
    const bool release_first = !effective_in_place && (tgt_experts > cur_experts || tgt_rows < cur_rows);
    Session::Parked parked;
    if (!effective_in_place) {
      const auto rooms = plan::ResidencyFitter::host_rooms(os::host_memory(), opt_.host_reserved,
                                                           opt_.ram_reserve, host_keep_profile_);
      const uint64_t host_room = std::min(rooms.pinned, rooms.pageable);
      std::string save_err;
      const double st0 = os::now_ms();
      const bool saved = release_first ? s.detach(&parked, &save_err, host_room)
                                       : s.save_state(&parked, &save_err, host_room);
      move_state_ms += os::now_ms() - st0;
      if (!saved) {
        move_detail = save_err;
        return 1;
      }
    }

    auto restore_after_failure = [&](const std::string& cause, int moved_so_far,
                                     const flyx_memory_info& ref_mi, int ref_experts) -> int {
      std::string rb_why;
      if (loan_lowered_plan) {
        if (api_ && api_->plan_free) api_->plan_free(loan_lowered_plan);
        loan_lowered_plan = nullptr;
      }
      if (!loan_temp_plan && tgt_rows < cur_rows && prefill_chunk_ != cur_rows) {
        std::string rw;
        (void)set_pass_rows(cur_rows, &rw);
      }
      if ((moved_so_far != cur_experts || resident_counts_differ(tgt_layer_res, new_planner_.layer_residency)) &&
          api_->set_expert_residency) {
        flyx_residency_cost back{};
        const int rrc = new_planner_set_residency(cur_experts, new_planner_.layer_residency, &back);
        if (rrc != 0) {
          if (!effective_in_place && !s.seq()) {
            std::string ae;
            (void)s.attach(parked.plan, parked, target.next_tokens, &relayout_info, &ae);
          }
          move_detail = cause + "; rollback set_expert_residency failed";
          return -1;
        }
        flyx_memory_info rb_mi{};
        if (!verify_split_state(cur_experts, new_planner_.layer_residency, ref_mi, ref_experts, &rb_mi, &rb_why)) {
          move_detail = cause + "; rollback split failed to verify (" + rb_why + ")";
          return -1;
        }
        (void)plan_follow_weights(rb_mi.weights, nullptr);
      }
      if (prefill_chunk_ != cur_rows) {
        std::string rw;
        if (!set_pass_rows(cur_rows, &rw)) {
          move_detail = cause + "; rollback width failed (" + rw + ")";
          return -1;
        }
      }
      if (!effective_in_place && !s.seq()) {
        std::string ae;
        if (!s.attach(parked.plan, parked, target.next_tokens, &relayout_info, &ae)) {
          s.abandon(parked);
          move_detail = cause + "; rollback attach failed (" + ae + ")";
          return -1;
        }
      }
      flyx_memory_info chk{};
      if (!verify_split_state(cur_experts, new_planner_.layer_residency, held_before, cur_experts, &chk, &rb_why)) {
        move_detail = cause + "; post-rollback verification failed (" + rb_why + ")";
        return -1;
      }
      move_detail = cause;
      return 1;
    };

    flyx_memory_info cur_mi = held_before;
    int active_experts = cur_experts;
    const bool narrower = !loan_temp_plan && tgt_rows > 0 && tgt_rows < cur_rows;
    if (narrower) {
      const double w0 = os::now_ms();
      std::string rw;
      const bool w_ok = set_pass_rows(tgt_rows, &rw);
      move_width_ms += os::now_ms() - w0;
      if (!w_ok) return restore_after_failure(rw, active_experts, held_before, cur_experts);
    }

    if (tgt_experts != cur_experts || resident_counts_differ(tgt_layer_res, new_planner_.layer_residency)) {
      if (!api_->set_expert_residency)
        return restore_after_failure("backend lacks set_expert_residency", cur_experts, held_before, cur_experts);
      flyx_residency_cost cost{};
      const int mrc = new_planner_set_residency(tgt_experts, tgt_layer_res, &cost);
      move_residency_ms += cost.ms;
      moved_pages += cost.pages;
      if (mrc > 0) {
        std::string why_open =
            mrc == 1 ? "the backend refused the residency (a request open)"
                     : "the backend's residency stopped moving: refused, dyn stays on";
        return restore_after_failure(why_open, cur_experts, held_before, cur_experts);
      }
      if (mrc != 0) {
        const std::string le = api_->last_error && api_->last_error() ? api_->last_error() : "residency failed";
        return restore_after_failure(le, tgt_experts, held_before, cur_experts);
      }
      flyx_memory_info after_mi{};
      std::string vwhy;
      if (!verify_split_state(tgt_experts, tgt_layer_res, held_before, cur_experts, &after_mi, &vwhy)) {
        return restore_after_failure("landed split verification failed: " + vwhy, tgt_experts, held_before,
                                     cur_experts);
      }
      std::string lease_why;
      if (!plan_follow_weights(after_mi.weights, &lease_why)) {
        return restore_after_failure(lease_why, tgt_experts, held_before, cur_experts);
      }
      cur_mi = after_mi;
      active_experts = tgt_experts;
    }

    if (loan_temp_plan) {
      plan::OffloadPlan loan_offload{};
      if (target.loan_exec_plan.has_value()) {
        loan_offload = *target.loan_exec_plan;
      } else {
        loan_offload = plan::make_uniform_plan(int(new_planner_.layer_meta.size()), true, tgt_experts, tgt_rows,
                                               tgt_cold, tgt_order, true);
      }
      loan_offload.own_row_buffers = true;
      const double w0 = os::now_ms();
      flyx_plan* temp = nullptr;
      const int lrc = model_ ? plan::lower_prefill_with_plan(api_, bm_, *model_, loan_offload, tgt_rows, &temp) : -1;
      move_width_ms += os::now_ms() - w0;
      if (lrc != 0 || !temp) {
        const std::string le =
            api_->last_error && api_->last_error() ? api_->last_error() : "loan temporary wide plan lowering failed";
        return restore_after_failure(le, active_experts, held_before, cur_experts);
      }
      loan_lowered_plan = temp;
    } else if (tgt_rows > cur_rows) {
      const double w0 = os::now_ms();
      std::string rw;
      const bool w_ok = set_pass_rows(tgt_rows, &rw);
      move_width_ms += os::now_ms() - w0;
      if (!w_ok) return restore_after_failure(rw, active_experts, held_before, cur_experts);
    }

    if (!effective_in_place) {
      plan::SessionPlan placed;
      std::string plan_err;
      if (!session_plan(qr.layout, &placed, &plan_err)) {
        return restore_after_failure("session_plan failed: " + plan_err, active_experts, held_before, cur_experts);
      }
      if (s.seq()) s.release_sequence();
      std::string attach_err;
      const double a0 = os::now_ms();
      const bool attached = s.attach(placed, parked, target.next_tokens, &relayout_info, &attach_err);
      if (attached) move_state_ms += os::now_ms() - a0;
      if (!attached || !s.seq()) {
        return restore_after_failure("relayout attach failed: " + attach_err, active_experts, held_before, cur_experts);
      }
    }

    *moved_flag = true;
    return 0;
  };

  const plan::ChosenCandidate from_active = new_planner_.active;
  const std::vector<int32_t> from_kv_dev_pos = new_planner_.kv_dev_pos;
  const std::vector<int32_t> from_kv_copy_host = new_planner_.kv_copy_host;
  const flyx_seq_layout from_layout = new_planner_.current_layout;
  const std::vector<plan::LayerResidency> from_layer_residency = new_planner_.layer_residency;

  const plan::ApplyResult l4 = plan::apply_candidate(areq, backend);
  out.applied_via_l4 = true;
  out.status = l4.status;
  out.reason = move_detail.empty() ? l4.reason : (l4.reason + ": " + move_detail);
  out.return_reserved = l4.return_reserved;

  switch (l4.status) {
    case plan::ApplyStatus::applied: {
      const std::string from_cand_id = from_active.candidate_id;
      new_planner_.table->advance_quote_version();
      new_planner_.active = l4.active;
      new_planner_.gpu_layers = tgt_layers;
      new_planner_.epoch = l4.published_quote_version;
      new_planner_.quote_id = l4.published_quote_id;
      new_planner_.last_backend_epoch = next_backend_epoch;
      new_planner_.kv_dev_pos = std::move(dest_dev_pos);
      new_planner_.kv_copy_host = std::move(dest_copy_host);
      new_planner_.current_layout = dest_layout;
      rebind_p7_layout_ptrs(&new_planner_.current_layout, new_planner_.kv_dev_pos, new_planner_.kv_copy_host);
      new_planner_.layer_residency = tgt_layer_res;
      loaded_layer_residency_ = tgt_layer_res;
      if (api_->memory(bm_, &held_before) == 0) new_planner_.last_verified_memory = held_before;

      if (target.borrow_target.has_value()) {
        // Section 3 loan outward apply: arm deferred_return back to the saved home state
        // so grow-back executes strictly through settle_return (never direct set_expert_residency).
        NewPlannerState::DeferredReturn def;
        def.fence = areq.reservation;
        def.source_quote = q;
        def.target_quote = q;
        def.source_active = l4.active;
        def.target_active = from_active;
        def.source_gpu_layers = tgt_layers;
        def.target_gpu_layers = cur_layers;
        def.source_kv_dev_pos = new_planner_.kv_dev_pos;
        def.source_kv_copy_host = new_planner_.kv_copy_host;
        def.source_layout = new_planner_.current_layout;
        rebind_p7_layout_ptrs(&def.source_layout, def.source_kv_dev_pos, def.source_kv_copy_host);
        def.target_kv_dev_pos = from_kv_dev_pos;
        def.target_kv_copy_host = from_kv_copy_host;
        def.target_layout = from_layout;
        rebind_p7_layout_ptrs(&def.target_layout, def.target_kv_dev_pos, def.target_kv_copy_host);
        def.source_layer_residency = tgt_layer_res;
        def.target_layer_residency = from_layer_residency;
        def.source_rows_per_pass = tgt_rows;
        def.target_rows_per_pass = cur_rows;
        def.target_next_tokens = target.next_tokens;
        def.temp_plan = loan_lowered_plan;
        new_planner_.deferred_return = std::move(def);
        deferred_return_fence_bytes_.store(std::max<uint64_t>(1, areq.reservation.return_bytes),
                                           std::memory_order_release);
        out.return_reserved = true;
        out.loan_plan = loan_lowered_plan;
        loan_lowered_plan = nullptr;
      } else if (loan_lowered_plan) {
        if (api_ && api_->plan_free) api_->plan_free(loan_lowered_plan);
        loan_lowered_plan = nullptr;
      }

      {
        std::lock_guard<std::mutex> lock(plan_mu_);
        dyn_.experts = plan::plan_min_resident_experts(l4.active.placement);
        dyn_.since_switch = 0;
        dyn_.last_direction = dyn_.experts > cur_experts ? 1 : dyn_.experts < cur_experts ? -1 : dyn_.last_direction;
        if (move_width_ms > 0) dyn_.link.width_ms = std::max(dyn_.link.width_ms, move_width_ms);
        if (relayout_info.bytes > 0 && move_state_ms > 0) {
          dyn_.state_rate_samples.push_back(2.0 * double(relayout_info.bytes) / move_state_ms);
          while (dyn_.state_rate_samples.size() > kRecentMoves) dyn_.state_rate_samples.pop_front();
          dyn_.link.state_bytes_per_ms = lower_median(dyn_.state_rate_samples);
        }
        const double total_ms = os::now_ms() - move_started_ms;
        if (!target.in_place && total_ms > 0) {
          const double rest = std::max<double>(0.0, total_ms - move_residency_ms - move_width_ms -
                                                        (relayout_info.bytes ? move_state_ms : 0.0));
          if (dyn_.first_relayout_ms < 0) {
            dyn_.first_relayout_ms = rest;
          } else {
            dyn_.relayout_samples.push_back(rest);
            while (dyn_.relayout_samples.size() > kRecentMoves) dyn_.relayout_samples.pop_front();
          }
          dyn_.link.relayout_ms =
              dyn_.relayout_samples.empty() ? dyn_.first_relayout_ms : lower_median(dyn_.relayout_samples);
        }
      }
      if (plan::plan_min_resident_experts(l4.active.placement) != cur_experts) {
        note_weight_bytes(plan::plan_min_resident_experts(l4.active.placement), l4.active.device_bytes);
      }
      advance_shadow_version(true);
      out.moved = *moved_flag;
      out.relayout_moved = relayout_info.moved;
      out.relayout_bytes = relayout_info.bytes;
      out.active = l4.active;
      out.published_epoch = l4.published_quote_version;
      out.published_quote_id = l4.published_quote_id;
      trace_status("plan_move", from_cand_id, out.reason, out.published_quote_id, out.active.candidate_id,
                   out.published_epoch);
      break;
    }
    case plan::ApplyStatus::rejected: {
      if (loan_lowered_plan) {
        if (api_ && api_->plan_free) api_->plan_free(loan_lowered_plan);
        loan_lowered_plan = nullptr;
      }
      out.active = new_planner_.active;
      out.published_epoch = new_planner_.epoch;
      out.published_quote_id = new_planner_.quote_id;
      out.moved = false;
      trace_status("plan_refusal", new_planner_.active.candidate_id, out.reason, q.quote_id, q.candidate_id,
                   new_planner_.epoch);
      break;
    }
    case plan::ApplyStatus::return_later: {
      if (loan_lowered_plan) {
        if (api_ && api_->plan_free) api_->plan_free(loan_lowered_plan);
        loan_lowered_plan = nullptr;
      }
      NewPlannerState::DeferredReturn def;
      def.fence = areq.reservation;
      def.source_quote = q;
      def.target_quote = q;
      def.source_active = new_planner_.active;
      def.target_active = desired;
      def.source_gpu_layers = cur_layers;
      def.target_gpu_layers = tgt_layers;
      def.source_kv_dev_pos = new_planner_.kv_dev_pos;
      def.source_kv_copy_host = new_planner_.kv_copy_host;
      def.source_layout = new_planner_.current_layout;
      rebind_p7_layout_ptrs(&def.source_layout, def.source_kv_dev_pos, def.source_kv_copy_host);
      def.target_kv_dev_pos = dest_dev_pos;
      def.target_kv_copy_host = dest_copy_host;
      def.target_layout = dest_layout;
      rebind_p7_layout_ptrs(&def.target_layout, def.target_kv_dev_pos, def.target_kv_copy_host);
      def.source_layer_residency = new_planner_.layer_residency;
      def.target_layer_residency = tgt_layer_res;
      def.source_rows_per_pass = cur_rows;
      def.target_rows_per_pass = tgt_rows;
      def.target_next_tokens = target.next_tokens;
      new_planner_.deferred_return = std::move(def);
      deferred_return_fence_bytes_.store(areq.reservation.return_bytes, std::memory_order_release);
      out.active = new_planner_.active;
      out.published_epoch = new_planner_.epoch;
      out.published_quote_id = new_planner_.quote_id;
      out.moved = false;
      out.return_reserved = true;
      trace_status("plan_defer", new_planner_.active.candidate_id, out.reason, q.quote_id, q.candidate_id,
                   new_planner_.epoch);
      break;
    }
    case plan::ApplyStatus::isolated: {
      if (loan_lowered_plan) {
        if (api_ && api_->plan_free) api_->plan_free(loan_lowered_plan);
        loan_lowered_plan = nullptr;
      }
      const std::string from_cand_id = new_planner_.active.candidate_id;
      isolate_plan_residency("request plan isolated: " + out.reason);
      s.discard_after_isolation(borrow_.isolated_reason);
      new_planner_.active.present = false;
      out.active = plan::ChosenCandidate{};
      out.moved = false;
      trace_status("plan_isolated", from_cand_id, out.reason, q.quote_id, q.candidate_id, new_planner_.epoch);
      break;
    }
  }
  return out;
}

Engine::NewPlannerReplaceResult Engine::settle_replace_return(bool another_request_open) {
  NewPlannerReplaceResult out;
  out.active = new_planner_.active;
  out.published_epoch = new_planner_.epoch;
  out.published_quote_id = new_planner_.quote_id;
  auto trace_status = [&](const char* event_type, const std::string& from_cand, const std::string& reason,
                          const std::string& qid, const std::string& cand_id, uint64_t ep) {
    if (opt_.plan_trace_path.empty()) return;
    trace_plan_event(plan::format_plan_status_trace(event_type, from_cand, cand_id, qid, ep, reason));
  };
  if (std::string iso_why; borrow_isolated(&iso_why)) {
    out.status = plan::ApplyStatus::isolated;
    out.reason = iso_why;
    out.active = plan::ChosenCandidate{};
    trace_status("plan_isolated", new_planner_.active.candidate_id, iso_why, "", "", new_planner_.epoch);
    return out;
  }
  if (!new_planner_.initialized || !new_planner_.table || !api_ || !bm_ ||
      deferred_return_fence_bytes_.load(std::memory_order_acquire) == 0) {
    out.status = plan::ApplyStatus::rejected;
    out.reason = "no deferred replacement return fence to settle";
    return out;
  }

  std::lock_guard<std::mutex> generation_lock(generations_mu_);
  BorrowSessionLocks residency_locks = acquire_borrow_session_locks(true);
  out.active = new_planner_.active;
  out.published_epoch = new_planner_.epoch;
  out.published_quote_id = new_planner_.quote_id;
  if (std::string iso_why; borrow_isolated(&iso_why)) {
    out.status = plan::ApplyStatus::isolated;
    out.reason = iso_why;
    out.active = plan::ChosenCandidate{};
    trace_status("plan_isolated", new_planner_.active.candidate_id, iso_why, "", "", new_planner_.epoch);
    return out;
  }
  if (!new_planner_.deferred_return.has_value()) {
    out.status = plan::ApplyStatus::rejected;
    out.reason = "no deferred replacement return fence to settle";
    return out;
  }

  // Section 3 loan settle: free temporary wide row buffers BEFORE taking the live
  // VRAM snapshot and running settle_return so grow-back sees the reclaimed headroom.
  if (new_planner_.deferred_return->temp_plan) {
    if (api_ && api_->plan_free) api_->plan_free(new_planner_.deferred_return->temp_plan);
    new_planner_.deferred_return->temp_plan = nullptr;
  }

  const NewPlannerState::DeferredReturn def = *new_planner_.deferred_return;
  const plan::MemoryReservation& fence = def.fence;
  const int cur_layers = new_planner_.gpu_layers;
  const int cur_experts = plan::plan_min_resident_experts(new_planner_.active.placement);
  const int cur_rows = prefill_chunk_ > 0 ? prefill_chunk_ : new_planner_.active.placement.rows_per_pass;
  const interfaces::PrefillOrder cur_order = new_planner_.active.placement.order;
  const interfaces::ColdExpertPath cur_cold = plan::plan_cold_path(new_planner_.active.placement);
  const int tgt_layers = def.target_gpu_layers;
  const int tgt_experts = plan::plan_min_resident_experts(def.target_active.placement);
  const int tgt_rows = def.target_rows_per_pass > 0 ? def.target_rows_per_pass : cur_rows;
  const interfaces::PrefillOrder tgt_order = def.target_active.placement.order;
  const interfaces::ColdExpertPath tgt_cold = plan::plan_cold_path(def.target_active.placement);
  const bool tgt_own_row_buffers = def.target_active.placement.own_row_buffers;
  flyx_seq_layout src_layout = new_planner_.current_layout;
  rebind_p7_layout_ptrs(&src_layout, new_planner_.kv_dev_pos, new_planner_.kv_copy_host);
  flyx_seq_layout tgt_layout = def.target_layout;
  rebind_p7_layout_ptrs(&tgt_layout, def.target_kv_dev_pos, def.target_kv_copy_host);

  auto reject_settle_unexecutable = [&](const std::string& reason) -> NewPlannerReplaceResult {
    out.status = plan::ApplyStatus::rejected;
    out.reason = reason;
    out.return_reserved = true;
    trace_status("plan_refusal", new_planner_.active.candidate_id, reason, def.target_quote.quote_id,
                 def.target_active.candidate_id, new_planner_.epoch);
    return out;
  };
  if (tgt_layers != cur_layers || tgt_order != cur_order || tgt_cold != cur_cold ||
      def.target_layer_residency.size() != new_planner_.layer_residency.size()) {
    return reject_settle_unexecutable(
        "deferred return target changes non-expert axes that settle_replace_return cannot execute");
  }
  if (!same_p7_kv_layout(tgt_layout, def.target_kv_dev_pos, def.target_kv_copy_host, src_layout,
                         new_planner_.kv_dev_pos, new_planner_.kv_copy_host)) {
    return reject_settle_unexecutable(
        "deferred return target changes KV layout that settle_replace_return cannot execute or verify");
  }
  for (size_t l = 0; l < def.target_layer_residency.size(); ++l) {
    if (def.target_layer_residency[l].dense_on_device != new_planner_.layer_residency[l].dense_on_device ||
        def.target_layer_residency[l].kv_device_positions != new_planner_.layer_residency[l].kv_device_positions) {
      return reject_settle_unexecutable(
          "deferred return target changes per-layer dense or KV residency that settle_replace_return cannot execute");
    }
  }

  plan::QuoteRequest qr;
  qr.layout = tgt_layout;
  qr.source_layout = src_layout;
  qr.current_candidate_id = new_planner_.active.candidate_id;
  qr.gpu_layers = tgt_layers;
  qr.gpu_experts_per_layer = tgt_experts;
  qr.rows_per_pass = tgt_rows;
  qr.kv_full_precision_rows = tgt_layout.strata_from;
  qr.order = tgt_order;
  qr.cold_path = tgt_cold;
  qr.layer_residency = def.target_layer_residency;
  qr.device_positions_per_cache = def.target_kv_dev_pos;
  qr.copy_host_per_cache = def.target_kv_copy_host;
  qr.committed_sessions = 1;
  qr.pre_open = false;
  qr.return_bytes = fence.return_bytes;

  const uint64_t prior_ws =
      (tgt_rows == cur_rows) ? UINT64_MAX
                             : (workspace_at_.count(cur_rows) ? workspace_at_.at(cur_rows) : budget_.workspace.bytes());
  new_planner_.table->advance_quote_version();
  std::string qerr;
  const auto quoted = quote_residency_change(
      *new_planner_.table, qr, [&] { return new_planner_live_available(new_planner_.has_device_budget); },
      [&](const auto& inputs) { return new_planner_observe_post_open_sizing(qr, inputs, cur_layers, cur_experts, prior_ws); },
      &qerr);
  if (!quoted || quoted->candidates.empty()) {
    return reject_settle_unexecutable(qerr.empty() ? "memory_needed refused return quote" : qerr);
  }
  const plan::MemoryNeeded::CandidateQuote sq = quoted->candidates.front();
  const auto need = sq.memory_to_reserve(&qerr);
  if (!need) {
    out.status = plan::ApplyStatus::rejected;
    out.reason = qerr;
    return out;
  }

  plan::ApplyRequest areq;
  areq.current = new_planner_.active;
  areq.desired = def.target_active;
  areq.desired.candidate_id = sq.candidate_id;
  areq.desired.device_bytes = sq.device_bytes;
  areq.reservation.candidate_id = sq.candidate_id;
  areq.reservation.quote_id = sq.quote_id;
  areq.reservation.quote_version = sq.quote_version;
  areq.reservation.device_bytes = need->device_admission;
  areq.reservation.pinned_ram_bytes = need->pinned;
  areq.reservation.pageable_ram_bytes = need->pageable;
  areq.reservation.return_bytes = std::max<uint64_t>(1, fence.return_bytes);
  areq.reservation.committed_sessions = 1;
  areq.reservation.pre_open = false;
  areq.reservation.valid = true;
  areq.quote = sq;
  areq.current_epoch = sq.quote_version;
  areq.move_requested = false;
  areq.quiescent = !another_request_open && (generations() <= 1);
  areq.another_request_open = another_request_open || (generations() > 1);

  flyx_memory_info held_before{};
  if (api_->memory(bm_, &held_before) != 0) {
    out.status = plan::ApplyStatus::rejected;
    out.reason = "could not observe pre-settle memory";
    return out;
  }
  auto moved_flag = std::make_shared<bool>(false);
  uint64_t next_backend_epoch = new_planner_.last_backend_epoch;

  auto read_settle_target = [&](uint64_t* observed_backend_epoch_out) -> std::optional<ObservedP7State> {
    const int obs_rows = prefill_chunk_ > 0 ? prefill_chunk_ : cur_rows;
    auto split_fn = [&](flyx_memory_info* out_mi) {
      flyx_memory_info mi{};
      if (api_->memory(bm_, &mi) != 0 ||
          (!counts_differ_between_layers(def.target_layer_residency, new_planner_.layer_meta) &&
           !counts_differ_between_layers(new_planner_.layer_residency, new_planner_.layer_meta) &&
           !plan_verify_residency(tgt_experts, mi, cur_experts, held_before)) ||
          !new_planner_verify_expert_split(tgt_experts, def.target_layer_residency, nullptr)) {
        return false;
      }
      if (out_mi) *out_mi = mi;
      return true;
    };
    return read_observed_p7_candidate(api_, bm_, split_fn, cur_layers, tgt_experts, cur_order, cur_cold,
                                      tgt_own_row_buffers, def.target_layer_residency, src_layout, obs_rows,
                                      new_planner_.last_backend_epoch, observed_backend_epoch_out);
  };

  plan::ApplyBackend backend;
  backend.memory_table = new_planner_.table.get();
  backend.observe_sizing = [&](const plan::QuoteRequest& rq, const plan::MemoryTable::SizingInputs& si) {
    return new_planner_observe_post_open_sizing(rq, si, cur_layers, cur_experts, prior_ws);
  };
  backend.barrier_held = [&]() -> bool {
    return !areq.another_request_open && !borrow_.isolated.load(std::memory_order_acquire) && generations() <= 1;
  };
  backend.verify_old = [&]() -> bool {
    flyx_memory_info mi{};
    return api_->memory(bm_, &mi) == 0 && plan_verify_residency(cur_experts, mi, cur_experts, held_before) &&
           new_planner_verify_expert_split(cur_experts, new_planner_.layer_residency, nullptr);
  };
  backend.verify_new = [&]() -> bool {
    if (!*moved_flag) return false;
    const auto obs = read_settle_target(nullptr);
    return obs && observed_candidate_matches(*obs, tgt_layers, tgt_experts, tgt_rows, tgt_order, tgt_cold,
                                             src_layout, tgt_layout, def.target_kv_dev_pos, def.target_kv_copy_host);
  };
  backend.snapshot = [&]() -> std::optional<plan::ApplyBackend::Snapshot> {
    const auto room = new_planner_live_available(new_planner_.has_device_budget);
    flyx_memory_info mi{};
    if (!room || api_->memory(bm_, &mi) != 0) return std::nullopt;
    plan::ApplyBackend::Snapshot snap;
    if (!*moved_flag) {
      snap.quote_version = sq.quote_version;
      snap.quote_id = sq.quote_id;
      snap.candidate = new_planner_.active;
      snap.candidate.device_bytes = mi.weights;
    } else {
      const auto observed = read_settle_target(&next_backend_epoch);
      if (!observed) {
        snap.candidate.present = false;
      } else {
        const uint64_t delta = next_backend_epoch > new_planner_.last_backend_epoch
                                   ? (next_backend_epoch - new_planner_.last_backend_epoch)
                                   : 1;
        snap.quote_version = sq.quote_version + std::max<uint64_t>(1, delta);
        snap.quote_id = sq.quote_id;
        snap.candidate = observed->candidate;
      }
    }
    snap.device_free = room->free_vram_known ? std::optional<uint64_t>(room->free_vram) : std::nullopt;
    snap.host_pinned_free = room->pinned_host_budget;
    snap.host_pageable_free = room->pageable_host_budget;
    snap.host_total_free = room->total_host_budget;
    snap.committed_sessions = 1;
    snap.resource_version = room->resource_version;
    snap.device_free_before_reserve = room->device_free_before_reserve;
    snap.device_total = room->device_total;
    snap.disk_staging_budget = room->disk_staging_budget;
    snap.free_pinned_ram_bytes = room->free_pinned_ram_bytes;
    return snap;
  };
  backend.move = [&]() -> int {
    if (another_request_open || generations() > 1) return 1;
    if (tgt_rows > 0 && tgt_rows < cur_rows) {
      std::string rw;
      if (!set_pass_rows(tgt_rows, &rw)) return 1;
    }
    if (tgt_experts != cur_experts || resident_counts_differ(def.target_layer_residency, new_planner_.layer_residency)) {
      if (!api_->set_expert_residency) return -1;
      flyx_residency_cost rc_cost{};
      const int rc = new_planner_set_residency(tgt_experts, def.target_layer_residency, &rc_cost);
      if (rc == 1 || rc == 2) {
        if (prefill_chunk_ != cur_rows) {
          std::string rw;
          (void)set_pass_rows(cur_rows, &rw);
        }
        return 1;
      }
      if (rc != 0) return rc;
      flyx_memory_info after_mi{};
      if (api_->memory(bm_, &after_mi) == 0) (void)plan_follow_weights(after_mi.weights, nullptr);
    }
    if (tgt_rows > cur_rows) {
      std::string rw;
      if (!set_pass_rows(tgt_rows, &rw)) return -1;
    }
    const auto landed = read_settle_target(nullptr);
    if (!landed || !observed_candidate_matches(*landed, tgt_layers, tgt_experts, tgt_rows, tgt_order, tgt_cold,
                                               src_layout, tgt_layout, def.target_kv_dev_pos, def.target_kv_copy_host)) {
      return -1;
    }
    *moved_flag = true;
    return 0;
  };

  const plan::ApplyResult l4 = plan::settle_return(areq, backend);
  out.applied_via_l4 = true;
  out.status = l4.status;
  out.reason = l4.reason;
  out.return_reserved = l4.return_reserved;
  if (l4.status == plan::ApplyStatus::applied) {
    const std::string from_cand_id = new_planner_.active.candidate_id;
    new_planner_.table->advance_quote_version();
    new_planner_.active = l4.active;
    new_planner_.gpu_layers = tgt_layers;
    new_planner_.epoch = l4.published_quote_version;
    new_planner_.quote_id = l4.published_quote_id;
    new_planner_.last_backend_epoch = next_backend_epoch;
    new_planner_.kv_dev_pos = def.target_kv_dev_pos;
    new_planner_.kv_copy_host = def.target_kv_copy_host;
    new_planner_.current_layout = def.target_layout;
    rebind_p7_layout_ptrs(&new_planner_.current_layout, new_planner_.kv_dev_pos, new_planner_.kv_copy_host);
    new_planner_.layer_residency = def.target_layer_residency;
    loaded_layer_residency_ = def.target_layer_residency;
    new_planner_.deferred_return.reset();
    deferred_return_fence_bytes_.store(0, std::memory_order_release);
    if (api_->memory(bm_, &held_before) == 0) {
      new_planner_.last_verified_memory = held_before;
      if (plan::plan_min_resident_experts(l4.active.placement) != cur_experts) {
        note_weight_bytes(plan::plan_min_resident_experts(l4.active.placement), l4.active.device_bytes);
      }
    }
    {
      std::lock_guard<std::mutex> lock(plan_mu_);
      dyn_.experts = plan::plan_min_resident_experts(l4.active.placement);
      dyn_.since_switch = 0;
      dyn_.last_direction = dyn_.experts > cur_experts ? 1 : dyn_.experts < cur_experts ? -1 : dyn_.last_direction;
    }
    advance_shadow_version(true);
    out.moved = *moved_flag;
    out.active = l4.active;
    out.published_epoch = l4.published_quote_version;
    out.published_quote_id = l4.published_quote_id;
    trace_status("plan_settle", from_cand_id, out.reason, out.published_quote_id, out.active.candidate_id,
                 out.published_epoch);
  } else if (l4.status == plan::ApplyStatus::return_later) {
    trace_status("plan_defer", new_planner_.active.candidate_id, out.reason, sq.quote_id, sq.candidate_id,
                 new_planner_.epoch);
  } else if (l4.status == plan::ApplyStatus::isolated) {
    const std::string from_cand_id = new_planner_.active.candidate_id;
    isolate_plan_residency("request plan settle isolated: " + out.reason);
    new_planner_.active.present = false;
    out.active = plan::ChosenCandidate{};
    trace_status("plan_isolated", from_cand_id, out.reason, sq.quote_id, sq.candidate_id, new_planner_.epoch);
  } else {
    trace_status("plan_refusal", new_planner_.active.candidate_id, out.reason, sq.quote_id, sq.candidate_id,
                 new_planner_.epoch);
  }
  return out;
}

void Engine::plan_remember_refused(const PlanEstimate& target, int from_experts, int from_rows,
                                   const plan::SessionPlan& session, bool short_of_room) {
  const plan::PlanPoint at = plan_point(session, from_experts);
  DynamicPlans::Refused f;
  f.experts = target.experts;
  f.rows = target.rows > 0 ? target.rows : from_rows;
  f.to_positions = target.device_positions;
  f.to_hosted = target.copies_host;
  f.from_experts = from_experts;
  f.from_rows = from_rows;
  f.positions = at.device_positions;
  f.hosted = at.hosted;
  f.available = ledger_.available();
  f.short_of_room = short_of_room;
  f.sessions_host = host_ledger_.used();
  std::lock_guard<std::mutex> lock(plan_mu_);
  dyn_.refused.push_front(f);
  if (dyn_.refused.size() > kRefusedMoves) dyn_.refused.pop_back();
}

void Engine::plan_observe(const PlanFacts& ran, int reused, int prompt, int output, const flyx_usage& usage) {
  if (!dyn_.on) return;
  std::lock_guard<std::mutex> lock(plan_mu_);
  plan::RequestSpan span;
  span.reused = std::clamp(reused, 0, prompt);
  span.begin = prompt;
  span.end = prompt + std::max(0, output);
  span.chunk = prefill_chunk_;
  span.rows = std::max(1, int(std::lround(dyn_.rows)));
  span.tokens_per_round = dyn_.tokens_per_round;
  dyn_.recent.push_front(span);
  while (dyn_.recent.size() > kRecentRequests) dyn_.recent.pop_back();
  dyn_.output_ewma = dyn_.output_ewma > 0 ? (1 - kObserved) * dyn_.output_ewma + kObserved * output : output;
  ++dyn_.since_switch;
  if (usage.rounds <= 0) return;
  const double per_round = double(std::max(1, usage.new_tokens)) / usage.rounds;
  const double rows = 1.0 + double(usage.drafted) / usage.rounds;
  dyn_.tokens_per_round = (1 - kObserved) * dyn_.tokens_per_round + kObserved * per_round;
  dyn_.rows = (1 - kObserved) * dyn_.rows + kObserved * rows;
  // The rounds' costs (plan::fit_rounds): the request's mean round against its uniform cold reads and its other reads at
  // the link's rate, fitted over the recent requests' rounds.
  if (usage.rounds < kLeastLearnRounds || usage.decode_ms <= 0 || ran.experts < 0) return;
  const double rate = dyn_.link.bytes_per_ms > 0 ? dyn_.link.bytes_per_ms : plan::kDefaultLinkBytesPerMs;
  const plan::PlanPoint point{ran.experts, std::min(ran.layout.device_positions, ran.layout.max_ctx),
                              std::min(ran.layout.copy_host, ran.copies), ran.strata_from, ran.rows, ran.qsa_round,
                              ran.qsa_prompt, ran.layout.max_ctx};
  const int at = prompt + std::max(0, output) / 2;
  const int r = std::max(1, int(std::lround(rows)));
  const plan::RoundSample sample{usage.decode_ms / usage.rounds,
                                 plan::round_cold_bytes(dyn_.shape, r, ran.experts) / rate,
                                 plan::round_link_bytes(dyn_.shape, r, point, at, 0.0) / rate};
  if (sample.cold_ms <= 0 && sample.other_ms <= 0) return;  // nothing read over the link: nothing to learn
  dyn_.rounds.push_front(sample);
  while (dyn_.rounds.size() > kRoundSamples) dyn_.rounds.pop_back();
  const std::vector<plan::RoundSample> samples(dyn_.rounds.begin(), dyn_.rounds.end());
  const plan::RoundFit fit = plan::fit_rounds(samples.data(), int(samples.size()));
  dyn_.link.cold_cost = fit.cold;
  dyn_.link.other_cost = fit.other;
}

uint64_t Engine::borrow_workspace_at(int rows) const {
  // A temporary plan's own buffers, in the order widen_prefill takes a width's workspace in: as a temporary plan of
  // these rows took them (the load's pass probe, a borrow's lowering), else on the line through the widths that were
  // measured, else the load estimate's line, else the load's shared workspace scaled to the rows.
  if (rows <= 0) return 0;
  std::vector<std::pair<double, double>> measured;
  {
    std::lock_guard<std::mutex> lock(plan_mu_);
    if (const auto it = dyn_.borrow_ws_at.find(rows); it != dyn_.borrow_ws_at.end()) return it->second;
    for (const auto& [r, b] : dyn_.borrow_ws_at) measured.emplace_back(double(r), double(b));
  }
  if (!measured.empty()) {
    const plan::CostLine line = plan::fit_cost_line(measured);
    if (const double b = line.at(double(rows)); b > 0) {
      if (b >= double(UINT64_MAX)) return UINT64_MAX;
      return uint64_t(b);
    }
  }
  if (dyn_.prefill_row_bytes > 0) return dyn_.prefill_fixed_bytes + uint64_t(rows) * dyn_.prefill_row_bytes;
  const uint64_t ws = budget_.workspace.bytes();
  const int base = std::max(1, prefill_chunk_);
  return ws > 0 ? ws / uint64_t(base) * uint64_t(rows) : 0;
}

flyx_plan* Engine::active_prefill_plan(const Session& s) const {
  if (owns_forced_shape(s)) return forced_.plan;
  if (!owns_prefill_borrow(s)) return plans_.prefill;
  std::lock_guard<std::mutex> lock(borrow_mu_);
  return borrow_.wide_plan ? borrow_.wide_plan : plans_.prefill;
}

int Engine::active_prefill_chunk(const Session& s) const {
  if (owns_forced_shape(s)) return forced_.width;  // exactly the shape's width, narrower or wider than the load's
  const int own = s.pass_rows();  // the engine's passes, no wider than the session's sequence was made for
  if (!owns_prefill_borrow(s)) return own;
  std::lock_guard<std::mutex> lock(borrow_mu_);
  return borrow_.wide_chunk > own ? borrow_.wide_chunk : own;
}

std::optional<ShadowPassStart> Engine::begin_shadow_pass_timing(const Session& s, int pass_pos, int rows,
                                                                     bool borrowed, uint64_t expected_generation) const {
  if (!plan::use_new_planner()) return std::nullopt;
  bool sole = false;
  uint64_t submit_epoch = 0;
  while_sole_generation([&] {
    sole = true;
    submit_epoch = generation_epoch();
  });
  if (!sole) return std::nullopt;
  const uint64_t gen_before = shadow_version_.load();
  if (gen_before != expected_generation) return std::nullopt;
  int resolved_layers = -1, non_borrowed_experts = -1;
  interfaces::PrefillOrder resolved_order = interfaces::PrefillOrder::pass_by_pass;
  interfaces::ColdExpertPath resolved_path = interfaces::ColdExpertPath::gpu_reads_ram;
  {
    std::lock_guard<std::mutex> lock(plan_mu_);
    if (shadow_snapshot_.valid) {
      resolved_layers = shadow_snapshot_.gpu_layers;
      resolved_order = shadow_snapshot_.order;
      resolved_path = shadow_snapshot_.cold_path;
      non_borrowed_experts = dyn_.experts >= 0 ? dyn_.experts : shadow_snapshot_.gpu_experts_per_layer;
    }
  }
  int active_experts = non_borrowed_experts;
  if (borrowed) {
    std::lock_guard<std::mutex> lock(borrow_mu_);
    active_experts = borrow_.current_experts;
  }
  if (resolved_layers < 0 || active_experts < 0) return std::nullopt;
  const int active_chunk = active_prefill_chunk(s);
  if (active_chunk <= 0 || rows <= 0) return std::nullopt;
  const flyx_seq_layout cur_layout = s.plan().layout;
  if (cur_layout.max_ctx <= 0) return std::nullopt;
  flyx_seq_size live_seq{};
  if (!api_ || !api_->seq_size || !bm_ || api_->seq_size(bm_, &cur_layout, &live_seq) != 0) return std::nullopt;
  const int kv_rows = live_seq.strata_from >= 0 ? live_seq.strata_from : cur_layout.strata_from;
  if (kv_rows < 0) return std::nullopt;
  const std::string cid = plan::format_candidate_id(
      resolved_layers, active_experts, live_seq.device_positions, live_seq.copies, kv_rows, resolved_order,
      resolved_path, borrowed ? std::optional<std::string>("prefill_borrow") : std::nullopt, active_chunk);
  bool still_stable = false;
  while_sole_generation([&] {
    still_stable = (generation_epoch() == submit_epoch) && (shadow_version_.load() == gen_before);
  });
  if (!still_stable) return std::nullopt;
  ShadowPassStart sub;
  sub.candidate_id = cid;
  sub.pass_pos = pass_pos;
  sub.rows = rows;
  sub.generation = gen_before;
  sub.epoch = submit_epoch;
  return sub;
}

std::optional<ShadowPassTiming> Engine::finish_shadow_pass_timing(const ShadowPassStart& sub, double ms) const {
  if (!plan::use_new_planner()) return std::nullopt;
  if (!std::isfinite(ms) || ms < 0.0 || sub.rows <= 0 || sub.candidate_id.empty()) return std::nullopt;
  bool ok = false;
  while_sole_generation([&] {
    if (generation_epoch() == sub.epoch && shadow_version_.load() == sub.generation) {
      ok = true;
    }
  });
  if (!ok) return std::nullopt;
  ShadowPassTiming pt;
  pt.candidate_id = sub.candidate_id;
  pt.pass_pos = sub.pass_pos;
  pt.rows = sub.rows;
  pt.ms = ms;
  pt.generation = sub.generation;
  return pt;
}

void Engine::advance_shadow_version(bool invalidate_placement) {
  if (!plan::use_new_planner()) return;
  ++shadow_version_;
  if (invalidate_placement) {
    std::lock_guard<std::mutex> lock(plan_mu_);
    shadow_snapshot_.valid = false;
  }
  if (plan_shadow_) plan_shadow_->advance_shadow_version(invalidate_placement);
}

void Engine::note_live_plan_applied() {
  if (!plan::use_new_planner()) return;
  ++shadow_version_;
  std::lock_guard<std::mutex> lock(plan_mu_);
  shadow_snapshot_.valid = false;
}

int Engine::active_prefill_end(const Session& s, int pos, int tokens, int next_cut) const {
  if (owns_forced_shape(s)) {
    // Passes of at most the shape's width from the alignment grid; the width is a multiple of the alignment
    // (set_forced_shape), so every pass after the first starts where a fresh prefill would reproduce it.
    const int start = pos / prefill_align_ * prefill_align_;
    return std::min(tokens, start + forced_.width);
  }
  const int wide = active_prefill_chunk(s);
  if (wide <= s.pass_rows()) return prefill_end(pos, tokens, next_cut, s.pass_rows());
  if (plan::use_new_planner()) {
    plan::PassRules rules;
    rules.align = prefill_align_;
    rules.base_chunk = prefill_base();
    return plan::base_prefill_end(pos, tokens, wide, next_cut, rules);
  }
  const int base = prefill_base();
  const int start = pos / prefill_align_ * prefill_align_;
  const int limit = start + std::min(wide, tokens - start);
  int end = start + std::min(base, tokens - start);
  // Class K: preserve any original <= FLYX_MAX_ROWS short tail on the base grid, matching widen_prefill/prefill_end.
  while (end - pos > FLYX_MAX_ROWS && end < limit && end < next_cut) {
    const int next = end + std::min(base, tokens - end);
    if (next > limit || std::min(next, next_cut) - end <= FLYX_MAX_ROWS) break;
    end = next;
  }
  return end;
}

flyx_seq_limits Engine::pass_limits(Session& s) const {
  flyx_seq_limits lim{INT32_MAX, INT32_MAX};
  if (api_ && api_->seq_limits && s.seq() && api_->seq_limits(s.seq(), &lim) != 0)
    lim = {s.pass_rows(), s.pass_rows()};  // the passes the session was built to take
  return lim;
}

uint64_t Engine::prefill_borrow_host_room() const {
  const uint64_t os_room =
      plan::ResidencyFitter::host_room(os::host_memory(), opt_.host_reserved, opt_.ram_reserve, host_keep_profile());
  return std::min(host_ledger_.available(), os_room);
}

plan::BorrowRequest Engine::prefill_borrow_request(const plan::SessionPlan& session, int from, int to, int base_rows,
                                               int max_rows, plan::PassTimes* pass_times) const {
  plan::BorrowRequest req;
  int base_experts;
  {
    std::lock_guard<std::mutex> lock(plan_mu_);
    base_experts = dyn_.experts;
    req.shape = dyn_.shape;
    req.link = dyn_.link;
    req.workspace = dyn_.workspace;
    *pass_times = dyn_.pass_times;
    req.streamed_bytes = dyn_.streamed_bytes;
  }
  req.base_point = plan_point(session, base_experts);
  req.from = from;
  req.to = to;
  req.base_chunk = base_rows;
  req.align = prefill_align_;
  req.max_rows = max_rows;
  req.free_vram = ledger_.available();
  req.host_free = prefill_borrow_host_room();
  req.weights_at = borrow_weights_fn(base_experts);
  req.workspace_at = [this](int r) { return borrow_workspace_at(r); };
  req.pass_times = pass_times;
  return req;
}

// Borrow-then-session lock acquisition shared by open_request,
// end_prefill_borrow, and settle_borrow_return (rule 5). Order is recorded into
// bounded thread-local storage for the deterministic lock-order test.
thread_local const char* Engine::lock_order_log_[Engine::kLockOrderDepth] = {};
thread_local int Engine::lock_order_count_ = 0;

Engine::BorrowSessionLocks Engine::acquire_borrow_session_locks(bool wait) {
  BorrowSessionLocks out;
  lock_order_count_ = 0;  // each acquisition leaves exactly its own order
  auto record = [](const char* name) {
    if (lock_order_count_ < kLockOrderDepth) lock_order_log_[lock_order_count_++] = name;
  };
  if (wait) {
    out.borrow = std::unique_lock<std::mutex>(borrow_mu_);
    record("borrow");
    out.session = std::unique_lock<std::recursive_mutex>(session_mu_);
    record("session");
    return out;
  }
  out.borrow = std::unique_lock<std::mutex>(borrow_mu_, std::try_to_lock);
  if (!out.borrow.owns_lock()) return out;
  record("borrow");
  out.session = std::unique_lock<std::recursive_mutex>(session_mu_, std::try_to_lock);
  if (out.session.owns_lock()) record("session");
  return out;
}

std::vector<std::string> Engine::recorded_lock_order_for_test() {
  std::vector<std::string> out;
  for (int i = 0; i < lock_order_count_; ++i) out.emplace_back(lock_order_log_[i]);
  return out;
}

std::function<std::optional<std::pair<uint64_t, uint64_t>>(int)> Engine::borrow_weights_fn(int base_experts) const {
  const auto base = plan_weights_at(base_experts);
  return [this, base, base_experts](int e) {
    auto w = plan_weights_at(e);
    if (w && base && e < base_experts && w->first <= base->first)
      w->first = base->first - std::min(base->first, shrink_bytes(base_experts, e, base->first - w->first));
    return w;
  };
}

int Engine::borrow_weight_layers() const {
  if (!model_) return -1;
  return model_->desc().n_blocks;
}

std::string Engine::base_split_id(int layers, int experts, const flyx_seq_layout& layout, int rows) const {
  // Identity only (D/H/S from the layout, no copies field there): the table
  // bills the real D/H/S from live seq_size; the engine binds this exact
  // string as the borrow's prior and the settle's comparison.
  return plan::format_candidate_id(layers, experts, layout.device_positions, 0, layout.strata_from,
                                   interfaces::PrefillOrder::pass_by_pass,
                                   interfaces::ColdExpertPath::gpu_reads_ram, std::nullopt, rows);
}

std::string Engine::borrowed_split_id(int layers, int experts, const flyx_seq_layout& layout, int rows) const {
  // The borrowed placement: identical except the borrow target, so the ledger and
  // telemetry tell the borrowed split from the recorded split it returns to.
  // The value names the borrow ("borrow"); L4 treats any present borrow_target
  // as a borrow quote.
  return plan::format_candidate_id(layers, experts, layout.device_positions, 0, layout.strata_from,
                                   interfaces::PrefillOrder::pass_by_pass,
                                   interfaces::ColdExpertPath::gpu_reads_ram, std::optional<std::string>("borrow"), rows);
}

std::optional<plan::MemoryTable::AvailableMemory> Engine::borrow_live_room() const {
  if (!api_ || !bm_) return std::nullopt;
  flyx_memory_info m{};
  if (api_->memory(bm_, &m) != 0) return std::nullopt;
  plan::MemoryTable::AvailableMemory s;
  s.free_vram = m.free;
  const os::HostMemory hm = os::host_memory();
  const plan::ResidencyFitter::HostRoom rooms =
      plan::ResidencyFitter::host_rooms(hm, opt_.host_reserved, opt_.ram_reserve, host_keep_profile());
  // Producer-level pinned room where the backend reports it; unknown stays unknown separately from the rest of the
  // snapshot, never dropping the whole snapshot and never zero.  Where the backend has no such hook, the OS room is
  // the ceiling.
  bool pinned_unknown = false;
  std::optional<uint64_t> pinned_room;
  if (flyx_backend_has_free_pinned_mem(api_)) {
    uint64_t room = 0;
    if (api_->free_pinned_ram_bytes(&room) == 0)
      pinned_room = room;
    else
      pinned_unknown = true;
  }
  const std::optional<uint64_t> os_room =
      rooms.pinned == UINT64_MAX ? std::nullopt : std::optional<uint64_t>(rooms.pinned);
  if (!pinned_unknown && !pinned_room.has_value()) {
    pinned_room = os_room;
  }
  if (!pinned_room.has_value()) {
    s.pinned_host_budget = std::nullopt;
  } else if (*pinned_room == UINT64_MAX) {
    s.pinned_host_budget = os_room.has_value() ? *os_room : uint64_t{UINT64_MAX};
  } else {
    s.pinned_host_budget = os_room.has_value() ? std::min(*pinned_room, *os_room) : *pinned_room;
  }
  s.pageable_host_budget = rooms.pageable == UINT64_MAX ? std::nullopt : std::optional<uint64_t>(rooms.pageable);
  s.total_host_budget = os_room;
  s.disk_staging_budget = std::nullopt;  // the borrow path stages nothing on disk
  s.resource_version = 0;  // no backend version counter: room values detect change
  return s;
}

plan::MemoryTable::ObservedCandidateSizing Engine::observe_borrow_candidate_sizing(
    const plan::QuoteRequest& qr, int anchor_experts, bool zero_workspace) const {
  auto obs_seq_size = [this](const plan::QuoteRequest& rq) -> std::optional<flyx_seq_size> {
    if (!api_ || !api_->seq_size || !bm_) return std::nullopt;
    flyx_seq_layout layout = rq.layout;
    std::vector<int32_t> dev_pos = rq.device_positions_per_cache;
    std::vector<int32_t> copy_host = rq.copy_host_per_cache;
    if (dev_pos.empty() && layout.n_device_positions > 0 && layout.device_positions_per_cache) {
      dev_pos.assign(layout.device_positions_per_cache,
                     layout.device_positions_per_cache + layout.n_device_positions);
    }
    if (copy_host.empty() && layout.n_copy_host > 0 && layout.copy_host_per_cache) {
      copy_host.assign(layout.copy_host_per_cache,
                       layout.copy_host_per_cache + layout.n_copy_host);
    }
    rebind_p7_layout_ptrs(&layout, dev_pos, copy_host);
    flyx_seq_size s{};
    if (api_->seq_size(bm_, &layout, &s) != 0) return std::nullopt;
    return s;
  };
  auto obs_main_memory = [this](const plan::QuoteRequest& rq) -> std::optional<plan::MemoryTable::MainModelMemory> {
    if (!api_ || !api_->estimate_load || !model_) return std::nullopt;
    flyx_open_options o;
    std::string opts_text;
    uint64_t free = 0, total = 0;
    {
      std::lock_guard<std::mutex> lock(plan_mu_);
      o = dyn_.open;
      opts_text = dyn_.open_text;
      free = dyn_.estimate_free;
      total = dyn_.estimate_total;
    }
    o.options = opts_text.c_str();
    o.gpu_experts_plus_one = flyx_encode_cap(rq.gpu_experts_per_layer);
    flyx_load_estimate e{};
    if (api_->estimate_load(&model_->desc(), &o, free, total, &e) != 0) return std::nullopt;
    if (e.draft_weights_bytes > e.weights_bytes) return std::nullopt;
    const uint64_t host_total = e.offload_pinned_bytes > UINT64_MAX - e.offload_pageable_bytes
                                    ? UINT64_MAX
                                    : e.offload_pinned_bytes + e.offload_pageable_bytes;
    const uint64_t cold = estimate_borrow_cold_expert_bytes(model_->desc(), rq.gpu_experts_per_layer, host_total);
    plan::MemoryTable::MainModelMemory out;
    out.device_bytes = e.weights_bytes;
    out.pinned_ram_bytes = e.offload_pinned_bytes;
    out.pageable_ram_bytes = e.offload_pageable_bytes;
    out.cold_expert_ram_bytes = cold;
    const uint64_t general = host_total > cold ? host_total - cold : 0;
    if (general > 0) {
      using TP = plan::MemoryNeeded::CandidateQuote::Phase;
      using TU = plan::MemoryNeeded::CandidateQuote::BytesPer;
      using TS = plan::MemoryNeeded::CandidateQuote::BytesCountedBy;
      out.main_model_non_expert_prefill_pcie_traffic =
          plan::MemoryNeeded::CandidateQuote::PcieTraffic{general, TP::prefill, TU::row, TS::estimate, ""};
      out.main_model_non_expert_decode_pcie_traffic =
          plan::MemoryNeeded::CandidateQuote::PcieTraffic{general, TP::decode, TU::row, TS::estimate, ""};
    }
    return out;
  };
  auto weights_at = borrow_weights_fn(anchor_experts);
  plan::MemoryTable::ObservedCandidateSizing obs;
  obs.request = qr;
  obs.seq_size = obs_seq_size(qr);
  obs.qsa_host_memory_class = plan::observed_qsa_host_memory_class(backend_name_ == "cuda", obs.seq_size);
  obs.main_model_memory = obs_main_memory(qr);
  if (zero_workspace) {
    obs.workspace_quote = uint64_t{0};
  } else {
    const uint64_t ws = borrow_workspace_at(qr.rows_per_pass);
    if (ws > 0) obs.workspace_quote = ws;
  }
  {
    using Out = std::pair<std::optional<uint64_t>, std::optional<uint64_t>>;
    const int ne = qr.gpu_experts_per_layer;
    if (anchor_experts >= 0 && ne >= 0) {
      if (ne == anchor_experts) {
        obs.move_bytes = Out{uint64_t{0}, uint64_t{0}};
      } else {
        const auto old_w = weights_at(anchor_experts);
        const auto new_w = weights_at(ne);
        if (old_w && new_w) {
          if (ne < anchor_experts) {
            const uint64_t freed = old_w->first > new_w->first ? old_w->first - new_w->first : 0;
            obs.move_bytes = Out{freed, uint64_t{0}};
          } else {
            const uint64_t back = new_w->first > old_w->first ? new_w->first - old_w->first : 0;
            obs.move_bytes = Out{uint64_t{0}, back};
          }
        }
      }
    }
  }
  if (!qr.pre_open && qr.current_candidate_id.has_value() && anchor_experts >= 0) {
    plan::QuoteRequest prior_rq = qr;
    if (qr.source_layout.has_value()) prior_rq.layout = *qr.source_layout;
    prior_rq.gpu_experts_per_layer = anchor_experts;
    prior_rq.current_candidate_id = std::nullopt;
    prior_rq.source_layout = std::nullopt;
    obs.prior_seq_size = obs_seq_size(prior_rq);
    obs.prior_main_model_memory = obs_main_memory(prior_rq);
  }
  return obs;
}

std::optional<plan::MemoryTable> Engine::make_borrow_table(const plan::QuoteRequest& qr, int anchor_experts,
                                                         bool zero_workspace, std::string* err) {
  auto refuse = [&](const std::string& reason) -> std::optional<plan::MemoryTable> {
    if (err) *err = reason;
    return std::nullopt;
  };
  if (!model_) return refuse("no model for borrow quote");
  const flyx_model_desc& desc = model_->desc();
  if (desc.n_blocks <= 0) return refuse("no weight layers for borrow quote");
  std::vector<plan::MemoryEntry> entries;
  for (int i = 0; i < desc.n_blocks; ++i) {
    const flyx_block& b = desc.blocks[i];
    if (b.kind == FLYX_BLOCK_MOE && b.moe.n_experts > 0) {
      for (int e = 0; e < b.moe.n_experts; ++e) {
        plan::MemoryEntry me;
        me.layer = i;
        me.expert = e;
        me.kind = plan::MemoryEntry::Kind::moe_expert;
        me.location = plan::MemoryLocation::gpu;
        me.bytes = 1;
        entries.push_back(me);
      }
    } else {
      plan::MemoryEntry me;
      me.layer = i;
      me.expert = -1;
      me.kind = plan::MemoryEntry::Kind::whole_layer;
      me.location = plan::MemoryLocation::gpu;
      me.bytes = 1;
      entries.push_back(me);
    }
  }
  plan::MemoryTable::ObservedSizing observed;
  observed.candidates.push_back(observe_borrow_candidate_sizing(qr, anchor_experts, zero_workspace));
  return plan::MemoryTable(std::move(observed), std::move(entries));
}

bool Engine::borrow_isolated(std::string* reason) const {
  if (!borrow_.isolated.load(std::memory_order_acquire)) return false;
  if (reason) {
    std::lock_guard<std::mutex> lock(borrow_mu_);
    *reason = borrow_.isolated_reason.empty() ? "prefill borrow isolated: torn residency split"
                                             : borrow_.isolated_reason;
  }
  return true;
}

Engine::BorrowAttempt Engine::begin_prefill_borrow_locked(Session& s, int from, int to, std::string* note) {
  // Callers hold borrow_mu_ then session_mu_ (acquire_borrow_session_locks).
  if (borrow_.isolated.load(std::memory_order_acquire)) {
    if (note) *note = borrow_.isolated_reason;
    return BorrowAttempt::kIsolated;
  }
  if (!dyn_.on || !api_ || !api_->set_expert_residency || !s.seq()) return BorrowAttempt::kNotApplied;
  if (borrow_.tainted) return BorrowAttempt::kNotApplied;  // a torn move stood the borrow machinery down
  // A due return settles first in open_request, where no request is open.
  if (borrow_return_due() || deferred_return_fence_bytes_.load(std::memory_order_acquire) > 0)
    return BorrowAttempt::kNotApplied;
  // Where request plans change the passes' width (dyn_.widths): no --prefill-chunk, and no layer-major passes that
  // already widen them in the same memory (a borrow's temporary plan runs its passes as one).
  if (opt_.prefill_chunk > 0 || !dyn_.widths) return BorrowAttempt::kNotApplied;
  if (prefill_base() <= FLYX_MAX_ROWS) return BorrowAttempt::kNotApplied;  // Class K: never merge <= FLYX_MAX_ROWS passes into > FLYX_MAX_ROWS
  if (generations() != 1) return BorrowAttempt::kNotApplied;            // sole active generation only
  if (borrow_.active.load(std::memory_order_acquire) || borrow_.owner.load(std::memory_order_acquire))
    return BorrowAttempt::kNotApplied;
  // The session's own passes (Session::pass_rows: a sequence made before a plan widened them keeps its rows).
  const int base_rows = s.pass_rows();
  if (to - from <= base_rows) return BorrowAttempt::kNotApplied;

  // The device's pass cap and the session's own (CUDA: a pageable K/V layer's ring of slots holds a pass's rows
  // beside its recent window, some 2K at default options, where the device's is 16,384).
  const int max_rows = std::min({opt_.max_ctx, backend_max_prefill_rows(), pass_limits(s).max_rows});
  if (max_rows <= base_rows) return BorrowAttempt::kNotApplied;

  // Probe residency availability before planning. A stopped backend is a
  // per-decision refusal (the request runs on the base plan), never a global
  // kill: dyn_ stays on.
  flyx_residency_cost probe{};
  if (const int rc = api_->set_expert_residency(bm_, -1, &probe); rc != 0) return BorrowAttempt::kNotApplied;

  plan::PassTimes pass_times;
  const auto req = prefill_borrow_request(s.plan(), from, to, base_rows, max_rows, &pass_times);
  const int base_experts = req.base_point.experts;
  if (base_experts < 0) return BorrowAttempt::kNotApplied;

  const plan::BorrowChoice choice = plan::plan_prefill_borrow(req);
  if (!choice.go || choice.candidates.empty()) {
    if (opt_.verbose && !choice.why.empty()) log::info("flyx: prefill borrow skipped: %s", choice.why.c_str());
    return BorrowAttempt::kNotApplied;
  }

  flyx_seq_layout layout = s.plan().layout;
  std::vector<int32_t> layout_dev_pos;
  std::vector<int32_t> layout_copy_host;
  if (layout.n_device_positions > 0 && layout.device_positions_per_cache) {
    layout_dev_pos.assign(layout.device_positions_per_cache,
                          layout.device_positions_per_cache + layout.n_device_positions);
  }
  if (layout.n_copy_host > 0 && layout.copy_host_per_cache) {
    layout_copy_host.assign(layout.copy_host_per_cache,
                            layout.copy_host_per_cache + layout.n_copy_host);
  }
  rebind_p7_layout_ptrs(&layout, layout_dev_pos, layout_copy_host);
  const int layers = borrow_weight_layers();
  if (layers <= 0) return BorrowAttempt::kNotApplied;
  // The recorded source split: the table bills the real bytes from live
  // backend quotes; the engine binds this exact string as the borrow's prior
  // (and the settle compares against the recorded borrowed split).
  const std::string base_id = base_split_id(layers, base_experts, layout, base_rows);
  flyx_memory_info base_mi{};
  if (api_->memory(bm_, &base_mi) != 0) return BorrowAttempt::kNotApplied;
  const uint64_t weights_before = base_mi.weights;
  const auto est_base = plan_weights_at(base_experts);
  // Sole-request barrier: open_request holds borrow_mu_ and session_mu_, so a
  // Generation constructed concurrently on another thread cannot open a
  // request or move residency while this borrow runs (generations() counts
  // constructed Generation objects, not open backend requests). Check the
  // backend's authoritative request barrier (rc == 0 quiescent, rc == 2
  // stopped without an open request; rc == 1 means another request opened).
  auto barrier = [this]() -> bool {
    flyx_residency_cost probe{};
    const int rc = api_->set_expert_residency(bm_, -1, &probe);
    return rc == 0 || rc == 2;
  };

  // L4 single path: every borrow is a quoted, barrier-checked, fully re-validated
  // apply_candidate ending in exactly one of the four states (rule 1: submitted
  // prefill work drains before a move). OOM takes the next (narrower)
  // candidate; any other refusal runs the request on the base plan; a torn
  // move isolates the split and fails the generation.
  for (const auto& cand : choice.candidates) {
    const uint64_t quoted_ws = borrow_workspace_at(cand.rows);
    if (quoted_ws == 0) continue;  // unmeasured width: never guessed
    plan::QuoteRequest qr;
    qr.device_positions_per_cache = layout_dev_pos;
    qr.copy_host_per_cache = layout_copy_host;
    qr.layout = layout;
    qr.source_layout = layout;  // layouts never change across a borrow: the prior binds this source, never the dest
    rebind_p7_layout_ptrs(&qr.layout, qr.device_positions_per_cache, qr.copy_host_per_cache);
    rebind_p7_layout_ptrs(&*qr.source_layout, qr.device_positions_per_cache, qr.copy_host_per_cache);
    qr.gpu_layers = layers;
    qr.gpu_experts_per_layer = cand.experts;
    qr.rows_per_pass = cand.rows;
    qr.kv_full_precision_rows = layout.strata_from;
    qr.order = interfaces::PrefillOrder::pass_by_pass;
    qr.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
    qr.committed_sessions = 1;
    qr.borrow_target = std::string("borrow");
    qr.current_candidate_id = base_id;
    qr.return_bytes = cand.borrow_bytes;
    std::string table_err;
    auto table = make_borrow_table(qr, base_experts, /*zero_workspace=*/false, &table_err);
    if (!table) {
      if (opt_.verbose) log::info("flyx: prefill borrow skipped: %s", table_err.c_str());
      return BorrowAttempt::kNotApplied;
    }
    std::string quote_err;
    const auto snap_before = borrow_live_room();
    const auto snap_after = borrow_live_room();
    auto quoted = table->memory_needed(qr, snap_before, &quote_err, snap_after ? &snap_after : nullptr);
    if (opt_.verbose && (!quoted || quoted->candidates.empty()))
      log::info("flyx: prefill borrow %d rows unquotable: %s", cand.rows, quote_err.c_str());
    if (!quoted || quoted->candidates.empty()) continue;  // backend cannot bill this width: try narrower
    const plan::MemoryNeeded::CandidateQuote& q = quoted->candidates.front();

    // Pass-boundary pre-check: validates barrier + quote + full peak without moving.
    if (s.seq() && api_->ready) {
      while (api_->ready(s.seq()) == 0) os::sleep_us(50);
    }
    std::string check_err;
    const auto chk_before = borrow_live_room();
    const auto chk_after = borrow_live_room();
    if (!table->check_plan(q.quote_version, q.quote_id, barrier(), chk_before, &check_err, false, std::nullopt,
                           std::nullopt, std::nullopt, std::nullopt, std::nullopt,
                           chk_after ? &chk_after : nullptr)) {
      if (opt_.verbose) log::info("flyx: prefill borrow %d rows pre-check refused: %s", cand.rows, check_err.c_str());
      continue;  // try narrower
    }

    // The workspace admission is staged in the ledger AFTER the borrow frees
    // its room: reserving pre-move could never succeed, since the room the
    // workspace needs is what the borrow frees. Every non-applied outcome
    // releases it below. Both locks stay held from validation through the
    // move, so no other admission can spend the room in between.
    Lease staged_lease;

    flyx_plan* wide = nullptr;
    uint64_t actual_ws = 0;
    uint64_t borrowed_weights = weights_before;
    bool verified_move = false;
    int move_rc = 0;
    bool move_oom = false;
    bool move_retry = false;  // clean refusal where a narrower candidate may fit: over-quote or ledger room
    double move_ms = 0;

    const auto est_cand = plan_weights_at(cand.experts);
    const uint64_t est_drop =
        (est_base && est_cand && est_base->first > est_cand->first) ? est_base->first - est_cand->first : 0;
    const uint64_t quoted_drop = q.download_bytes.value_or(est_drop);
    const uint64_t expected_drop = quoted_drop > 0 ? quoted_drop : est_drop;
    uint64_t separation = expected_drop;
    for (const int neighbor : {cand.experts - 1, cand.experts + 1}) {
      if (!est_cand || neighbor < 0 || neighbor > dyn_.shape.experts) continue;
      if (const auto adjacent = plan_weights_at(neighbor))
        separation = std::min(separation, weight_distance(adjacent->first, est_cand->first));
    }
    std::optional<uint64_t> measured_cand_weights;
    {
      std::lock_guard<std::mutex> lock(plan_mu_);
      if (const auto it = dyn_.measured_weights.find(cand.experts); it != dyn_.measured_weights.end()) {
        measured_cand_weights = it->second;
      }
    }

    // Independent backend placement observation: never trust set_expert_residency's
    // return code alone or fabricate candidate/weights from the requested bill.
    auto observe_split = [&](int want_experts, uint64_t* out_weights, std::string* why) -> bool {
      flyx_memory_info m{};
      if (api_->memory(bm_, &m) != 0) {
        if (why) *why = "independent memory() query failed";
        return false;
      }
      bool pf_observed = false;
      if (api_->plan_facts) {
        flyx_plan_facts pf{};
        if (api_->plan_facts(bm_, &pf) != 0) {
          if (why) *why = "independent plan_facts() query failed";
          return false;
        }
        if (!plan_facts_matches_experts(pf, want_experts, why, &pf_observed)) return false;
      }
      if (want_experts == base_experts) {
        if (m.weights != weights_before) {
          if (why) *why = "base device weights mismatch";
          return false;
        }
        if (out_weights) *out_weights = m.weights;
        return true;
      }
      if (want_experts > base_experts) {
        if (why) *why = "borrow target residency exceeds base residency";
        return false;
      }
      if (m.weights > weights_before) {
        if (why) *why = "device weights increased on borrow shrink";
        return false;
      }
      const uint64_t freed = weights_before - m.weights;
      if (freed > est_drop) {
        if (why) *why = "backend freed more weight bytes than requested residency permits (over-shrink)";
        return false;
      }
      if (expected_drop > 0 && m.weights >= weights_before) {
        if (why) *why = "backend freed zero device weight bytes for non-zero quoted shrink";
        return false;
      }
      if (measured_cand_weights.has_value()) {
        if (m.weights != *measured_cand_weights) {
          if (why) *why = "observed device weights differ from measured split weights";
          return false;
        }
      } else if (expected_drop > 0) {
        const uint64_t gran = std::max<uint64_t>(m.granularity, base_mi.granularity);
        if (!split_weights_match(freed, expected_drop, gran, separation)) {
          if (why) *why = "observed device weights do not distinguish target split from prior/adjacent split";
          return false;
        }
      } else if (!pf_observed) {
        if (why) *why = "no independent observation distinguishes target split from prior split";
        return false;
      }
      if (out_weights) *out_weights = m.weights;
      return true;
    };

    // Back where it was: restores the base split (at quiescence the barrier
    // holds it), verifying base placement independently. Nonzero: torn.
    auto restore_base = [&]() -> int {
      flyx_residency_cost back{};
      const int rrc = api_->set_expert_residency(bm_, base_experts, &back);
      if (rrc == 0) {
        uint64_t restored = 0;
        if (!observe_split(base_experts, &restored, nullptr) || !plan_follow_weights(restored, nullptr)) return -1;
      }
      return rrc;
    };
    // Backend mechanics for the L4 move: borrow, verify independent placement,
    // lower temporary wide plan, and fit staged lease.
    // Returns 0 moved, 1 clean retryable refusal (old placement verified intact),
    // 2 stopped, other torn (L4 isolates).
    auto move = [&]() -> int {
      flyx_residency_cost cost{};
      const int rc = api_->set_expert_residency(bm_, cand.experts, &cost);
      if (rc != 0) {
        move_rc = rc;
        if (rc == FLYX_ERR_OOM) {
          move_oom = true;
          // A partial OOM may leave moved pages standing; reconcile back to
          // base so the old placement is genuinely intact for L4 verify_old()
          // before trying a narrower candidate (if restore fails, isolate).
          flyx_memory_info after{};
          if (api_->memory(bm_, &after) != 0 || (after.weights != weights_before && restore_base() != 0)) {
            move_rc = -1;
            return -1;
          }
          return 1;
        }
        return rc;
      }
      if (cand.experts != base_experts && expected_drop > 0 && cost.pages == 0) {
        log::warn("flyx: prefill borrow reported zero moved pages for %d -> %d experts (quoted drop %llu bytes): rolling back",
                  base_experts, cand.experts, static_cast<unsigned long long>(expected_drop));
        if (restore_base() != 0) {
          move_rc = -1;
          return -1;
        }
        move_rc = 1;
        move_retry = false;
        return 1;
      }
      uint64_t obs_weights = 0;
      std::string obs_why;
      if (!observe_split(cand.experts, &obs_weights, &obs_why)) {
        log::warn("flyx: prefill borrow independent residency verification failed (%s): rolling back",
                  obs_why.c_str());
        if (restore_base() != 0) {
          move_rc = -1;
          return -1;
        }
        move_rc = 1;
        move_retry = false;
        return 1;
      }
      if (obs_weights != weights_before) {
        std::string why;
        if (!plan_follow_weights(obs_weights, &why)) {
          log::warn("flyx: the weights' lease after a borrow: %s", why.c_str());
          if (restore_base() != 0) {
            move_rc = -1;
            return -1;
          }
          move_rc = -1;
          return -1;  // lease refused with pages moved: torn, L4 isolates
        }
      }
      move_ms = cost.ms;
      borrowed_weights = obs_weights;
      verified_move = true;

      flyx_memory_info wbefore{};
      if (api_->memory(bm_, &wbefore) != 0) {
        if (cand.experts != base_experts) (void)restore_base();
        move_rc = -1;
        return -1;
      }
      flyx_plan* w = nullptr;
      const double t0 = os::now_ms();
      const int lrc = plan::lower_prefill(api_, bm_, *model_, cand.rows, &w, /*temporary=*/true);
      const double wall_alloc = os::now_ms() - t0;
      flyx_memory_info wafter{};
      if (api_->memory(bm_, &wafter) != 0) {
        if (w) api_->plan_free(w);
        if (cand.experts != base_experts) (void)restore_base();
        move_rc = -1;
        return -1;
      }
      if (lrc != 0 || !w) {
        if (w) api_->plan_free(w);
        move_oom = (lrc == FLYX_ERR_OOM);
        // Lowering failed: restore the base split where the borrow moved, then
        // refuse cleanly (narrower), unless the restore itself tore.
        if (cand.experts != base_experts && restore_base() != 0) {
          move_rc = -1;
          return -1;
        }
        verified_move = false;
        move_rc = 1;
        return 1;
      }
      const uint64_t actual =
          wafter.workspace > wbefore.workspace ? wafter.workspace - wbefore.workspace : quoted_ws;
      note_workspace(double(actual), wall_alloc, -1);
      if (actual > 0) {
        std::lock_guard<std::mutex> lock(plan_mu_);
        dyn_.borrow_ws_at[cand.rows] = actual;
      }
      if (actual > quoted_ws) {
        // Over the quoted workspace: refuse cleanly (restore + narrower),
        // never run past the validated peak.
        api_->plan_free(w);
        if (cand.experts != base_experts && restore_base() != 0) {
          move_rc = -1;
          return -1;
        }
        verified_move = false;
        if (opt_.verbose)
          log::info("flyx: prefill borrow %d rows over quote (%.2f GB actual, %.2f GB quoted); trying narrower",
                    cand.rows, double(actual) / 1e9, double(quoted_ws) / 1e9);
        move_rc = 1;
        move_retry = true;
        return 1;
      }
      const uint64_t lent_actual = weights_before > borrowed_weights ? weights_before - borrowed_weights : 0;
      // Admit the workspace in the ledger now that the borrow freed its room.
      {
        std::string reserve_err;
        Lease admitted =
            ledger_.reserve("workspace", "prefill_borrow", std::max(actual, lent_actual), &reserve_err);
        if (!admitted) {
          const double tf0 = os::now_ms();
          api_->plan_free(std::exchange(w, nullptr));
          note_workspace(double(actual), -1, os::now_ms() - tf0);
          if (cand.experts != base_experts && restore_base() != 0) {
            move_rc = -1;
            return -1;
          }
          verified_move = false;
          if (opt_.verbose)
            log::info("flyx: prefill borrow %d rows exceeded the memory budget; trying narrower candidate", cand.rows);
          move_rc = 1;
          move_retry = true;
          return 1;
        }
        staged_lease = std::move(admitted);
      }
      wide = w;
      actual_ws = actual;
      return 0;
    };

    // L4 wiring: quote-bound admission credential plus the live backend mechanics.
    const auto need = q.memory_to_reserve(nullptr, std::nullopt);
    if (!need) continue;
    plan::MemoryReservation r;
    r.candidate_id = q.candidate_id;
    r.quote_id = q.quote_id;
    r.quote_version = q.quote_version;
    r.device_bytes = need->device_admission;
    r.pinned_ram_bytes = need->pinned;
    r.pageable_ram_bytes = need->pageable;
    r.return_bytes = need->return_fence;
    r.committed_sessions = 1;
    r.pre_open = false;
    r.valid = true;

    auto moved_flag = std::make_shared<bool>(false);
    plan::ApplyRequest areq;
    areq.current.present = true;
    areq.current.candidate_id = base_id;
    areq.current.device_bytes = weights_before;
    areq.desired.present = true;
    areq.desired.candidate_id = q.candidate_id;
    areq.desired.device_bytes = q.device_bytes;
    areq.reservation = r;
    areq.quote = q;
    areq.current_epoch = q.quote_version;
    areq.move_requested = true;
    areq.quiescent = true;  // drained above
    areq.another_request_open = false;  // sole generation, enforced by the barrier

    plan::ApplyBackend backend;
    backend.memory_table = &table.value();
    backend.observe_sizing = [this, base_experts](const plan::QuoteRequest& rq,
                                                  const plan::MemoryTable::SizingInputs&) {
      return observe_borrow_candidate_sizing(rq, base_experts, /*zero_workspace=*/false);
    };
    backend.verify_old = [&]() -> bool {
      return observe_split(base_experts, nullptr, nullptr);
    };
    backend.verify_new = [&]() -> bool {
      uint64_t obs_w = 0;
      return verified_move && observe_split(cand.experts, &obs_w, nullptr) && obs_w == borrowed_weights;
    };
    backend.barrier_held = barrier;
    backend.move = [&]() -> int {
      const int rc = move();
      if (rc == 0) *moved_flag = true;
      return rc;
    };
    backend.snapshot = [&]() -> std::optional<plan::ApplyBackend::Snapshot> {
      const auto room = borrow_live_room();
      if (!room) return std::nullopt;
      plan::ApplyBackend::Snapshot snap;
      const bool moved = *moved_flag;
      uint64_t obs_w = 0;
      if (!moved) {
        if (!observe_split(base_experts, &obs_w, nullptr)) {
          snap.candidate.present = false;
        } else {
          snap.quote_version = q.quote_version;
          snap.quote_id = q.quote_id;
          snap.candidate.present = true;
          snap.candidate.candidate_id = base_id;
          snap.candidate.device_bytes = obs_w;
        }
      } else {
        if (!verified_move || !observe_split(cand.experts, &obs_w, nullptr) || obs_w != borrowed_weights) {
          snap.candidate.present = false;
        } else {
          snap.quote_version = q.quote_version + 1;
          snap.quote_id = q.quote_id;
          snap.candidate.present = true;
          snap.candidate.candidate_id = q.candidate_id;
          snap.candidate.device_bytes = obs_w;
        }
      }
      snap.device_free = room->free_vram;
      snap.host_pinned_free = room->pinned_host_budget;
      snap.host_pageable_free = room->pageable_host_budget;
      snap.host_total_free = room->total_host_budget;
      snap.committed_sessions = 1;
      return snap;
    };

    const plan::ApplyResult res = plan::apply_candidate(areq, backend);
    if (res.status == plan::ApplyStatus::applied) {
      note_weight_bytes(base_experts, weights_before);
      note_weight_bytes(cand.experts, borrowed_weights);
      note_page_price(base_experts, cand.experts, move_ms);
      {
        std::lock_guard<std::mutex> lock(plan_mu_);
        dyn_.experts = cand.experts;
      }
      const uint64_t lent_actual = weights_before > borrowed_weights ? weights_before - borrowed_weights : 0;
      borrow_.wide_plan = std::exchange(wide, nullptr);
      borrow_.wide_chunk = cand.rows;
      borrow_.base_experts = base_experts;
      borrow_.current_experts = cand.experts;
      borrow_.base_weights = weights_before;
      borrow_.borrowed_weights = borrowed_weights;
      borrow_.borrow_bytes = lent_actual;
      borrow_.ws_bytes = actual_ws;
      borrow_.workspace_lease = std::move(staged_lease);
      borrow_.applied_borrow = q;
      borrow_.applied_source_kv_dev_pos = layout_dev_pos;
      borrow_.applied_source_kv_copy_host = layout_copy_host;
      borrow_.applied_source_layout = layout;
      rebind_p7_layout_ptrs(&*borrow_.applied_source_layout, borrow_.applied_source_kv_dev_pos,
                            borrow_.applied_source_kv_copy_host);
      borrow_.applied_base_rows = base_rows;
      borrow_.return_fence_bytes.store(0, std::memory_order_release);
      borrow_.yield_requested.store(false, std::memory_order_release);
      borrow_.tainted = false;
      borrow_.owner.store(&s, std::memory_order_release);
      borrow_.active.store(true, std::memory_order_release);
      if (opt_.verbose)
        log::info("flyx: prefill borrow: %d -> %d rows, %d -> %d experts (%.2f GB ws, %.2f GB borrowed; est %.0f -> %.0f ms)",
                  base_rows, cand.rows, base_experts, cand.experts, double(actual_ws) / 1e9,
                  double(borrow_.borrow_bytes) / 1e9, choice.base_ms, cand.total_ms);
      if (note) {
        char buf[192];
        std::snprintf(buf, sizeof buf, "prefill borrow: %d -> %d rows, %d -> %d experts (%.2f GB ws, %.2f GB borrowed)",
                      base_rows, cand.rows, base_experts, cand.experts, double(actual_ws) / 1e9,
                      double(borrow_.borrow_bytes) / 1e9);
        *note = buf;
      }
      if (plan::use_new_planner()) {
        ++shadow_version_;
        if (plan_shadow_) plan_shadow_->advance_shadow_version();
      }
      return BorrowAttempt::kApplied;
    }
    if (wide) {
      const double tf0 = os::now_ms();
      api_->plan_free(std::exchange(wide, nullptr));
      note_workspace(double(actual_ws), -1, os::now_ms() - tf0);
    }
    // staged_lease releases here on every non-applied outcome.
    if (res.status == plan::ApplyStatus::isolated) {
      isolate_plan_residency("prefill borrow isolated: " + res.reason);
      borrow_.return_fence_bytes.store(0, std::memory_order_release);
      borrow_.active.store(false, std::memory_order_release);
      borrow_.owner.store(nullptr, std::memory_order_release);
      borrow_.yield_requested.store(false, std::memory_order_release);
      borrow_.applied_borrow.reset();
      borrow_.applied_source_layout.reset();
      borrow_.applied_source_kv_dev_pos.clear();
      borrow_.applied_source_kv_copy_host.clear();
      borrow_.applied_base_rows = 0;
      borrow_.base_experts = -1;
      borrow_.current_experts = -1;
      borrow_.base_weights = 0;
      borrow_.borrowed_weights = 0;
      borrow_.borrow_bytes = 0;
      borrow_.ws_bytes = 0;
      log::error("flyx: %s", borrow_.isolated_reason.c_str());
      if (note) *note = borrow_.isolated_reason;
      return BorrowAttempt::kIsolated;
    }
    if (move_oom || move_retry) {
      if (move_oom && opt_.verbose) {
        const char* why = api_->last_error ? api_->last_error() : nullptr;
        log::info("flyx: prefill borrow %d rows OOM (%.2f GB workspace estimated, %.2f GB borrowed estimated): %s; "
                  "trying narrower candidate",
                  cand.rows, double(cand.ws_bytes) / 1e9, double(cand.borrow_bytes) / 1e9,
                  why && *why ? why : "no reason given");
      }
      continue;  // OOM or ledger room: take the next candidate
    }
    if (opt_.verbose && !res.reason.empty())
      log::info("flyx: prefill borrow %d rows refused (%s)", cand.rows, res.reason.c_str());
    return BorrowAttempt::kNotApplied;  // rejected (or unexpected return_later): the request runs on the base plan
  }
  return BorrowAttempt::kNotApplied;
}

std::optional<int> Engine::open_request(Session& s, int from, int to, bool wait, bool* borrowed, std::string* note) {
  // Hold the lock through both the potential settle, the potential borrow, and
  // the boundary, borrow-then-session (rule 5). Another thread can be borrowing
  // or returning pages before this request reaches admission, even when the
  // scheduler's earlier owner check passed.
  BorrowSessionLocks locks = acquire_borrow_session_locks(wait);
  if (!locks.session.owns_lock()) return std::nullopt;
  *borrowed = false;
  if (planned_shape_owner_ && planned_shape_owner_ != &s) return std::nullopt;
  if (borrow_.isolated.load(std::memory_order_acquire)) {
    if (note) *note = borrow_.isolated_reason;
    s.discard_after_isolation(borrow_.isolated_reason);
    return FLYX_ERR_DEVICE;
  }
  if (borrow_held_elsewhere(s)) {
    request_borrow_yield();
    return std::nullopt;
  }
  if (borrow_return_due()) {
    // A return the last close could not make comes first (no request is open here).
    std::string settle_note;
    const SettleAttempt settle = settle_borrow_via_l4_locked(false, prefill_chunk_, &settle_note);
    if (settle == SettleAttempt::kIsolated) {
      if (note) *note = borrow_.isolated_reason;
      s.discard_after_isolation(borrow_.isolated_reason);
      return FLYX_ERR_DEVICE;
    }
    if (settle != SettleAttempt::kApplied) return std::nullopt;
  }
  if (hand_plan_ && !forced_shape_active() && !unified_loop_available()) {
    const int eff_pass =
        (hand_plan_->shape.pass_rows > 0 && hand_plan_->shape.pass_rows < hand_plan_->shape.rows)
            ? hand_plan_->shape.pass_rows
            : hand_plan_->shape.rows;
    if (eff_pass > 0) {
      ForcedShape auto_shape;
      auto_shape.width = eff_pass;
      auto_shape.order = hand_plan_->shape.order == interfaces::ManifestOrder::layer_by_layer
                             ? interfaces::PrefillOrder::layer_by_layer
                             : interfaces::PrefillOrder::pass_by_pass;
      auto_shape.sub_rows = auto_shape.order == interfaces::PrefillOrder::layer_by_layer
                                ? ((hand_plan_->shape.sub_rows > 0 && hand_plan_->shape.sub_rows < eff_pass)
                                       ? hand_plan_->shape.sub_rows
                                       : eff_pass)
                                : 0;
      auto_shape.decode = DecodeLayout::return_to_default;
      forced_.shape = std::move(auto_shape);
      forced_.report = ForcedShapeReport{};
      forced_.active.store(true, std::memory_order_release);
    }
  }
  if (forced_shape_active() && !owns_forced_shape(s)) {
    if (forced_.return_due) {  // a return the last close could not make comes first (no request is open here)
      std::string settle_note;
      if (!settle_forced_return_locked(&settle_note)) {
        if (note) *note = settle_note;
        return FLYX_ERR_DEVICE;
      }
    }
    if (const auto rc = begin_forced_shape_locked(s, note); rc && *rc != 0) return *rc;
  } else if (from < to && !plan::use_new_planner() && !owns_forced_shape(s) && !unified_loop_available()) {
    const BorrowAttempt attempt = begin_prefill_borrow_locked(s, from, to, note);
    if (attempt == BorrowAttempt::kIsolated) {
      s.discard_after_isolation(borrow_.isolated_reason);
      return FLYX_ERR_DEVICE;
    }
    *borrowed = (attempt == BorrowAttempt::kApplied);
  }
  // Null-safe for tests driving admission on an unloaded engine; loaded
  // engines always have api_ here (identical behavior when loaded).
  return api_ && api_->request_boundary ? api_->request_boundary(s.seq(), 1) : 0;
}

// Settles a due borrow return through L4 settle_return (rule 2: the
// sole-request barrier lets the request's own return through; pages stay
// borrowed while another request is open, recorded as return_later). Callers hold
// borrow_mu_ then session_mu_.
Engine::SettleAttempt Engine::settle_borrow_via_l4_locked(bool another_request_open, int rows, std::string* note) {
  if (borrow_.isolated.load(std::memory_order_acquire)) {
    if (note) *note = borrow_.isolated_reason;
    return SettleAttempt::kIsolated;
  }
  // Called only when pages are out (end_prefill_borrow with a borrowed split) or
  // when a return is due (open_request/settle_borrow_return after a deferral).
  // Both the recorded split/fence and the borrower's exact source layout come
  // from the applied borrow, never from an incoming session or budget layout.
  const int base = borrow_.base_experts;
  const std::string borrowed_id =
      borrow_.applied_borrow ? borrow_.applied_borrow->candidate_id : std::string();
  const uint64_t fence = borrow_.applied_borrow && borrow_.applied_borrow->return_bytes
                             ? *borrow_.applied_borrow->return_bytes
                             : 0;
  if (base < 0 || borrowed_id.empty() || fence == 0 || !borrow_.applied_source_layout.has_value()) {
    if (note) *note = "borrow return inconsistent: no recorded split or source layout to settle";
    return SettleAttempt::kDeferred;  // cannot settle blind: retry at the next boundary
  }
  flyx_seq_layout layout = *borrow_.applied_source_layout;
  rebind_p7_layout_ptrs(&layout, borrow_.applied_source_kv_dev_pos, borrow_.applied_source_kv_copy_host);
  const int settle_rows = borrow_.applied_base_rows > 0 ? borrow_.applied_base_rows : rows;
  const int layers = borrow_weight_layers();
  if (layers <= 0) return SettleAttempt::kDeferred;
  plan::QuoteRequest qr;
  qr.device_positions_per_cache = borrow_.applied_source_kv_dev_pos;
  qr.copy_host_per_cache = borrow_.applied_source_kv_copy_host;
  qr.layout = layout;
  qr.source_layout = layout;  // borrower's recorded source layout, never incoming session's
  rebind_p7_layout_ptrs(&qr.layout, qr.device_positions_per_cache, qr.copy_host_per_cache);
  rebind_p7_layout_ptrs(&*qr.source_layout, qr.device_positions_per_cache, qr.copy_host_per_cache);
  qr.gpu_layers = layers;
  qr.gpu_experts_per_layer = base;
  qr.rows_per_pass = settle_rows > 0 ? settle_rows : 1;
  qr.kv_full_precision_rows = layout.strata_from;
  qr.order = interfaces::PrefillOrder::pass_by_pass;
  qr.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
  qr.committed_sessions = 1;
  qr.borrow_target = std::nullopt;
  qr.current_candidate_id = borrowed_id;
  qr.return_bytes = fence;
  std::string table_err;
  // A settle needs no new pass buffers (the wide plan is already freed), so
  // the workspace quotes zero honestly instead of billing the shared buffers.
  auto table = make_borrow_table(qr, borrow_.current_experts, /*zero_workspace=*/true, &table_err);
  if (!table) return SettleAttempt::kDeferred;
  std::string quote_err;
  const auto snap_before = borrow_live_room();
  const auto snap_after = borrow_live_room();
  auto quoted = table->memory_needed(qr, snap_before, &quote_err, snap_after ? &snap_after : nullptr);
  if (!quoted || quoted->candidates.empty()) return SettleAttempt::kDeferred;
  const plan::MemoryNeeded::CandidateQuote& q = quoted->candidates.front();

  const auto need = q.memory_to_reserve(nullptr, std::nullopt);
  if (!need) return SettleAttempt::kDeferred;
  plan::MemoryReservation r;
  r.candidate_id = q.candidate_id;
  r.quote_id = q.quote_id;
  r.quote_version = q.quote_version;
  r.device_bytes = need->device_admission;
  r.pinned_ram_bytes = need->pinned;
  r.pageable_ram_bytes = need->pageable;
  r.return_bytes = need->return_fence;
  r.committed_sessions = 1;
  r.pre_open = false;
  r.valid = true;

  auto moved_flag = std::make_shared<bool>(false);
  double move_ms = 0;
  auto verify_split = [&](int want_experts, uint64_t want_weights, uint64_t* out_weights) -> bool {
    flyx_memory_info m{};
    if (api_->memory(bm_, &m) != 0 || m.weights != want_weights) return false;
    bool pf_observed = false;
    if (api_->plan_facts) {
      flyx_plan_facts pf{};
      if (api_->plan_facts(bm_, &pf) != 0) return false;
      if (!plan_facts_matches_experts(pf, want_experts, nullptr, &pf_observed)) return false;
    }
    if (want_experts == base && base > borrow_.current_experts && m.weights <= borrow_.borrowed_weights && !pf_observed) {
      return false;
    }
    if (out_weights) *out_weights = m.weights;
    return true;
  };

  plan::ApplyRequest areq;
  areq.current.present = true;
  areq.current.candidate_id = borrowed_id;
  areq.current.device_bytes = borrow_.borrowed_weights;
  areq.desired.present = true;
  areq.desired.candidate_id = q.candidate_id;
  areq.desired.device_bytes = q.device_bytes;
  areq.reservation = r;
  areq.quote = q;
  areq.current_epoch = q.quote_version;
  areq.move_requested = true;
  areq.quiescent = true;
  areq.another_request_open = another_request_open;

  plan::ApplyBackend backend;
  backend.memory_table = &table.value();
  const int cur_borrow_experts = borrow_.current_experts;
  backend.observe_sizing = [this, cur_borrow_experts](const plan::QuoteRequest& rq,
                                                      const plan::MemoryTable::SizingInputs&) {
    return observe_borrow_candidate_sizing(rq, cur_borrow_experts, /*zero_workspace=*/true);
  };
  backend.verify_old = [&]() -> bool {
    return verify_split(borrow_.current_experts, borrow_.borrowed_weights, nullptr);
  };
  backend.verify_new = [&]() -> bool {
    return *moved_flag && verify_split(base, borrow_.base_weights, nullptr);
  };
  // Sole open request's own return goes through even where idle Generation
  // objects exist (E constructs B before A's end to prove it waits): what
  // matters is no other REQUEST is open (another_request_open, proven by
  // request_boundary(2)), not the constructed-generation count.
  backend.barrier_held = [this, another_request_open]() -> bool {
    return !another_request_open || generations() <= 1;
  };
  backend.move = [&]() -> int {
    flyx_residency_cost cost{};
    const int rc = api_->set_expert_residency(bm_, base, &cost);
    if (rc != 0) {
      // 1 (request open) still owes the return: L4 records return_later.
      // OOM moved nothing: same, still due. Other negatives with pages out
      // tear (L4 isolates); without moved pages the return is still due.
      if (rc != 1 && rc != 2 && rc != FLYX_ERR_OOM) {
        if (!verify_split(borrow_.current_experts, borrow_.borrowed_weights, nullptr)) return rc;
        return 1;
      }
      return rc == FLYX_ERR_OOM ? 1 : rc;
    }
    if (base != borrow_.current_experts && borrow_.base_weights != borrow_.borrowed_weights && cost.pages == 0) {
      log::warn("flyx: prefill borrow return reported zero moved pages for %d -> %d experts", borrow_.current_experts,
                base);
      return -1;
    }
    uint64_t after_weights = 0;
    if (!verify_split(base, borrow_.base_weights, &after_weights)) {
      log::warn("flyx: prefill borrow return contradicted expected base split %d experts / %llu bytes", base,
                static_cast<unsigned long long>(borrow_.base_weights));
      return -1;
    }
    std::string why;
    if (after_weights != borrow_.borrowed_weights && !plan_follow_weights(after_weights, &why)) {
      log::warn("flyx: the weights' lease after a borrow return: %s", why.c_str());
      return -1;  // torn: L4 isolates
    }
    move_ms = cost.ms;
    *moved_flag = true;
    return 0;
  };
  backend.snapshot = [&]() -> std::optional<plan::ApplyBackend::Snapshot> {
    const auto room = borrow_live_room();
    if (!room) return std::nullopt;
    plan::ApplyBackend::Snapshot snap;
    const bool moved = *moved_flag;
    uint64_t obs_w = 0;
    if (!moved) {
      if (!verify_split(borrow_.current_experts, borrow_.borrowed_weights, &obs_w)) {
        snap.candidate.present = false;
      } else {
        snap.quote_version = q.quote_version;
        snap.quote_id = q.quote_id;
        snap.candidate.present = true;
        snap.candidate.candidate_id = borrowed_id;
        snap.candidate.device_bytes = obs_w;
      }
    } else {
      if (!verify_split(base, borrow_.base_weights, &obs_w)) {
        snap.candidate.present = false;
      } else {
        snap.quote_version = q.quote_version + 1;
        snap.quote_id = q.quote_id;
        snap.candidate.present = true;
        snap.candidate.candidate_id = q.candidate_id;
        snap.candidate.device_bytes = obs_w;
      }
    }
    snap.device_free = room->free_vram;
    snap.host_pinned_free = room->pinned_host_budget;
    snap.host_pageable_free = room->pageable_host_budget;
    snap.host_total_free = room->total_host_budget;
    snap.committed_sessions = 1;
    return snap;
  };

  const plan::ApplyResult res = plan::settle_return(areq, backend);
  if (res.status == plan::ApplyStatus::applied) {
    note_page_price(borrow_.current_experts, base, move_ms);
    {
      std::lock_guard<std::mutex> lock(plan_mu_);
      dyn_.experts = base;
    }
    borrow_.base_experts = -1;
    borrow_.current_experts = -1;
    borrow_.base_weights = 0;
    borrow_.borrowed_weights = 0;
    borrow_.borrow_bytes = 0;
    borrow_.return_fence_bytes.store(0, std::memory_order_release);
    borrow_.applied_borrow.reset();
    borrow_.applied_source_layout.reset();
    borrow_.applied_source_kv_dev_pos.clear();
    borrow_.applied_source_kv_copy_host.clear();
    borrow_.applied_base_rows = 0;
    if (opt_.verbose)
      log::info("flyx: prefill borrow return settled: restored %d experts", base);
    if (note) {
      char buf[96];
      std::snprintf(buf, sizeof buf, "prefill borrow return settled: restored %d experts", base);
      *note = buf;
    }
    if (plan::use_new_planner()) {
      ++shadow_version_;
      if (plan_shadow_) plan_shadow_->advance_shadow_version();
    }
    return SettleAttempt::kApplied;
  }
  if (res.status == plan::ApplyStatus::isolated) {
    isolate_plan_residency("prefill borrow return isolated: " + res.reason);
    borrow_.return_fence_bytes.store(0, std::memory_order_release);
    borrow_.active.store(false, std::memory_order_release);
    borrow_.owner.store(nullptr, std::memory_order_release);
    borrow_.yield_requested.store(false, std::memory_order_release);
    borrow_.applied_borrow.reset();
    borrow_.applied_source_layout.reset();
    borrow_.applied_source_kv_dev_pos.clear();
    borrow_.applied_source_kv_copy_host.clear();
    borrow_.applied_base_rows = 0;
    borrow_.base_experts = -1;
    borrow_.current_experts = -1;
    borrow_.base_weights = 0;
    borrow_.borrowed_weights = 0;
    borrow_.borrow_bytes = 0;
    borrow_.ws_bytes = 0;
    log::error("flyx: %s", borrow_.isolated_reason.c_str());
    if (note) *note = borrow_.isolated_reason;
    return SettleAttempt::kIsolated;
  }
  // return_later (pages stay borrowed, fence intact) or rejected (peak does not
  // fit yet): the return stays due, retried at the next boundary or close.
  if (opt_.verbose)
    log::info("flyx: prefill borrow return deferred (%s)", res.reason.c_str());
  if (note) *note = std::string("prefill borrow return deferred: ") + res.reason;
  return SettleAttempt::kDeferred;
}

bool Engine::end_prefill_borrow(Session& s, bool inside_request) {
  const bool forced_ok = end_forced_shape(s, inside_request);
  if (!owns_prefill_borrow(s)) return forced_ok && !borrow_.isolated.load(std::memory_order_acquire);
  BorrowSessionLocks locks = acquire_borrow_session_locks(true);

  // Rule 1: drain submitted prefill work before the move.
  if (s.seq() && api_->ready) {
    while (api_->ready(s.seq()) == 0) os::sleep_us(50);
  }

  // Free the wide plan and release the workspace lease unconditionally: the
  // workspace is not needed past prefill, while the return space stays fenced
  // (never a scope-guard lease).
  double wall_free = 0;
  if (borrow_.wide_plan) {
    const double tf0 = os::now_ms();
    api_->plan_free(borrow_.wide_plan);
    wall_free = os::now_ms() - tf0;
    borrow_.wide_plan = nullptr;
    note_workspace(double(borrow_.ws_bytes), -1, wall_free);
  }
  borrow_.workspace_lease.release();
  const int base_experts = borrow_.base_experts;
  const int from_experts = borrow_.current_experts;
  const bool had_borrowed = base_experts >= 0 && from_experts != base_experts;

  borrow_.wide_chunk = 0;
  borrow_.borrow_bytes = 0;
  borrow_.ws_bytes = 0;

  SettleAttempt settle = SettleAttempt::kApplied;
  if (had_borrowed) {
    // The barrier lets the sole open request's own return through; with
    // another request open the L4 barrier refuses and the pages stay borrowed
    // until the last open request closes (return_later).
    const bool another = inside_request && api_ && api_->request_boundary && s.seq() &&
                         api_->request_boundary(s.seq(), 2) != 0;
    std::string settle_note;
    settle = settle_borrow_via_l4_locked(another, prefill_chunk_, &settle_note);
    if (settle == SettleAttempt::kDeferred) {
      // The return stays due with the L2-quoted fence intact (never a
      // scope-guard lease): admission cannot spend it, and the close that
      // frees the last request settles it.
      if (borrow_.applied_borrow && borrow_.applied_borrow->return_bytes) {
        borrow_.return_fence_bytes.store(*borrow_.applied_borrow->return_bytes, std::memory_order_release);
      }
      std::lock_guard<std::mutex> lock(plan_mu_);
      dyn_.experts = from_experts;  // what the device holds until the return is made
    }
  } else {
    borrow_.return_fence_bytes.store(0, std::memory_order_release);
    borrow_.applied_borrow.reset();
    borrow_.applied_source_layout.reset();
    borrow_.applied_source_kv_dev_pos.clear();
    borrow_.applied_source_kv_copy_host.clear();
    borrow_.applied_base_rows = 0;
    borrow_.base_experts = -1;
    borrow_.current_experts = -1;
    borrow_.base_weights = 0;
    borrow_.borrowed_weights = 0;
  }

  if (opt_.verbose && settle != SettleAttempt::kIsolated)
    log::info("flyx: prefill borrow ended: %s %d -> %d experts",
              settle == SettleAttempt::kApplied ? "returned" : "return deferred (another request open)",
              from_experts, base_experts);

  // Publish the end after the barrier and grow, so advance() can keep waiting without blocking the scheduler.
  borrow_.yield_requested.store(false, std::memory_order_release);
  borrow_.active.store(false, std::memory_order_release);
  borrow_.owner.store(nullptr, std::memory_order_release);
  if (plan::use_new_planner()) {
    ++shadow_version_;
    if (plan_shadow_) plan_shadow_->advance_shadow_version();
  }
  return settle != SettleAttempt::kIsolated && forced_ok;
}

bool Engine::settle_borrow_return() {
  BorrowSessionLocks locks = acquire_borrow_session_locks(true);
  if (forced_.return_due && forced_.owner.load(std::memory_order_acquire) == nullptr) {
    std::string forced_note;
    if (!settle_forced_return_locked(&forced_note)) log::warn("flyx: %s", forced_note.c_str());
  }
  if (borrow_.isolated.load(std::memory_order_acquire)) return false;
  if (!borrow_return_due()) return true;
  std::string note;
  return settle_borrow_via_l4_locked(false, prefill_chunk_, &note) != SettleAttempt::kIsolated;
}

void Engine::note_page_price(int from, int to, double ms) {
  const auto a = plan_weights_at(from), b = plan_weights_at(to);  // (each takes plan_mu_ itself)
  if (!a || !b || ms <= 0) return;
  std::lock_guard<std::mutex> lock(plan_mu_);
  note_page_price_locked(a->first > b->first ? a->first - b->first : b->first - a->first, ms, plan::page_way(from, to));
}

void Engine::note_page_price_locked(uint64_t planned, double ms, plan::PageWay way) {
  const double priced = plan::pages_ms(planned, dyn_.link, way);
  if (planned == 0 || ms <= 0 || priced <= 0) return;
  dyn_.scale_samples.push_back(ms / priced);
  while (dyn_.scale_samples.size() > kRecentMoves) dyn_.scale_samples.pop_front();
  dyn_.link.switch_scale = std::max(1.0, lower_median(dyn_.scale_samples));
}

void Engine::note_pass_time(int rows, double ms) {
  if (rows <= FLYX_MAX_ROWS || !(ms > 0)) return;
  std::lock_guard<std::mutex> lock(plan_mu_);
  if (!dyn_.on || !dyn_.widths || dyn_.experts < 0) return;
  dyn_.pass_times.add({rows, dyn_.experts, ms}, /*at_load=*/false);
}

void Engine::note_sequence_made(double ms) {
  if (!(ms >= 0)) return;
  std::lock_guard<std::mutex> lock(plan_mu_);
  // Before a move is measured its relayout was priced at nothing: an Inkling-2-Mini 128K session's sequence takes
  // 0.37 s to make, and a permanent plan priced 0.56 s for a 1.04 s move won over the borrow by its underpriced switch.
  if (dyn_.first_relayout_ms < 0) dyn_.link.relayout_ms = ms;
}

bool Engine::can_time_borrow_pass(const Session& s, int rows) const {
  // PassPrice adds the host K/V reads separately. The load's samples come from position zero with device K/V.
  if (rows <= FLYX_MAX_ROWS || prefill_base() <= FLYX_MAX_ROWS || rows > s.plan().layout.device_positions) return false;
  std::lock_guard<std::mutex> lock(plan_mu_);
  return dyn_.on && dyn_.widths && dyn_.experts >= 0;
}

void Engine::note_workspace(double bytes, double alloc_ms, double free_ms) {
  std::lock_guard<std::mutex> lock(plan_mu_);
  auto add = [](std::deque<std::pair<double, double>>& q, double x, double y) {
    q.emplace_back(x, y);
    while (q.size() > kRecentMoves) q.pop_front();
  };
  if (alloc_ms >= 0) add(dyn_.ws_alloc_recent, bytes, alloc_ms);
  if (free_ms >= 0) add(dyn_.ws_free_recent, bytes, free_ms);
  auto fit = [](const std::vector<std::pair<double, double>>& load, const std::deque<std::pair<double, double>>& recent) {
    std::vector<std::pair<double, double>> points(load);
    points.insert(points.end(), recent.begin(), recent.end());
    return plan::fit_cost_line(points);
  };
  dyn_.workspace.alloc = fit(dyn_.ws_alloc_load, dyn_.ws_alloc_recent);
  dyn_.workspace.free = fit(dyn_.ws_free_load, dyn_.ws_free_recent);
  dyn_.workspace.measured = !dyn_.ws_alloc_load.empty() || !dyn_.ws_alloc_recent.empty();
}

bool Engine::time_borrow_passes(const flyx_open_options& opened) {
  // Prompt passes timed from position 0 as a borrow runs them, now, before any session.  One sequence first, as a
  // request's session is there before its borrow: for the widest pass the probe may take (the backend's cap and the
  // context), else half as many rows while that stays above the load's pass.  Then the load's pass on its own plan, and
  // twice as wide on a temporary plan each (flyx_program::temporary), lowered after borrowing what the estimate says its
  // workspace needs beside the room the sequence leaves (plan::borrow_to_fit, a borrow's own rule), and freed after; one pass each, timed from its submission until the device finished it (a
  // borrow's first pass runs on a plan as freshly lowered).  Their times price a borrow's passes and its base's
  // (plan::PassTimes); their lowerings and frees are the workspace's first cost points (WorkspaceCost).  Every width a
  // request plan takes (plan_widths: a request's base passes) is timed, then wider ones while a row costs less than at
  // the width before: a borrow gains only where its rows cost less than the base's, and past the width where a row
  // stopped getting cheaper its fixed work's share shrinks no more than its own attention grows (a wider pass also
  // needs more borrowed, so more cold experts copied); plan_prefill_borrow prices no width past the widest timed.  The
  // pages come back last taken first (set_expert_residency's grow), as the seed's: false where they did not.  A
  // completed ladder needs no new timings. A workspace refusal leaves a prefix that can be extended when more
  // device room becomes available.
  if (!api_->ready || !api_->seq_new || !api_->rewind || !api_->set_expert_residency) return true;
  const int base = prefill_chunk_;
  if (base <= FLYX_MAX_ROWS) return true;  // borrows take passes past a round's rows only (begin_prefill_borrow)
  const int widest_base = plan_widths().back();
  const int probe_rows = std::min(opt_.max_ctx, backend_max_prefill_rows());
  const int load_experts = dyn_.experts;
  auto describe_workspace = [this](const char* what) {
    std::lock_guard<std::mutex> lock(plan_mu_);
    log::info("flyx: a prefill borrow's passes: %s; its workspace lowered in %.2f ms + %.3f ms/MB, freed in %.2f ms + "
              "%.3f ms/MB%s",
              what, dyn_.workspace.alloc.fixed_ms, dyn_.workspace.alloc.ms_per_byte * 1e6,
              dyn_.workspace.free.fixed_ms, dyn_.workspace.free.ms_per_byte * 1e6,
              dyn_.workspace.measured && dyn_.pass_times.widths().size() > 1 ? "" : " (no borrow is priced)");
  };
  // Scratch passes start at position zero with the backend's all-device, exact sequence (seq_new). They do not
  // read the loaded session's K/V placement or its AUTO switch. The ladder's bounds and the weights still matter.
  const std::string opened_text = opened.options;
  const std::string profile_dir = os::strata_profile_dir();
  const std::string cache_dir = interfaces::strata_cache_enabled(profile_dir, opened_text) ? profile_dir : std::string();
  const std::string cache_key =
      "flyx loan passes 6|files " + std::to_string(files_id_) +
      plan_cache_machine(device_, backend_name_, backend_build_,
                         api_ ? api_->abi_version : FLYX_BACKEND_ABI_VERSION) +
      "|kv " + std::to_string(opened.kv_fp8) + "|placement " +
      std::to_string(load_experts) + " " + std::to_string(dyn_.weights_at_load) + " " +
      std::to_string(opened.gpu_layers_plus_one) + " " + std::to_string(opened.ple_placement) + " " +
      std::to_string(opened.ple_hot_bytes) + "|act " + key_field(opt_.activations) + "|drafter " + key_field(opt_.drafter) +
      " " + std::to_string(opened.draft_weights) + " " + key_field(active_draft_weights_) + "|passes " +
      std::to_string(base) + " " + std::to_string(widest_base) + " " + std::to_string(probe_rows) + "|opts " +
      key_field(interfaces::backend_opt_strip_switch(opened_text));
  // The scratch sequence has no lease here yet. Even before charging for it, the workspace cannot use more than
  // the ledger's remaining room and every expert page the model could borrow.
  uint64_t borrowable = budget_.weights.bytes();
  const auto loaded = plan_weights_at(load_experts), cold = plan_weights_at(0);
  if (loaded && cold) borrowable = std::min(borrowable, loaded->first - std::min(loaded->first, cold->first));
  const uint64_t max_workspace = ledger_.available() + borrowable;
  flyx_memory_info before_seq{};
  if (api_->memory(bm_, &before_seq) != 0) return true;  // no verified baseline for the scratch probe
  const uint64_t headroom = before_seq.free;
  std::string timed;
  BorrowProbeRecord record;
  if (auto cached = read_borrow_probe(cache_dir, cache_key, base, probe_rows, load_experts, max_workspace,
                                    device_.mem_total);
      cached && std::all_of(cached->weights.begin(), cached->weights.end(), [&](const auto& weight) {
        return plan_verify_residency_weights(weight.first, weight.second, load_experts, before_seq.weights,
                                             before_seq.granularity);
      }) && std::all_of(cached->passes.begin(), cached->passes.end(), [&](const auto& pass) {
        return pass.experts == load_experts || cached->weights.count(pass.experts) > 0;
      })) {
    for (const auto& [experts, bytes] : cached->weights) note_weight_bytes(experts, bytes);
    {
      std::lock_guard<std::mutex> lock(plan_mu_);
      for (const auto& p : cached->passes) {
        dyn_.pass_times.add(p, /*at_load=*/true);
        timed += (timed.empty() ? "" : ", ") + std::to_string(p.rows) + " rows at " + std::to_string(p.experts) +
                 " experts " + std::to_string(int(std::lround(p.ms))) + " ms";
      }
      for (const auto& w : cached->workspaces) {
        dyn_.ws_alloc_load.emplace_back(double(w.bytes), w.alloc_ms);
        dyn_.ws_free_load.emplace_back(double(w.bytes), w.free_ms);
        if (w.bytes > 0) dyn_.borrow_ws_at[w.rows] = w.bytes;
      }
    }
    note_workspace(0, -1, -1);  // fit
    // Finer increases cannot buy a device piece for the width that failed.
    const uint64_t old_room = cached->oom_headroom.value_or(headroom);
    if (!cached->oom_headroom ||
        headroom - std::min(headroom, old_room) < std::max<uint64_t>(1, before_seq.granularity)) {
      if (opt_.verbose) describe_workspace((timed + " (from the cache in " + cache_dir + ")").c_str());
      return true;
    }
    record = std::move(*cached);
  }
  auto weights_at = [this](int e) { return plan_weights_at(e); };
  auto why = [this](const char* what) {
    const char* e = api_->last_error();
    return std::string(what) + (e && *e ? std::string(" (") + e + ")" : std::string());
  };
  const double t_all = os::now_ms();
  std::string stopped;
  bool complete = true;
  bool measured_stop = false;
  bool workspace_oom = false;
  const size_t cached_passes = record.passes.size();
  int experts = load_experts;
  bool moved = false;
  bool restored = true;
  std::map<int, uint64_t> observed_weights;
  {
    // Track D deleted KeepLentPages: the probe runs at load with no sessions,
    // and every OOM below already retries narrower. Free each temporary plan,
    // then the scratch sequence, then return the pages.
    const ScopeExit restore{[&] {
      if (experts == load_experts && !moved) return;
      restored = false;
      for (int tries = 0; tries < 3 && !restored; ++tries) {
        flyx_memory_info after{};
        flyx_residency_cost cost{};
        const int rc = api_->set_expert_residency(bm_, load_experts, &cost);
        if (api_->memory(bm_, &after) == 0) {
          const bool lease_fits = plan_follow_weights(after.weights, nullptr);
          restored = rc == 0 && lease_fits && after.weights == before_seq.weights &&
                     plan_verify_residency(load_experts, after, load_experts, before_seq);
        }
      }
    }};
    flyx_memory_info after_seq{};
    flyx_seq* seq = nullptr;
    const ScopeExit free_seq{[&] {
      if (seq) api_->seq_free(seq);
    }};
    int widest = probe_rows;
    for (; widest >= base; widest /= 2) {
      if (api_->seq_new(bm_, widest + FLYX_MAX_ROWS, &seq) == 0 && seq) break;
      complete = false;
      if (seq) api_->seq_free(seq);
      seq = nullptr;
    }
    if (!seq) stopped = why("no sequence for the load's pass");
    // The sequence's own pass cap (seq_limits: a pageable or host-stored K/V layer's ring), as a borrow's width is.
    if (flyx_seq_limits lim{INT32_MAX, INT32_MAX}; seq && api_->seq_limits) {
      if (api_->seq_limits(seq, &lim) != 0) {
        complete = false;
        stopped = why("could not query the sequence's pass limits");
        lim.max_rows = base;
      }
      widest = std::min(widest, int(lim.max_rows));
    }
    api_->memory(bm_, &after_seq);
    const uint64_t seq_bytes = before_seq.free > after_seq.free ? before_seq.free - after_seq.free : 0;
    const uint64_t room = ledger_.available() > seq_bytes ? ledger_.available() - seq_bytes : 0;
    // Each fit is relative to load_experts. Compare the cumulative borrow with the room before any pages moved.
    const uint64_t host_room = prefill_borrow_host_room();
    std::vector<int32_t> tokens;
    const int first = cached_passes ? 2 * record.passes.back().rows : base;
    double last_row_ms = cached_passes ? record.passes.back().ms / record.passes.back().rows : 0;
    for (int rows = first; seq && rows <= widest; rows *= 2) {
      int want = record.passes.empty() ? experts : std::min(experts, record.passes.back().experts);
      if (rows > base) {
        const uint64_t ws = borrow_workspace_at(rows);
        if (ws > room) {
          const auto fit = plan::borrow_to_fit(load_experts, ws - room, weights_at);
          if (!fit) {
            stopped = std::to_string(rows) + " rows: no split leaves room for their workspace";
            break;
          }
          if (fit->host_bytes > host_room) {
            stopped = std::to_string(rows) + " rows: the borrow exceeds host headroom";
            break;
          }
          want = std::min(want, fit->experts);
        }
      }
      if (want != experts) {
        const int previous = experts;
        flyx_memory_info before{}, after{};
        if (api_->memory(bm_, &before) != 0) {
          stopped = "could not observe the current split before the probe move";
          break;
        }
        flyx_residency_cost cost{};
        // A throw during the post-move observation still owes the way back.
        const bool moved_earlier = std::exchange(moved, true);
        const int rc = api_->set_expert_residency(bm_, want, &cost);
        const bool observed = api_->memory(bm_, &after) == 0;
        moved = moved_earlier || rc == 0 || cost.pages || !observed || after.weights != before.weights ||
                !plan_verify_residency(previous, after, previous, before);
        const bool lease_fits = observed && plan_follow_weights(after.weights, nullptr);
        if (rc != 0 || !lease_fits) {
          stopped = std::to_string(rows) + " rows: " + why("the borrow or its lease was refused");
          break;
        }
        if (!plan_verify_residency(want, after, load_experts, before_seq)) {
          stopped = std::to_string(rows) + " rows: the startup residency split did not verify";
          break;
        }
        experts = want;
        observed_weights[want] = after.weights;
        if (want < load_experts && after.weights) record.weights[want] = after.weights;
      }
      flyx_plan* plan = plans_.prefill;
      flyx_plan* temporary = nullptr;
      const ScopeExit free_plan{[&] {
        if (temporary) api_->plan_free(temporary);
      }};
      uint64_t ws_bytes = 0;
      double alloc_ms = -1;
      if (rows > base) {
        flyx_memory_info before{}, after{};
        api_->memory(bm_, &before);
        const double t0 = os::now_ms();
        const int rc = plan::lower_prefill(api_, bm_, *model_, rows, &temporary, /*temporary=*/true);
        alloc_ms = os::now_ms() - t0;
        if (rc != 0 || !temporary) {
          stopped = std::to_string(rows) + " rows: " + why("their temporary plan was refused");
          workspace_oom = rc == FLYX_ERR_OOM;
          break;
        }
        api_->memory(bm_, &after);
        ws_bytes = after.workspace > before.workspace ? after.workspace - before.workspace : 0;
        plan = temporary;
      }
      if (int(tokens.size()) < rows) tokens = probe_pass_tokens(rows);
      double ms = -1;
      if (api_->rewind(seq, 0, 0) >= 0) {
        const double t0 = os::now_ms();
        if (api_->prefill(plan, seq, tokens.data(), rows, nullptr) == 0) {
          int ready = 0;
          while ((ready = api_->ready(seq)) == 0) os::sleep_us(50);
          if (ready > 0) ms = os::now_ms() - t0;
        }
      }
      if (!(ms > 0)) stopped = std::to_string(rows) + " rows: " + why("the pass failed");
      if (temporary) {
        const double t0 = os::now_ms();
        api_->plan_free(std::exchange(temporary, nullptr));
        const double free_ms = os::now_ms() - t0;
        std::lock_guard<std::mutex> lock(plan_mu_);
        dyn_.ws_alloc_load.emplace_back(double(ws_bytes), alloc_ms);
        dyn_.ws_free_load.emplace_back(double(ws_bytes), free_ms);
        if (ws_bytes > 0) dyn_.borrow_ws_at[rows] = ws_bytes;
        record.workspaces.push_back({rows, ws_bytes, alloc_ms, free_ms});
      }
      if (!(ms > 0)) break;
      {
        std::lock_guard<std::mutex> lock(plan_mu_);
        dyn_.pass_times.add({rows, experts, ms}, /*at_load=*/true);
      }
      record.passes.push_back({rows, experts, ms});
      timed += (timed.empty() ? "" : ", ") + std::to_string(rows) + " rows at " + std::to_string(experts) +
               " experts " + std::to_string(int(std::lround(ms))) + " ms";
      const double row_ms = ms / rows;
      if (rows > base && rows >= widest_base && !(row_ms < last_row_ms)) {
        stopped = std::to_string(rows) + " rows cost no less a row than " + std::to_string(rows / 2);
        measured_stop = true;
        break;
      }
      last_row_ms = row_ms;
    }
  }
  if (!restored) {
    isolate_plan_residency("prefill pass probe isolated: the way back did not verify the load's split");
    log::warn("flyx: the prefill borrows' pass probe did not come back to %d experts a layer: %s", load_experts,
              api_->last_error() ? api_->last_error() : "refused");
    return false;
  }
  for (const auto& [split, bytes] : observed_weights) note_weight_bytes(split, bytes);
  note_workspace(0, -1, -1);  // fit
  // A wider workspace refused for lack of device room still leaves a usable measured prefix. A failed pass or a
  // failed scratch-sequence/limit query does not establish the end of the ladder.
  const bool finished = measured_stop || (stopped.empty() && record.passes.size() > cached_passes);
  if (complete && (finished || (workspace_oom && record.passes.size() > 1))) {
    record.oom_headroom = workspace_oom ? std::optional<uint64_t>(headroom) : std::nullopt;
    write_borrow_probe(cache_dir, cache_key, record, device_.mem_total);
  }
  if (opt_.verbose) {
    char took[64];
    std::snprintf(took, sizeof(took), " (timed in %.0f ms", os::now_ms() - t_all);
    describe_workspace(((timed.empty() ? std::string("none timed") : timed) + took +
                        (stopped.empty() ? std::string() : "; stopped: " + stopped) + ")")
                           .c_str());
  }
  return true;
}

uint64_t estimate_borrow_cold_expert_bytes(const flyx_model_desc& d, int gpu_experts_per_layer,
                                          uint64_t offload_total) {
  if (gpu_experts_per_layer < 0 || offload_total == 0) return 0;
  double cold_d = 0.0;
  for (int i = 0; i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    if (b.kind != FLYX_BLOCK_MOE || b.moe.n_experts <= 0) continue;
    const int cold_experts_i = b.moe.n_experts - std::min(b.moe.n_experts, gpu_experts_per_layer);
    if (cold_experts_i <= 0) continue;
    double layer_bytes = 0.0;
    const int ws[] = {b.moe.gate_up, b.moe.down, b.moe.gate_up < 0 ? b.moe.gate : -1,
                      b.moe.gate_up < 0 ? b.moe.up : -1};
    for (int w : ws) {
      if (w >= 0 && w < d.n_weights && d.weights[w].t) layer_bytes += double(d.weights[w].t->nbytes);
    }
    if (layer_bytes > 0.0) {
      cold_d += double(cold_experts_i) * (layer_bytes / double(b.moe.n_experts));
    }
  }
  if (cold_d <= 0.0) return 0;
  return cold_d >= double(offload_total) ? offload_total : uint64_t(cold_d);
}

}  // namespace flyx
