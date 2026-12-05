// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The 2D offload candidate selector's second cut (core/plan/rank_candidates.h): determinism,
// strict cost ordering (no tie band, ties by stable candidate_id), the decode
// bound (bytes/ms over tokens/s, with the ms->s factor), the legal rows grid
// (multiples of lcm(align, base_rows), never below the base), wall priced
// once, compute quoted serially unless its width carries overlap evidence,
// directional switch bytes at their direction's measured rate (only an
// explicit zero move skips pricing), no compute extrapolation, no guessed
// inputs (missing means refused, never defaulted; measured zero host room
// still fits zero need; decode geometry always passed explicitly), zero partial
// candidates in ranked output (missing passes, empty scopes, and
// lower-bound-only passes refuse with exact position and diagnostics), one
// layer/KV scope per call, and per-kind timing-looks-wrong flags that never
// change the order. Uses a small 8-expert candidate with no K/V so cold bytes
// alone move the costs; all physics comes from the inputs, never hardcoded.
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

#include "core/plan/rank_candidates.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {

struct OldWorkspace {
  int rows_per_pass = 0;
  uint64_t bytes = 0;
};

struct OldLevel {
  int gpu_layers = 0;
  int gpu_experts_per_layer = 0;
  uint64_t device_bytes = 0;
  uint64_t host_bytes = 0;
  int device_positions = 0;
  int hosted_copies = 0;
  int strata_from = 0;
  std::optional<uint64_t> download_bytes;
  std::optional<uint64_t> upload_bytes;
};

struct OldLedger {
  std::vector<OldLevel> levels;
  uint64_t free_vram = 0;
  std::optional<uint64_t> host_budget;
  std::vector<OldWorkspace> workspace;
};

struct OldGrid {
  int align = 1;
  int base_rows = 0;
  int max_rows = 0;
};

struct OldInputs {
  plan::JointShape shape;
  OldLedger ledger;
  plan::StartupMeasurements measured;
  plan::CandidateWorkload workload;
  OldGrid grid;
  plan::ChosenCandidate current;
};

int64_t old_grid_step(int align, int base_rows) {
  const int64_t a = std::max(1, align);
  if (base_rows <= 0) return a;
  const int64_t b = base_rows;
  int64_t g = std::gcd(a, b);
  // std::gcd needs <numeric>; already included via rank_candidates.h chain.
  const int64_t step = a / g * b;
  if (step <= 0 || step > INT32_MAX) return 0;
  return step;
}

std::vector<int> explicit_rows(const OldInputs& in);

plan::MemoryNeeded to_needed(const OldInputs& in);

std::vector<plan::OffloadCandidate> rank_via_needed(const OldInputs& in,
                                                   std::vector<plan::RejectedCandidate>* refused = nullptr,
                                                   std::vector<plan::WiderIsSlower>* anomalies = nullptr) {
  plan::MemoryNeeded need = to_needed(in);
  return plan::rank_candidates(need, in.measured, in.workload, in.current, refused, anomalies);
}

std::vector<int> explicit_rows(const OldInputs& in) {
  const int align = std::max(1, in.grid.align);
  if (in.grid.max_rows <= 0 || in.workload.ctx <= 0) return {};
  const int64_t step = old_grid_step(align, in.grid.base_rows);
  if (step <= 0 || step > in.grid.max_rows) return {};
  const int prompt = std::max(0, in.workload.prompt_rows);
  std::vector<int> grid;
  if (prompt == 0) {
    grid.push_back(int(step));
    return grid;
  }
  const int64_t top = std::min<int64_t>(in.grid.max_rows, ((int64_t(prompt) + step - 1) / step) * step);
  for (int64_t r = step; r <= top; r += step) grid.push_back(int(r));
  return grid;
}

plan::MemoryNeeded to_needed(const OldInputs& in) {
  plan::MemoryNeeded need;
  need.epoch = 0;
  need.shape = in.shape;
  need.free_vram = in.ledger.free_vram;
  need.pinned_host_budget = in.ledger.host_budget;
  need.pageable_host_budget = in.ledger.host_budget;
  need.total_host_budget = std::nullopt;
  for (const auto& w : in.ledger.workspace) need.workspace.push_back({w.rows_per_pass, w.bytes});
  const std::vector<int> rows = explicit_rows(in);
  const int prompt = std::max(0, in.workload.prompt_rows);
  // Explicit enumeration: one CandidateQuote per level x grid row that covers
  // the prompt (grid rows are the legal widths; prompt-forced short tails are
  // priced as actual pass widths via the same rows list plus the tail).
  // For prompts that need a short tail below the grid (e.g. 1000 with base
  // 512), include the tail width explicitly so L3 can refuse it with position.
  std::vector<int> all_rows = rows;
  if (prompt > 0 && !rows.empty()) {
    const int top = rows.back();
    if (prompt > top) {
      const int tail = prompt - top;
      if (std::find(all_rows.begin(), all_rows.end(), tail) == all_rows.end()) all_rows.push_back(tail);
    } else if (prompt < rows.front()) {
      if (std::find(all_rows.begin(), all_rows.end(), prompt) == all_rows.end())
        all_rows.push_back(prompt);
    }
  }
  for (const auto& lv : in.ledger.levels) {
    for (int r : all_rows) {
      // Skip narrow rows below the base: P0 never narrows below the base.
      // The grid starts at the base; narrower explicit rows would re-cut tails.
      // Tests that need short-only prompts use base == tail (e.g. base 256
      // with prompt 100 handled via tail inclusion above).
      if (!rows.empty() && r < rows.front()) continue;
      plan::MemoryNeeded::CandidateQuote q;
      q.gpu_layers = lv.gpu_layers;
      q.gpu_experts_per_layer = lv.gpu_experts_per_layer;
      q.device_bytes = lv.device_bytes;
      q.host_pinned_bytes = lv.host_bytes;
      q.host_pageable_bytes = 0;
      q.session.device_bytes = 0;
      q.session.host_pinned_bytes = 0;
      q.session.host_pageable_bytes = 0;
      q.qsa_round_bytes = 0;
      q.qsa_prompt_bytes = 0;
      q.rows_per_pass = r;
      q.workspace_bytes = 0;
      for (const auto& w : in.ledger.workspace)
        if (w.rows_per_pass == r) q.workspace_bytes = w.bytes;
      q.device_positions = lv.device_positions;
      q.hosted_copies = lv.hosted_copies;
      q.kv_full_precision_rows = lv.strata_from;
      q.order = plan::PrefillOrder::pass_by_pass;
      q.cold_path = plan::ColdExpertPath::gpu_reads_ram;
      q.download_bytes = lv.download_bytes;
      q.upload_bytes = lv.upload_bytes;
      // Fresh loads with no current placement need explicit zero moves to
      // rank (unknown moves refuse even with no current).
      if (!q.download_bytes.has_value() && !q.upload_bytes.has_value() && !in.current.present) {
        q.download_bytes = 0;
        q.upload_bytes = 0;
      }
      q.return_bytes = std::nullopt;
      q.max_ctx = in.workload.ctx;
      q.candidate_id = plan::format_candidate_id(lv.gpu_layers, lv.gpu_experts_per_layer,
                                                 lv.device_positions, lv.hosted_copies, lv.strata_from,
                                                 q.order, q.cold_path, std::nullopt, r);
      q.epoch = 0;
      need.candidates.push_back(q);
    }
  }
  return need;
}

plan::JointShape small_shape() {
  plan::JointShape s;
  s.moe_visits = 4;
  s.topk = 2;
  s.experts = 8;
  s.expert_bytes = 1e6;
  // Measured cold-expert routing for the row counts the tests price:
  // uniform routing's touched counts (moe_visits * (experts - on_device) *
  // (1 - (1 - topk/experts)^rows)), so measured pricing matches the old
  // uniform expectations exactly at these points and log-interpolates
  // between them. Empty would mean unknown and refuse; tests provide it.
  const std::vector<int> rows = {1, 2, 4, 8, 16, 32, 64, 88, 100, 128, 256, 512, 1024};
  s.cold_rows = rows;
  s.cold_touched.resize(rows.size(), std::vector<double>(size_t(s.experts) + 1, 0.0));
  for (size_t i = 0; i < rows.size(); ++i) {
    const double touch = 1.0 - std::pow(1.0 - double(s.topk) / double(s.experts), double(rows[i]));
    for (int n = 0; n <= s.experts; ++n) {
      s.cold_touched[i][size_t(n)] = double(s.moe_visits) * double(s.experts - n) * touch;
    }
  }
  return s;
}

OldLevel level(int layers, int experts, uint64_t device_gb_x10, uint64_t host_gb_x10) {
  OldLevel r;
  r.gpu_layers = layers;
  r.gpu_experts_per_layer = experts;
  r.device_bytes = device_gb_x10 * 100000000ull;
  r.host_bytes = host_gb_x10 * 100000000ull;
  return r;
}

using Kind = plan::StartupMeasurements::Kind;

// One timing entry on the call's scope (or the given scope): kind, width,
// time, whether the transfer was shown able to run alongside compute, and
// the full candidate identity (L/E/D/H/S/R) plus pass start position it was
// measured for. Wall time and overlap credit need exact full identity: an
// entry without them (or missing /R) never prices wall time and never grants
// overlap.
void quote(plan::StartupMeasurements& m, int rows, double ms, Kind kind, bool overlap = false,
           const std::string& scope = "", const std::string& cid = "", std::optional<int> pos = std::nullopt) {
  plan::StartupMeasurements::Quote q;
  q.rows = rows;
  q.ms = ms;
  q.kind = kind;
  q.scope = scope.empty() ? m.scope : scope;
  q.candidate_id = cid;
  q.pass_pos = pos;
  q.overlap_evidenced = overlap;
  m.quotes.push_back(q);
}

// Base inputs with an explicit workspace quote (possibly zero bytes) for
// every grid row: missing rows are unknown, never silently zero. Every rate,
// room, and geometry is explicit: nothing here relies on a default.
OldInputs base_inputs() {
  OldInputs in;
  in.shape = small_shape();
  // 4 levels, 8 to 0 experts at 1 layer; device grows 100 MB an expert.
  in.ledger.levels = {level(1, 8, 108, 0), level(1, 7, 107, 1), level(1, 4, 104, 4), level(1, 0, 100, 8)};
  in.ledger.free_vram = 12000000000ull;
  in.ledger.host_budget = 10000000000ull;
  in.workload.ctx = 4096;
  in.workload.prompt_start = 0;
  in.workload.prompt_rows = 1024;
  in.workload.decode_tokens = 512;
  in.workload.plain_decode = true;  // exact 1 token in 1 row, passed explicitly
  in.measured.link.bytes_per_ms = 16e6;
  in.measured.link.shrink.bytes_per_ms = 16e6;
  in.measured.link.grow.bytes_per_ms = 16e6;
  in.grid.align = 16;
  in.grid.base_rows = 1024;
  in.grid.max_rows = 1024;
  for (int r : explicit_rows(in)) in.ledger.workspace.push_back({r, 0});
  return in;
}

// Re-quote the workspace for the input's own grid (the grid moves with the
// base, the prompt and the cap).
void reworkspace(OldInputs& in) {
  in.ledger.workspace.clear();
  for (int r : explicit_rows(in)) in.ledger.workspace.push_back({r, 0});
}

const plan::OffloadCandidate* find_rows(const std::vector<plan::OffloadCandidate>& v, int rows_per_pass) {
  for (const auto& p : v)
    if (p.rows_per_pass == rows_per_pass) return &p;
  return nullptr;
}
const plan::OffloadCandidate* find_rows(const std::vector<plan::OffloadCandidate>&&, int) = delete;

const plan::OffloadCandidate* find_experts(const std::vector<plan::OffloadCandidate>& v, int experts) {
  for (const auto& p : v)
    if (p.gpu_experts_per_layer == experts) return &p;
  return nullptr;
}
const plan::OffloadCandidate* find_experts(const std::vector<plan::OffloadCandidate>&&, int) = delete;

bool near(double a, double b, double eps = 1e-6) {
  return std::fabs(a - b) <= eps * std::max(1.0, std::fabs(b));
}

// The minimum engaged whole_ms; candidates with disengaged totals do not move it.
double min_whole(const std::vector<plan::OffloadCandidate>& v) {
  double m = 0;
  bool first = true;
  for (const auto& p : v) {
    if (!p.whole_ms) continue;
    if (first || *p.whole_ms < m) {
      m = *p.whole_ms;
      first = false;
    }
  }
  return m;
}

bool all_priced(const std::vector<plan::OffloadCandidate>& v) {
  for (const auto& p : v)
    if (!p.whole_ms || !p.compute_quoted) return false;
  return !v.empty();
}

bool refused_with(const std::vector<plan::RejectedCandidate>& refused, const std::string& want) {
  for (const auto& f : refused)
    if (f.reason.find(want) != std::string::npos) return true;
  return false;
}

}  // namespace

int main() {
  flyx::test::print_passes = true;

  {  // Determinism: the same inputs rank the same, whatever the level order.
    auto a = base_inputs(), b = base_inputs();
    quote(a.measured, 1024, 60.0, Kind::compute_only);
    quote(b.measured, 1024, 60.0, Kind::compute_only);
    std::reverse(b.ledger.levels.begin(), b.ledger.levels.end());
    const auto ra = rank_via_needed(a), rb = rank_via_needed(b);
    check(!ra.empty() && ra == rb, "the same inputs rank the same in any level order");
    check(rank_via_needed(a) == ra, "ranking twice gives the identical list");
  }

  {  // Rows grid: multiples of lcm(align, base_rows) within the cap, never below the base.
    auto in = base_inputs();
    quote(in.measured, 1024, 60.0, Kind::compute_only);
    check(explicit_rows(in) == std::vector<int>{1024}, "base 1024 and max 1024 admit the base width alone");
    const auto ranked_in = rank_via_needed(in);
    check(!ranked_in.empty(), "quoted base width ranks");
    for (const auto& p : ranked_in) check(p.rows_per_pass == 1024, "every candidate's rows are the legal grid");
    OldInputs narrow = base_inputs();
    narrow.grid.base_rows = 256;
    narrow.grid.max_rows = 1024;
    reworkspace(narrow);
    check(explicit_rows(narrow) == std::vector<int>({256, 512, 768, 1024}),
          "base 256 admits its multiples up to the cap");
    for (int r : explicit_rows(narrow)) check(r % 256 == 0 && r % 16 == 0, "grid rows are lcm multiples");
    OldInputs tiny = base_inputs();
    tiny.workload.prompt_rows = 100;
    reworkspace(tiny);
    quote(tiny.measured, 100, 10.0, Kind::compute_only);
    const auto ranked_tiny = rank_via_needed(tiny);
    check(!ranked_tiny.empty(), "short-only quoted prompt ranks at base width");
    for (const auto& p : ranked_tiny) check(p.rows_per_pass == 1024, "the grid starts at the base, never below");
  }

  {  // Monotonicity: more VRAM never picks a worse whole time (fully priced).
    auto tight = base_inputs(), roomy = base_inputs();
    tight.ledger.free_vram = 10500000000ull;  // holds E<=4 plus session/workspace
    roomy.ledger.free_vram = 12000000000ull;  // holds every level
    quote(tight.measured, 1024, 60.0, Kind::compute_only);
    quote(roomy.measured, 1024, 60.0, Kind::compute_only);
    const auto rt = rank_via_needed(tight), rr = rank_via_needed(roomy);
    check(all_priced(rt) && all_priced(rr), "both budgets rank fully priced candidates");
    if (all_priced(rt) && all_priced(rr))
      check(*rr.front().whole_ms <= *rt.front().whole_ms + 1e-9,
            "more VRAM picks no worse whole time (" + std::to_string(*rr.front().whole_ms) + " vs " +
                std::to_string(*rt.front().whole_ms) + " ms)");
  }

  {  // Decode hard bound, in units: rate is bytes/ms, target tok/s, so the
    // round budget is 1000 * rate * tokens_per_round / target_tok_s bytes.
    // At 16 GB/ms and 1 token/round, 4000 tok/s allows 4 MB a round: E8, E7
    // and E4 (0, 1 and 4 MB) rank, E0 (8 MB) is refused.
    auto in = base_inputs();
    quote(in.measured, 1024, 60.0, Kind::compute_only);
    in.workload.target_tok_s = 4000;
    const auto tight = rank_via_needed(in);
    check(!tight.empty() && tight.front().gpu_experts_per_layer == 8, "a tight decode bound keeps full residency");
    check(find_experts(tight, 7) && find_experts(tight, 4), "E7 and E4 fit the 4 MB round budget");
    check(!find_experts(tight, 0), "E0's 8 MB a round exceeds the 4 MB budget");
    for (const auto& p : tight) check(p.gpu_experts_per_layer >= 4, "nothing below the decode bound ranks");
    in.workload.target_tok_s = 1;  // loose: every level's rounds fit
    const auto loose = rank_via_needed(in);
    check(find_experts(loose, 0) && loose.size() > tight.size(), "a loose bound ranks the wider feasible set");
  }

  {  // Strict cost ordering, no band: a strictly cheaper candidate always
    // wins, however small the margin (here 0.1%, inside the old 0.5% band).
    // Width 512 costs 20.0, width 256 costs 2 x 10.01 = 20.02; the link is
    // zero (no expert bytes) so compute alone decides.
    OldInputs in = base_inputs();
    in.shape.experts = 0;
    in.shape.expert_bytes = 0;
    in.shape.topk = 0;
    in.ledger.levels = {level(1, 0, 100, 0)};
    in.grid.base_rows = 256;
    in.grid.max_rows = 512;
    in.workload.prompt_rows = 512;
    in.workload.decode_tokens = 0;
    reworkspace(in);
    quote(in.measured, 256, 10.01, Kind::compute_only);
    quote(in.measured, 512, 20.0, Kind::compute_only);
    const auto ranked = rank_via_needed(in);
    check(all_priced(ranked), "the margin fixture ranks fully priced candidates");
    if (all_priced(ranked)) {
      check(ranked.front().rows_per_pass == 512, "a 0.1% cheaper candidate wins: no tie band");
      check(near(*ranked.front().whole_ms, 20.0) && near(*find_rows(ranked, 256)->whole_ms, 20.02),
            "the margin is 0.1%, inside the old band");
    }
  }

  {  // Exact ties sort by stable candidate_id: equal cost, most experts or
    // not, the lexicographically smaller id ranks first.
    OldInputs in = base_inputs();
    in.shape.experts = 0;
    in.shape.expert_bytes = 0;
    in.shape.topk = 0;
    in.ledger.levels = {level(1, 8, 108, 0), level(1, 7, 107, 0), level(1, 4, 104, 0), level(1, 0, 100, 0)};
    in.grid.base_rows = 256;
    in.grid.max_rows = 512;
    in.workload.prompt_rows = 512;
    in.workload.decode_tokens = 0;
    reworkspace(in);
    quote(in.measured, 256, 10.0, Kind::compute_only);
    quote(in.measured, 512, 20.0, Kind::compute_only);
    const auto ranked = rank_via_needed(in);
    check(all_priced(ranked), "the tie fixture ranks fully priced candidates");
    if (all_priced(ranked)) {
      check(find_rows(ranked, 256) && find_rows(ranked, 512), "both legal widths rank, so the tie is exercised");
      for (size_t i = 1; i < ranked.size(); ++i)
        check(*ranked[i - 1].whole_ms <= *ranked[i].whole_ms + 1e-9, "costs ascend without a band");
      // Every point costs 20.0; candidate_ids ascend, so E0/R256 leads: the
      // old fuller-then-narrower rule would have led with E8.
      check(ranked.front().candidate_id == "L1/E0/D0/H0/S0/R256",
            "equal costs sort by candidate_id, not residency (" + ranked.front().candidate_id + ")");
      check(find_experts(ranked, 8) != nullptr, "the fullest level still ranks, on cost alone");
    }
  }

  {  // One scope per call: several layer groups or K/V layouts are refused.
    OldInputs lay = base_inputs();
    lay.ledger.levels = {level(1, 8, 108, 0), level(2, 8, 108, 0)};
    std::vector<plan::RejectedCandidate> refused;
    check(rank_via_needed(lay, &refused).empty(), "mixed layer groups do not rank against each other");
    check(refused_with(refused, "scope"), "the refusal names the scope precondition");
    OldInputs kv = base_inputs();
    kv.ledger.levels = {level(1, 8, 108, 0), level(1, 7, 107, 1)};
    kv.ledger.levels[1].device_positions = 2048;
    check(rank_via_needed(kv).empty(), "mixed K/V layouts do not rank against each other");
  }

  {  // Strictly cheapest wins with a move priced in: current placement at E0, E8
    // pays its quoted pages both ways, E0 stays on its explicit zero move.
    // No band can save the dearer candidate.
    auto in = base_inputs();
    in.ledger.levels = {level(1, 8, 108, 0), level(1, 0, 100, 8)};
    in.ledger.levels[0].download_bytes = 800000000ull;
    in.ledger.levels[0].upload_bytes = 800000000ull;
    in.ledger.levels[1].download_bytes = 0;  // explicit zero move: staying prices nothing
    in.ledger.levels[1].upload_bytes = 0;
    in.workload.decode_tokens = 0;  // prefill + switch only, so the arithmetic is exact
    quote(in.measured, 1024, 60.0, Kind::compute_only);
    in.current.present = true;
    in.current.gpu_layers = 1;
    in.current.gpu_experts_per_layer = 0;
    in.current.device_bytes = 100 * 100000000ull;
    const auto ranked = rank_via_needed(in);
    check(all_priced(ranked), "the move fixture ranks fully priced candidates");
    if (all_priced(ranked)) {
      check(near(*find_experts(ranked, 8)->whole_ms, 60.0 + 100.0),
            "each quoted direction prices at its own rate (0.8 GB out + 0.8 GB in at 16 GB/s)");
      check(near(*find_experts(ranked, 0)->whole_ms, 62.0), "the stayer pays compute plus link, no switch");
      check(ranked.front().gpu_experts_per_layer == 0, "the strictly cheaper candidate wins with a move priced in");
      check(near(*ranked.front().whole_ms, min_whole(ranked)), "the winner is the minimum whole_ms");
    }
    // The invariant holds across budgets, workloads and compute curves, on
    // fully priced rankings only.
    for (uint64_t vram : {10500000000ull, 12000000000ull}) {
      for (int prompt : {1024, 2048}) {
        auto w = base_inputs();
        w.ledger.free_vram = vram;
        w.workload.prompt_rows = prompt;
        reworkspace(w);
        quote(w.measured, 1024, 60.0, Kind::compute_only);
        const auto rr = rank_via_needed(w);
        if (all_priced(rr)) check(near(*rr.front().whole_ms, min_whole(rr)), "cheapest-first invariant holds");
      }
    }
  }

  {  // No extrapolation: grid rows outside the measured compute interval are refused.
    auto in = base_inputs();
    in.grid.base_rows = 256;
    in.grid.max_rows = 1024;
    quote(in.measured, 1024, 60.0, Kind::compute_only);  // quoted: 1024-row passes alone
    reworkspace(in);
    std::vector<plan::RejectedCandidate> refused;
    const auto ranked = rank_via_needed(in, &refused);
    check(!ranked.empty(), "the quoted width still ranks");
    for (const auto& p : ranked) check(p.rows_per_pass == 1024, "unmeasured widths are refused, never link-only ranked");
    check(refused_with(refused, "no timing evidence"),
          "the refusals name the missing timing evidence");
  }

  {  // Missing is not zero: rows without a workspace quote are refused.
    auto in = base_inputs();
    in.grid.base_rows = 256;
    in.grid.max_rows = 1024;
    in.ledger.workspace.clear();
    in.ledger.workspace.push_back({1024, 0});  // explicit zero quote for 1024 alone
    quote(in.measured, 1024, 60.0, Kind::compute_only);
    std::vector<plan::RejectedCandidate> refused;
    const auto ranked = rank_via_needed(in, &refused);
    for (const auto& p : ranked) check(p.rows_per_pass == 1024 && p.workspace_quoted, "only quoted rows rank");
    check(!ranked.empty() && refused_with(refused, "no workspace quote"),
          "unknown workspace is refused and named, never priced as 0");
  }

  {  // Overlap is per entry: without it a compute quote prices serial, with
    // it a pass costs max(compute, link) and `covered` reports the fit.
    auto overlap_inputs = [] {
      auto in = base_inputs();
      in.grid.base_rows = 256;
      in.grid.max_rows = 256;  // the grid is {256} alone
      in.ledger.levels = {level(1, 0, 100, 8)};  // all cold: 32 MB a 256-row pass, 2 ms
      in.ledger.workspace.clear();
      in.workload.prompt_rows = 256;
      in.workload.decode_tokens = 0;
      for (int r : explicit_rows(in)) in.ledger.workspace.push_back({r, 0});
      return in;
    };
    {
      // (a) 1 ms compute + 2 ms link without overlap evidence: serial 3 ms.
      auto in = overlap_inputs();
      quote(in.measured, 256, 1.0, Kind::compute_only);
      const auto ranked = rank_via_needed(in);
      const auto* serial = find_rows(ranked, 256);
      check(serial && serial->compute_quoted && serial->prefill_ms && near(*serial->prefill_ms, 3.0, 1e-3) &&
                !serial->covered,
            "1 ms compute + 2 ms link without overlap evidence prices 3 ms serial, coverage unknown");
    }
    {
      // (b) 1 ms compute + 2 ms link with compute-only + overlap evidence:
      // the pass costs the link, exposed.
      auto in = overlap_inputs();
      quote(in.measured, 256, 1.0, Kind::compute_only, true, "", "L1/E0/D0/H0/S0/R256", 0);
      const auto ranked = rank_via_needed(in);
      const auto* linky = find_rows(ranked, 256);
      check(linky && linky->compute_quoted && linky->prefill_ms && near(*linky->prefill_ms, 2.0, 1e-3) &&
                !linky->covered,
            "1 ms compute + 2 ms link with overlap evidence costs the link, exposed");
    }
    {
      // (c) 10 ms compute over 2 ms link with overlap evidence: covered.
      auto in = overlap_inputs();
      quote(in.measured, 256, 10.0, Kind::compute_only, true, "", "L1/E0/D0/H0/S0/R256", 0);
      const auto ranked = rank_via_needed(in);
      const auto* wide = find_rows(ranked, 256);
      check(wide && wide->compute_quoted && wide->prefill_ms && near(*wide->prefill_ms, 10.0) && wide->covered,
            "10 ms compute over 2 ms link with overlap evidence costs compute, covered, quoted");
    }
    {
      // (f) A lower bound never ranks as a partial: it is refused with its
      // pass position, row count, coverage status (proven vs unknown), and
      // link subtotal diagnostic.
      auto in = overlap_inputs();
      quote(in.measured, 256, 5.0, Kind::compute_lower_bound, true, "", "L1/E0/D0/H0/S0/R256", 0);
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = rank_via_needed(in, &refused);
      check(ranked.empty() && refused_with(refused, "compute lower bound only at position 0 (256 rows)") &&
                refused_with(refused, "coverage proven") && refused_with(refused, "link subtotal 2.000 ms"),
            "lower bound with overlap evidence is refused with coverage proven and link subtotal");
      // Without overlap evidence, or with the bound below the link, coverage stays unknown in the refusal.
      auto bare2 = overlap_inputs();
      quote(bare2.measured, 256, 5.0, Kind::compute_lower_bound);
      std::vector<plan::RejectedCandidate> bare_refused;
      const auto ranked_noflag = rank_via_needed(bare2, &bare_refused);
      check(ranked_noflag.empty() &&
                refused_with(bare_refused, "compute lower bound only at position 0 (256 rows)") &&
                refused_with(bare_refused, "coverage unknown"),
            "lower bound without overlap evidence is refused with coverage unknown");
      auto short2 = overlap_inputs();
      quote(short2.measured, 256, 1.0, Kind::compute_lower_bound, true, "", "L1/E0/D0/H0/S0/R256", 0);
      std::vector<plan::RejectedCandidate> short_refused;
      const auto ranked_short = rank_via_needed(short2, &short_refused);
      check(ranked_short.empty() &&
                refused_with(short_refused, "compute lower bound only at position 0 (256 rows)") &&
                refused_with(short_refused, "coverage unknown"),
            "lower bound below the link is refused with coverage unknown");
    }
  }

  {  // Wall prices once: a matching scoped wall quote is the pass's whole
    // cost, never topped up with the transfer it already holds.
    auto wall_inputs = [] {
      auto in = base_inputs();
      in.grid.base_rows = 256;
      in.grid.max_rows = 256;
      in.ledger.levels = {level(1, 0, 100, 8)};
      in.ledger.workspace.clear();
      in.workload.prompt_rows = 256;
      in.workload.decode_tokens = 0;
      for (int r : explicit_rows(in)) in.ledger.workspace.push_back({r, 0});
      return in;
    };
    {
      // (d) Matching scoped wall: priced once.
      auto in = wall_inputs();
      quote(in.measured, 256, 10.0, Kind::wall_end_to_end, false, "", "L1/E0/D0/H0/S0/R256", 0);
      const auto ranked = rank_via_needed(in);
      const auto* wall = find_rows(ranked, 256);
      check(wall && wall->compute_quoted && wall->prefill_ms && near(*wall->prefill_ms, 10.0, 1e-3) &&
                !wall->covered,
            "matching wall prices once: 10 ms, no top-up, coverage unknown");
    }
    {
      // (e) A wall quote from another scope is invisible: zero valid quotes in
      // scope, so the candidate is refused for missing timing evidence (no partial).
      auto in = wall_inputs();
      quote(in.measured, 256, 10.0, Kind::wall_end_to_end, false, "other-scope");
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = rank_via_needed(in, &refused);
      check(ranked.empty() && refused_with(refused, "no timing evidence") &&
                refused_with(refused, "position 0 (256 rows)") && refused_with(refused, "link subtotal 2.000 ms"),
            "non-matching wall is not reused and empty scope refuses with position, rows, and link subtotal");
    }
  }

  {  // Zero partial candidates in ranked: only fully priced candidates rank;
    // unquoted tails and empty scopes refuse into rejected_candidates.
    // Base 512, prompt 1000: 512 leaves a 488-row tail below [512,1024]
    // (refused at position 512, 488 rows); 1024 covers the prompt in one pass (ranked).
    auto in = base_inputs();
    in.grid.base_rows = 512;
    in.grid.max_rows = 1024;
    in.ledger.levels = {level(1, 0, 100, 8)};
    in.workload.prompt_rows = 1000;
    reworkspace(in);
    quote(in.measured, 512, 20.0, Kind::compute_only);
    quote(in.measured, 1024, 40.0, Kind::compute_only);  // equal per row: no width anomaly here
    std::vector<plan::RejectedCandidate> refused;
    const auto ranked = rank_via_needed(in, &refused);
    check(ranked.size() == 1 && all_priced(ranked), "only the fully priced candidate ranks (zero partials)");
    if (ranked.size() == 1) {
      check(ranked[0].rows_per_pass == 1024 && ranked[0].compute_quoted && ranked[0].whole_ms,
            "the fully priced candidate orders first, totals engaged");
    }
    check(refused_with(refused, "no timing evidence at position 512 (488 rows)"),
          "the tail-unquoted candidate is refused naming position 512 and 488 rows");
    // Empty timing scope (zero quotes): refused with position, rows, and link subtotal.
    auto bare = base_inputs();
    bare.ledger.levels = {level(1, 0, 100, 8)};
    bare.workload.prompt_rows = 256;
    reworkspace(bare);
    std::vector<plan::RejectedCandidate> bare_refused;
    const auto bl = rank_via_needed(bare, &bare_refused);
    check(bl.empty() && refused_with(bare_refused, "no timing evidence") &&
              refused_with(bare_refused, "position 0 (256 rows)") &&
              refused_with(bare_refused, "link subtotal 2.000 ms"),
          "empty timing scope ranks nothing and refuses with position, rows, and link subtotal");
  }

  {  // A same-size exchange still moves data: the net device-byte change is
    // zero, yet both directions price at their own measured rates.
    auto in = base_inputs();
    OldLevel swap = level(1, 7, 108, 0);  // same device bytes as the current placement's E8
    swap.download_bytes = 500000000ull;
    swap.upload_bytes = 500000000ull;
    in.ledger.levels = {swap};
    in.measured.link.shrink.bytes_per_ms = 8e6;
    in.measured.link.grow.bytes_per_ms = 16e6;
    in.workload.decode_tokens = 0;
    quote(in.measured, 1024, 60.0, Kind::compute_only);
    in.current.present = true;
    in.current.gpu_layers = 1;
    in.current.gpu_experts_per_layer = 8;
    in.current.device_bytes = 108 * 100000000ull;
    const auto ranked = rank_via_needed(in);
    check(ranked.size() == 1, "the quoted exchange ranks");
    if (!ranked.empty())
      check(near(ranked[0].switch_ms, 500000000.0 / 8e6 + 500000000.0 / 16e6, 1e-9),
            "zero net change still prices both directions (62.5 ms out + 31.25 ms in)");
  }

  {  // No guessed transitions: a move without quoted bytes, or with quoted
    // bytes but no measured rate for a moving direction, is refused.
    auto move_inputs = [] {
      auto in = base_inputs();
      OldLevel swap = level(1, 7, 108, 0);
      swap.download_bytes = 500000000ull;
      swap.upload_bytes = 500000000ull;
      in.ledger.levels = {swap};
      quote(in.measured, 1024, 60.0, Kind::compute_only);
      in.current.present = true;
      in.current.gpu_layers = 1;
      in.current.gpu_experts_per_layer = 8;
      in.current.device_bytes = 108 * 100000000ull;
      return in;
    };
    {
      auto in = move_inputs();
      in.ledger.levels[0].download_bytes.reset();
      std::vector<plan::RejectedCandidate> refused;
      check(rank_via_needed(in, &refused).empty(), "a move without quoted bytes does not rank");
      check(refused_with(refused, "no transition quote"), "the refusal names the missing transition quote");
    }
    {
      auto in = move_inputs();
      in.measured.link.grow.bytes_per_ms = 0;  // upload moves, but its rate is unmeasured
      std::vector<plan::RejectedCandidate> refused;
      check(rank_via_needed(in, &refused).empty(), "a move without its direction's rate does not rank");
      check(refused_with(refused, "no measured page rate"), "the refusal names the missing directional rate");
    }
    {
      // A quoted zero in a direction that moves nothing needs no rate: a
      // pure download prices the shrink rate alone.
      auto in = move_inputs();
      in.ledger.levels[0].upload_bytes = 0;
      in.measured.link.grow.bytes_per_ms = 0;
      const auto ranked = rank_via_needed(in);
      check(ranked.size() == 1 && near(ranked[0].switch_ms, 500000000.0 / 16e6, 1e-9),
            "a quoted-zero direction moves nothing and needs no rate");
    }
  }

  {  // No guessed link, room, or yield: missing inputs refuse, never default.
    {
      auto in = base_inputs();  // no link rate: not even the tightest candidate may price a transfer
      in.measured.link.bytes_per_ms = 0;
      std::vector<plan::RejectedCandidate> refused;
      check(rank_via_needed(in, &refused).empty(), "no link rate ranks nothing");
      check(refused_with(refused, "no measured link rate"), "the refusal names the missing link rate");
    }
    {
      auto in = base_inputs();  // unknown host budget: room is unknown, never unbounded
      in.ledger.host_budget.reset();
      std::vector<plan::RejectedCandidate> refused;
      check(rank_via_needed(in, &refused).empty(), "no host budget ranks nothing");
      check(refused_with(refused, "no host budget quote"), "the refusal names the missing host budget");
    }
    {
      // A measured zero budget is real (a cgroup limit): zero host need still fits.
      auto in = base_inputs();
      in.ledger.levels = {level(1, 8, 108, 0)};  // device bytes only, no host need
      quote(in.measured, 1024, 60.0, Kind::compute_only);
      in.ledger.host_budget = uint64_t{0};
      check(!rank_via_needed(in).empty(), "a measured zero budget fits zero host need");
    }
    {
      // A measured zero budget rejects host need: the E0 level needs 8 GB in host memory.
      auto in = base_inputs();
      in.ledger.levels = {level(1, 0, 100, 8)};
      quote(in.measured, 1024, 60.0, Kind::compute_only);
      in.ledger.host_budget = uint64_t{0};
      check(rank_via_needed(in).empty(), "a measured zero budget rejects host need");
    }
    {
      // Rows without yield refuse where decode runs.
      auto in = base_inputs();
      in.workload.plain_decode = false;
      in.workload.decode_rows = 1;
      in.workload.tokens_per_round.reset();
      std::vector<plan::RejectedCandidate> refused;
      check(rank_via_needed(in, &refused).empty(), "no yield ranks nothing where decode runs");
      check(refused_with(refused, "no decode geometry quote"), "the refusal names the missing yield");
    }
    {
      // Yield without rows refuses where decode runs.
      auto in = base_inputs();
      in.workload.plain_decode = false;
      in.workload.decode_rows.reset();
      in.workload.tokens_per_round = 1.0;
      std::vector<plan::RejectedCandidate> refused;
      check(rank_via_needed(in, &refused).empty(), "no decode rows ranks nothing where decode runs");
      check(refused_with(refused, "no decode geometry quote"), "the refusal names the missing decode rows");
    }
    {
      // Plain decode beside explicit geometry is contradictory.
      auto in = base_inputs();
      in.workload.decode_rows = 1;
      std::vector<plan::RejectedCandidate> refused;
      check(rank_via_needed(in, &refused).empty(), "plain decode beside explicit rows refuses");
      check(refused_with(refused, "contradictory decode geometry"), "the refusal names the contradiction");
    }
    {
      // Plain decode's 1 token in 1 row is explicit, never defaulted: the
      // struct carries no 1/1 defaults, and omitted geometry refuses.
      check(!OldInputs{}.workload.plain_decode &&
                !OldInputs{}.workload.decode_rows &&
                !OldInputs{}.workload.tokens_per_round,
            "decode geometry defaults to unset, never to plain decode");
      auto explicit_in = base_inputs();
      quote(explicit_in.measured, 1024, 60.0, Kind::compute_only);
      const auto ranked = rank_via_needed(explicit_in);
      check(!ranked.empty(), "explicit plain decode geometry ranks");
      auto omitted = base_inputs();
      quote(omitted.measured, 1024, 60.0, Kind::compute_only);
      omitted.workload.plain_decode = false;
      std::vector<plan::RejectedCandidate> refused;
      check(rank_via_needed(omitted, &refused).empty(), "omitted geometry refuses where decode runs");
      check(refused_with(refused, "no decode geometry quote"), "the refusal names the omitted geometry");
      // And where no decode runs, the geometry is unused and unneeded (both
      // with prompt_rows > 0 and with prompt_rows == 0 where no prefill runs).
      auto idle = base_inputs();
      quote(idle.measured, 1024, 60.0, Kind::compute_only);
      idle.workload.decode_tokens = 0;
      idle.workload.plain_decode = false;
      check(!rank_via_needed(idle).empty(), "no decode needs no decode geometry");
      auto decode_only = base_inputs();
      decode_only.workload.prompt_rows = 0;
      check(all_priced(rank_via_needed(decode_only)),
            "prompt_rows == 0 runs zero prefill passes and ranks decode+switch without prefill quotes");
    }
  }

  {  // Width anomaly: within one timing kind, a wider width slower per row
    // than a narrower one is reported as a suspect measurement of that kind,
    // its candidates are marked, and the order still follows cost alone (the
    // wider width wins here on fewer passes: no retreat, no narrowing).
    auto in = base_inputs();
    in.grid.base_rows = 256;
    in.grid.max_rows = 512;
    in.ledger.levels = {level(1, 0, 100, 8)};  // 32 MB (2 ms) a pass whatever its width
    in.workload.prompt_rows = 512;
    in.workload.decode_tokens = 0;
    reworkspace(in);
    in.measured.scope = "test-passes";   // the input names its timing scope; anomalies echo it
    quote(in.measured, 256, 10.0, Kind::compute_only);  // 0.0390625 ms/row
    quote(in.measured, 512, 21.0, Kind::compute_only);  // 0.041015625 ms/row: slower a row, yet 23 ms < 24 ms a prompt
    std::vector<plan::WiderIsSlower> anomalies;
    const auto ranked = rank_via_needed(in, nullptr, &anomalies);
    check(plan::StartupMeasurements{}.scope == "prefill_pass_compute", "the timing input names P0's scope by default");
    check(anomalies.size() == 1, "the inversion is reported once");
    if (anomalies.size() == 1) {
      check(anomalies[0].kind == Kind::compute_only, "the anomaly names the quote kind that held it");
      check(anomalies[0].scope == "test-passes", "the anomaly echoes the input's timing scope");
      check(anomalies[0].narrower_rows == 256 && anomalies[0].wider_rows == 512,
            "the anomaly names the offending widths");
      check(near(anomalies[0].narrower_ms_per_row, 10.0 / 256) && near(anomalies[0].wider_ms_per_row, 21.0 / 512),
            "the anomaly carries both per-row values");
    }
    check(ranked.size() == 2, "both widths still rank");
    if (ranked.size() == 2) {
      check(ranked[0].rows_per_pass == 512 && ranked[1].rows_per_pass == 256,
            "the wider width still wins on cost: the flag never retreats");
      check(ranked[0].timing_looks_wrong && ranked[1].timing_looks_wrong,
            "candidates drawing compute from the suspect interval are marked");
      check(!ranked[0].covered && !ranked[1].covered, "serial prices never claim coverage");
    }
    // A monotone curve reports nothing and marks nothing.
    auto clean = base_inputs();
    clean.grid.base_rows = 256;
    clean.grid.max_rows = 512;
    clean.ledger.levels = {level(1, 0, 100, 8)};
    clean.workload.prompt_rows = 512;
    clean.workload.decode_tokens = 0;
    reworkspace(clean);
    quote(clean.measured, 256, 10.0, Kind::compute_only);
    quote(clean.measured, 512, 20.0, Kind::compute_only);  // equal per row: no anomaly
    quote(clean.measured, 256, 12.0, Kind::wall_end_to_end, false, "", "L1/E0/D0/H0/S0/R256", 0);
    quote(clean.measured, 512, 24.0, Kind::wall_end_to_end, false, "", "L1/E0/D0/H0/S0/R512", 0);  // equal per row: no anomaly either
    std::vector<plan::WiderIsSlower> none;
    const auto tidy = rank_via_needed(clean, nullptr, &none);
    check(none.empty(), "a monotone curve reports no anomaly");
    for (const auto& p : tidy) check(!p.timing_looks_wrong, "no anomaly marks no candidate");
  }

  {  // Kinds never compare across: a compute-only sample is a different
    // quantity than a wall sample, so a narrow compute quote beside a wider
    // wall quote (or the reverse) flags nothing.
    auto mixed_inputs = [] {
      auto in = base_inputs();
      in.grid.base_rows = 256;
      in.grid.max_rows = 512;
      in.ledger.levels = {level(1, 0, 100, 8)};
      in.workload.prompt_rows = 512;
      in.workload.decode_tokens = 0;
      reworkspace(in);
      return in;
    };
    {
      // Wall inverts, compute is monotone: exactly the wall anomaly.
      auto in = mixed_inputs();
      quote(in.measured, 256, 12.0, Kind::wall_end_to_end, false, "", "L1/E0/D0/H0/S0/R256", 0);
      quote(in.measured, 512, 25.0, Kind::wall_end_to_end, false, "", "L1/E0/D0/H0/S0/R512", 0);  // slower a row
      quote(in.measured, 256, 10.0, Kind::compute_only);
      quote(in.measured, 512, 20.0, Kind::compute_only);
      std::vector<plan::WiderIsSlower> anomalies;
      const auto ranked = rank_via_needed(in, nullptr, &anomalies);
      check(anomalies.size() == 1 && anomalies[0].kind == Kind::wall_end_to_end,
            "a wall-only inversion reports one wall anomaly");
      check(ranked.size() == 2 && ranked[0].timing_looks_wrong && ranked[1].timing_looks_wrong,
            "full-width wall inversion marks both nominal wall-priced candidates");
    }
    {
      // Compute inverts, wall is monotone: exactly the compute anomaly.
      auto in = mixed_inputs();
      quote(in.measured, 256, 12.0, Kind::wall_end_to_end, false, "", "L1/E0/D0/H0/S0/R256", 0);
      quote(in.measured, 512, 24.0, Kind::wall_end_to_end, false, "", "L1/E0/D0/H0/S0/R512", 0);
      quote(in.measured, 256, 10.0, Kind::compute_only);
      quote(in.measured, 512, 21.0, Kind::compute_only);  // slower a row
      std::vector<plan::WiderIsSlower> anomalies;
      rank_via_needed(in, nullptr, &anomalies);
      check(anomalies.size() == 1 && anomalies[0].kind == Kind::compute_only,
            "a compute-only inversion reports one compute anomaly");
    }
    {
      // One point a kind: no adjacency within either kind, no anomaly.
      auto in = mixed_inputs();
      quote(in.measured, 256, 10.0, Kind::compute_only);
      quote(in.measured, 512, 21.0, Kind::wall_end_to_end, false, "", "L1/E0/D0/H0/S0/R512", 0);
      std::vector<plan::WiderIsSlower> anomalies;
      rank_via_needed(in, nullptr, &anomalies);
      check(anomalies.empty(), "a narrow compute quote beside a wider wall quote never pairs across kinds");
    }
    {
      // Different scopes never compare: inversions in another scope are invisible.
      auto in = mixed_inputs();
      in.measured.scope = "test-passes";
      quote(in.measured, 256, 10.0, Kind::compute_only, false, "other-scope");
      quote(in.measured, 512, 21.0, Kind::compute_only, false, "other-scope");  // inverted, elsewhere
      std::vector<plan::WiderIsSlower> anomalies;
      rank_via_needed(in, nullptr, &anomalies);
      check(anomalies.empty(), "different-scope entries never compare and never flag");
    }
  }

  {  // An equal-count, equal-bytes exchange with quoted bytes still moves
    // them: equal counts and equal device bytes prove nothing, so both
    // directions price at their measured rates.
    auto exchange_inputs = [] {
      auto in = base_inputs();
      OldLevel same = level(1, 8, 108, 0);  // same counts and bytes as the current placement
      in.ledger.levels = {same};
      in.workload.decode_tokens = 0;
      quote(in.measured, 1024, 60.0, Kind::compute_only);
      in.current.present = true;
      in.current.gpu_layers = 1;
      in.current.gpu_experts_per_layer = 8;
      in.current.device_bytes = 108 * 100000000ull;
      return in;
    };
    {
      // (a) Nonzero directional bytes with unverified identity price both ways.
      auto in = exchange_inputs();
      in.ledger.levels[0].download_bytes = 500000000ull;
      in.ledger.levels[0].upload_bytes = 500000000ull;
      const auto ranked = rank_via_needed(in);
      check(ranked.size() == 1 && near(ranked[0].switch_ms, 500000000.0 / 16e6 * 2, 1e-9),
            "equal counts and bytes with quoted bytes price both directions (100 ms switch)");
    }
    {
      // (b) Omitted bytes with unverified identity refuse: unknown transition.
      auto in = exchange_inputs();
      std::vector<plan::RejectedCandidate> refused;
      check(rank_via_needed(in, &refused).empty(), "omitted bytes with unverified identity refuse");
      check(refused_with(refused, "no transition quote"), "the refusal names the unknown transition");
    }
    {
      // (c) An explicit zero move skips pricing even with unverified identity.
      auto in = exchange_inputs();
      in.ledger.levels[0].download_bytes = 0;
      in.ledger.levels[0].upload_bytes = 0;
      const auto ranked = rank_via_needed(in);
      check(ranked.size() == 1 && ranked[0].switch_ms == 0,
            "an explicit zero move prices no switch (100 ms would prove movement)");
    }
    {
      // (d) A verified identity match with no move prices nothing: no quotes needed.
      auto in = exchange_inputs();
      in.current.candidate_id = "L1/E8/D0/H0/S0/R1024";  // the candidate's id, verified out of band
      const auto ranked = rank_via_needed(in);
      check(ranked.size() == 1 && ranked[0].switch_ms == 0,
            "a verified identity match with no move prices no switch");
      // Verified identity with contradictory nonzero bytes still prices them.
      auto moved = exchange_inputs();
      moved.current.candidate_id = "L1/E8/D0/H0/S0/R1024";
      moved.ledger.levels[0].download_bytes = 500000000ull;
      moved.ledger.levels[0].upload_bytes = 500000000ull;
      const auto priced = rank_via_needed(moved);
      check(priced.size() == 1 && near(priced[0].switch_ms, 500000000.0 / 16e6 * 2, 1e-9),
            "verified identity with contradictory bytes still prices both directions");
    }
  }

  {  // Duplicate placements collapse by candidate_id to the cheapest quote.
    auto in = base_inputs();
    in.ledger.levels = {level(1, 8, 108, 0), level(1, 8, 108, 0)};
    quote(in.measured, 1024, 60.0, Kind::compute_only);
    const auto ranked = rank_via_needed(in);
    check(ranked.size() == 1, "duplicate candidate_id collapses to one entry");
    for (size_t i = 1; i < ranked.size(); ++i)
      check(!(ranked[i].candidate_id == ranked[0].candidate_id), "no candidate_id ranks twice");
  }

  {  // Degenerate inputs rank nothing, deterministically.
    check(rank_via_needed(OldInputs{}).empty(), "default inputs rank nothing");
    auto in = base_inputs();
    in.ledger.levels.clear();
    check(rank_via_needed(in).empty(), "no ledger levels rank nothing");
    in = base_inputs();
    in.grid.max_rows = 0;
    check(rank_via_needed(in).empty(), "no pass cap ranks nothing");
    in = base_inputs();
    in.workload.ctx = 0;
    check(rank_via_needed(in).empty(), "no context ranks nothing");
    in = base_inputs();
    in.ledger.free_vram = 1;  // nothing fits
    check(rank_via_needed(in).empty(), "no feasible candidate ranks nothing");
  }

  {  // Switch price: with an current the move's quoted pages enter whole_ms.
    auto in = base_inputs();
    in.ledger.levels = {level(1, 8, 108, 0), level(1, 0, 100, 8)};
    for (auto& l : in.ledger.levels) {
      l.download_bytes = 0;  // staying or shrinking onto free room: priced per direction below
      l.upload_bytes = 0;
    }
    quote(in.measured, 1024, 60.0, Kind::compute_only);
    in.current.present = true;
    in.current.gpu_layers = 1;
    in.current.gpu_experts_per_layer = 8;
    in.current.device_bytes = 108 * 100000000ull;
    const auto ranked = rank_via_needed(in);
    const auto* stay = find_rows(ranked, 1024);
    check(stay && stay->switch_ms == 0, "staying on the current placement moves no pages");
    // Leaving quotes only the download: 0.8 GB out at the shrink rate.
    auto away = base_inputs();
    away.ledger.levels = {level(1, 0, 100, 8)};
    away.ledger.levels[0].download_bytes = 800000000ull;
    away.ledger.levels[0].upload_bytes = 0;
    quote(away.measured, 1024, 60.0, Kind::compute_only);
    away.current = in.current;
    const auto moved = rank_via_needed(away);
    check(moved.size() == 1 && near(moved[0].switch_ms, 800000000.0 / 16e6, 1e-9),
          "leaving the current prices its quoted pages in switch_ms");
  }

  {  // Wall binds to placement and position: two splits share the scope,
    // only E8 carries a matching wall quote; E0 must not inherit it.
    auto in = base_inputs();
    in.ledger.levels = {level(1, 8, 108, 0), level(1, 0, 100, 8)};
    in.workload.decode_tokens = 0;  // prefill only, so the arithmetic is exact
    quote(in.measured, 1024, 60.0, Kind::compute_only);
    quote(in.measured, 1024, 50.0, Kind::wall_end_to_end, false, "", "L1/E8/D0/H0/S0/R1024", 0);
    const auto ranked = rank_via_needed(in);
    const auto* e8 = find_experts(ranked, 8);
    const auto* e0 = find_experts(ranked, 0);
    check(e8 && e8->compute_quoted && e8->prefill_ms && near(*e8->prefill_ms, 50.0),
          "the split with the matching wall quote prices it once");
    check(e0 && e0->compute_quoted && e0->prefill_ms && near(*e0->prefill_ms, 62.0, 1e-3),
          "the split without a wall quote prices compute plus link, never the other's wall");
    if (e8 && e0) check(*e8->whole_ms < *e0->whole_ms, "wall-priced E8 wins on its own quote");
  }

  {  // No wall interpolation: wall quotes at 256 and 1024 rows never price a
    // 512-row pass, even with exact placement and position.
    OldInputs in = base_inputs();
    in.shape.experts = 0;
    in.shape.expert_bytes = 0;
    in.shape.topk = 0;  // zero link: compute alone decides
    in.ledger.levels = {level(1, 0, 100, 0)};
    in.grid.base_rows = 256;
    in.grid.max_rows = 1024;
    in.workload.prompt_rows = 512;
    in.workload.decode_tokens = 0;
    reworkspace(in);
    quote(in.measured, 256, 1000.0, Kind::wall_end_to_end, false, "", "L1/E0/D0/H0/S0/R256", 0);
    quote(in.measured, 1024, 4000.0, Kind::wall_end_to_end, false, "", "L1/E0/D0/H0/S0/R1024", 0);
    quote(in.measured, 256, 10.0, Kind::compute_only);
    quote(in.measured, 1024, 40.0, Kind::compute_only);
    const auto ranked = rank_via_needed(in);
    const auto* half = find_rows(ranked, 512);
    check(half && half->compute_quoted && half->prefill_ms && near(*half->prefill_ms, 20.0),
          "an unmeasured width interpolates compute but never wall (20 ms, not 2000 ms)");
  }

  {  // Pass position binds: a wall quote for pass_pos 0 never prices the
    // pass at reused 8192, and overlap evidence elsewhere grants nothing.
    auto in = base_inputs();
    in.ledger.levels = {level(1, 0, 100, 8)};
    in.grid.base_rows = 256;
    in.grid.max_rows = 256;
    in.ledger.workspace.clear();
    in.workload.ctx = 16384;
    in.workload.prompt_start = 8192;
    in.workload.prompt_rows = 256;
    in.workload.decode_tokens = 0;
    for (int r : explicit_rows(in)) in.ledger.workspace.push_back({r, 0});
    quote(in.measured, 256, 10.0, Kind::wall_end_to_end, false, "", "L1/E0/D0/H0/S0/R256", 0);
    quote(in.measured, 256, 60.0, Kind::compute_only);
    const auto ranked = rank_via_needed(in);
    const auto* at = find_rows(ranked, 256);
    check(at && at->compute_quoted && at->prefill_ms && near(*at->prefill_ms, 62.0, 1e-3),
          "a wall quote for another pass position is a miss: compute plus link prices");
  }

  {  // Same-sample overlap: two entries at one width never cross-borrow the
    // flag; the first selected entry without evidence prices serial.
    auto in = base_inputs();
    in.ledger.levels = {level(1, 0, 100, 8)};  // all cold: 32 MB (2 ms) a 256-row pass
    in.grid.base_rows = 256;
    in.grid.max_rows = 256;
    in.ledger.workspace.clear();
    in.workload.prompt_rows = 256;
    in.workload.decode_tokens = 0;
    for (int r : explicit_rows(in)) in.ledger.workspace.push_back({r, 0});
    quote(in.measured, 256, 10.0, Kind::compute_only, false, "", "L1/E0/D0/H0/S0/R256", 0);
    quote(in.measured, 256, 10.0, Kind::compute_only, true, "", "L1/E0/D0/H0/S0/R256", 0);
    const auto ranked = rank_via_needed(in);
    const auto* serial = find_rows(ranked, 256);
    check(serial && serial->compute_quoted && serial->prefill_ms && near(*serial->prefill_ms, 12.0, 1e-3) &&
              !serial->covered,
          "overlap is not borrowed from an unselected same-width entry: 10 ms compute + 2 ms link serial");
  }

  {  // Lower bounds never flag: real compute improves 50 to 40 us/row while
    // two lower bounds rise 10 to 30 us/row: zero WiderIsSlower pairs.
    auto in = base_inputs();
    in.shape.experts = 0;
    in.shape.expert_bytes = 0;
    in.shape.topk = 0;  // zero link keeps the arithmetic exact
    in.ledger.levels = {level(1, 0, 100, 0)};
    in.grid.base_rows = 256;
    in.grid.max_rows = 512;
    in.workload.prompt_rows = 512;
    in.workload.decode_tokens = 0;
    reworkspace(in);
    quote(in.measured, 256, 12.8, Kind::compute_only);   // 50 us/row
    quote(in.measured, 512, 20.48, Kind::compute_only);  // 40 us/row: improving
    quote(in.measured, 256, 2.56, Kind::compute_lower_bound);   // 10 us/row
    quote(in.measured, 512, 15.36, Kind::compute_lower_bound);  // 30 us/row: rising, still a bound
    std::vector<plan::WiderIsSlower> anomalies;
    const auto ranked = rank_via_needed(in, nullptr, &anomalies);
    check(anomalies.empty(), "rising lower bounds beside improving compute flag nothing");
    for (const auto& p : ranked) check(!p.timing_looks_wrong, "no bound ever marks a candidate");
    // And bounds still work as coverage diagnostics in refused: bound-only
    // quotes with exact identity and overlap report coverage proven in
    // rejected_candidates without fabricating a total or entering ranked.
    auto bare = base_inputs();
    bare.shape.experts = 0;
    bare.shape.expert_bytes = 0;
    bare.shape.topk = 0;
    bare.ledger.levels = {level(1, 0, 100, 0)};
    bare.grid.base_rows = 512;
    bare.grid.max_rows = 512;
    bare.workload.prompt_rows = 512;
    bare.workload.decode_tokens = 0;
    reworkspace(bare);
    quote(bare.measured, 512, 15.36, Kind::compute_lower_bound, true, "", "L1/E0/D0/H0/S0/R512", 0);
    std::vector<plan::RejectedCandidate> bare_refused;
    const auto bl = rank_via_needed(bare, &bare_refused);
    check(bl.empty() && refused_with(bare_refused, "compute lower bound only at position 0 (512 rows)") &&
              refused_with(bare_refused, "coverage proven"),
          "an identified bound with overlap evidence is refused with coverage proven and no ranked entry");
  }

  {  // Full candidate_id binding across /R256 and /R512 on a 600-row prompt:
    // both candidates reach pass_pos 512 with an 88-row tail, yet a wall or
    // overlap-evidenced quote bound to /R256 matches ONLY /R256 (and vice versa).
    auto tail_inputs = [] {
      auto in = base_inputs();
      in.ledger.levels = {level(1, 0, 100, 8)};
      in.grid.base_rows = 256;
      in.grid.max_rows = 512;
      in.workload.prompt_start = 0;
      in.workload.prompt_rows = 600;
      in.workload.decode_tokens = 0;
      reworkspace(in);
      return in;
    };
    {
      // Wall quote bound to /R256 at (pos=512, rows=88) prices ONLY /R256;
      // /R512 has no quote at (pos=512, rows=88) and is refused (never partial).
      auto in = tail_inputs();
      quote(in.measured, 256, 10.0, Kind::wall_end_to_end, false, "", "L1/E0/D0/H0/S0/R256", 0);
      quote(in.measured, 256, 10.0, Kind::wall_end_to_end, false, "", "L1/E0/D0/H0/S0/R256", 256);
      quote(in.measured, 88, 4.0, Kind::wall_end_to_end, false, "", "L1/E0/D0/H0/S0/R256", 512);
      quote(in.measured, 512, 20.0, Kind::wall_end_to_end, false, "", "L1/E0/D0/H0/S0/R512", 0);
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = rank_via_needed(in, &refused);
      const auto* r256 = find_rows(ranked, 256);
      const auto* r512 = find_rows(ranked, 512);
      check(r256 && r256->compute_quoted && r256->prefill_ms && near(*r256->prefill_ms, 24.0),
            "600-row prompt: /R256 wall quote at pos 512 tail 88 prices /R256");
      check(r512 == nullptr && refused_with(refused, "no timing evidence at position 512 (88 rows)"),
            "600-row prompt: /R256 wall quote at pos 512 tail 88 does NOT match /R512 (refused)");
    }
    {
      // Reverse: wall quote bound to /R512 at (pos=512, rows=88) prices ONLY /R512.
      auto in = tail_inputs();
      quote(in.measured, 256, 10.0, Kind::wall_end_to_end, false, "", "L1/E0/D0/H0/S0/R256", 0);
      quote(in.measured, 256, 10.0, Kind::wall_end_to_end, false, "", "L1/E0/D0/H0/S0/R256", 256);
      quote(in.measured, 512, 20.0, Kind::wall_end_to_end, false, "", "L1/E0/D0/H0/S0/R512", 0);
      quote(in.measured, 88, 4.0, Kind::wall_end_to_end, false, "", "L1/E0/D0/H0/S0/R512", 512);
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = rank_via_needed(in, &refused);
      const auto* r256 = find_rows(ranked, 256);
      const auto* r512 = find_rows(ranked, 512);
      check(r512 && r512->compute_quoted && r512->prefill_ms && near(*r512->prefill_ms, 24.0),
            "600-row prompt: /R512 wall quote at pos 512 tail 88 prices /R512");
      check(r256 == nullptr && refused_with(refused, "no timing evidence at position 512 (88 rows)"),
            "600-row prompt: /R512 wall quote at pos 512 tail 88 does NOT match /R256 (refused)");
    }
    {
      // Overlap-evidenced quote bound to /R256 at (pos=512, rows=88) grants
      // overlap ONLY to /R256; /R512 with generic 88-row compute stays serial.
      auto in = tail_inputs();
      quote(in.measured, 256, 10.0, Kind::compute_only, true, "", "L1/E0/D0/H0/S0/R256", 0);
      quote(in.measured, 256, 10.0, Kind::compute_only, true, "", "L1/E0/D0/H0/S0/R256", 256);
      quote(in.measured, 88, 10.0, Kind::compute_only, true, "", "L1/E0/D0/H0/S0/R256", 512);
      quote(in.measured, 512, 20.0, Kind::compute_only, true, "", "L1/E0/D0/H0/S0/R512", 0);
      quote(in.measured, 88, 10.0, Kind::compute_only);  // generic fallback without overlap
      const auto ranked = rank_via_needed(in);
      const auto* r256 = find_rows(ranked, 256);
      const auto* r512 = find_rows(ranked, 512);
      check(r256 && r256->compute_quoted && r256->covered && r256->prefill_ms && near(*r256->prefill_ms, 30.0),
            "600-row prompt: /R256 overlap quote at pos 512 tail 88 grants overlap ONLY to /R256");
      check(r512 && r512->compute_quoted && !r512->covered && r512->prefill_ms && *r512->prefill_ms > 30.5,
            "600-row prompt: /R512 does NOT inherit /R256 overlap at pos 512 tail 88 (prices serial)");
    }
    {
      // Reverse overlap: bound to /R512 at (pos=512, rows=88) grants overlap ONLY to /R512.
      auto in = tail_inputs();
      quote(in.measured, 256, 10.0, Kind::compute_only, true, "", "L1/E0/D0/H0/S0/R256", 0);
      quote(in.measured, 256, 10.0, Kind::compute_only, true, "", "L1/E0/D0/H0/S0/R256", 256);
      quote(in.measured, 512, 20.0, Kind::compute_only, true, "", "L1/E0/D0/H0/S0/R512", 0);
      quote(in.measured, 88, 10.0, Kind::compute_only, true, "", "L1/E0/D0/H0/S0/R512", 512);
      quote(in.measured, 88, 10.0, Kind::compute_only);  // generic fallback without overlap
      const auto ranked = rank_via_needed(in);
      const auto* r256 = find_rows(ranked, 256);
      const auto* r512 = find_rows(ranked, 512);
      check(r512 && r512->compute_quoted && r512->covered && r512->prefill_ms && near(*r512->prefill_ms, 30.0),
            "600-row prompt: /R512 overlap quote at pos 512 tail 88 grants overlap ONLY to /R512");
      check(r256 && r256->compute_quoted && !r256->covered && r256->prefill_ms && *r256->prefill_ms > 30.5,
            "600-row prompt: /R256 does NOT inherit /R512 overlap at pos 512 tail 88 (prices serial)");
    }
    {
      // Stripped prefix (missing /R), empty candidate_id, or missing pass_pos
      // remain misses for wall pricing and for overlap evidence.
      auto wall_miss = tail_inputs();
      wall_miss.workload.prompt_rows = 256;
      wall_miss.grid.max_rows = 256;
      reworkspace(wall_miss);
      quote(wall_miss.measured, 256, 10.0, Kind::wall_end_to_end, false, "", "L1/E0/D0/H0/S0", 0);  // stripped /R
      quote(wall_miss.measured, 256, 10.0, Kind::wall_end_to_end, false, "", "", 0);               // empty id
      quote(wall_miss.measured, 256, 10.0, Kind::wall_end_to_end, false, "", "L1/E0/D0/H0/S0/R256", std::nullopt);
      std::vector<plan::RejectedCandidate> refused;
      const auto wall_ranked = rank_via_needed(wall_miss, &refused);
      check(wall_ranked.empty() && refused_with(refused, "no timing evidence"),
            "stripped prefix, empty candidate_id, and missing pass_pos remain misses for wall");

      auto stripped_bound = wall_miss;
      stripped_bound.measured.quotes.clear();
      quote(stripped_bound.measured, 256, 10.0, Kind::compute_lower_bound, true, "", "L1/E0/D0/H0/S0", 0);
      std::vector<plan::RejectedCandidate> sb_refused;
      check(rank_via_needed(stripped_bound, &sb_refused).empty() &&
                refused_with(sb_refused, "no timing evidence"),
            "stripped prefix on bound quote is a miss");

      for (const auto& [cid, pos] :
           std::vector<std::pair<std::string, std::optional<int>>>{{"", 0}, {"L1/E0/D0/H0/S0/R256", std::nullopt}}) {
        auto ov_miss = wall_miss;
        ov_miss.measured.quotes.clear();
        quote(ov_miss.measured, 256, 10.0, Kind::compute_lower_bound, true, "", cid, pos);
        std::vector<plan::RejectedCandidate> ov_refused;
        const auto r = rank_via_needed(ov_miss, &ov_refused);
        check(r.empty() && refused_with(ov_refused, "coverage unknown"),
              "empty candidate_id or missing pass_pos never grants overlap");
      }
    }
  }

  {  // Short tail under base width: 128-row prompt with base 256 and a valid
    // full-candidate 128-row wall quote at pos 0 is accepted and priced cleanly
    // (not refused for lacking a 256-row quote).
    auto in = base_inputs();
    in.ledger.levels = {level(1, 0, 100, 8)};
    in.grid.base_rows = 256;
    in.grid.max_rows = 512;
    in.workload.prompt_start = 0;
    in.workload.prompt_rows = 128;
    in.workload.decode_tokens = 0;
    reworkspace(in);
    quote(in.measured, 128, 5.0, Kind::wall_end_to_end, false, "", "L1/E0/D0/H0/S0/R256", 0);
    std::vector<plan::RejectedCandidate> refused;
    const auto ranked = rank_via_needed(in, &refused);
    check(ranked.size() == 1 && refused.empty(), "128-row prompt with base 256 and 128-row wall quote is not refused");
    if (ranked.size() == 1) {
      check(ranked[0].candidate_id == "L1/E0/D0/H0/S0/R256" && ranked[0].compute_quoted && ranked[0].prefill_ms &&
                near(*ranked[0].prefill_ms, 5.0) && ranked[0].whole_ms && near(*ranked[0].whole_ms, 5.0),
            "128-row prompt with base 256 prices the actual 128-row wall quote cleanly");
    }
    // Missing actual-pass quote (only 256-row quote exists when 128 runs) still refuses cleanly.
    auto miss = in;
    miss.measured.quotes.clear();
    quote(miss.measured, 256, 10.0, Kind::wall_end_to_end, false, "", "L1/E0/D0/H0/S0/R256", 0);
    std::vector<plan::RejectedCandidate> miss_refused;
    const auto miss_ranked = rank_via_needed(miss, &miss_refused);
    check(miss_ranked.empty() && refused_with(miss_refused, "no timing evidence at position 0 (128 rows)"),
          "128-row prompt without a 128-row quote still refuses cleanly");
  }

  {  // Mixed full-pass + tail workloads & empty scope (zero partial candidates
    // in ranked): every executed pass requires matching wall or compute_only
    // evidence.
    auto mixed_600 = [] {
      auto in = base_inputs();
      in.ledger.levels = {level(1, 0, 100, 8)};
      in.grid.base_rows = 512;
      in.grid.max_rows = 512;
      in.workload.prompt_start = 0;
      in.workload.prompt_rows = 600;
      in.workload.decode_tokens = 0;
      reworkspace(in);
      return in;
    };
    {
      // 600-row /R512 with ONLY a tail quote at (pos=512, rows=88) and no
      // quote for (pos=0, rows=512): refused naming position 0 (512 rows).
      auto in = mixed_600();
      quote(in.measured, 88, 4.0, Kind::wall_end_to_end, false, "", "L1/E0/D0/H0/S0/R512", 512);
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = rank_via_needed(in, &refused);
      check(ranked.empty() && refused_with(refused, "no timing evidence at position 0 (512 rows)"),
            "600-row /R512 with only a tail quote refuses the unquoted 512-row full pass");
    }
    {
      // 600-row /R512 with a valid wall quote at (pos=0, rows=512) and NO
      // quote for the 88-row tail at (pos=512, rows=88): ranked is empty and
      // rejected_candidates holds /R512 naming position 512 and 88 rows.
      auto in = mixed_600();
      quote(in.measured, 512, 20.0, Kind::wall_end_to_end, false, "", "L1/E0/D0/H0/S0/R512", 0);
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = rank_via_needed(in, &refused);
      check(ranked.empty() && refused.size() == 1 && refused[0].candidate_id == "L1/E0/D0/H0/S0/R512" &&
                refused_with(refused, "no timing evidence at position 512 (88 rows)"),
            "600-row /R512 with quoted full pass and unquoted tail refuses naming position 512 and 88 rows");
    }
    {
      // Same 600-row /R512 fixture with an empty timing scope (zero quotes):
      // ranked is empty and rejected_candidates holds /R512 naming "no timing
      // evidence", position 0, and 512 rows.
      auto in = mixed_600();
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = rank_via_needed(in, &refused);
      check(ranked.empty() && refused.size() == 1 && refused[0].candidate_id == "L1/E0/D0/H0/S0/R512" &&
                refused_with(refused, "no timing evidence") && refused_with(refused, "position 0 (512 rows)"),
            "600-row /R512 with empty timing scope refuses naming no timing evidence, position 0, and 512 rows");
    }
    {
      // Bound on pass 0 and NO quote on tail pass 1: reports the missing pass
      // ("no timing evidence at position 512 (88 rows)").
      auto in = mixed_600();
      quote(in.measured, 512, 20.0, Kind::compute_lower_bound, true, "", "L1/E0/D0/H0/S0/R512", 0);
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = rank_via_needed(in, &refused);
      check(ranked.empty() && refused_with(refused, "no timing evidence at position 512 (88 rows)"),
            "bound on pass 0 plus missing tail pass 1 reports the missing pass at position 512 (88 rows)");
    }
    {
      // 1024-row /R512 with a valid wall quote only for (pos=0, rows=512) and
      // none for (pos=512, rows=512): refused naming position 512 (512 rows).
      auto in = mixed_600();
      in.workload.prompt_rows = 1024;
      reworkspace(in);
      quote(in.measured, 512, 20.0, Kind::wall_end_to_end, false, "", "L1/E0/D0/H0/S0/R512", 0);
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = rank_via_needed(in, &refused);
      check(ranked.empty() && refused_with(refused, "no timing evidence at position 512 (512 rows)"),
            "1024-row /R512 missing quote on its second full pass refuses cleanly");
    }
  }

  {  // Non-finite timings (NaN, +Inf, -Inf) are rejected everywhere across all
    // quote kinds, even when another valid quote enables the scope: never
    // clamped to 0, never granting coverage, never corrupting WiderIsSlower.
    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    const double pinf_v = std::numeric_limits<double>::infinity();
    const double ninf_v = -std::numeric_limits<double>::infinity();
    for (const double bad_ms : {nan_v, pinf_v, ninf_v}) {
      for (const Kind kind : {Kind::wall_end_to_end, Kind::compute_only, Kind::compute_lower_bound}) {
        auto in = base_inputs();
        in.ledger.levels = {level(1, 0, 100, 8)};
        in.grid.base_rows = 256;
        in.grid.max_rows = 512;
        in.workload.prompt_rows = 512;
        in.workload.decode_tokens = 0;
        reworkspace(in);
        // Enable scope with a valid quote on /R512, and place the bad quote on /R256.
        quote(in.measured, 512, 20.0, Kind::wall_end_to_end, false, "", "L1/E0/D0/H0/S0/R512", 0);
        quote(in.measured, 256, bad_ms, kind, true, "", "L1/E0/D0/H0/S0/R256", 0);
        // Also pair with a valid 128-row quote at the same pass_pos=0 to verify WiderIsSlower ignores bad_ms.
        quote(in.measured, 128, 5.0, kind, false, "", "L1/E0/D0/H0/S0/R256", 0);
        std::vector<plan::RejectedCandidate> refused;
        std::vector<plan::WiderIsSlower> anomalies;
        const auto ranked = rank_via_needed(in, &refused, &anomalies);
        check(anomalies.empty(), "non-finite quote never corrupts WiderIsSlower");
        check(find_rows(ranked, 256) == nullptr && refused_with(refused, "no timing evidence"),
              "non-finite quote is rejected cleanly and never becomes a zero-cost pass");
        const auto* r512 = find_rows(ranked, 512);
        check(r512 && r512->whole_ms && near(*r512->whole_ms, 20.0) && !r512->timing_looks_wrong,
              "valid candidate still ranks cleanly beside non-finite quotes");
      }
    }
    // Non-finite compute_lower_bound with overlap_evidenced alone never grants coverage.
    for (const double bad_ms : {nan_v, pinf_v, ninf_v}) {
      auto in = base_inputs();
      in.ledger.levels = {level(1, 0, 100, 8)};
      in.grid.base_rows = 256;
      in.grid.max_rows = 256;
      in.workload.prompt_rows = 256;
      in.workload.decode_tokens = 0;
      reworkspace(in);
      quote(in.measured, 256, bad_ms, Kind::compute_lower_bound, true, "", "L1/E0/D0/H0/S0/R256", 0);
      std::vector<plan::RejectedCandidate> refused;
      std::vector<plan::WiderIsSlower> anomalies;
      const auto ranked = rank_via_needed(in, &refused, &anomalies);
      check(anomalies.empty(), "alone non-finite bound emits no anomaly");
      check(ranked.empty() && refused_with(refused, "no timing evidence"),
            "non-finite bound never grants coverage, never prices 0, and is refused");
    }
    // Non-finite link rate, target_tok_s, and tokens_per_round refuse cleanly.
    for (const double bad_rate : {nan_v, pinf_v, ninf_v}) {
      auto bad_link = base_inputs();
      bad_link.measured.link.bytes_per_ms = bad_rate;
      check(rank_via_needed(bad_link).empty(), "non-finite link bytes_per_ms refuses cleanly");
      auto bad_target = base_inputs();
      bad_target.workload.target_tok_s = bad_rate;
      check(rank_via_needed(bad_target).empty(), "non-finite target_tok_s refuses cleanly");
      auto bad_tpr = base_inputs();
      bad_tpr.workload.plain_decode = false;
      bad_tpr.workload.decode_rows = 1;
      bad_tpr.workload.tokens_per_round = bad_rate;
      check(rank_via_needed(bad_tpr).empty(), "non-finite tokens_per_round refuses cleanly");
    }
  }

  {  // Quote must cover workload + snapshot epoch match (L3).
    auto make_need = [&](int q_max_ctx, uint64_t needed_epoch, uint64_t q_epoch) {
      plan::MemoryNeeded need;
      need.epoch = needed_epoch;
      need.free_vram = 32ull << 30;
      need.pinned_host_budget = 16ull << 30;
      need.pageable_host_budget = 16ull << 30;
      need.workspace = {{512, 0}};
      plan::MemoryNeeded::CandidateQuote q;
      q.candidate_id = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                 plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 512);
      q.epoch = q_epoch;
      q.rows_per_pass = 512;
      q.max_ctx = q_max_ctx;
      q.download_bytes = 0;
      q.upload_bytes = 0;
      need.candidates = {q};
      return need;
    };
    plan::StartupMeasurements m;
    m.link.bytes_per_ms = 3000.0;
    m.link.shrink.bytes_per_ms = 3000.0;
    m.link.grow.bytes_per_ms = 3000.0;
    plan::ChosenCandidate cur;

    {  // q.max_ctx = 1 with workload.ctx = 100 -> refused.
      plan::CandidateWorkload w;
      w.ctx = 100;
      w.prompt_rows = 0;
      w.decode_tokens = 0;
      std::vector<plan::RejectedCandidate> refused;
      auto ranked = plan::rank_candidates(make_need(1, 0, 0), m, w, cur, &refused);
      check(ranked.empty() && refused_with(refused, "quote max_ctx < workload context"),
            "quote max_ctx=1 with workload.ctx=100 refuses");
    }
    {  // q.max_ctx = 0 -> refused.
      plan::CandidateWorkload w;
      w.ctx = 100;
      w.prompt_rows = 0;
      w.decode_tokens = 0;
      std::vector<plan::RejectedCandidate> refused;
      auto ranked = plan::rank_candidates(make_need(0, 0, 0), m, w, cur, &refused);
      check(ranked.empty() && refused_with(refused, "missing quote max_ctx"),
            "quote max_ctx=0 refuses");
    }
    {  // q.max_ctx = 500, workload.ctx = 500, prompt_start = 400, prompt_rows = 100, decode_tokens = 50 -> refused.
      plan::CandidateWorkload w;
      w.ctx = 500;
      w.prompt_start = 400;
      w.prompt_rows = 100;
      w.decode_tokens = 50;
      w.plain_decode = true;
      std::vector<plan::RejectedCandidate> refused;
      auto ranked = plan::rank_candidates(make_need(500, 0, 0), m, w, cur, &refused);
      check(ranked.empty() && refused_with(refused, "workload token span exceeds workload.ctx"),
            "end=550 > workload.ctx=500 refuses");
    }
    {  // needed.epoch = 5, candidate A q.epoch = 5, candidate B q.epoch = 4 -> B refused, A ranks.
      plan::MemoryNeeded need = make_need(512, 5, 5);
      plan::MemoryNeeded::CandidateQuote b = need.candidates[0];
      b.candidate_id = plan::format_candidate_id(1, 1, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                 plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 512);
      b.epoch = 4;
      need.candidates.push_back(b);
      plan::CandidateWorkload w;
      w.ctx = 512;
      w.prompt_rows = 0;
      w.decode_tokens = 0;
      std::vector<plan::RejectedCandidate> refused;
      auto ranked = plan::rank_candidates(need, m, w, cur, &refused);
      check(ranked.size() == 1 && ranked[0].candidate_id == need.candidates[0].candidate_id &&
                ranked[0].quote_epoch == 5,
            "matching epoch candidate A ranks");
      check(refused.size() == 1 && refused[0].candidate_id == b.candidate_id &&
                refused[0].reason.find("candidate epoch != MemoryNeeded snapshot epoch") != std::string::npos,
            "mismatched epoch candidate B refuses");
    }
  }

  {  // No batch-wide refusal: each candidate ranks on its own traffic.
    // Two placements (differing gpu_layers, differing KV) that rank alone
    // also rank together in the same order, with and without decode.
    auto make_two_scope = [] {
      plan::MemoryNeeded need;
      need.epoch = 0;
      need.free_vram = 32ull << 30;
      need.pinned_host_budget = 16ull << 30;
      need.pageable_host_budget = 16ull << 30;
      need.shape = small_shape();
      need.workspace = {{256, 0}};
      plan::MemoryNeeded::CandidateQuote a, b;
      a.candidate_id = plan::format_candidate_id(1, 8, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                 plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      a.epoch = 0;
      a.rows_per_pass = 256;
      a.max_ctx = 1024;
      a.download_bytes = 0;
      a.upload_bytes = 0;
      a.device_positions = 0;
      a.hosted_copies = 0;
      a.kv_full_precision_rows = 0;
      a.gpu_layers = 1;
      a.gpu_experts_per_layer = 8;
      b = a;
      b.candidate_id = plan::format_candidate_id(2, 8, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                 plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      b.gpu_layers = 2;
      need.candidates = {a, b};
      return need;
    };
    auto make_two_kv = [] {
      plan::MemoryNeeded need;
      need.epoch = 0;
      need.free_vram = 32ull << 30;
      need.pinned_host_budget = 16ull << 30;
      need.pageable_host_budget = 16ull << 30;
      need.shape = small_shape();
      need.shape.kv_bytes = 1000000;
      need.workspace = {{256, 0}};
      plan::MemoryNeeded::CandidateQuote a, b;
      a.candidate_id = plan::format_candidate_id(1, 0, 0, 512, 0, plan::PrefillOrder::pass_by_pass,
                                                 plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      a.epoch = 0;
      a.rows_per_pass = 256;
      a.max_ctx = 4096;
      a.download_bytes = 0;
      a.upload_bytes = 0;
      a.device_positions = 0;
      a.hosted_copies = 0;
      a.kv_full_precision_rows = 512;
      a.gpu_layers = 1;
      a.gpu_experts_per_layer = 0;
      b = a;
      b.candidate_id = plan::format_candidate_id(1, 0, 2048, 512, 0, plan::PrefillOrder::pass_by_pass,
                                                 plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      b.device_positions = 2048;
      need.candidates = {a, b};
      return need;
    };
    for (int decode_tokens : {0, 1}) {
      for (int which = 0; which < 2; ++which) {
        auto need = (which == 0) ? make_two_scope() : make_two_kv();
        plan::StartupMeasurements m;
        m.link.bytes_per_ms = 16e6;
        m.link.shrink.bytes_per_ms = 16e6;
        m.link.grow.bytes_per_ms = 16e6;
        // Wall timing for both so prefill needs no link rate.
        for (const auto& qc : need.candidates) {
          quote(m, 256, 10.0, Kind::wall_end_to_end, false, "", qc.candidate_id, 0);
        }
        plan::ChosenCandidate cur;
        plan::CandidateWorkload w;
        w.ctx = (which == 0) ? 1024 : 4096;
        w.prompt_rows = 256;
        w.decode_tokens = decode_tokens;
        if (decode_tokens > 0) w.plain_decode = true;

        std::vector<plan::OffloadCandidate> alone_sorted;
        for (const auto& qc : need.candidates) {
          auto single = need;
          single.candidates = {qc};
          const auto single_ranked = plan::rank_candidates(single, m, w, cur, nullptr);
          check(single_ranked.size() == 1 && single_ranked[0].whole_ms.has_value(),
                "differing placement ranks alone");
          if (single_ranked.size() == 1) alone_sorted.push_back(single_ranked[0]);
        }
        std::sort(alone_sorted.begin(), alone_sorted.end(),
                  [](const plan::OffloadCandidate& a, const plan::OffloadCandidate& b) {
                    if (*a.whole_ms != *b.whole_ms) return *a.whole_ms < *b.whole_ms;
                    return a.candidate_id < b.candidate_id;
                  });
        const auto ranked = plan::rank_candidates(need, m, w, cur, nullptr);
        check(ranked.size() == 2 && alone_sorted.size() == 2 &&
                  ranked[0].candidate_id == alone_sorted[0].candidate_id &&
                  ranked[1].candidate_id == alone_sorted[1].candidate_id &&
                  near(*ranked[0].whole_ms, *alone_sorted[0].whole_ms) &&
                  near(*ranked[1].whole_ms, *alone_sorted[1].whole_ms),
              "differing placements rank together in the exact same order and whole_ms as alone");
      }
    }
    // Zero-transfer wall ranks cleanly with measured link rate 0.
    {
      plan::ChosenCandidate cur;
      plan::MemoryNeeded need;
      need.epoch = 0;
      need.free_vram = 32ull << 30;
      need.pinned_host_budget = 16ull << 30;
      need.pageable_host_budget = 16ull << 30;
      need.shape = small_shape();
      need.shape.experts = 0;
      need.shape.expert_bytes = 0;
      need.shape.topk = 0;
      need.workspace = {{256, 0}};
      plan::MemoryNeeded::CandidateQuote wall_q;
      wall_q.candidate_id = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                      plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      wall_q.epoch = 0;
      wall_q.rows_per_pass = 256;
      wall_q.max_ctx = 1024;
      wall_q.download_bytes = 0;
      wall_q.upload_bytes = 0;
      wall_q.gpu_layers = 1;
      wall_q.gpu_experts_per_layer = 0;
      need.candidates = {wall_q};
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 0;
      m.link.shrink.bytes_per_ms = 0;
      m.link.grow.bytes_per_ms = 0;
      quote(m, 256, 10.0, Kind::wall_end_to_end, false, "", wall_q.candidate_id, 0);
      plan::CandidateWorkload w;
      w.ctx = 1024;
      w.prompt_rows = 256;
      w.decode_tokens = 0;
      check(!plan::rank_candidates(need, m, w, cur, nullptr).empty(),
            "zero-transfer wall ranks cleanly with link rate 0");
    }
    // Link transfer needed with rate 0 refuses naming link rate; wall still ranks.
    {
      plan::ChosenCandidate cur;
      plan::MemoryNeeded need;
      need.epoch = 0;
      need.free_vram = 32ull << 30;
      need.pinned_host_budget = 16ull << 30;
      need.pageable_host_budget = 16ull << 30;
      need.shape = small_shape();
      need.shape.kv_bytes = 1000000;
      need.workspace = {{256, 0}, {512, 0}};
      plan::MemoryNeeded::CandidateQuote wall_q, link_q;
      wall_q.candidate_id = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                      plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      wall_q.epoch = 0;
      wall_q.rows_per_pass = 256;
      wall_q.max_ctx = 4096;
      wall_q.download_bytes = 0;
      wall_q.upload_bytes = 0;
      wall_q.gpu_layers = 1;
      wall_q.gpu_experts_per_layer = 8;
      wall_q.device_positions = 2048;
      wall_q.kv_full_precision_rows = 2048;
      link_q = wall_q;
      link_q.candidate_id = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                      plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 512);
      link_q.rows_per_pass = 512;
      link_q.device_positions = 0;
      link_q.kv_full_precision_rows = 0;
      need.candidates = {wall_q, link_q};
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 0;
      m.link.shrink.bytes_per_ms = 0;
      m.link.grow.bytes_per_ms = 0;
      quote(m, 256, 10.0, Kind::wall_end_to_end, false, "", wall_q.candidate_id, 0);
      quote(m, 256, 10.0, Kind::wall_end_to_end, false, "", wall_q.candidate_id, 256);
      quote(m, 512, 10.0, Kind::compute_only, false, "", link_q.candidate_id, 0);
      plan::CandidateWorkload w;
      w.ctx = 4096;
      w.prompt_rows = 512;
      w.decode_tokens = 0;
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = plan::rank_candidates(need, m, w, cur, &refused);
      check(ranked.size() == 1 && ranked.front().candidate_id == wall_q.candidate_id &&
                refused.size() == 1 && refused.front().reason.find("no measured link rate") != std::string::npos,
            "link-needing candidate refuses with no rate while zero-transfer wall ranks");
    }
    // Explicitly zero traffic terms are accepted; missing required terms
    // refuse only that candidate.
    {
      plan::ChosenCandidate cur;
      // QSA: explicit 0 accepted, missing refuses only that candidate.
      plan::MemoryNeeded need;
      need.epoch = 0;
      need.free_vram = 32ull << 30;
      need.pinned_host_budget = 16ull << 30;
      need.pageable_host_budget = 16ull << 30;
      need.shape = small_shape();
      need.shape.qsa_keep = 2;
      need.shape.qsa_group = 4;
      need.workspace = {{256, 0}};
      plan::MemoryNeeded::CandidateQuote zero_q, miss_q;
      zero_q.candidate_id = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                      plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      zero_q.epoch = 0;
      zero_q.rows_per_pass = 256;
      zero_q.max_ctx = 1024;
      zero_q.download_bytes = 0;
      zero_q.upload_bytes = 0;
      zero_q.gpu_layers = 1;
      zero_q.gpu_experts_per_layer = 8;
      zero_q.qsa_round_bytes = std::optional<uint64_t>(0);
      zero_q.qsa_prompt_bytes = std::optional<uint64_t>(0);
      miss_q = zero_q;
      miss_q.candidate_id = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                      plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      // Still distinct ids: use different rows to keep ids distinct.
      miss_q.rows_per_pass = 256;
      miss_q.qsa_round_bytes = std::nullopt;
      miss_q.qsa_prompt_bytes = std::nullopt;
      // Make ids distinct via gpu_layers (1 vs 1? use different order? keep same but need distinct: use different candidate via layers 1 vs 1? Use explicit different id via borrow? Simpler: change gpu_layers for miss to 1 as well but need distinct id - use different rows? Use 256 both but ids would collide if same params. Use layer_by_layer for miss to make id distinct while still needing QSA.
      miss_q.order = plan::PrefillOrder::layer_by_layer;
      miss_q.candidate_id = plan::format_candidate_id(1, 8, 0, 0, 0, plan::PrefillOrder::layer_by_layer,
                                                      plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      need.candidates = {zero_q, miss_q};
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      m.link.shrink.bytes_per_ms = 16e6;
      m.link.grow.bytes_per_ms = 16e6;
      quote(m, 256, 10.0, Kind::compute_only, false, "", zero_q.candidate_id, 0);
      quote(m, 256, 10.0, Kind::compute_only, false, "", miss_q.candidate_id, 0);
      plan::CandidateWorkload w;
      w.ctx = 1024;
      w.prompt_rows = 256;
      w.decode_tokens = 0;
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = plan::rank_candidates(need, m, w, cur, &refused);
      check(ranked.size() == 1 && ranked.front().candidate_id == zero_q.candidate_id &&
                refused.size() == 1 && refused.front().reason.find("no QSA traffic quote") != std::string::npos,
            "explicit zero QSA accepted, missing QSA refuses only that candidate");
    }
  }

  {  // P4: owner SLO bars. Chat decode at most 1 percent worse and TTFT at most
    // 5 percent worse than the explicit baseline. Violations refuse naming the
    // bar; a 0.1 percent cheaper candidate wins when bars hold.
    auto make_slo_need = [] {
      plan::MemoryNeeded need;
      need.epoch = 0;
      need.free_vram = 32ull << 30;
      need.pinned_host_budget = 16ull << 30;
      need.pageable_host_budget = 16ull << 30;
      need.shape = small_shape();
      need.shape.experts = 0;
      need.shape.expert_bytes = 0;
      need.shape.topk = 0;
      need.workspace = {{256, 0}, {512, 0}};
      plan::MemoryNeeded::CandidateQuote a, b;
      a.candidate_id = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                 plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      a.epoch = 0;
      a.rows_per_pass = 256;
      a.max_ctx = 1024;
      a.download_bytes = 0;
      a.upload_bytes = 0;
      a.gpu_layers = 1;
      a.gpu_experts_per_layer = 0;
      b.candidate_id = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                 plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 512);
      b.epoch = 0;
      b.rows_per_pass = 512;
      b.max_ctx = 1024;
      b.download_bytes = 0;
      b.upload_bytes = 0;
      b.gpu_layers = 1;
      b.gpu_experts_per_layer = 0;
      need.candidates = {a, b};
      return need;
    };
    // 0.1 percent cheaper wins when bars hold (generous baseline).
    {
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      m.link.shrink.bytes_per_ms = 16e6;
      m.link.grow.bytes_per_ms = 16e6;
      quote(m, 256, 10.01, Kind::compute_only);
      quote(m, 512, 20.0, Kind::compute_only);
      plan::CandidateWorkload w;
      w.ctx = 1024;
      w.prompt_rows = 512;
      w.decode_tokens = 0;
      w.speed_baseline = plan::CandidateWorkload::SpeedBaseline{};
      w.speed_baseline->baseline_candidate_id = "L1/E0/D0/H0/S0/R512";
      w.speed_baseline->baseline_first_token_ms = 1000.0;
      plan::ChosenCandidate cur;
      const auto ranked = plan::rank_candidates(make_slo_need(), m, w, cur, nullptr);
      check(ranked.size() == 2 && ranked.front().rows_per_pass == 512,
            "P4: 0.1 percent cheaper wins when SLO bars hold (no old band)");
    }
    // first-token bar: 512 costs 21.2 vs 256x2 costs 20.02, more than 5 percent worse.
    {
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      m.link.shrink.bytes_per_ms = 16e6;
      m.link.grow.bytes_per_ms = 16e6;
      quote(m, 256, 10.01, Kind::compute_only);
      quote(m, 512, 21.2, Kind::compute_only);
      plan::CandidateWorkload w;
      w.ctx = 1024;
      w.prompt_rows = 512;
      w.decode_tokens = 0;
      w.speed_baseline = plan::CandidateWorkload::SpeedBaseline{};
      w.speed_baseline->baseline_candidate_id = "L1/E0/D0/H0/S0/R256";
      w.speed_baseline->baseline_first_token_ms = 20.02;
      plan::ChosenCandidate cur;
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = plan::rank_candidates(make_slo_need(), m, w, cur, &refused);
      check(find_rows(ranked, 256) && !find_rows(ranked, 512) &&
                refused_with(refused, "first-token bar (5%)"),
            "P4: TTFT more than 5 percent worse than baseline refuses naming the bar");
    }
    // Decode bar: E0 decodes slower than E8; baseline is E8's decode.
    {
      plan::MemoryNeeded need;
      need.epoch = 0;
      need.free_vram = 32ull << 30;
      need.pinned_host_budget = 16ull << 30;
      need.pageable_host_budget = 16ull << 30;
      need.shape = small_shape();
      need.workspace = {{1024, 0}};
      plan::MemoryNeeded::CandidateQuote e8, e0;
      e8.candidate_id = plan::format_candidate_id(1, 8, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                  plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 1024);
      e8.epoch = 0;
      e8.rows_per_pass = 1024;
      e8.max_ctx = 4096;
      e8.download_bytes = 0;
      e8.upload_bytes = 0;
      e8.gpu_layers = 1;
      e8.gpu_experts_per_layer = 8;
      e0 = e8;
      e0.candidate_id = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                  plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 1024);
      e0.gpu_experts_per_layer = 0;
      need.candidates = {e8, e0};
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      m.link.shrink.bytes_per_ms = 16e6;
      m.link.grow.bytes_per_ms = 16e6;
      quote(m, 1024, 60.0, Kind::compute_only);
      plan::CandidateWorkload base_w;
      base_w.ctx = 4096;
      base_w.prompt_rows = 1024;
      base_w.decode_tokens = 512;
      base_w.plain_decode = true;
      plan::ChosenCandidate cur;
      const auto base_ranked = plan::rank_candidates(need, m, base_w, cur, nullptr);
      const auto* base_e8 = find_experts(base_ranked, 8);
      check(base_e8 != nullptr, "P4: baseline E8 ranks without SLO to read its decode");
      if (base_e8 != nullptr) {
        plan::CandidateWorkload w = base_w;
        w.speed_baseline = plan::CandidateWorkload::SpeedBaseline{};
        w.speed_baseline->baseline_candidate_id = base_e8->candidate_id;
        w.speed_baseline->baseline_decode_ms = base_e8->decode_ms;
        std::vector<plan::RejectedCandidate> refused;
        const auto ranked = plan::rank_candidates(need, m, w, cur, &refused);
        check(find_experts(ranked, 8) && !find_experts(ranked, 0) &&
                  refused_with(refused, "decode bar (1%)"),
              "P4: decode more than 1 percent worse than baseline refuses naming the bar");
      }
    }
  }

  {  // P4: load-time workload prior. Weighted scenarios price with measured
    // evidence for every scenario's passes; missing timing refuses, never
    // fabricated. Strictly cheapest weighted wins, ties by candidate_id.
    auto make_mix_need = [] {
      plan::MemoryNeeded need;
      need.epoch = 0;
      need.free_vram = 32ull << 30;
      need.pinned_host_budget = 16ull << 30;
      need.pageable_host_budget = 16ull << 30;
      need.shape = small_shape();
      need.shape.experts = 0;
      need.shape.expert_bytes = 0;
      need.shape.topk = 0;
      need.workspace = {{256, 0}};
      plan::MemoryNeeded::CandidateQuote a, b;
      a.candidate_id = plan::format_candidate_id(1, 8, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                 plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      a.epoch = 0;
      a.rows_per_pass = 256;
      a.max_ctx = 1024;
      a.download_bytes = 0;
      a.upload_bytes = 0;
      a.gpu_layers = 1;
      a.gpu_experts_per_layer = 8;
      b.candidate_id = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                 plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      b.epoch = 0;
      b.rows_per_pass = 256;
      b.max_ctx = 1024;
      b.download_bytes = 0;
      b.upload_bytes = 0;
      b.gpu_layers = 1;
      b.gpu_experts_per_layer = 0;
      need.candidates = {a, b};
      return need;
    };
    plan::CandidateWorkload::RequestMix chat_long;
    // present
    plan::CandidateWorkload::RequestShare chat, lon;
    chat.prompt_start = 0;
    chat.prompt_rows = 256;
    chat.decode_tokens = 0;
    chat.plain_decode = false;
    chat.weight = 0.9;
    lon.prompt_start = 0;
    lon.prompt_rows = 512;
    lon.decode_tokens = 0;
    lon.plain_decode = false;
    lon.weight = 0.1;
    chat_long.shares = {chat, lon};
    // Both scenarios quoted: chat needs (0,256), long needs (0,256)+(256,256).
    {
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      m.link.shrink.bytes_per_ms = 16e6;
      m.link.grow.bytes_per_ms = 16e6;
      // E8 cheaper on long (fewer link bytes would matter, but expert_bytes=0
      // keeps link zero so compute alone decides; give E8 10.0 and E0 10.01 per
      // 256 pass to make E8 cheaper weighted by 0.1 percent).
      quote(m, 256, 10.0, Kind::compute_only);
      plan::CandidateWorkload w;
      w.ctx = 1024;
      w.prompt_rows = 256;
      w.decode_tokens = 0;
      w.request_mix = chat_long;
      plan::ChosenCandidate cur;
      const auto ranked = plan::rank_candidates(make_mix_need(), m, w, cur, nullptr);
      check(ranked.size() == 2, "P4: prior with full timing ranks both candidates");
      if (ranked.size() == 2)
        check(near(*ranked.front().whole_ms, 11.0),
              "P4: prior weighted whole prices both scenarios (0.9 chat plus 0.1 long)");
    }
    // Missing timing for long's second pass refuses with scenario reason.
    {
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      m.link.shrink.bytes_per_ms = 16e6;
      m.link.grow.bytes_per_ms = 16e6;
      // Only (0,256) quoted via generic compute; (256,256) missing. Generic
      // compute quotes are position-agnostic for compute_only, so to force a
      // miss we use wall quotes bound to (0,256) only: long's (256,256) then
      // has no evidence. Use wall for exactness.
      m.quotes.clear();
      quote(m, 256, 10.0, Kind::wall_end_to_end, false, "", "L1/E8/D0/H0/S0/R256", 0);
      quote(m, 256, 10.0, Kind::wall_end_to_end, false, "", "L1/E0/D0/H0/S0/R256", 0);
      plan::CandidateWorkload w;
      w.ctx = 1024;
      w.prompt_rows = 256;
      w.decode_tokens = 0;
      w.request_mix = chat_long;
      plan::ChosenCandidate cur;
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = plan::rank_candidates(make_mix_need(), m, w, cur, &refused);
      check(ranked.empty() && refused_with(refused, "request_mix share 1"),
            "P4: request_mix share missing its pass timing refuses naming the scenario");
    }
    // Weighted prior flips the winner: R256 is chat-faster (10.0 vs 10.1 on a
    // 256-row chat) while R512 is long-faster (38.0 vs 40.0 on a 1024-row
    // long), so chat-only ranks R256 first but the 0.9/0.1 blend ranks R512.
    {
      plan::MemoryNeeded need;
      need.epoch = 0;
      need.free_vram = 32ull << 30;
      need.pinned_host_budget = 16ull << 30;
      need.pageable_host_budget = 16ull << 30;
      need.shape = small_shape();
      need.shape.experts = 0;
      need.shape.expert_bytes = 0;
      need.shape.topk = 0;
      need.workspace = {{256, 0}, {512, 0}};
      const std::string id256 = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                          plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      const std::string id512 = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                          plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 512);
      for (const auto& [id, rows] : {std::pair<std::string, int>{id256, 256}, {id512, 512}}) {
        plan::MemoryNeeded::CandidateQuote q;
        q.candidate_id = id;
        q.epoch = 0;
        q.rows_per_pass = rows;
        q.max_ctx = 2048;
        q.download_bytes = 0;
        q.upload_bytes = 0;
        q.gpu_layers = 1;
        q.gpu_experts_per_layer = 0;
        need.candidates.push_back(q);
      }
      plan::CandidateWorkload::RequestMix blend;
      // present
      plan::CandidateWorkload::RequestShare chat, lon;
      chat.prompt_rows = 256;
      chat.weight = 0.9;
      lon.prompt_rows = 1024;
      lon.weight = 0.1;
      blend.shares = {chat, lon};
      // Chat-only: R256 prices 10.0, R512 prices its 256-row tail at 10.1.
      {
        plan::StartupMeasurements m;
        m.link.bytes_per_ms = 16e6;
        m.link.shrink.bytes_per_ms = 16e6;
        m.link.grow.bytes_per_ms = 16e6;
        quote(m, 256, 10.0, Kind::compute_only);
        quote(m, 512, 19.0, Kind::compute_only);
        quote(m, 256, 10.1, Kind::compute_only, false, "", id512, 0);
        plan::CandidateWorkload w;
        w.ctx = 2048;
        w.prompt_rows = 256;
        w.decode_tokens = 0;
        plan::ChosenCandidate cur;
        const auto ranked = plan::rank_candidates(need, m, w, cur, nullptr);
        check(ranked.size() == 2 && ranked.front().rows_per_pass == 256,
              "P4: chat-only ranks the chat-faster width first");
      }
      // Weighted blend: R256 prices 0.9*10 + 0.1*40 = 13.0, R512 prices
      // 0.9*10.1 + 0.1*38 = 12.89, so the long-faster width wins overall.
      {
        plan::StartupMeasurements m;
        m.link.bytes_per_ms = 16e6;
        m.link.shrink.bytes_per_ms = 16e6;
        m.link.grow.bytes_per_ms = 16e6;
        quote(m, 256, 10.0, Kind::compute_only);
        quote(m, 512, 19.0, Kind::compute_only);
        quote(m, 256, 10.1, Kind::compute_only, false, "", id512, 0);
        plan::CandidateWorkload w;
        w.ctx = 2048;
        w.prompt_rows = 256;
        w.decode_tokens = 0;
        w.request_mix = blend;
        plan::ChosenCandidate cur;
        const auto ranked = plan::rank_candidates(need, m, w, cur, nullptr);
        check(ranked.size() == 2 && ranked.front().rows_per_pass == 512 &&
                  near(*ranked.front().whole_ms, 12.89),
              "P4: weighted request_mix flips the winner to the long-faster width");
      }
    }
    // Prior scenario decode geometry wider than the quote refuses cleanly.
    {
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      m.link.shrink.bytes_per_ms = 16e6;
      m.link.grow.bytes_per_ms = 16e6;
      quote(m, 256, 10.0, Kind::compute_only);
      plan::CandidateWorkload::RequestMix prior;
      // present
      plan::CandidateWorkload::RequestShare s;
      s.prompt_rows = 0;
      s.decode_tokens = 10;
      s.plain_decode = false;
      s.decode_rows = 2048;
      s.tokens_per_round = 1.0;
      s.weight = 1.0;
      prior.shares = {s};
      plan::CandidateWorkload w;
      w.ctx = 1024;
      w.prompt_rows = 0;
      w.decode_tokens = 0;
      w.request_mix = prior;
      plan::ChosenCandidate cur;
      std::vector<plan::RejectedCandidate> refused;
      check(plan::rank_candidates(make_mix_need(), m, w, cur, &refused).empty() &&
                refused_with(refused, "request_mix share decode_rows exceeds quote max_ctx"),
            "P4: request_mix share decode wider than the quote refuses cleanly");
    }
    // Empty speed baseline (neither bound engaged) refuses every candidate.
    {
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      m.link.shrink.bytes_per_ms = 16e6;
      m.link.grow.bytes_per_ms = 16e6;
      quote(m, 256, 10.0, Kind::compute_only);
      plan::CandidateWorkload w;
      w.ctx = 1024;
      w.prompt_rows = 256;
      w.decode_tokens = 0;
      w.speed_baseline = plan::CandidateWorkload::SpeedBaseline{};
      w.speed_baseline->baseline_candidate_id = "L1/E0/D0/H0/S0/R256";
      plan::ChosenCandidate cur;
      std::vector<plan::RejectedCandidate> refused;
      check(plan::rank_candidates(make_mix_need(), m, w, cur, &refused).empty() &&
                refused_with(refused, "speed baseline has neither decode nor first-token bound"),
            "P4: empty speed baseline refuses every candidate");
    }
    // Prior-mode SLO: main prompt and decode are both zero, so the ranked
    // weighted costs are checked (TTFT here; decode covered below).
    {
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      m.link.shrink.bytes_per_ms = 16e6;
      m.link.grow.bytes_per_ms = 16e6;
      quote(m, 256, 10.0, Kind::compute_only);
      plan::CandidateWorkload::RequestMix prior;
      // present
      plan::CandidateWorkload::RequestShare s;
      s.prompt_rows = 256;
      s.weight = 1.0;
      s.is_chat = true;
      prior.shares = {s};
      // Tight baseline refuses the weighted prefill.
      {
        plan::CandidateWorkload w;
        w.ctx = 1024;
        w.prompt_rows = 0;
        w.decode_tokens = 0;
        w.request_mix = prior;
        w.speed_baseline = plan::CandidateWorkload::SpeedBaseline{};
        w.speed_baseline->baseline_candidate_id = "L1/E0/D0/H0/S0/R256";
        w.speed_baseline->baseline_first_token_ms = 9.0;
        plan::ChosenCandidate cur;
        std::vector<plan::RejectedCandidate> refused;
        check(plan::rank_candidates(make_mix_need(), m, w, cur, &refused).empty() &&
                  refused_with(refused, "first-token bar (5%)"),
              "P4: request_mix-mode SLO checks the weighted prefill");
      }
      // Generous baseline ranks on the weighted cost.
      {
        plan::CandidateWorkload w;
        w.ctx = 1024;
        w.prompt_rows = 0;
        w.decode_tokens = 0;
        w.request_mix = prior;
        w.speed_baseline = plan::CandidateWorkload::SpeedBaseline{};
        w.speed_baseline->baseline_candidate_id = "L1/E0/D0/H0/S0/R256";
        w.speed_baseline->baseline_first_token_ms = 100.0;
        plan::ChosenCandidate cur;
        const auto ranked = plan::rank_candidates(make_mix_need(), m, w, cur, nullptr);
        check(ranked.size() == 2 && near(*ranked.front().whole_ms, 10.0),
              "P4: request_mix-mode SLO passes under a generous baseline");
      }
      // Prior-mode decode bar: main decode is zero, the weighted decode runs.
      {
        plan::MemoryNeeded need;
        need.epoch = 0;
        need.free_vram = 32ull << 30;
        need.pinned_host_budget = 16ull << 30;
        need.pageable_host_budget = 16ull << 30;
        need.shape = small_shape();
        need.workspace = {{1024, 0}};
        plan::MemoryNeeded::CandidateQuote e8, e0;
        e8.candidate_id = plan::format_candidate_id(1, 8, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                    plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 1024);
        e8.epoch = 0;
        e8.rows_per_pass = 1024;
        e8.max_ctx = 4096;
        e8.download_bytes = 0;
        e8.upload_bytes = 0;
        e8.gpu_layers = 1;
        e8.gpu_experts_per_layer = 8;
        e0 = e8;
        e0.candidate_id = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                    plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 1024);
        e0.gpu_experts_per_layer = 0;
        need.candidates = {e8, e0};
        plan::StartupMeasurements dm;
        dm.link.bytes_per_ms = 16e6;
        dm.link.shrink.bytes_per_ms = 16e6;
        dm.link.grow.bytes_per_ms = 16e6;
        quote(dm, 1024, 60.0, Kind::compute_only);
        plan::CandidateWorkload::RequestMix dprior;
        // present
        plan::CandidateWorkload::RequestShare ds;
        ds.prompt_rows = 1024;
        ds.decode_tokens = 512;
        ds.plain_decode = true;
        ds.weight = 1.0;
        ds.is_chat = true;
        dprior.shares = {ds};
        // Read E8's weighted decode as the baseline, then enforce it.
        plan::CandidateWorkload base_w;
        base_w.ctx = 4096;
        base_w.prompt_rows = 0;
        base_w.decode_tokens = 0;
        base_w.request_mix = dprior;
        plan::ChosenCandidate cur;
        const auto base_ranked = plan::rank_candidates(need, dm, base_w, cur, nullptr);
        const auto* base_e8 = find_experts(base_ranked, 8);
        check(base_e8 != nullptr, "P4: request_mix-mode baseline E8 ranks to read its decode");
        if (base_e8 != nullptr) {
          plan::CandidateWorkload w = base_w;
          w.speed_baseline = plan::CandidateWorkload::SpeedBaseline{};
          w.speed_baseline->baseline_candidate_id = base_e8->candidate_id;
          w.speed_baseline->baseline_decode_ms = base_e8->decode_ms;
          std::vector<plan::RejectedCandidate> refused;
          const auto ranked = plan::rank_candidates(need, dm, w, cur, &refused);
          check(find_experts(ranked, 8) && !find_experts(ranked, 0) &&
                    refused_with(refused, "decode bar (1%)"),
                "P4: request_mix-mode SLO checks the weighted decode");
        }
      }
    }
  }

  {  // P5: layer_by_layer wins on a cold-heavy prompt when legal and quoted.
    plan::MemoryNeeded need;
    need.epoch = 0;
    need.free_vram = 32ull << 30;
    need.pinned_host_budget = 16ull << 30;
    need.pageable_host_budget = 16ull << 30;
    need.shape = small_shape();
    need.workspace = {{512, 0}};
    plan::MemoryNeeded::CandidateQuote pass, layer;
    pass.candidate_id = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                  plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 512);
    pass.epoch = 0;
    pass.rows_per_pass = 512;
    pass.max_ctx = 2048;
    pass.download_bytes = 0;
    pass.upload_bytes = 0;
    pass.gpu_layers = 1;
    pass.gpu_experts_per_layer = 0;
    pass.order = plan::PrefillOrder::pass_by_pass;
    pass.cold_path = plan::ColdExpertPath::gpu_reads_ram;
    layer = pass;
    layer.candidate_id = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::layer_by_layer,
                                                  plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 512);
    layer.order = plan::PrefillOrder::layer_by_layer;
    need.candidates = {pass, layer};
    plan::StartupMeasurements m;
    m.link.bytes_per_ms = 16e6;
    m.link.shrink.bytes_per_ms = 16e6;
    m.link.grow.bytes_per_ms = 16e6;
    quote(m, 512, 20.0, Kind::compute_only);
    plan::CandidateWorkload w;
    w.ctx = 2048;
    w.prompt_rows = 1024;
    w.decode_tokens = 0;
    plan::ChosenCandidate cur;
    const auto ranked = plan::rank_candidates(need, m, w, cur, nullptr);
    check(ranked.size() == 2, "P5: mixed order candidates compare on the same objective");
    if (ranked.size() == 2) {
      check(ranked.front().order == plan::PrefillOrder::layer_by_layer,
            "P5: layer_by_layer wins on a cold-heavy prompt when legal and quoted");
      check(ranked.front().candidate_id.find("/Olayer_by_layer") != std::string::npos,
            "P5: layer-major id carries its lossless order axis");
      check(ranked[0].order != ranked[1].order, "P5: order propagates from the L2 quote");
    }
  }

  {  // P5: section 9 item 14 full refusals for GDN, special drafters,
    // HC/PLE/indexer, and adapters.
    auto make_layer_need = [] {
      plan::MemoryNeeded need;
      need.epoch = 0;
      need.free_vram = 32ull << 30;
      need.pinned_host_budget = 16ull << 30;
      need.pageable_host_budget = 16ull << 30;
      need.shape = small_shape();
      need.workspace = {{256, 0}};
      plan::MemoryNeeded::CandidateQuote q;
      q.candidate_id = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::layer_by_layer,
                                                plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      q.epoch = 0;
      q.rows_per_pass = 256;
      q.max_ctx = 1024;
      q.download_bytes = 0;
      q.upload_bytes = 0;
      q.gpu_layers = 1;
      q.gpu_experts_per_layer = 0;
      q.order = plan::PrefillOrder::layer_by_layer;
      q.cold_path = plan::ColdExpertPath::gpu_reads_ram;
      need.candidates = {q};
      return need;
    };
    plan::StartupMeasurements m;
    m.link.bytes_per_ms = 16e6;
    m.link.shrink.bytes_per_ms = 16e6;
    m.link.grow.bytes_per_ms = 16e6;
    quote(m, 256, 10.0, Kind::compute_only);
    for (int which = 0; which < 6; ++which) {
      plan::CandidateWorkload w;
      w.ctx = 1024;
      w.prompt_rows = 256;
      w.decode_tokens = 0;
      if (which == 0) w.has_gated_delta_net = true;
      if (which == 1) w.has_special_drafter = true;
      if (which == 2) w.has_per_layer_embeddings = true;
      if (which == 3) w.has_hyper_connections = true;
      if (which == 4) w.has_attention_indexer = true;
      if (which == 5) w.has_adapters = true;
      plan::ChosenCandidate cur;
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = plan::rank_candidates(make_layer_need(), m, w, cur, &refused);
      const char* want = which == 0   ? "gated delta net"
                         : which == 1 ? "special drafter"
                         : which == 2 ? "per-layer embeddings"
                         : which == 3 ? "hyper-connections"
                         : which == 4 ? "attention indexer"
                                      : "adapters";
      check(ranked.empty() && refused_with(refused, want) &&
                refused_with(refused, "layer_major full refusal"),
            std::string("P5: layer-major refuses whole with ") + want);
    }
    {  // Legal layer-major (no flags) ranks.
      plan::CandidateWorkload w;
      w.ctx = 1024;
      w.prompt_rows = 256;
      w.decode_tokens = 0;
      plan::ChosenCandidate cur;
      check(!plan::rank_candidates(make_layer_need(), m, w, cur, nullptr).empty(),
            "P5: legal layer-major ranks when no refusal flag is set");
    }
  }

  {  // P5: cpu and hybrid path pricing plus missing-rate refusals.
    auto make_path_need = [](plan::ColdExpertPath path) {
      plan::MemoryNeeded need;
      need.epoch = 0;
      need.free_vram = 32ull << 30;
      need.pinned_host_budget = 16ull << 30;
      need.pageable_host_budget = 16ull << 30;
      need.shape = small_shape();
      need.shape.experts = 0;
      need.shape.expert_bytes = 0;
      need.shape.topk = 0;
      need.workspace = {{256, 0}};
      plan::MemoryNeeded::CandidateQuote q;
      q.candidate_id = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass, path,
                                                std::nullopt, 256);
      q.epoch = 0;
      q.rows_per_pass = 256;
      q.max_ctx = 1024;
      q.download_bytes = 0;
      q.upload_bytes = 0;
      q.gpu_layers = 1;
      q.gpu_experts_per_layer = 0;
      q.order = plan::PrefillOrder::pass_by_pass;
      q.cold_path = path;
      need.candidates = {q};
      return need;
    };
    // CPU with explicit rate ranks; without it refuses naming the rate.
    {
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      m.link.shrink.bytes_per_ms = 16e6;
      m.link.grow.bytes_per_ms = 16e6;
      quote(m, 256, 10.0, Kind::compute_only);
      plan::CandidateWorkload w;
      w.ctx = 1024;
      w.prompt_rows = 256;
      w.decode_tokens = 0;
      w.cpu_cold_expert_bytes_per_ms = 8e6;
      plan::ChosenCandidate cur;
      const auto ranked = plan::rank_candidates(make_path_need(plan::ColdExpertPath::cpu), m, w, cur, nullptr);
      check(!ranked.empty() && ranked.front().cold_path == plan::ColdExpertPath::cpu,
            "P5: cpu path with explicit CPU rate ranks and propagates its path");
    }
    {
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      m.link.shrink.bytes_per_ms = 16e6;
      m.link.grow.bytes_per_ms = 16e6;
      quote(m, 256, 10.0, Kind::compute_only);
      plan::CandidateWorkload w;
      w.ctx = 1024;
      w.prompt_rows = 256;
      w.decode_tokens = 0;
      plan::ChosenCandidate cur;
      std::vector<plan::RejectedCandidate> refused;
      check(plan::rank_candidates(make_path_need(plan::ColdExpertPath::cpu), m, w, cur, &refused).empty() &&
                refused_with(refused, "no measured CPU cold-expert rate"),
            "P5: cpu path without a CPU rate refuses explicitly, never guessed");
    }
    // Hybrid prices only matched wall timing, never assumed overlap: a wall
    // sample ranks, compute-only refuses.
    {
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      m.link.shrink.bytes_per_ms = 16e6;
      m.link.grow.bytes_per_ms = 16e6;
      const std::string hid = plan::format_candidate_id(
          1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass, plan::ColdExpertPath::gpu_and_cpu, std::nullopt, 256);
      quote(m, 256, 10.0, Kind::wall_end_to_end, false, "", hid, 0);
      plan::CandidateWorkload w;
      w.ctx = 1024;
      w.prompt_rows = 256;
      w.decode_tokens = 0;
      w.cpu_cold_expert_bytes_per_ms = 8e6;
      plan::ChosenCandidate cur;
      const auto ranked =
          plan::rank_candidates(make_path_need(plan::ColdExpertPath::gpu_and_cpu), m, w, cur, nullptr);
      check(!ranked.empty() && ranked.front().cold_path == plan::ColdExpertPath::gpu_and_cpu,
            "P5: hybrid path with matched wall timing ranks and propagates its path");
    }
    {
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      m.link.shrink.bytes_per_ms = 16e6;
      m.link.grow.bytes_per_ms = 16e6;
      quote(m, 256, 10.0, Kind::compute_only);
      plan::CandidateWorkload w;
      w.ctx = 1024;
      w.prompt_rows = 256;
      w.decode_tokens = 0;
      w.cpu_cold_expert_bytes_per_ms = 8e6;
      plan::ChosenCandidate cur;
      std::vector<plan::RejectedCandidate> refused;
      check(plan::rank_candidates(make_path_need(plan::ColdExpertPath::gpu_and_cpu), m, w, cur, &refused).empty() &&
                refused_with(refused, "gpu_and_cpu") &&
                refused_with(refused, "overlap is never assumed"),
            "P5: hybrid path without matched wall refuses explicitly, never guessed");
    }
  }

  {  // P5: distinct ids and zero cross-axis anomaly pollution across order and
    // path pairs. An inversion on one axis flags only that axis.
    plan::MemoryNeeded need;
    need.epoch = 0;
    need.free_vram = 32ull << 30;
    need.pinned_host_budget = 16ull << 30;
    need.pageable_host_budget = 16ull << 30;
    need.shape = small_shape();
    need.shape.experts = 0;
    need.shape.expert_bytes = 0;
    need.shape.topk = 0;
    need.workspace = {{256, 0}, {512, 0}};
    const std::string pass256 = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                           plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
    const std::string pass512 = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                           plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 512);
    const std::string layer256 = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::layer_by_layer,
                                                           plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
    const std::string layer512 = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::layer_by_layer,
                                                           plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 512);
    check(pass256 != layer256 && pass256 != pass512 && layer256 != layer512,
          "P5: mixed order candidates carry distinct lossless ids");
    for (const auto& id : {pass256, pass512, layer256, layer512}) {
      plan::MemoryNeeded::CandidateQuote q;
      q.candidate_id = id;
      q.epoch = 0;
      q.max_ctx = 1024;
      q.download_bytes = 0;
      q.upload_bytes = 0;
      q.gpu_layers = 1;
      q.gpu_experts_per_layer = 0;
      q.order = id.find("/Olayer_by_layer") != std::string::npos ? plan::PrefillOrder::layer_by_layer
                                                                 : plan::PrefillOrder::pass_by_pass;
      q.cold_path = plan::ColdExpertPath::gpu_reads_ram;
      q.rows_per_pass = id.back() == '6' ? 256 : 512;
      need.candidates.push_back(q);
    }
    plan::StartupMeasurements m;
    m.link.bytes_per_ms = 16e6;
    m.link.shrink.bytes_per_ms = 16e6;
    m.link.grow.bytes_per_ms = 16e6;
    m.scope = "test-passes";
    // Candidate-scoped quotes: the pass axis inverts (10.0 vs 21.0 per
    // 256/512 rows) while the layer axis stays monotone, so exactly one
    // anomaly reports and only the pass axis flags timing_looks_wrong.
    quote(m, 256, 10.0, Kind::compute_only, false, "", pass256, 0);
    quote(m, 512, 21.0, Kind::compute_only, false, "", pass256, 0);
    quote(m, 256, 10.0, Kind::compute_only, false, "", pass256, 256);
    quote(m, 256, 10.0, Kind::compute_only, false, "", pass512, 0);
    quote(m, 512, 20.0, Kind::compute_only, false, "", pass512, 0);
    quote(m, 256, 10.0, Kind::compute_only, false, "", layer256, 0);
    quote(m, 256, 10.0, Kind::compute_only, false, "", layer256, 256);
    quote(m, 512, 20.0, Kind::compute_only, false, "", layer512, 0);
    plan::CandidateWorkload w;
    w.ctx = 1024;
    w.prompt_rows = 512;
    w.decode_tokens = 0;
    plan::ChosenCandidate cur;
    std::vector<plan::WiderIsSlower> anomalies;
    const auto ranked = plan::rank_candidates(need, m, w, cur, nullptr, &anomalies);
    check(ranked.size() == 4, "P5: mixed order candidates all rank on the same objective");
    check(anomalies.size() == 1, "P5: one inversion reports one anomaly, never cross-axis");
    for (const auto& p : ranked) {
      if (p.candidate_id == pass256)
        check(p.timing_looks_wrong, "P5: inverted pass axis flags timing_looks_wrong");
      else
        check(!p.timing_looks_wrong, "P5: non-inverted axes stay timing_looks_wrong == false");
    }
  }

  {  // P5: cold-expert paths with non-zero cold experts price prefill and
    // decode at their own rates, and the path-aware decode floor binds.
    auto make_cold_need = [](plan::ColdExpertPath path) {
      plan::MemoryNeeded need;
      need.epoch = 0;
      need.free_vram = 32ull << 30;
      need.pinned_host_budget = 16ull << 30;
      need.pageable_host_budget = 16ull << 30;
      need.shape = small_shape();
      need.workspace = {{256, 0}};
      plan::MemoryNeeded::CandidateQuote q;
      q.candidate_id = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass, path,
                                                std::nullopt, 256);
      q.epoch = 0;
      q.rows_per_pass = 256;
      q.max_ctx = 4096;
      q.download_bytes = 0;
      q.upload_bytes = 0;
      q.gpu_layers = 1;
      q.gpu_experts_per_layer = 0;
      q.order = plan::PrefillOrder::pass_by_pass;
      q.cold_path = path;
      need.candidates = {q};
      return need;
    };
    // CPU: prefill 10 + 32/8 = 14 ms, decode 64 x 8/8 = 64 ms, whole 78 ms.
    {
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      m.link.shrink.bytes_per_ms = 16e6;
      m.link.grow.bytes_per_ms = 16e6;
      quote(m, 256, 10.0, Kind::compute_only);
      plan::CandidateWorkload w;
      w.ctx = 4096;
      w.prompt_rows = 256;
      w.decode_tokens = 64;
      w.plain_decode = true;
      w.target_tok_s = 500;
      w.cpu_cold_expert_bytes_per_ms = 8e6;
      plan::ChosenCandidate cur;
      const auto ranked = plan::rank_candidates(make_cold_need(plan::ColdExpertPath::cpu), m, w, cur, nullptr);
      check(ranked.size() == 1 && near(*ranked.front().whole_ms, 78.0),
            "P5: cpu path prices cold prefill and decode at the CPU rate");
    }
    // GPU on the same quote prices the same cold over the link: 44 ms whole.
    {
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      m.link.shrink.bytes_per_ms = 16e6;
      m.link.grow.bytes_per_ms = 16e6;
      quote(m, 256, 10.0, Kind::compute_only);
      plan::CandidateWorkload w;
      w.ctx = 4096;
      w.prompt_rows = 256;
      w.decode_tokens = 64;
      w.plain_decode = true;
      w.target_tok_s = 500;
      plan::ChosenCandidate cur;
      const auto ranked =
          plan::rank_candidates(make_cold_need(plan::ColdExpertPath::gpu_reads_ram), m, w, cur, nullptr);
      check(ranked.size() == 1 && near(*ranked.front().whole_ms, 44.0),
            "P5: gpu path prices the same cold over the link");
    }
    // Tight floor binds per path: cpu 1.0 ms a round exceeds 0.5 ms, gpu 0.5
    // ms a round still fits.
    {
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      m.link.shrink.bytes_per_ms = 16e6;
      m.link.grow.bytes_per_ms = 16e6;
      quote(m, 256, 10.0, Kind::compute_only);
      plan::CandidateWorkload w;
      w.ctx = 4096;
      w.prompt_rows = 256;
      w.decode_tokens = 64;
      w.plain_decode = true;
      w.target_tok_s = 2000;
      w.cpu_cold_expert_bytes_per_ms = 8e6;
      plan::ChosenCandidate cur;
      std::vector<plan::RejectedCandidate> refused;
      check(plan::rank_candidates(make_cold_need(plan::ColdExpertPath::cpu), m, w, cur, &refused).empty() &&
                refused_with(refused, "decode bound fails"),
            "P5: path-aware decode floor refuses the cpu path past its rate");
      check(!plan::rank_candidates(make_cold_need(plan::ColdExpertPath::gpu_reads_ram), m, w, cur, nullptr).empty(),
            "P5: path-aware decode floor still fits the gpu path");
    }
    // Hybrid with offloaded cold refuses without matched wall timing: overlap
    // is never assumed, even with an explicit CPU rate (prefill-only so the
    // prefill pricer, not the decode floor, reports the overlap refusal).
    {
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      m.link.shrink.bytes_per_ms = 16e6;
      m.link.grow.bytes_per_ms = 16e6;
      quote(m, 256, 10.0, Kind::compute_only);
      plan::CandidateWorkload w;
      w.ctx = 4096;
      w.prompt_rows = 256;
      w.decode_tokens = 0;
      w.target_tok_s = 0;
      w.cpu_cold_expert_bytes_per_ms = 8e6;
      plan::ChosenCandidate cur;
      std::vector<plan::RejectedCandidate> refused;
      check(plan::rank_candidates(make_cold_need(plan::ColdExpertPath::gpu_and_cpu), m, w, cur, &refused).empty() &&
                refused_with(refused, "gpu_and_cpu") &&
                refused_with(refused, "overlap is never assumed"),
            "P5: hybrid path with offloaded cold refuses compute-only, needs wall");
    }
    // An explicitly invalid CPU rate refuses, never guessed.
    {
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      m.link.shrink.bytes_per_ms = 16e6;
      m.link.grow.bytes_per_ms = 16e6;
      quote(m, 256, 10.0, Kind::compute_only);
      plan::CandidateWorkload w;
      w.ctx = 4096;
      w.prompt_rows = 256;
      w.decode_tokens = 0;
      w.cpu_cold_expert_bytes_per_ms = -5.0;
      plan::ChosenCandidate cur;
      std::vector<plan::RejectedCandidate> refused;
      check(plan::rank_candidates(make_cold_need(plan::ColdExpertPath::cpu), m, w, cur, &refused).empty() &&
                refused_with(refused, "invalid measured CPU cold-expert rate"),
            "P5: negative cpu rate refuses, never guessed");
    }
    // Multi-pass overlapped layer-major spreads cold across passes by row
    // share and covers against the whole prompt's compute.
    {
      plan::MemoryNeeded need;
      need.epoch = 0;
      need.free_vram = 32ull << 30;
      need.pinned_host_budget = 16ull << 30;
      need.pageable_host_budget = 16ull << 30;
      need.shape = small_shape();
      need.workspace = {{256, 0}};
      const std::string lid = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::layer_by_layer,
                                                        plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      plan::MemoryNeeded::CandidateQuote q;
      q.candidate_id = lid;
      q.epoch = 0;
      q.rows_per_pass = 256;
      q.max_ctx = 1024;
      q.download_bytes = 0;
      q.upload_bytes = 0;
      q.gpu_layers = 1;
      q.gpu_experts_per_layer = 0;
      q.order = plan::PrefillOrder::layer_by_layer;
      q.cold_path = plan::ColdExpertPath::gpu_reads_ram;
      need.candidates = {q};
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      m.link.shrink.bytes_per_ms = 16e6;
      m.link.grow.bytes_per_ms = 16e6;
      quote(m, 256, 1.0, Kind::compute_only, true, "", lid, 0);
      quote(m, 256, 1.0, Kind::compute_only, true, "", lid, 256);
      plan::CandidateWorkload w;
      w.ctx = 1024;
      w.prompt_rows = 512;
      w.decode_tokens = 0;
      plan::ChosenCandidate cur;
      const auto ranked = plan::rank_candidates(need, m, w, cur, nullptr);
      check(ranked.size() == 1 && ranked.front().covered && near(*ranked.front().prefill_ms, 2.0),
            "P5: multi-pass overlapped layer-major covers its spread cold");
    }
  }

  {  // Borrowing is not supported in PR 2 (deferred to PR 3): any quote
    // carrying borrow_target refuses whole into RejectedCandidate, never
    // priced and never executed.
    auto make_borrow_need = [](bool with_borrow) {
      plan::MemoryNeeded need;
      need.epoch = 0;
      need.free_vram = 32ull << 30;
      need.pinned_host_budget = 16ull << 30;
      need.pageable_host_budget = 16ull << 30;
      need.shape = small_shape();
      need.shape.experts = 0;
      need.shape.expert_bytes = 0;
      need.shape.topk = 0;
      need.workspace = {{256, 0}};
      plan::MemoryNeeded::CandidateQuote normal;
      normal.candidate_id = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                      plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      normal.epoch = 0;
      normal.rows_per_pass = 256;
      normal.max_ctx = 1024;
      normal.download_bytes = 800000000ull;
      normal.upload_bytes = 800000000ull;
      normal.gpu_layers = 1;
      normal.gpu_experts_per_layer = 0;
      normal.order = plan::PrefillOrder::pass_by_pass;
      normal.cold_path = plan::ColdExpertPath::gpu_reads_ram;
      need.candidates.push_back(normal);
      if (with_borrow) {
        plan::MemoryNeeded::CandidateQuote borrow = normal;
        borrow.candidate_id = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                        plan::ColdExpertPath::gpu_reads_ram,
                                                        std::optional<std::string>("lend1"), 256);
        borrow.borrow_target = std::optional<std::string>("lend1");
        borrow.download_bytes = 100000000ull;
        borrow.upload_bytes = 100000000ull;
        borrow.return_bytes = 100000000ull;
        need.candidates.push_back(borrow);
      }
      return need;
    };
    // Borrow quotes refuse whole even when fully quoted: PR 2 defers
    // borrowing to PR 3.
    {
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      m.link.shrink.bytes_per_ms = 16e6;
      m.link.grow.bytes_per_ms = 16e6;
      quote(m, 256, 10.0, Kind::compute_only);
      plan::CandidateWorkload w;
      w.ctx = 1024;
      w.prompt_rows = 256;
      w.decode_tokens = 0;
      plan::ChosenCandidate cur;
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = plan::rank_candidates(make_borrow_need(true), m, w, cur, &refused);
      check(ranked.size() == 1 && refused_with(refused, "borrowing is not supported in PR 2"),
            "borrow quotes refuse whole in PR 2, normal still ranks");
      if (!ranked.empty())
        check(ranked.front().candidate_id.find("/Blend1") == std::string::npos,
              "borrow id never ranks in PR 2");
    }
    // Normal without borrow still ranks.
    {
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      m.link.shrink.bytes_per_ms = 16e6;
      m.link.grow.bytes_per_ms = 16e6;
      quote(m, 256, 10.0, Kind::compute_only);
      plan::CandidateWorkload w;
      w.ctx = 1024;
      w.prompt_rows = 256;
      w.decode_tokens = 0;
      plan::ChosenCandidate cur;
      check(plan::rank_candidates(make_borrow_need(false), m, w, cur, nullptr).size() == 1,
            "normal without borrow still ranks in PR 2");
    }
  }

  {  // Audit edges: missing measured routing, is_chat ambiguity, and
    // first-token with switch.
    auto make_audit_need = [] {
      plan::MemoryNeeded need;
      need.epoch = 0;
      need.free_vram = 32ull << 30;
      need.pinned_host_budget = 16ull << 30;
      need.pageable_host_budget = 16ull << 30;
      need.shape = small_shape();
      need.shape.experts = 0;
      need.shape.expert_bytes = 0;
      need.shape.topk = 0;
      need.workspace = {{256, 0}};
      plan::MemoryNeeded::CandidateQuote q;
      q.candidate_id = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      q.epoch = 0;
      q.rows_per_pass = 256;
      q.max_ctx = 1024;
      q.download_bytes = 0;
      q.upload_bytes = 0;
      q.gpu_layers = 1;
      q.gpu_experts_per_layer = 0;
      need.candidates = {q};
      return need;
    };
    // Missing cold-expert routing refuses instead of guessing uniform.
    {
      plan::MemoryNeeded need;
      need.epoch = 0;
      need.free_vram = 32ull << 30;
      need.pinned_host_budget = 16ull << 30;
      need.pageable_host_budget = 16ull << 30;
      need.shape = small_shape();
      need.shape.cold_rows.clear();
      need.shape.cold_touched.clear();
      need.workspace = {{256, 0}};
      plan::MemoryNeeded::CandidateQuote q;
      q.candidate_id = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      q.epoch = 0;
      q.rows_per_pass = 256;
      q.max_ctx = 1024;
      q.download_bytes = 0;
      q.upload_bytes = 0;
      q.gpu_layers = 1;
      q.gpu_experts_per_layer = 0;
      need.candidates = {q};
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      m.link.shrink.bytes_per_ms = 16e6;
      m.link.grow.bytes_per_ms = 16e6;
      quote(m, 256, 10.0, Kind::compute_only);
      plan::CandidateWorkload w;
      w.ctx = 1024;
      w.prompt_rows = 256;
      w.decode_tokens = 0;
      plan::ChosenCandidate cur;
      std::vector<plan::RejectedCandidate> refused;
      check(plan::rank_candidates(need, m, w, cur, &refused).empty() &&
                refused_with(refused, "no measured cold-expert routing traffic"),
            "missing measured cold routing refuses, never guessed");
    }
    // Two is_chat shares refuse as ambiguous.
    {
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      m.link.shrink.bytes_per_ms = 16e6;
      m.link.grow.bytes_per_ms = 16e6;
      quote(m, 256, 10.0, Kind::compute_only);
      plan::CandidateWorkload::RequestMix mix;
      // present
      plan::CandidateWorkload::RequestShare a, b;
      a.prompt_rows = 256;
      a.weight = 0.5;
      a.is_chat = true;
      b.prompt_rows = 256;
      b.weight = 0.5;
      b.is_chat = true;
      mix.shares = {a, b};
      plan::CandidateWorkload w;
      w.ctx = 1024;
      w.prompt_rows = 256;
      w.decode_tokens = 0;
      w.request_mix = mix;
      plan::ChosenCandidate cur;
      std::vector<plan::RejectedCandidate> refused;
      check(plan::rank_candidates(make_audit_need(), m, w, cur, &refused).empty() &&
                refused_with(refused, "more than one is_chat"),
            "two is_chat shares refuse as ambiguous chat workload");
    }
    // Speed baseline with mix but no is_chat refuses as unknown chat.
    {
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      m.link.shrink.bytes_per_ms = 16e6;
      m.link.grow.bytes_per_ms = 16e6;
      quote(m, 256, 10.0, Kind::compute_only);
      plan::CandidateWorkload::RequestMix mix;
      // present
      plan::CandidateWorkload::RequestShare s;
      s.prompt_rows = 256;
      s.weight = 1.0;
      mix.shares = {s};
      plan::CandidateWorkload w;
      w.ctx = 1024;
      w.prompt_rows = 0;
      w.decode_tokens = 0;
      w.request_mix = mix;
      w.speed_baseline = plan::CandidateWorkload::SpeedBaseline{};
      w.speed_baseline->baseline_candidate_id = "L1/E0/D0/H0/S0/R256";
      w.speed_baseline->baseline_first_token_ms = 100.0;
      plan::ChosenCandidate cur;
      std::vector<plan::RejectedCandidate> refused;
      check(plan::rank_candidates(make_audit_need(), m, w, cur, &refused).empty() &&
                refused_with(refused, "needs exactly one is_chat"),
            "speed baseline with mix but no is_chat refuses as unknown chat");
    }
    // First-token bar includes switch: prefill 10 plus switch 100 exceeds a
    // 10 ms baseline by more than 5 percent.
    {
      plan::MemoryNeeded need;
      need.epoch = 0;
      need.free_vram = 32ull << 30;
      need.pinned_host_budget = 16ull << 30;
      need.pageable_host_budget = 16ull << 30;
      need.shape = small_shape();
      need.shape.experts = 0;
      need.shape.expert_bytes = 0;
      need.shape.topk = 0;
      need.workspace = {{256, 0}};
      plan::MemoryNeeded::CandidateQuote q;
      q.candidate_id = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      q.epoch = 0;
      q.rows_per_pass = 256;
      q.max_ctx = 1024;
      q.download_bytes = 800000000ull;
      q.upload_bytes = 800000000ull;
      q.gpu_layers = 1;
      q.gpu_experts_per_layer = 0;
      need.candidates = {q};
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      m.link.shrink.bytes_per_ms = 16e6;
      m.link.grow.bytes_per_ms = 16e6;
      quote(m, 256, 10.0, Kind::compute_only);
      plan::CandidateWorkload w;
      w.ctx = 1024;
      w.prompt_rows = 256;
      w.decode_tokens = 0;
      w.speed_baseline = plan::CandidateWorkload::SpeedBaseline{};
      w.speed_baseline->baseline_candidate_id = q.candidate_id;
      w.speed_baseline->baseline_first_token_ms = 10.0;
      plan::ChosenCandidate cur;
      std::vector<plan::RejectedCandidate> refused;
      check(plan::rank_candidates(need, m, w, cur, &refused).empty() &&
                refused_with(refused, "first-token bar (5%)"),
            "first-token bar counts prefill plus switch, not prefill alone");
    }
    // Speed baseline compares the SAME chat workload, never the weighted mix:
    // chat decode >1% worse fails even when long is faster (weighted below).
    {
      plan::MemoryNeeded need;
      need.epoch = 0;
      need.free_vram = 32ull << 30;
      need.pinned_host_budget = 16ull << 30;
      need.pageable_host_budget = 16ull << 30;
      need.shape = small_shape();
      need.shape.kv_bytes = 1000000;
      need.workspace = {{256, 0}};
      plan::MemoryNeeded::CandidateQuote e8, e0;
      e8.candidate_id = plan::format_candidate_id(1, 8, 0, 0, 1024, plan::PrefillOrder::pass_by_pass,
                                                  plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      e8.epoch = 0;
      e8.rows_per_pass = 256;
      e8.max_ctx = 4096;
      e8.download_bytes = 0;
      e8.upload_bytes = 0;
      e8.gpu_layers = 1;
      e8.gpu_experts_per_layer = 8;
      e8.device_positions = 0;
      e8.kv_full_precision_rows = 1024;
      e0 = e8;
      e0.candidate_id = plan::format_candidate_id(1, 0, 0, 0, 1024, plan::PrefillOrder::pass_by_pass,
                                                  plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      e0.gpu_experts_per_layer = 0;
      need.candidates = {e8, e0};
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      m.link.shrink.bytes_per_ms = 16e6;
      m.link.grow.bytes_per_ms = 16e6;
      quote(m, 256, 10.0, Kind::compute_only);
      // Direct chat geometry to read E8 chat decode as baseline.
      plan::CandidateWorkload chat_w;
      chat_w.ctx = 4096;
      chat_w.prompt_rows = 256;
      chat_w.decode_tokens = 100;
      chat_w.plain_decode = true;
      plan::ChosenCandidate cur;
      const auto chat_ranked = plan::rank_candidates(need, m, chat_w, cur, nullptr);
      const auto* chat_e8 = find_experts(chat_ranked, 8);
      check(chat_e8 != nullptr, "chat baseline E8 ranks to read its chat decode");
      if (chat_e8 != nullptr) {
        // Mix: chat (0.9, is_chat, 100 decode) + long (0.1, no decode).
        plan::CandidateWorkload::RequestMix mix;
        // present
        plan::CandidateWorkload::RequestShare chat, lon;
        chat.prompt_rows = 256;
        chat.decode_tokens = 100;
        chat.plain_decode = true;
        chat.weight = 0.9;
        chat.is_chat = true;
        lon.prompt_rows = 256;
        lon.decode_tokens = 0;
        lon.weight = 0.1;
        mix.shares = {chat, lon};
        plan::CandidateWorkload w;
        w.ctx = 4096;
        w.prompt_rows = 0;
        w.decode_tokens = 0;
        w.request_mix = mix;
        w.speed_baseline = plan::CandidateWorkload::SpeedBaseline{};
        w.speed_baseline->baseline_candidate_id = chat_e8->candidate_id;
        // Baseline 5% below E8 chat would still pass E8 (equal) but E0 chat
        // (slower) fails even though its weighted (0.9*chat) dips below.
        w.speed_baseline->baseline_decode_ms = chat_e8->decode_ms * 0.95;
        std::vector<plan::RejectedCandidate> refused;
        const auto ranked = plan::rank_candidates(need, m, w, cur, &refused);
        const auto* e8r = find_experts(ranked, 8);
        const auto* e0r = find_experts(ranked, 0);
        check(e8r == nullptr && e0r == nullptr,
              "chat >1% worse fails even when weighted long pulls below baseline");
      }
    }
    // Same chat passes even when weighted long pushes above baseline.
    {
      plan::MemoryNeeded need;
      need.epoch = 0;
      need.free_vram = 32ull << 30;
      need.pinned_host_budget = 16ull << 30;
      need.pageable_host_budget = 16ull << 30;
      need.shape = small_shape();
      need.shape.kv_bytes = 1000000;
      need.workspace = {{256, 0}};
      plan::MemoryNeeded::CandidateQuote e8;
      e8.candidate_id = plan::format_candidate_id(1, 8, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                  plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      e8.epoch = 0;
      e8.rows_per_pass = 256;
      e8.max_ctx = 4096;
      e8.download_bytes = 0;
      e8.upload_bytes = 0;
      e8.gpu_layers = 1;
      e8.gpu_experts_per_layer = 8;
      need.candidates = {e8};
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      m.link.shrink.bytes_per_ms = 16e6;
      m.link.grow.bytes_per_ms = 16e6;
      quote(m, 256, 10.0, Kind::compute_only);
      plan::CandidateWorkload chat_w;
      chat_w.ctx = 4096;
      chat_w.prompt_rows = 256;
      chat_w.decode_tokens = 10;
      chat_w.plain_decode = true;
      plan::ChosenCandidate cur;
      const auto chat_ranked = plan::rank_candidates(need, m, chat_w, cur, nullptr);
      check(!chat_ranked.empty(), "chat-only E8 ranks to read its chat decode");
      if (!chat_ranked.empty()) {
        const double chat_decode = chat_ranked.front().decode_ms;
        plan::CandidateWorkload::RequestMix mix;
        // present
        plan::CandidateWorkload::RequestShare chat, lon;
        chat.prompt_rows = 256;
        chat.decode_tokens = 10;
        chat.plain_decode = true;
        chat.weight = 0.9;
        chat.is_chat = true;
        lon.prompt_rows = 256;
        lon.decode_tokens = 1000;
        lon.plain_decode = true;
        lon.weight = 0.1;
        mix.shares = {chat, lon};
        plan::CandidateWorkload w;
        w.ctx = 4096;
        w.prompt_rows = 0;
        w.decode_tokens = 0;
        w.request_mix = mix;
        w.speed_baseline = plan::CandidateWorkload::SpeedBaseline{};
        w.speed_baseline->baseline_candidate_id = e8.candidate_id;
        w.speed_baseline->baseline_decode_ms = chat_decode;
        const auto ranked = plan::rank_candidates(need, m, w, cur, nullptr);
        check(ranked.size() == 1,
              "chat <=1% worse passes even when weighted long pushes above baseline");
      }
    }
    // First-token 1ms prefill + 100ms switch fails a 1ms baseline; cached
    // 0ms prefill + 2ms switch also fails a 1ms baseline.
    {
      auto make_switch_need = [](uint64_t down, uint64_t up) {
        plan::MemoryNeeded need;
        need.epoch = 0;
        need.free_vram = 32ull << 30;
        need.pinned_host_budget = 16ull << 30;
        need.pageable_host_budget = 16ull << 30;
        need.shape = small_shape();
        need.shape.experts = 0;
        need.shape.expert_bytes = 0;
        need.shape.topk = 0;
        need.workspace = {{256, 0}};
        plan::MemoryNeeded::CandidateQuote q;
        q.candidate_id = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                  plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
        q.epoch = 0;
        q.rows_per_pass = 256;
        q.max_ctx = 1024;
        q.download_bytes = down;
        q.upload_bytes = up;
        q.gpu_layers = 1;
        q.gpu_experts_per_layer = 0;
        need.candidates = {q};
        return need;
      };
      // 1ms prefill (10ms compute? use 1ms wall) + 100ms switch vs 1ms baseline.
      {
        plan::StartupMeasurements m;
        m.link.bytes_per_ms = 16e6;
        m.link.shrink.bytes_per_ms = 16e6;
        m.link.grow.bytes_per_ms = 16e6;
        // Wall 1ms for the single 256 pass.
        const std::string wid = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                          plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
        quote(m, 256, 1.0, Kind::wall_end_to_end, false, "", wid, 0);
        plan::CandidateWorkload w;
        w.ctx = 1024;
        w.prompt_rows = 256;
        w.decode_tokens = 0;
        w.speed_baseline = plan::CandidateWorkload::SpeedBaseline{};
        w.speed_baseline->baseline_candidate_id = wid;
        w.speed_baseline->baseline_first_token_ms = 1.0;
        plan::ChosenCandidate cur;
        std::vector<plan::RejectedCandidate> refused;
        // 800MB each way at 16GB/s = 50ms+50ms=100ms switch +1ms prefill.
        auto need = make_switch_need(800000000ull, 800000000ull);
        check(plan::rank_candidates(need, m, w, cur, &refused).empty() &&
                  refused_with(refused, "first-token bar (5%)"),
              "1ms prefill + 100ms switch fails a 1ms first-token baseline");
      }
      // Cached prompt (0 rows) + 2ms switch vs 1ms baseline.
      {
        plan::StartupMeasurements m;
        m.link.bytes_per_ms = 16e6;
        m.link.shrink.bytes_per_ms = 16e6;
        m.link.grow.bytes_per_ms = 16e6;
        plan::CandidateWorkload w;
        w.ctx = 1024;
        w.prompt_rows = 0;
        w.decode_tokens = 0;
        w.speed_baseline = plan::CandidateWorkload::SpeedBaseline{};
        w.speed_baseline->baseline_candidate_id = "L1/E0/D0/H0/S0/R256";
        w.speed_baseline->baseline_first_token_ms = 1.0;
        plan::ChosenCandidate cur;
        std::vector<plan::RejectedCandidate> refused;
        // 16MB each way at 16GB/s = 1ms+1ms=2ms switch, 0 prefill.
        auto need = make_switch_need(16000000ull, 16000000ull);
        check(plan::rank_candidates(need, m, w, cur, &refused).empty() &&
                  refused_with(refused, "first-token bar (5%)"),
              "0ms prefill + 2ms switch fails a 1ms first-token baseline");
      }
    }
    // Baseline decode with no chat decode refuses, never silently passes.
    {
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      m.link.shrink.bytes_per_ms = 16e6;
      m.link.grow.bytes_per_ms = 16e6;
      quote(m, 256, 10.0, Kind::compute_only);
      // Direct mode, decode_tokens == 0.
      {
        plan::CandidateWorkload w;
        w.ctx = 1024;
        w.prompt_rows = 256;
        w.decode_tokens = 0;
        w.speed_baseline = plan::CandidateWorkload::SpeedBaseline{};
        w.speed_baseline->baseline_candidate_id = "L1/E0/D0/H0/S0/R256";
        w.speed_baseline->baseline_decode_ms = 10.0;
        plan::ChosenCandidate cur;
        std::vector<plan::RejectedCandidate> refused;
        check(plan::rank_candidates(make_audit_need(), m, w, cur, &refused).empty() &&
                  refused_with(refused, "no chat decode tokens"),
              "baseline_decode_ms with decode_tokens==0 refuses in direct mode");
      }
      // Mix mode, is_chat share has decode_tokens == 0.
      {
        plan::CandidateWorkload::RequestMix mix;
        // present
        plan::CandidateWorkload::RequestShare s;
        s.prompt_rows = 256;
        s.decode_tokens = 0;
        s.weight = 1.0;
        s.is_chat = true;
        mix.shares = {s};
        plan::CandidateWorkload w;
        w.ctx = 1024;
        w.prompt_rows = 0;
        w.decode_tokens = 0;
        w.request_mix = mix;
        w.speed_baseline = plan::CandidateWorkload::SpeedBaseline{};
        w.speed_baseline->baseline_candidate_id = "L1/E0/D0/H0/S0/R256";
        w.speed_baseline->baseline_decode_ms = 10.0;
        plan::ChosenCandidate cur;
        std::vector<plan::RejectedCandidate> refused;
        check(plan::rank_candidates(make_audit_need(), m, w, cur, &refused).empty() &&
                  refused_with(refused, "no chat decode tokens"),
              "baseline_decode_ms with is_chat decode_tokens==0 refuses in mix mode");
      }
      // Present-but-empty mix refuses; absent mix prices direct.
      {
        plan::StartupMeasurements m;
        m.link.bytes_per_ms = 16e6;
        m.link.shrink.bytes_per_ms = 16e6;
        m.link.grow.bytes_per_ms = 16e6;
        quote(m, 256, 10.0, Kind::compute_only);
        // Absent prices direct.
        {
          plan::CandidateWorkload w;
          w.ctx = 1024;
          w.prompt_rows = 256;
          w.decode_tokens = 0;
          plan::ChosenCandidate cur;
          check(!plan::rank_candidates(make_audit_need(), m, w, cur, nullptr).empty(),
                "absent request_mix prices direct workload");
        }
        // Present empty refuses.
        {
          plan::CandidateWorkload w;
          w.ctx = 1024;
          w.prompt_rows = 256;
          w.decode_tokens = 0;
          w.request_mix = plan::CandidateWorkload::RequestMix{};
          plan::ChosenCandidate cur;
          std::vector<plan::RejectedCandidate> refused;
          check(plan::rank_candidates(make_audit_need(), m, w, cur, &refused).empty() &&
                    refused_with(refused, "present but empty"),
                "present empty request_mix refuses every candidate");
        }
      }
      // Joint order matches sorted alone order (no batch refusal).
      {
        auto need = make_audit_need();
        // Second placement differing in gpu_layers to force distinct ids.
        auto need2 = need;
        need2.candidates[0].gpu_layers = 2;
        need2.candidates[0].candidate_id = plan::format_candidate_id(
            2, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass, plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
        plan::MemoryNeeded both = need;
        both.candidates.push_back(need2.candidates[0]);
        plan::StartupMeasurements m;
        m.link.bytes_per_ms = 16e6;
        m.link.shrink.bytes_per_ms = 16e6;
        m.link.grow.bytes_per_ms = 16e6;
        quote(m, 256, 10.0, Kind::compute_only, false, "", need.candidates[0].candidate_id, 0);
        quote(m, 256, 12.0, Kind::compute_only, false, "", need2.candidates[0].candidate_id, 0);
        plan::ChosenCandidate cur;
        plan::CandidateWorkload w0;
        w0.ctx = 1024;
        w0.prompt_rows = 256;
        w0.decode_tokens = 0;
        auto alone_a = plan::rank_candidates(need, m, w0, cur, nullptr);
        auto alone_b = plan::rank_candidates(need2, m, w0, cur, nullptr);
        check(alone_a.size() == 1 && alone_b.size() == 1, "both placements rank alone");
        if (alone_a.size() == 1 && alone_b.size() == 1) {
          const bool a_first = (*alone_a[0].whole_ms < *alone_b[0].whole_ms) ||
                               (*alone_a[0].whole_ms == *alone_b[0].whole_ms &&
                                alone_a[0].candidate_id < alone_b[0].candidate_id);
          const std::string e0 = a_first ? alone_a[0].candidate_id : alone_b[0].candidate_id;
          const std::string e1 = a_first ? alone_b[0].candidate_id : alone_a[0].candidate_id;
          plan::CandidateWorkload w;
          w.ctx = 1024;
          w.prompt_rows = 256;
          w.decode_tokens = 0;
          const auto ranked = plan::rank_candidates(both, m, w, cur, nullptr);
          check(ranked.size() == 2 && ranked[0].candidate_id == e0 && ranked[1].candidate_id == e1,
                "joint order matches sorted alone order");
        }
      }
    }
  }

  {  // Round 4 Fix 1: Missing traffic is not zero traffic.
    // Reviewer's exact case: host-backed exact-KV quote with compute_only
    // timing and shape.kv_bytes == 0 refuses naming missing host exact KV.
    auto make_host_kv_need = [](int kv_full_precision_rows, uint64_t kv_bytes) {
      plan::MemoryNeeded need;
      need.epoch = 0;
      need.free_vram = 32ull << 30;
      need.pinned_host_budget = 16ull << 30;
      need.pageable_host_budget = 16ull << 30;
      need.shape = plan::JointShape{};
      need.shape.kv_bytes = kv_bytes;
      need.workspace = {{256, 0}};
      plan::MemoryNeeded::CandidateQuote q;
      q.candidate_id = plan::format_candidate_id(1, 0, 0, 0, kv_full_precision_rows,
                                                 plan::PrefillOrder::pass_by_pass,
                                                 plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      q.epoch = 0;
      q.rows_per_pass = 256;
      q.max_ctx = 8192;
      q.gpu_layers = 1;
      q.gpu_experts_per_layer = 0;
      q.device_positions = 0;
      q.hosted_copies = 0;
      q.kv_full_precision_rows = kv_full_precision_rows;
      q.session.host_pinned_bytes = 64ull << 20;
      q.download_bytes = 0;
      q.upload_bytes = 0;
      need.candidates = {q};
      return need;
    };

    for (int strata_rows : {4096, 0}) {
      for (int decode_toks : {0, 64}) {
        auto need = make_host_kv_need(strata_rows, 0);
        plan::StartupMeasurements m;
        m.link.bytes_per_ms = 16e6;
        m.link.shrink.bytes_per_ms = 16e6;
        m.link.grow.bytes_per_ms = 16e6;
        quote(m, 256, 10.0, Kind::compute_only, false, "", need.candidates[0].candidate_id, 0);
        plan::CandidateWorkload w;
        w.ctx = 8192;
        w.prompt_rows = 256;
        w.decode_tokens = decode_toks;
        if (decode_toks > 0) w.plain_decode = true;
        plan::ChosenCandidate cur;
        std::vector<plan::RejectedCandidate> refused;
        const auto ranked = plan::rank_candidates(need, m, w, cur, &refused);
        check(ranked.empty() && refused_with(refused, "missing host exact KV traffic"),
              "host-backed exact-KV with kv_bytes==0 and compute_only refuses naming host exact KV");
      }
      // Control: wall_end_to_end with decode_tokens == 0 ranks.
      {
        auto need = make_host_kv_need(strata_rows, 0);
        plan::StartupMeasurements m;
        m.link.bytes_per_ms = 16e6;
        quote(m, 256, 10.0, Kind::wall_end_to_end, false, "", need.candidates[0].candidate_id, 0);
        plan::CandidateWorkload w;
        w.ctx = 8192;
        w.prompt_rows = 256;
        w.decode_tokens = 0;
        plan::ChosenCandidate cur;
        check(plan::rank_candidates(need, m, w, cur, nullptr).size() == 1,
              "host-backed exact-KV wall_end_to_end with decode_tokens==0 ranks");
      }
      // Control: wall_end_to_end with decode_tokens > 0 still refuses decode when kv_bytes == 0.
      {
        auto need = make_host_kv_need(strata_rows, 0);
        plan::StartupMeasurements m;
        m.link.bytes_per_ms = 16e6;
        quote(m, 256, 10.0, Kind::wall_end_to_end, false, "", need.candidates[0].candidate_id, 0);
        plan::CandidateWorkload w;
        w.ctx = 8192;
        w.prompt_rows = 256;
        w.decode_tokens = 64;
        w.plain_decode = true;
        plan::ChosenCandidate cur;
        std::vector<plan::RejectedCandidate> refused;
        check(plan::rank_candidates(need, m, w, cur, &refused).empty() &&
                  refused_with(refused, "missing host exact KV traffic"),
              "host-backed exact-KV wall prefill still refuses decode when kv_bytes==0");
      }
      // Control: measured kv_bytes > 0 with positive link rate ranks with non-zero link bytes and non-zero decode_ms.
      {
        auto need = make_host_kv_need(strata_rows, 1000000);
        plan::StartupMeasurements m;
        m.link.bytes_per_ms = 16e6;
        quote(m, 256, 10.0, Kind::compute_only, false, "", need.candidates[0].candidate_id, 0);
        plan::CandidateWorkload w;
        w.ctx = 8192;
        w.prompt_rows = 256;
        w.decode_tokens = 64;
        w.plain_decode = true;
        plan::ChosenCandidate cur;
        const auto ranked = plan::rank_candidates(need, m, w, cur, nullptr);
        check(ranked.size() == 1 && ranked[0].link_bytes > 0 && ranked[0].decode_ms > 0,
              "host-backed exact-KV with kv_bytes>0 ranks with non-zero link_bytes and decode_ms");
      }
    }

    // Hosted low-bit copy without copy_bytes in decode refuses naming missing hosted-copy traffic.
    {
      plan::MemoryNeeded need;
      need.epoch = 0;
      need.free_vram = 32ull << 30;
      need.pinned_host_budget = 16ull << 30;
      need.pageable_host_budget = 16ull << 30;
      need.shape = plan::JointShape{};
      need.workspace = {{256, 0}};
      plan::MemoryNeeded::CandidateQuote q;
      q.candidate_id = plan::format_candidate_id(1, 0, 0, 1, 0, plan::PrefillOrder::pass_by_pass,
                                                 plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      q.epoch = 0;
      q.rows_per_pass = 256;
      q.max_ctx = 1024;
      q.gpu_layers = 1;
      q.hosted_copies = 1;
      q.kv_full_precision_rows = 0;
      q.download_bytes = 0;
      q.upload_bytes = 0;
      need.candidates = {q};
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      quote(m, 256, 10.0, Kind::wall_end_to_end, false, "", q.candidate_id, 0);
      plan::CandidateWorkload w;
      w.ctx = 1024;
      w.prompt_rows = 256;
      w.decode_tokens = 16;
      w.plain_decode = true;
      plan::ChosenCandidate cur;
      std::vector<plan::RejectedCandidate> refused;
      check(plan::rank_candidates(need, m, w, cur, &refused).empty() &&
                refused_with(refused, "missing hosted-copy traffic"),
            "hosted_copies > 0 without copy_bytes refuses in decode");
    }

    // Offloaded MoE with expert_bytes == 0 refuses naming missing cold-expert traffic.
    {
      plan::MemoryNeeded need;
      need.epoch = 0;
      need.free_vram = 32ull << 30;
      need.pinned_host_budget = 16ull << 30;
      need.pageable_host_budget = 16ull << 30;
      need.shape = small_shape();
      need.shape.expert_bytes = 0;
      need.workspace = {{256, 0}};
      plan::MemoryNeeded::CandidateQuote q;
      q.candidate_id = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                 plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      q.epoch = 0;
      q.rows_per_pass = 256;
      q.max_ctx = 1024;
      q.gpu_layers = 1;
      q.gpu_experts_per_layer = 0;
      q.download_bytes = 0;
      q.upload_bytes = 0;
      need.candidates = {q};
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      quote(m, 256, 10.0, Kind::compute_only, false, "", q.candidate_id, 0);
      plan::CandidateWorkload w;
      w.ctx = 1024;
      w.prompt_rows = 256;
      w.decode_tokens = 0;
      plan::ChosenCandidate cur;
      std::vector<plan::RejectedCandidate> refused;
      check(plan::rank_candidates(need, m, w, cur, &refused).empty() &&
                refused_with(refused, "no measured cold-expert routing traffic"),
            "offloaded MoE with expert_bytes==0 refuses naming missing cold-expert traffic");
    }

    // Per-candidate cost test (zero shared shape): distinct QSA costs + decode_tokens > 0.
    {
      plan::MemoryNeeded need;
      need.epoch = 0;
      need.free_vram = 32ull << 30;
      need.pinned_host_budget = 16ull << 30;
      need.pageable_host_budget = 16ull << 30;
      need.shape = plan::JointShape{};
      need.shape.qsa_keep = 2;
      need.shape.qsa_group = 4;  // qsa_sink() = 12
      need.workspace = {{256, 0}};
      plan::MemoryNeeded::CandidateQuote qa, qb;
      qa.candidate_id = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                  plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      qa.epoch = 0;
      qa.rows_per_pass = 256;
      qa.max_ctx = 2048;
      qa.gpu_layers = 1;
      qa.qsa_prompt_bytes = 160000;
      qa.qsa_round_bytes = 320000;
      qa.download_bytes = 0;
      qa.upload_bytes = 0;
      qb = qa;
      qb.candidate_id = plan::format_candidate_id(2, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                  plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      qb.gpu_layers = 2;
      qb.qsa_prompt_bytes = 320000;
      qb.qsa_round_bytes = 640000;
      need.candidates = {qa, qb};
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      quote(m, 256, 15.0, Kind::compute_only, false, "", qa.candidate_id, 0);
      quote(m, 256, 10.0, Kind::compute_only, false, "", qb.candidate_id, 0);
      plan::CandidateWorkload w;
      w.ctx = 2048;
      w.prompt_rows = 256;
      w.decode_tokens = 64;
      w.plain_decode = true;
      plan::ChosenCandidate cur;
      std::vector<plan::OffloadCandidate> alone;
      for (const auto& qc : need.candidates) {
        auto single = need;
        single.candidates = {qc};
        const auto sr = plan::rank_candidates(single, m, w, cur, nullptr);
        check(sr.size() == 1, "per-candidate QSA candidate ranks alone");
        if (sr.size() == 1) alone.push_back(sr[0]);
      }
      std::sort(alone.begin(), alone.end(), [](const plan::OffloadCandidate& x, const plan::OffloadCandidate& y) {
        if (*x.whole_ms != *y.whole_ms) return *x.whole_ms < *y.whole_ms;
        return x.candidate_id < y.candidate_id;
      });
      const auto ranked = plan::rank_candidates(need, m, w, cur, nullptr);
      check(ranked.size() == 2 && alone.size() == 2 && ranked[0].candidate_id == alone[0].candidate_id &&
                ranked[1].candidate_id == alone[1].candidate_id && near(*ranked[0].whole_ms, *alone[0].whole_ms) &&
                near(*ranked[1].whole_ms, *alone[1].whole_ms),
            "per-candidate QSA batch matches standalone whole_ms and order");
    }

    // Per-candidate cost batch: host-offloaded wall + zero-offload compute + host-offloaded compute (refused).
    {
      plan::MemoryNeeded need;
      need.epoch = 0;
      need.free_vram = 32ull << 30;
      need.pinned_host_budget = 16ull << 30;
      need.pageable_host_budget = 16ull << 30;
      need.shape = plan::JointShape{};
      need.workspace = {{256, 0}};
      plan::MemoryNeeded::CandidateQuote host_wall, gpu_comp, host_comp;
      host_wall.candidate_id = plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                         plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      host_wall.epoch = 0;
      host_wall.rows_per_pass = 256;
      host_wall.max_ctx = 1024;
      host_wall.gpu_layers = 1;
      host_wall.host_pinned_bytes = 800ull << 20;
      host_wall.download_bytes = 0;
      host_wall.upload_bytes = 0;

      gpu_comp = host_wall;
      gpu_comp.candidate_id = plan::format_candidate_id(2, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                        plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      gpu_comp.gpu_layers = 2;
      gpu_comp.host_pinned_bytes = 0;

      host_comp = host_wall;
      host_comp.candidate_id = plan::format_candidate_id(3, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                         plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
      host_comp.gpu_layers = 3;
      host_comp.host_pinned_bytes = 800ull << 20;

      need.candidates = {host_wall, gpu_comp, host_comp};
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 16e6;
      quote(m, 256, 12.0, Kind::wall_end_to_end, false, "", host_wall.candidate_id, 0);
      quote(m, 256, 10.0, Kind::compute_only, false, "", gpu_comp.candidate_id, 0);
      quote(m, 256, 8.0, Kind::compute_only, false, "", host_comp.candidate_id, 0);

      plan::CandidateWorkload w;
      w.ctx = 1024;
      w.prompt_rows = 256;
      w.decode_tokens = 0;
      plan::ChosenCandidate cur;
      std::vector<plan::OffloadCandidate> alone;
      for (const auto& qc : {host_wall, gpu_comp}) {
        auto single = need;
        single.candidates = {qc};
        const auto sr = plan::rank_candidates(single, m, w, cur, nullptr);
        check(sr.size() == 1, "eligible per-candidate member ranks alone");
        if (sr.size() == 1) alone.push_back(sr[0]);
      }
      std::sort(alone.begin(), alone.end(), [](const plan::OffloadCandidate& x, const plan::OffloadCandidate& y) {
        if (*x.whole_ms != *y.whole_ms) return *x.whole_ms < *y.whole_ms;
        return x.candidate_id < y.candidate_id;
      });
      std::vector<plan::RejectedCandidate> refused;
      const auto ranked = plan::rank_candidates(need, m, w, cur, &refused);
      check(ranked.size() == 2 && alone.size() == 2 && ranked[0].candidate_id == alone[0].candidate_id &&
                ranked[1].candidate_id == alone[1].candidate_id && near(*ranked[0].whole_ms, *alone[0].whole_ms) &&
                near(*ranked[1].whole_ms, *alone[1].whole_ms),
            "host-wall + gpu-compute batch ranks matching standalone order and whole_ms");
      check(refused.size() == 1 && refused[0].candidate_id == host_comp.candidate_id &&
                refused[0].reason.find("missing host-weight traffic") != std::string::npos,
            "host-offloaded compute_only sibling refuses individually naming missing host-weight traffic");
    }
  }

  return flyx::test::finish("rank_candidates_test");
}
