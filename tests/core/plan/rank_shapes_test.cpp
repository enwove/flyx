// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The 2D shape selector's first cut (core/plan/rank_shapes.h): determinism,
// monotonicity, decode bound, rows grid, tie breaks, degenerate inputs, and
// the balance overlap. Uses a small 8-expert shape with no K/V so cold bytes
// alone move the costs; all physics comes from the inputs, never hardcoded.
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "core/plan/rank_shapes.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {

plan::JointShape small_shape() {
  plan::JointShape s;
  s.moe_visits = 4;
  s.topk = 2;
  s.experts = 8;
  s.expert_bytes = 1e6;
  return s;
}

plan::ResidencyLevel level(int layers, int experts, uint64_t device_gb_x10, uint64_t host_gb_x10) {
  plan::ResidencyLevel r;
  r.layers = layers;
  r.experts = experts;
  r.device_bytes = device_gb_x10 * 100000000ull;
  r.host_bytes = host_gb_x10 * 100000000ull;
  return r;
}

plan::ShapeInputs base_inputs() {
  plan::ShapeInputs in;
  in.shape = small_shape();
  // 2 levels, 8 and 0 experts at 1 layer; device grows 100 MB an expert.
  in.residency = {level(1, 8, 108, 0), level(1, 7, 107, 1), level(1, 4, 104, 4), level(1, 0, 100, 8)};
  in.free_vram = 12000000000ull;
  in.host_budget = 10000000000ull;
  in.wl.ctx = 4096;
  in.wl.prompt_start = 0;
  in.wl.prompt_rows = 1024;
  in.wl.decode_tokens = 512;
  in.wl.decode_rows = 1;
  in.wl.tokens_per_round = 1.0;
  in.link.bytes_per_ms = 16e6;
  in.align = 16;
  in.base_rows = 256;
  in.max_rows = 1024;
  return in;
}

const plan::ShapePoint* find_rows(const std::vector<plan::ShapePoint>& v, int rows) {
  for (const auto& p : v)
    if (p.rows == rows) return &p;
  return nullptr;
}

bool near(double a, double b, double eps = 1e-6) {
  return std::fabs(a - b) <= eps * std::max(1.0, std::fabs(b));
}

}  // namespace

int main() {
  flyx::test::print_passes = true;

  {  // Deterministic: the same inputs rank the same, whatever the input order.
    auto a = base_inputs(), b = base_inputs();
    std::reverse(b.residency.begin(), b.residency.end());
    const auto ra = plan::rank_shapes(a), rb = plan::rank_shapes(b);
    check(!ra.empty() && ra == rb, "the same inputs rank the same in any residency order");
    check(plan::rank_shapes(a) == ra, "ranking twice gives the identical list");
  }

  {  // Rows grid: align multiples within the cap, capped by the prompt.
    const auto in = base_inputs();
    for (const auto& p : plan::rank_shapes(in))
      check(p.rows % 16 == 0 && p.rows <= 1024, "every shape's rows aligned and capped");
    const auto grid = plan::shape_row_grid(in);
    check(!grid.empty() && grid.front() >= 16 && grid.back() <= 1024, "the grid lives within align and max_rows");
    for (size_t i = 1; i < grid.size(); ++i) check(grid[i] > grid[i - 1], "the grid ascends deterministically");
    plan::ShapeInputs tiny = base_inputs();
    tiny.wl.prompt_rows = 100;
    for (const auto& p : plan::rank_shapes(tiny))
      check(p.rows <= 256, "rows wider than the prompt rounded up never rank");
  }

  {  // Monotonicity: more VRAM never picks a worse whole time.
    auto tight = base_inputs(), roomy = base_inputs();
    tight.free_vram = 10500000000ull;   // holds E<=4 plus session/workspace
    roomy.free_vram = 12000000000ull;   // holds every level
    const auto rt = plan::rank_shapes(tight), rr = plan::rank_shapes(roomy);
    check(!rt.empty() && !rr.empty(), "both budgets rank something");
    if (!rt.empty() && !rr.empty())
      check(rr.front().whole_ms <= rt.front().whole_ms + 1e-9,
            "more VRAM picks no worse whole time (" + std::to_string(rr.front().whole_ms) + " vs " +
                std::to_string(rt.front().whole_ms) + " ms)");
  }

  {  // Decode hard bound: a tight target keeps only near-full residency.
    auto in = base_inputs();
    in.wl.target_tok_s = 1000;  // 16 us a byte: ~16 KB a round at 1 token/round
    const auto tight = plan::rank_shapes(in);
    check(!tight.empty() && tight.front().experts == 8, "a tight decode bound keeps full residency");
    for (const auto& p : tight) check(p.experts == 8, "nothing below the decode bound ranks");
    in.wl.target_tok_s = 1;  // loose: every level's rounds fit
    const auto loose = plan::rank_shapes(in);
    check(loose.size() > tight.size(), "a loose bound ranks the wider feasible set");
  }

  {  // Ties: no cold bytes, so costs tie and the fuller, narrower shape wins.
    plan::ShapeInputs in = base_inputs();
    in.shape.expert_bytes = 0;
    in.shape.topk = 0;
    const auto ranked = plan::rank_shapes(in);
    check(!ranked.empty() && ranked.front().experts == 8, "within the tie the most experts win");
    if (!ranked.empty()) {
      int narrowest = ranked.front().rows;
      for (const auto& p : ranked)
        if (p.experts == ranked.front().experts) narrowest = std::min(narrowest, p.rows);
      check(ranked.front().rows == narrowest, "at equal experts the narrowest rows win the tie");
    }
    // Layers break before rows: same experts, more layers win.
    plan::ShapeInputs lay = base_inputs();
    lay.shape.expert_bytes = 0;
    lay.shape.topk = 0;
    lay.residency = {level(1, 8, 108, 0), level(2, 8, 108, 0)};
    const auto rl = plan::rank_shapes(lay);
    check(!rl.empty() && rl.front().layers == 2, "at equal experts the fuller layer matrix wins");
  }

  {  // Balance overlap: a pass costs max(compute, link), and `covered` reports it.
    plan::ShapeInputs in = base_inputs();
    in.residency = {level(1, 0, 100, 8)};  // all cold: 32 MB a 256-row pass, 2 ms
    in.wl.prompt_rows = 256;
    in.compute.set(256, 10.0);
    auto ranked = plan::rank_shapes(in);
    const auto* wide = find_rows(ranked, 256);
    check(wide && near(wide->prefill_ms, 10.0) && wide->covered, "compute over link: the pass costs compute, covered");
    in.compute.set(256, 1.0);
    ranked = plan::rank_shapes(in);
    const auto* linky = find_rows(ranked, 256);
    check(linky && near(linky->prefill_ms, 2.0, 1e-3) && !linky->covered,
          "link over compute: the pass costs the link, exposed");
    // No compute curve: link-only pricing, nothing to be uncovered against.
    plan::ShapeInputs bare = base_inputs();
    bare.residency = {level(1, 0, 100, 8)};
    bare.wl.prompt_rows = 256;
    const auto bl = plan::rank_shapes(bare);
    const auto* b0 = find_rows(bl, 256);
    check(b0 && near(b0->prefill_ms, 2.0, 1e-3) && b0->covered, "no compute input: link-only, covered by definition");
  }

  {  // Degenerate inputs rank nothing, deterministically.
    check(plan::rank_shapes(plan::ShapeInputs{}).empty(), "default inputs rank nothing");
    auto in = base_inputs();
    in.residency.clear();
    check(plan::rank_shapes(in).empty(), "no residency levels rank nothing");
    in = base_inputs();
    in.max_rows = 0;
    check(plan::rank_shapes(in).empty(), "no pass cap ranks nothing");
    in = base_inputs();
    in.wl.ctx = 0;
    check(plan::rank_shapes(in).empty(), "no context ranks nothing");
    in = base_inputs();
    in.free_vram = 1;  // nothing fits
    check(plan::rank_shapes(in).empty(), "no feasible shape ranks nothing");
  }

  {  // Switch price: with an incumbent the move's pages enter whole_ms.
    auto in = base_inputs();
    in.has_incumbent = true;
    in.incumbent_layers = 1;
    in.incumbent_experts = 8;
    in.incumbent_device_bytes = 108 * 100000000ull;
    const auto ranked = plan::rank_shapes(in);
    const auto* stay = find_rows(ranked, 256);
    check(stay && stay->switch_ms == 0, "staying on the incumbent moves no pages");
    bool priced = false;
    for (const auto& p : ranked)
      if (p.experts < 8 && p.switch_ms > 0) priced = true;
    check(priced, "leaving the incumbent prices its pages in switch_ms");
  }

  return flyx::test::finish("rank_shapes_test");
}
