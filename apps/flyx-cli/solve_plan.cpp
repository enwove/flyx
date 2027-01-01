// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// flyx solve-plan: the plan the runtime would make for a fresh prompt of a length, as the file --resource-plan-file
// takes.
#include <algorithm>
#include <cstdio>
#include <string>

#include "apps/flyx-cli/commands.h"
#include "core/plan/hand_plan_export.h"
#include "core/plan/residency_solver.h"

namespace flyx::cli {
namespace {

using interfaces::ManifestOrder;

constexpr double kMiB = 1 << 20;

const char* order_name(ManifestOrder order) { return order == ManifestOrder::layer_by_layer ? "lbl" : "pbp"; }

int pass_rows_of(const plan::HandPlanShape& s) { return s.pass_rows > 0 ? s.pass_rows : s.rows; }

// The shapes the command line leaves to choose among: none named, the automatic search's (no candidate); an order
// alone, that search's widths in this order, not one step of every row (past the backend's widest pass on a long
// prompt, which left the solver nothing to evaluate); a pass or a sub-batch, that shape.
bool choose_shapes(const Args::Solve& s, exec::PrefillPreview* preview, std::string* err) {
  if (s.pass_rows == 0 && s.sub_rows == 0 && s.order.empty()) return true;
  const int pass = s.pass_rows > 0 ? s.pass_rows : s.rows, widest = preview->max_sub_rows;
  const bool by_layer = s.order == "lbl" || s.order == "layer_by_layer" ||
                        (s.order.empty() && s.sub_rows > 0 && s.sub_rows < pass);
  plan::HandPlanShape shape;
  shape.rows = s.rows;
  shape.pass_rows = pass < s.rows ? pass : 0;
  shape.order = by_layer ? ManifestOrder::layer_by_layer : ManifestOrder::pass_by_pass;
  shape.sub_rows = by_layer ? (s.sub_rows > 0 ? s.sub_rows : pass) : 0;
  if (s.pass_rows == 0 && s.sub_rows == 0) {
    const int narrowest = widest > 0 ? std::min(512, widest) : 512;
    for (const plan::HandPlanShape& c : plan::default_candidate_shapes(s.rows, narrowest, widest))
      if (c.order == shape.order && (!by_layer || pass_rows_of(c) <= c.sub_rows * 8)) preview->candidates.push_back(c);
    if (preview->candidates.empty())  // none would leave the automatic search, of either order
      return *err = std::string("no ") + (by_layer ? "layer-by-layer" : "pass-by-pass") + " shape splits " +
                    std::to_string(s.rows) + " rows",
             false;
    return true;
  }
  if (pass > s.rows || shape.sub_rows > pass || (!by_layer && s.sub_rows > 0) ||
      (widest > 0 && (by_layer ? shape.sub_rows : pass) > widest))
    return *err = "incompatible solve-plan pass, order or sub-row constraints", false;
  preview->candidates.push_back(shape);
  return true;
}

void print_candidates(const std::vector<plan::ShapeCandidateSummary>& shapes) {
  if (shapes.empty()) return;
  std::fprintf(stderr, "solve candidate shapes (%zu):\n", shapes.size());
  for (const auto& c : shapes) {
    std::fprintf(stderr, "  cand pass_rows=%d order=%s sub_rows=%d ", pass_rows_of(c.shape), order_name(c.shape.order),
                 c.shape.sub_rows);
    if (!c.feasible) {
      std::fprintf(stderr, "| INFEASIBLE: %s\n", c.error.c_str());
      continue;
    }
    std::fprintf(stderr,
                 "pull=%d stage=%d | ttft=%.1f pass=%.1f comp=%.1f exp=%.1f vmm=%.1f dec_cb=%.1f kv_rel=%.1f "
                 "tr_vmm=%.1f | held=%.1f res=%.1f pin=%.1f pg=%.1f priv=%.1f h2d=%.1f d2h=%.1f stg=%.1f MiB | "
                 "FEASIBLE\n",
                 c.pull_ahead, c.stage_ahead, c.total_ms, c.pass_ms, c.compute_ms, c.exposed_transfer_ms,
                 c.vmm_pass_ms, c.decode_copy_back_ms, c.kv_reload_ms, c.transition_vmm_ms,
                 double(c.held_vram_bytes) / kMiB, double(c.resident_weight_bytes) / kMiB,
                 double(c.pinned_peak_bytes) / kMiB, double(c.pageable_bytes) / kMiB,
                 double(c.private_host_ram_bytes) / kMiB, double(c.h2d_total_bytes) / kMiB,
                 double(c.d2h_total_bytes) / kMiB, double(c.stage_bytes_total) / kMiB);
  }
}

void print_solved(const exec::PreparedStep& step) {
  const plan::UnifiedPlan& p = step.plan;
  std::fprintf(stderr,
               "solved plan: pass_rows=%d order=%s sub_rows=%d pull_ahead=%d stage_ahead=%d | "
               "ttft=%.1f ms (move_in=%.1f pass=%.1f return_to_decode=%.1f) | "
               "held=%.1f MiB pinned=%.1f MiB private_pageable=%.1f MiB | solved in %.1f ms\n",
               pass_rows_of(p.shape), order_name(p.shape.order), p.shape.sub_rows, p.walk_plan.pull_ahead,
               p.walk_plan.stage_ahead, p.total_cost_ms, p.move_in_ms, p.exec_ms, p.move_to_decode_ms,
               double(p.held_peak_bytes) / kMiB, double(p.walk_result.host_peak_bytes) / kMiB,
               double(p.walk_result.private_pageable_bytes) / kMiB, step.plan_ms);
}

}  // namespace

int cmd_solve_plan(const Args& a) {
  auto e = load(a);
  if (a.solve.rows > e->options().max_ctx)
    return fail("--rows exceeds the loaded context of " + std::to_string(e->options().max_ctx) + " tokens");
  std::string err;
  exec::PrefillPreview preview;
  preview.max_sub_rows = a.solve.max_sub_rows;
  preview.quote_threads = a.solve.quote_threads;
  if (!choose_shapes(a.solve, &preview, &err)) return fail(err);
  const exec::PreparedStep step = Generation::preview_prefill(*e, a.solve.rows, preview);
  print_candidates(preview.evaluated_shapes);
  const plan::UnifiedPlan& solved = step.plan;
  if (!step.ok || !solved.manifest) return fail("solve-plan: " + (step.error.empty() ? "no manifest" : step.error));
  print_solved(step);
  const std::string name =
      a.solve.plan_name.empty() ? "solved-" + std::to_string(solved.shape.rows) : a.solve.plan_name;
  plan::HandPlan hand;
  std::string json;
  if (!plan::export_hand_plan(*solved.manifest, solved.walk_plan, solved.shape, name, e->model_file().arch(),
                              "Unified prefill plan for a fresh session", &hand, &json, &err))
    return fail("cannot export unified plan: " + err);
  const int status = write_output(json, a.out_file);
  if (status == 0 && !a.out_file.empty())
    std::fprintf(stderr, "wrote solved plan JSON to %s\n", a.out_file.c_str());
  return status;
}

}  // namespace flyx::cli
