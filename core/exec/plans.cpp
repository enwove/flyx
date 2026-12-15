// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/plans.h"

#include <algorithm>
#include <cstdint>
#include <optional>

#include "core/interfaces/options.h"

namespace flyx::plan {

void free_plans(const flyx_backend_api* api, Plans* plans) {
  if (!plans) return;
  for (auto* p : plans->rounds) api->plan_free(p);
  for (auto* p : plans->given) api->plan_free(p);
  for (auto* p : plans->trees) api->plan_free(p);
  for (auto* p : plans->adaptive)
    if (p) api->plan_free(p);
  if (plans->prefill) api->plan_free(plans->prefill);
  if (plans->vision) api->plan_free(plans->vision);
  plans->clear_handles();
}

int lower_prefill(const flyx_backend_api* api, flyx_bmodel* bm, const interfaces::Model& model, int rows,
                  flyx_plan** out, bool temporary) {
  auto pre = model.prefill_program();
  flyx_program pp{FLYX_PHASE_PREFILL, 0, rows, static_cast<int32_t>(pre.size()), pre.data()};
  pp.temporary = temporary ? 1 : 0;
  pp.cold_path = FLYX_PROGRAM_COLD_AUTO;
  pp.order = FLYX_PROGRAM_ORDER_AUTO;
  return api->lower(bm, &pp, out);
}

bool user_prefill_width_refused(const flyx_backend_api* api, flyx_bmodel* bm, const std::string& backend_options,
                                int rows, bool allow_layered, std::string* err) {
  if (rows <= 0 || !api || !bm) return false;
  flyx_backend_abilities raw{};
  if (flyx_backend_query_abilities(api, bm, &raw) != 0) return false;
  const int launch = raw.prefill_launch_rows;
  if (launch <= 0 || launch >= INT32_MAX - FLYX_MAX_ROWS || rows <= launch) return false;
  if (allow_layered) {
    const bool layered_reported = (raw.orders & (1u << FLYX_PROGRAM_ORDER_LAYER_BY_LAYER)) != 0;
    if (layered_reported && rows <= raw.max_layer_by_layer_rows) return false;
    const std::string layer_major = interfaces::backend_opt_get(backend_options, "prefill_layer_major");
    if (!layer_major.empty() && layer_major != "0") return false;
  }
  if (err)
    *err = "--prefill-chunk " + std::to_string(rows) + " rows exceeds the limit of " + std::to_string(launch) +
           " rows (backend abilities' prefill_launch_rows for this model)";
  return true;
}

bool build(const flyx_backend_api* api, flyx_bmodel* bm, const interfaces::Model& model, int prefill_chunk,
           int fixed_width, bool given, bool draft_trees, Plans* out, std::string* err, bool adaptive) {
  out->oom = false;
  if (user_prefill_width_refused(api, bm, "", prefill_chunk, /*allow_layered=*/false, err)) return false;
  // Load plans start with GPU reads and pass-by-pass order. A request can lower its own prefill shape later.
  auto lower = [&](flyx_program& program, flyx_plan** plan) {
    program.cold_path = FLYX_PROGRAM_COLD_GPU_READS_RAM;
    program.order = FLYX_PROGRAM_ORDER_PASS_BY_PASS;
    return api->lower(bm, &program, plan);
  };
  auto error = [&](const char* prefix) {
    const char* message = api->last_error();
    return std::string(prefix) + (message ? message : "");
  };
  {
    auto pre = model.prefill_program();
    flyx_program pp{FLYX_PHASE_PREFILL, 0, prefill_chunk, static_cast<int32_t>(pre.size()), pre.data()};
    if (const int rc = lower(pp, &out->prefill); rc != 0) {
      out->oom = rc == FLYX_ERR_OOM;
      *err = error("lower prefill: ");
      return false;
    }
  }
  if (auto vp = model.vision_program(); !vp.empty()) {
    constexpr int32_t kMaxVisionPatches = 16384;
    flyx_program vprog{FLYX_PHASE_VISION, 0, kMaxVisionPatches, static_cast<int32_t>(vp.size()), vp.data()};
    if (const int rc = lower(vprog, &out->vision); rc != 0) {
      out->oom = rc == FLYX_ERR_OOM;
      *err = error("lower vision: ");
      return false;
    }
  }
  auto add = [&](int width, int drafter) {
    out->widths.push_back(width);
    out->drafters.push_back(drafter);
    out->drafter_trees.push_back(false);
  };
  auto lower_round = [&](int k, int drafter, bool given_drafts, std::vector<flyx_plan*>* to, bool tree = false,
                         bool* is_oom = nullptr) {
    if (is_oom) *is_oom = false;
    auto rnd = model.round_program(k, drafter, given_drafts);
    for (auto& n : rnd) {
      if (tree && n.kind == FLYX_NODE_GIVEN) n.arg1 = FLYX_GIVEN_TREE;
      if (tree && n.kind == FLYX_NODE_DRAFT) n.arg1 = FLYX_DRAFT_TREE;
    }
    flyx_program rp{FLYX_PHASE_ROUND, k, k + 1, static_cast<int32_t>(rnd.size()), rnd.data()};
    flyx_plan* plan = nullptr;
    if (const int rc = lower(rp, &plan); rc != 0) {
      if (is_oom) *is_oom = rc == FLYX_ERR_OOM;
      else out->oom = rc == FLYX_ERR_OOM;
      *err = error("lower round: ");
      return false;
    }
    to->push_back(plan);
    return true;
  };
  struct ProbeErr {
    std::string msg;
    bool oom = false;
  };
  auto probe_round = [&](int k, int drafter, bool given_drafts, std::vector<flyx_plan*>* to,
                         bool tree) -> std::optional<ProbeErr> {
    std::string e;
    bool oom = false;
    std::swap(e, *err);
    const bool ok = lower_round(k, drafter, given_drafts, to, tree, &oom);
    std::swap(e, *err);
    if (ok) return std::nullopt;
    return ProbeErr{std::move(e), oom};
  };
  auto lower_given_trees = [&]() {
    for (int k : tree_widths()) {
      if (auto why = probe_round(k, -1, true, &out->trees, true)) {
        if (why->oom) return out->oom = true, *err = why->msg, false;
        break;
      }
      out->tree_widths.push_back(k);
    }
    return true;
  };
  int pinned = -1;
  auto lower_trees = [&](int d) {
    const std::vector<int> drafts = model.draft_widths(d);
    std::vector<int> tries = drafts;
    if (fixed_width > 0) {
      tries.clear();
      for (auto w = drafts.rbegin(); w != drafts.rend(); ++w)
        if (std::find(tries.begin(), tries.end(), std::min(fixed_width, *w)) == tries.end())
          tries.push_back(std::min(fixed_width, *w));
    }
    std::vector<flyx_plan*> lowered;
    std::vector<int> widths;
    auto free_lowered = [&] {
      for (auto* p : lowered) api->plan_free(p);
      lowered.clear();
    };
    auto refuse = [&](int k, const std::string& e) {
      out->refused += (out->refused.empty() ? "" : "; ") + std::string(model.drafter_name(d)) + " " +
                      (k > 0 ? std::to_string(k) : std::string("warm-up")) + ": " + e;
    };
    for (int k : tries) {
      if (auto why = probe_round(k, d, false, &lowered, true)) {
        if (why->oom) return free_lowered(), out->oom = true, *err = why->msg, false;
        refuse(k, why->msg);
        continue;
      }
      widths.push_back(k);
      if (fixed_width > 0) break;
    }
    if (!widths.empty() && fixed_width < 0 && model.restarts(d)) {
      if (auto why = probe_round(0, d, false, &lowered, false)) {
        if (why->oom) return free_lowered(), out->oom = true, *err = why->msg, false;
        refuse(0, why->msg);
        widths.clear();
      } else {
        widths.push_back(0);
      }
    }
    if (widths.empty()) {
      free_lowered();
      out->refused_drafter = d;
      return true;
    }
    for (size_t j = 0; j < widths.size(); ++j) {
      add(widths[j], d);
      out->drafter_trees.back() = widths[j] > 0;
      out->rounds.push_back(lowered[j]);
    }
    if (fixed_width > 0) pinned = d;
    return true;
  };
  auto add_round = [&](int k, int d) {
    add(k, d);
    return lower_round(k, d, false, &out->rounds);
  };
  if (fixed_width < 0 && !add_round(0, -1)) return false;
  if (fixed_width != 0)
    for (int d = 0; d < model.drafters() && pinned < 0; ++d) {
      const std::vector<int> drafts = model.draft_widths(d);
      if (drafts.empty()) continue;
      if (model.drafts_trees(d)) {
        if (!lower_trees(d)) return false;
        if (pinned >= 0) {
          const int width = out->widths.back();
          out->widths.assign(1, width);
          out->drafters.assign(1, d);
          out->drafter_trees.assign(1, true);
          flyx_plan* keep = out->rounds.back();
          out->rounds.pop_back();
          for (auto* p : out->rounds) api->plan_free(p);
          out->rounds.assign(1, keep);
        }
        continue;
      }
      if (fixed_width > 0) {
        if (!add_round(std::min(fixed_width, drafts.back()), d)) return false;
      } else {
        for (int k : drafts)
          if (!add_round(k, d)) return false;
      }
    }
  if (out->widths.empty() && !add_round(0, -1)) return false;
  if (draft_trees && fixed_width < 0)
    for (int d = 0; d < model.drafters(); ++d)
      for (int k : draft_tree_widths()) {
        if (model.drafts_trees(d)) break;
        if (model.widest_trees(d) && k != FLYX_MAX_ROWS - 1) continue;
        if (auto why = probe_round(k, d, false, &out->rounds, true)) {
          if (why->oom) return out->oom = true, *err = why->msg, false;
          break;
        }
        add(k, d);
        out->drafter_trees.back() = true;
      }
  if (pinned >= 0) {
    return lower_given_trees();
  }
  if (given) {
    for (int k : given_widths()) {
      if (!lower_round(k, -1, true, &out->given)) return false;
      out->given_widths.push_back(k);
    }
    for (int k : wide_given_widths()) {
      if (auto why = probe_round(k, -1, true, &out->given, false)) {
        if (why->oom) return out->oom = true, *err = why->msg, false;
        break;
      }
      out->given_widths.push_back(k);
    }
  }
  if (!lower_given_trees()) return false;
  if (adaptive && fixed_width < 0 && model.drafters() > 0) {
    out->adaptive.assign(size_t(model.drafters()), nullptr);
    out->adaptive_checkpoints.resize(size_t(model.drafters()));
    for (int d = 0; d < model.drafters(); ++d) {
      const std::vector<int> cps = model.adaptive_checkpoints(d);
      const flyx_stop_mode mode = model.stop_mode(d);
      if (cps.size() < 2 || cps.size() > FLYX_MAX_STOP_BUCKETS || mode == FLYX_STOP_NONE) continue;
      auto rnd = model.round_program(cps.back(), d, false);
      flyx_program rp{FLYX_PHASE_ROUND, cps.back(), cps.back() + 1, static_cast<int32_t>(rnd.size()), rnd.data(),
                      static_cast<int32_t>(cps.size()), cps.data(), mode};
      flyx_plan* plan = nullptr;
      const int rc = lower(rp, &plan);
      if (rc == FLYX_ERR_OOM) return out->oom = true, *err = error("lower adaptive: "), false;
      if (rc == 0 && plan) {
        out->adaptive[size_t(d)] = plan;
        out->adaptive_checkpoints[size_t(d)] = cps;
      }
    }
  }
  return true;
}

}  // namespace flyx::plan
