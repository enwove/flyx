// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/plans.h"

#include <algorithm>
#include <optional>

namespace flyx::plan {

int Plans::widest() const { return widths.empty() ? 0 : *std::max_element(widths.begin(), widths.end()); }

void Plans::free(const flyx_backend_api* api) {
  for (auto* p : rounds) api->plan_free(p);
  for (auto* p : given) api->plan_free(p);
  for (auto* p : trees) api->plan_free(p);
  for (auto* p : adaptive)
    if (p) api->plan_free(p);
  if (prefill) api->plan_free(prefill);
  if (vision) api->plan_free(vision);
  rounds.clear();
  widths.clear();
  drafters.clear();
  drafter_trees.clear();
  given.clear();
  given_widths.clear();
  trees.clear();
  tree_widths.clear();
  adaptive.clear();
  adaptive_checkpoints.clear();
  refused.clear();
  refused_drafter = -1;
  oom = false;
  prefill = nullptr;
  vision = nullptr;
}

int lower_prefill(const flyx_backend_api* api, flyx_bmodel* bm, const interfaces::Model& model, int rows,
                  flyx_plan** out, bool temporary) {
  auto pre = model.prefill_program();
  flyx_program pp{FLYX_PHASE_PREFILL, 0, rows, static_cast<int32_t>(pre.size()), pre.data()};
  pp.temporary = temporary ? 1 : 0;
  return api->lower(bm, &pp, out);
}

bool build(const flyx_backend_api* api, flyx_bmodel* bm, const interfaces::Model& model, int prefill_chunk,
           int fixed_width, bool given, bool draft_trees, Plans* out, std::string* err, bool adaptive) {
  out->oom = false;
  if (const int rc = lower_prefill(api, bm, model, prefill_chunk, &out->prefill); rc != 0) {
    out->oom = rc == FLYX_ERR_OOM;
    *err = std::string("lower prefill: ") + api->last_error();
    return false;
  }
  if (auto vp = model.vision_program(); !vp.empty()) {
    constexpr int32_t kMaxVisionPatches = 16384;
    flyx_program vprog{FLYX_PHASE_VISION, 0, kMaxVisionPatches, static_cast<int32_t>(vp.size()), vp.data()};
    if (const int rc = api->lower(bm, &vprog, &out->vision); rc != 0) {
      out->oom = rc == FLYX_ERR_OOM;
      *err = std::string("lower vision: ") + api->last_error();
      return false;
    }
  }
  // Rounds to choose from: plain decoding and each drafter's draft counts (a fixed width: that many, every drafter).
  auto add = [&](int width, int drafter) {
    out->widths.push_back(width);
    out->drafters.push_back(drafter);
    out->drafter_trees.push_back(false);
  };
  auto lower_round = [&](int k, int drafter, bool given_drafts, std::vector<flyx_plan*>* to, bool tree = false,
                         bool* is_oom = nullptr) {
    if (is_oom) *is_oom = false;
    auto rnd = model.round_program(k, drafter, given_drafts);
    for (auto& n : rnd) {  // the tree is the round's (DV's say so themselves): the node of its drafts says so
      if (tree && n.kind == FLYX_NODE_GIVEN) n.arg1 = FLYX_GIVEN_TREE;
      if (tree && n.kind == FLYX_NODE_DRAFT) n.arg1 = FLYX_DRAFT_TREE;
    }
    flyx_program rp{FLYX_PHASE_ROUND, k, k + 1, static_cast<int32_t>(rnd.size()), rnd.data()};
    flyx_plan* plan = nullptr;
    if (const int rc = api->lower(bm, &rp, &plan); rc != 0) {
      if (is_oom) *is_oom = rc == FLYX_ERR_OOM;
      else out->oom = rc == FLYX_ERR_OOM;
      *err = std::string("lower round: ") + api->last_error();
      return false;
    }
    to->push_back(plan);
    return true;
  };
  // A round the engine can do without: lowered where the backend takes it, else the backend's refusal.  *err is
  // left as it was.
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
  // A drafter that drafts nothing but trees (DV): its widths where the backend lowers them, each refused said
  // (cpu_ref has no tree rounds); none lowered, the rounds are the ones without it.  Pinned (a width asked for), its
  // widest at most that many drafts the backend lowers, alone: no plain decoding or lookup round beside it.
  // Unpinned, one whose state follows its own rounds only (Model::restarts: DV's canvas) also has its warm-up,
  // round_program(0, d): plain decoding that brings the state along (the controller runs it before the drafter's
  // first round after any other).
  int pinned = -1;  // pinned to such a drafter: its rounds alone
  auto lower_trees = [&](int d) {
    const std::vector<int> drafts = model.draft_widths(d);
    std::vector<int> tries = drafts;
    if (fixed_width > 0) {  // widest first, capped at the width asked for, until one lowers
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
        // Memory the load can give back (engine.cpp: trim) is not a reason to draft without it: the load lowers
        // the plans again once it has (the ones lowered here freed first).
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
        refuse(0, why->msg);  // without its warm-up the drafter is not run: its rounds after others' would draft nothing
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
  auto add_round = [&](int k, int d) {  // a round of a drafter of chains (or plain decoding), lowered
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
        if (pinned >= 0) {  // its rounds alone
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
  if (out->widths.empty() && !add_round(0, -1)) return false;  // pinned, with no drafter to draft: plain decoding
  if (draft_trees && fixed_width < 0)
    for (int d = 0; d < model.drafters(); ++d)
      for (int k : draft_tree_widths()) {
        if (model.drafts_trees(d)) break;  // its rounds are trees already
        if (model.widest_trees(d) && k != FLYX_MAX_ROWS - 1) continue;
        if (auto why = probe_round(k, d, false, &out->rounds, true)) {
          if (why->oom) return out->oom = true, *err = why->msg, false;
          break;
        }
        add(k, d);
        out->drafter_trees.back() = true;
      }
  if (pinned >= 0) {  // a drafter's rounds alone, pinned: no lookup rounds beside them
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
      if (cps.size() < 2 || cps.size() > FLYX_MAX_STOP_BUCKETS) continue;
      auto rnd = model.round_program(cps.back(), d, false);
      flyx_program rp{FLYX_PHASE_ROUND, cps.back(), cps.back() + 1, static_cast<int32_t>(rnd.size()), rnd.data(),
                      static_cast<int32_t>(cps.size()), cps.data(), model.draft_steps_cheap(d) ? 1 : 0};
      flyx_plan* plan = nullptr;
      const int rc = api->lower(bm, &rp, &plan);
      if (rc == FLYX_ERR_OOM) return out->oom = true, *err = std::string("lower adaptive: ") + api->last_error(), false;
      if (rc == 0 && plan) {
        out->adaptive[size_t(d)] = plan;
        out->adaptive_checkpoints[size_t(d)] = cps;
      }
    }
  }
  return true;
}

void round_programs(const interfaces::Model& model, int fixed_width, bool given, bool draft_trees, bool adaptive,
                    RoundProgramSet* out) {
  out->nodes.clear();
  out->checkpoints.clear();
  out->programs.clear();
  // width, max_rows and whether the program is an adaptive one (checkpoints), filled beside the arrays.
  struct Dims {
    int32_t width, max_rows, earlier;
  };
  std::vector<Dims> dims;
  auto add = [&](std::vector<flyx_node> rnd, int width, int max_rows, bool tree, const std::vector<int>& cps = {},
                 bool earlier = false) {
    for (auto& n : rnd) {  // as build()'s lower_round makes a tree round's nodes
      if (tree && n.kind == FLYX_NODE_GIVEN) n.arg1 = FLYX_GIVEN_TREE;
      if (tree && n.kind == FLYX_NODE_DRAFT) n.arg1 = FLYX_DRAFT_TREE;
    }
    out->nodes.push_back(std::move(rnd));
    out->checkpoints.emplace_back(cps.begin(), cps.end());
    dims.push_back(Dims{width, max_rows, earlier ? 1 : 0});
  };
  bool any_drafter = false;
  if (fixed_width < 0) add(model.round_program(0, -1, false), 0, 1, false);
  if (fixed_width != 0)
    for (int d = 0; d < model.drafters(); ++d) {
      const std::vector<int> drafts = model.draft_widths(d);
      if (drafts.empty()) continue;
      any_drafter = true;
      if (model.drafts_trees(d)) {  // a drafter that drafts nothing but trees: its widths, and its warm-up
        std::vector<int> tries = drafts;
        if (fixed_width > 0) {
          tries.clear();
          for (auto w = drafts.rbegin(); w != drafts.rend(); ++w)
            if (std::find(tries.begin(), tries.end(), std::min(fixed_width, *w)) == tries.end())
              tries.push_back(std::min(fixed_width, *w));
        }
        for (int k : tries) add(model.round_program(k, d, false), k, k + 1, true);
        if (fixed_width < 0 && model.restarts(d)) add(model.round_program(0, d, false), 0, 1, false);
      } else if (fixed_width > 0) {
        const int k = std::min(fixed_width, drafts.back());
        add(model.round_program(k, d, false), k, k + 1, false);
      } else {
        for (int k : drafts) add(model.round_program(k, d, false), k, k + 1, false);
      }
    }
  // Plain decoding also where no drafter lowers a round (build() adds it once the rounds are empty).
  if (fixed_width >= 0 && !any_drafter) add(model.round_program(0, -1, false), 0, 1, false);
  // Draft trees beside the chains (a drafter that drafts trees has them already).
  if (draft_trees && fixed_width < 0)
    for (int d = 0; d < model.drafters(); ++d)
      for (int k : draft_tree_widths()) {
        if (model.drafts_trees(d)) break;
        if (model.widest_trees(d) && k != FLYX_MAX_ROWS - 1) continue;
        add(model.round_program(k, d, false), k, k + 1, true);
      }
  // A tree-only drafter asked for a width leaves the given trees alone (build()'s lower_given_trees); any other load
  // has the given rounds too.
  bool pinned = false;
  if (fixed_width > 0)
    for (int d = 0; d < model.drafters(); ++d) pinned = pinned || model.drafts_trees(d);
  if (given && !pinned) {
    for (int k : given_widths()) add(model.round_program(k, -1, true), k, k + 1, false);
    for (int k : wide_given_widths()) add(model.round_program(k, -1, true), k, k + 1, false);
  }
  for (int k : tree_widths()) add(model.round_program(k, -1, true), k, k + 1, true);
  if (adaptive && fixed_width < 0)
    for (int d = 0; d < model.drafters(); ++d) {
      const std::vector<int> cps = model.adaptive_checkpoints(d);
      if (cps.size() < 2 || cps.size() > FLYX_MAX_STOP_BUCKETS) continue;
      add(model.round_program(cps.back(), d, false), cps.back(), cps.back() + 1, false, cps,
          model.draft_steps_cheap(d));
    }
  // The programs' pointers into the arrays set once every array is complete.
  out->programs.resize(dims.size());
  uint64_t signature = 1469598103934665603ull;  // FNV-1a
  auto mix = [&](int32_t v) { signature = (signature ^ uint32_t(v)) * 1099511628211ull; };
  for (size_t i = 0; i < dims.size(); ++i) {
    flyx_program p{};
    p.phase = FLYX_PHASE_ROUND;
    p.width = dims[i].width;
    p.max_rows = dims[i].max_rows;
    p.n_nodes = static_cast<int32_t>(out->nodes[i].size());
    p.nodes = out->nodes[i].data();
    if (!out->checkpoints[i].empty()) {
      p.n_checkpoints = static_cast<int32_t>(out->checkpoints[i].size());
      p.checkpoints = out->checkpoints[i].data();
      p.earlier_checkpoints = dims[i].earlier;
    }
    out->programs[i] = p;
    mix(p.phase);
    mix(p.width);
    mix(p.max_rows);
    mix(p.n_checkpoints);
    for (const int32_t c : out->checkpoints[i]) mix(c);
    for (const flyx_node& n : out->nodes[i]) {
      mix(n.kind);
      mix(n.block);
      mix(n.arg0);
      mix(n.arg1);
    }
  }
  out->signature = signature;
}

int expected_round_rows(const interfaces::Model& model, bool speculative, int fixed_width, bool adaptive) {
  if (!speculative || fixed_width == 0 || model.drafters() <= 0) return 1;
  int rows = 1;
  for (int d = 0; d < model.drafters(); ++d) {
    const std::vector<int> widths = model.draft_widths(d);
    if (widths.empty()) continue;
    if (fixed_width > 0) {
      const int draft = std::max(0, std::min(fixed_width, widths.back()));
      // build() pins exclusively to the first tree-only drafter when fixed_width > 0, discarding other drafters.
      if (model.drafts_trees(d)) return draft + 1;
      rows = std::max(rows, draft + 1);
    } else if (adaptive) {
      const std::vector<int> cps = model.adaptive_checkpoints(d);
      const int draft = std::max(0, (cps.size() >= 2 && cps.size() <= FLYX_MAX_STOP_BUCKETS)
                                        ? cps[(cps.size() - 1) / 2]
                                        : widths[(widths.size() - 1) / 2]);
      rows = std::max(rows, draft + 1);
    } else {
      rows = std::max(rows, std::max(0, widths[(widths.size() - 1) / 2]) + 1);
    }
  }
  return rows;
}

}  // namespace flyx::plan
