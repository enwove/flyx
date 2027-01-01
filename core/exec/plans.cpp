// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/plans.h"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace flyx::plan {

void free_plans(const flyx_backend_api* api, Plans* plans) {
  if (!plans) return;
  for (auto* p : plans->rounds) api->plan_free(p);
  for (auto* p : plans->given) api->plan_free(p);
  for (auto* p : plans->trees) api->plan_free(p);
  for (auto* p : plans->adaptive)
    if (p) api->plan_free(p);
  if (plans->prefill) api->plan_free(plans->prefill);
  if (plans->bound) api->plan_free(plans->bound);
  if (plans->vision) api->plan_free(plans->vision);
  plans->clear_handles();
}

namespace {

// `nodes` as a program of a phase; it points into them.
flyx_program program_of(int32_t phase, int drafts, int rows, const std::vector<flyx_node>& nodes) {
  return {phase, drafts, rows, static_cast<int32_t>(nodes.size()), nodes.data()};
}

}  // namespace

int lower_prefill(const flyx_backend_api* api, flyx_bmodel* bm, const interfaces::Model& model, int rows,
                  flyx_plan** out, bool temporary) {
  const auto nodes = model.prefill_program();
  flyx_program program = program_of(FLYX_PHASE_PREFILL, 0, rows, nodes);
  program.temporary = temporary ? 1 : 0;
  program.cold_path = FLYX_PROGRAM_COLD_AUTO;
  program.order = FLYX_PROGRAM_ORDER_AUTO;
  return api->lower(bm, &program, out);
}

int lower_bound_prefill(const flyx_backend_api* api, flyx_bmodel* bm, const interfaces::Model& model, int rows,
                        flyx_plan** out) {
  const auto nodes = model.prefill_program();
  flyx_program program = program_of(FLYX_PHASE_PREFILL, 0, rows, nodes);
  program.cold_path = FLYX_PROGRAM_COLD_AUTO;
  program.order = FLYX_PROGRAM_ORDER_PASS_BY_PASS;
  program.bound = 1;
  return api->lower(bm, &program, out);
}

bool user_prefill_width_refused(const flyx_backend_api* api, flyx_bmodel* bm, int rows, std::string* err) {
  if (rows <= 0 || !api || !bm) return false;
  flyx_backend_abilities raw{};
  if (flyx_backend_query_abilities(api, bm, &raw) != 0) return false;
  const int launch = raw.prefill_launch_rows;
  if (launch <= 0 || launch >= INT32_MAX - FLYX_MAX_ROWS || rows <= launch) return false;
  if (err)
    *err = "--prefill-chunk " + std::to_string(rows) + " rows exceeds the limit of " + std::to_string(launch) +
           " rows (backend abilities' prefill_launch_rows for this model)";
  return true;
}

namespace {

// Lowers a load's plans into *out, one kind a call.  Each call is false, with *err and out->oom, where the load cannot
// go on without what it asked for.
class PlanBuilder {
 public:
  PlanBuilder(const flyx_backend_api* api, flyx_bmodel* bm, const interfaces::Model& model, Plans* out,
              std::string* err)
      : api_(api), bm_(bm), model_(model), out_(out), err_(err) {}

  bool prompt_passes(int rows) {
    const auto nodes = model_.prefill_program();
    return need(lower(program_of(FLYX_PHASE_PREFILL, 0, rows, nodes), "lower prefill: ", &out_->prefill));
  }

  // For the most patches the model's image processor gives one image (VisionAdapter::max_patches: Qwen3.5 / Qwen4's
  // 4096 x 4096 pixels are 65,536), else for as many as a program's rows count.  Lowering allocates nothing for
  // them: each encode takes the buffers its image's patches need, no more than the device holds then (vision_room).
  bool images() {
    const auto nodes = model_.vision_program();
    if (nodes.empty()) return true;
    const interfaces::VisionAdapter* adapter = model_.vision();
    const int patches = adapter && adapter->max_patches() > 0 ? adapter->max_patches() : INT32_MAX;
    return need(lower(program_of(FLYX_PHASE_VISION, 0, patches, nodes), "lower vision: ", &out_->vision));
  }

  // Plain decoding's round and each drafter's at each of its widths.
  bool every_round() {
    if (!own_round(0, -1)) return false;
    for (int d = 0; d < model_.drafters(); ++d)
      for (const int k : model_.draft_widths(d))
        if (!own_round(k, d)) return false;
    return true;
  }

  // Each drafter's round at the one width asked for, or plain decoding's alone where that is 0 or nothing drafts.
  bool one_round_each(int drafts, bool draft_trees) {
    for (int d = 0; drafts > 0 && d < model_.drafters(); ++d)
      if (!one_round(d, drafts, draft_trees)) return false;
    return !out_->widths.empty() || own_round(0, -1);
  }

  // Each drafter's tree rounds beside its chains.
  bool trees_of_drafters() {
    for (int d = 0; d < model_.drafters(); ++d) {
      const Kind tree{d, false, true};
      const auto took = [&](int k) { add(k, tree); };
      if (!(model_.widest_trees(d) ? while_taken({kWidestTree}, tree, &out_->rounds, took)
                                   : while_taken(tree_widths(), tree, &out_->rounds, took)))
        return false;
    }
    return true;
  }

  // The rounds that verify drafts the host gives.
  bool given_chains() {
    for (const int k : given_widths()) {
      if (!need(round(k, kGiven, &out_->given))) return false;
      out_->given_widths.push_back(k);
    }
    return while_taken(wide_given_widths(), kGiven, &out_->given, [&](int k) { out_->given_widths.push_back(k); });
  }
  bool given_trees() {
    return while_taken(tree_widths(), {-1, true, true}, &out_->trees, [&](int k) { out_->tree_widths.push_back(k); });
  }

  // Each drafter's round that stops on the device, where the model has one and the backend takes it.
  bool stopping_rounds() {
    const int drafters = model_.drafters();
    if (drafters <= 0) return true;
    out_->adaptive.assign(size_t(drafters), nullptr);
    out_->adaptive_checkpoints.resize(size_t(drafters));
    for (int d = 0; d < drafters; ++d) {
      const std::vector<int> stops = model_.adaptive_checkpoints(d);
      const flyx_stop_mode mode = model_.stop_mode(d);
      if (stops.size() < 2 || stops.size() > FLYX_MAX_STOP_BUCKETS || mode == FLYX_STOP_NONE) continue;
      const auto nodes = model_.round_program(stops.back(), d, false);
      flyx_program program = program_of(FLYX_PHASE_ROUND, stops.back(), stops.back() + 1, nodes);
      program.n_checkpoints = static_cast<int32_t>(stops.size());
      program.checkpoints = stops.data();
      program.stop_mode = mode;
      flyx_plan* plan = nullptr;
      const Lowered lowered = lower(program, "lower adaptive: ", &plan);
      if (lowered == Lowered::kNoRoom) return need(lowered);
      if (lowered == Lowered::kRefused || !plan) continue;
      out_->adaptive[size_t(d)] = plan;
      out_->adaptive_checkpoints[size_t(d)] = stops;
    }
    return true;
  }

 private:
  enum class Lowered { kYes, kRefused, kNoRoom };
  // A round's drafts: whose they are (-1: nobody's), whether the host gives them, and whether they are a tree.
  struct Kind {
    int drafter;
    bool given, tree;
  };
  static constexpr Kind kGiven{-1, true, false};
  static constexpr int kWidestTree = FLYX_MAX_ROWS - 1;

  // Load plans start with GPU reads and pass-by-pass order.  A request can lower its own prefill shape later.
  Lowered lower(flyx_program program, const char* what, flyx_plan** plan) {
    program.cold_path = FLYX_PROGRAM_COLD_GPU_READS_RAM;
    program.order = FLYX_PROGRAM_ORDER_PASS_BY_PASS;
    const int rc = api_->lower(bm_, &program, plan);
    if (rc == 0) return Lowered::kYes;
    const char* const message = api_->last_error();
    why_ = std::string(what) + (message ? message : "");
    return rc == FLYX_ERR_OOM ? Lowered::kNoRoom : Lowered::kRefused;
  }

  // Whether the load goes on after a plan it cannot do without.
  bool need(Lowered lowered) {
    if (lowered == Lowered::kYes) return true;
    out_->oom = lowered == Lowered::kNoRoom;
    *err_ = why_;
    return false;
  }

  Lowered round(int drafts, const Kind& kind, std::vector<flyx_plan*>* to) {
    auto nodes = model_.round_program(drafts, kind.drafter, kind.given);
    for (flyx_node& n : nodes) {
      if (kind.tree && n.kind == FLYX_NODE_GIVEN) n.arg1 = FLYX_GIVEN_TREE;
      if (kind.tree && n.kind == FLYX_NODE_DRAFT) n.arg1 = FLYX_DRAFT_TREE;
    }
    flyx_plan* plan = nullptr;
    const Lowered lowered = lower(program_of(FLYX_PHASE_ROUND, drafts, drafts + 1, nodes), "lower round: ", &plan);
    if (lowered == Lowered::kYes) to->push_back(plan);
    return lowered;
  }

  // Rounds of each width, up to the first the backend refuses (one it does not run, no error); took(width) after each.
  template <class Took>
  bool while_taken(const std::vector<int>& widths, const Kind& kind, std::vector<flyx_plan*>* to, Took took) {
    for (const int k : widths) {
      const Lowered lowered = round(k, kind, to);
      if (lowered == Lowered::kNoRoom) return need(lowered);
      if (lowered == Lowered::kRefused) break;
      took(k);
    }
    return true;
  }

  void add(int drafts, const Kind& kind) {
    out_->widths.push_back(drafts);
    out_->drafters.push_back(kind.drafter);
    out_->drafter_trees.push_back(kind.tree);
  }
  bool own_round(int drafts, int drafter) {
    const Kind chain{drafter, false, false};
    if (!need(round(drafts, chain, &out_->rounds))) return false;
    add(drafts, chain);
    return true;
  }

  // Drafter d's tree of `drafts` drafts in place of its chain, where trees are asked for and the backend drafts one
  // (EAGLE-4's trees are FLYX_MAX_ROWS - 1 wide); else its chain.
  bool one_round(int d, int drafts, bool draft_trees) {
    const std::vector<int> widths = model_.draft_widths(d);
    if (widths.empty()) return true;
    const int k = std::min(drafts, kWidestTree);
    if (draft_trees && k >= 2 && (k == kWidestTree || !model_.widest_trees(d))) {
      const Kind tree{d, false, true};
      bool taken = false;
      if (!while_taken({k}, tree, &out_->rounds, [&](int) { add(k, tree), taken = true; })) return false;
      if (taken) return true;
    }
    return own_round(std::min(drafts, widths.back()), d);
  }

  const flyx_backend_api* api_;
  flyx_bmodel* bm_;
  const interfaces::Model& model_;
  Plans* out_;
  std::string* err_;
  std::string why_;  // the last program the backend did not lower, and its words
};

}  // namespace

bool build(const flyx_backend_api* api, flyx_bmodel* bm, const interfaces::Model& model, int prefill_chunk,
           int fixed_width, bool given, bool draft_trees, Plans* out, std::string* err, bool adaptive) {
  out->oom = false;
  if (user_prefill_width_refused(api, bm, prefill_chunk, err)) return false;
  const bool every_width = fixed_width < 0;
  PlanBuilder plans(api, bm, model, out, err);
  return plans.prompt_passes(prefill_chunk) && plans.images() &&
         (every_width ? plans.every_round() : plans.one_round_each(fixed_width, draft_trees)) &&
         (!draft_trees || !every_width || plans.trees_of_drafters()) && (!given || plans.given_chains()) &&
         plans.given_trees() && (!adaptive || !every_width || plans.stopping_rounds());
}

}  // namespace flyx::plan
