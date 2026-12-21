// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Exercise the load's plan builder with a chain drafter.  Check refusal, optional plans, OOM propagation, a pinned
// width's tree (--width N --draft-trees) and the vision plan's rows (the model's own most patches) with a backend that
// only lowers programs.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "core/exec/plans.h"
#include "core/plan/plans.h"
#include "models/vision/preprocess.h"
#include "tests/common/check.h"

struct flyx_bmodel {};
struct flyx_plan {
  int width, drafter_block, tree;  // what the fake backend lowered
  int phase = FLYX_PHASE_ROUND, max_rows = 0;
};

using namespace flyx;

namespace {

constexpr int kDrafterBlock = 7;
bool g_takes_drafter = true;  // the backend lowers the drafter's DRAFT nodes
std::vector<int> g_refuses;   // ... but not of these widths
bool g_refuses_trees = false;  // ... nor as a tree
std::string g_why = "no rounds of this drafter here";
int g_fail_rc = -1;
std::string g_error;
enum class OptionalPlan { none, given_tree, draft_tree, wide_given, adaptive };
OptionalPlan g_oom_plan = OptionalPlan::none;

int lower(flyx_bmodel*, const flyx_program* p, flyx_plan** out) {
  if (p->cold_path != FLYX_PROGRAM_COLD_GPU_READS_RAM || p->order != FLYX_PROGRAM_ORDER_PASS_BY_PASS)
    check(false, "every load program has the explicit cold path and pass order");
  int block = -1, tree = 0;
  if (g_oom_plan == OptionalPlan::adaptive && p->n_checkpoints) return g_error = "optional plan OOM", FLYX_ERR_OOM;
  for (int i = 0; i < p->n_nodes; ++i) {
    const auto& node = p->nodes[i];
    if ((g_oom_plan == OptionalPlan::given_tree && node.kind == FLYX_NODE_GIVEN && node.arg1 == FLYX_GIVEN_TREE) ||
        (g_oom_plan == OptionalPlan::draft_tree && node.kind == FLYX_NODE_DRAFT && node.arg1 == FLYX_DRAFT_TREE) ||
        (g_oom_plan == OptionalPlan::wide_given && node.kind == FLYX_NODE_GIVEN && p->width >= FLYX_MAX_ROWS))
      return g_error = "optional plan OOM", FLYX_ERR_OOM;
    if (p->nodes[i].kind == FLYX_NODE_DRAFT) {
      block = p->nodes[i].block;
      tree = p->nodes[i].arg1;
      if (!g_takes_drafter || std::count(g_refuses.begin(), g_refuses.end(), p->width) ||
          (g_refuses_trees && tree == FLYX_DRAFT_TREE))
        return g_error = g_why, g_fail_rc;
    }
  }
  *out = new flyx_plan{p->width, block, tree, p->phase, p->max_rows};
  return 0;
}
void plan_free(flyx_plan* p) { delete p; }
const char* last_error() { return g_error.c_str(); }

// The lookup rounds a backend that lowers every round has: given_widths() and, wide, wide_given_widths().
std::vector<int> all_given() {
  std::vector<int> w = plan::given_widths();
  w.insert(w.end(), plan::wide_given_widths().begin(), plan::wide_given_widths().end());
  return w;
}

flyx_backend_api fake_backend() {
  flyx_backend_api api{};
  api.lower = lower;
  api.plan_free = plan_free;
  api.last_error = last_error;
  return api;
}

// A model with one drafter of widths {3, 7, 15}, and an image processor where `vision` is one.
class FakeModel final : public interfaces::Model {
 public:
  explicit FakeModel(const interfaces::VisionAdapter* vision = nullptr) : vision_(vision) {}
  const flyx_model_desc& desc() const override { return desc_; }
  const interfaces::VisionAdapter* vision() const override { return vision_; }
  int drafters() const override { return 1; }
  const char* drafter_name(int) const override { return "mtp"; }
  const char* drafter() const override { return drafter_name(0); }
  std::vector<int> draft_widths(int) const override { return {3, 7, 15}; }
  std::vector<int> adaptive_checkpoints(int) const override { return {3, 7}; }
  flyx_stop_mode stop_mode(int) const override { return FLYX_STOP_STEP; }
  int trained_ctx() const override { return 0; }
  int block_drafts(int) const override { return 15; }  // one pass: its widest chain
  kv_storage::KvFormat default_kv_format() const override { return kv_storage::KvFormat::binary16; }
  std::vector<flyx_node> vision_program() const override { return {{FLYX_NODE_RUN, 0, 0, 0}}; }
  std::vector<flyx_node> prefill_program() const override { return {{FLYX_NODE_RUN, 0, 0, 0}}; }
  std::vector<flyx_node> round_program(int width, int d, bool given) const override {
    std::vector<flyx_node> p;
    if (given && width > 0) p.push_back({FLYX_NODE_GIVEN, -1, width, 0});
    if (!given && width > 0 && d >= 0) p.push_back({FLYX_NODE_DRAFT, kDrafterBlock, width, 0});
    p.push_back({FLYX_NODE_RUN, 0, 0, 0});
    p.push_back({FLYX_NODE_ACCEPT, -1, width, 0});
    return p;
  }

 private:
  flyx_model_desc desc_{};
  const interfaces::VisionAdapter* vision_ = nullptr;
};

struct Built {
  plan::Plans plans;
  bool ok = false;
  std::string err;
};

Built build(const interfaces::Model& m, int fixed_width, bool given, bool draft_trees, bool takes,
            std::vector<int> refuses = {}, const std::string& why = "no rounds of this drafter here",
            int fail_rc = -1) {
  g_takes_drafter = takes;
  g_refuses = std::move(refuses);
  g_why = why;
  g_fail_rc = fail_rc;
  const flyx_backend_api api = fake_backend();
  Built b;
  b.ok = plan::build(&api, nullptr, m, 64, fixed_width, given, draft_trees, &b.plans, &b.err);
  return b;
}

std::string str(const std::vector<int>& v) {
  std::string s;
  for (int x : v) s += (s.empty() ? "" : ",") + std::to_string(x);
  return "{" + s + "}";
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  const flyx_backend_api api = fake_backend();
  const FakeModel chain;
  {
    flyx_backend_api limited = api;
    limited.abi_version = FLYX_BACKEND_ABI_VERSION;
    limited.struct_size = sizeof(limited);
    limited.backend_abilities = [](flyx_bmodel*, flyx_backend_abilities* out) {
      out->prefill_launch_rows = 32;
      out->orders = 1u << FLYX_PROGRAM_ORDER_LAYER_BY_LAYER;
      out->max_layer_by_layer_rows = 128;
      return 0;
    };
    flyx_bmodel bm{};
    Built b;
    check(!plan::user_prefill_width_refused(&limited, &bm, 128, /*allow_layered=*/true, &b.err) &&
              plan::user_prefill_width_refused(&limited, &bm, 129, /*allow_layered=*/true, &b.err),
          "automatic order can use the reported layer-major limit");
    b.err.clear();
    b.ok = plan::build(&limited, &bm, chain, 64, -1, true, false, &b.plans, &b.err);
    check(!b.ok && !b.plans.prefill && b.err.find("prefill_launch_rows") != std::string::npos,
          "a wider layer-major limit cannot admit a pass-by-pass load plan");
    plan::free_plans(&limited, &b.plans);
  }
  for (auto plan : {OptionalPlan::given_tree, OptionalPlan::draft_tree, OptionalPlan::wide_given, OptionalPlan::adaptive}) {
    g_oom_plan = plan;
    Built b = build(chain, -1, true, true, true);
    check(!b.ok && b.plans.oom && b.err.find("optional plan OOM") != std::string::npos,
          "OOM while lowering an optional plan reaches the loader");
    plan::free_plans(&api, &b.plans);
  }
  g_oom_plan = OptionalPlan::none;
  {  // Out of GPU memory is no refusal: the load gives back what the backend keeps for speed, then builds again.
    Built b = build(chain, -1, true, false, false, {}, "out of GPU memory: 300 MiB asked", FLYX_ERR_OOM);
    check(!b.ok && b.plans.oom && b.err.find("out of GPU memory") != std::string::npos,
          "a drafter refused for want of GPU memory: the build fails (" + b.err + ")");
    plan::free_plans(&api, &b.plans);
  }
  {
    // The encoder lowered for the most patches the model's image processor gives one image, no cap of core's own (the
    // 16,384 it was lowered for before): Qwen3.5 / Qwen4's 65,536 (4096 x 4096 pixels), Muse Glimmer's and Inkling-2's
    // 16,384; a model with no limit of its own for as many as a program's rows count.  Lowering allocates nothing for
    // them: each encode is bounded by what the device holds then (vision_room).
    const models::vision::Qwen35VisionAdapter qwen({});
    const models::vision::MuseGlimmerVisionAdapter muse({});
    const models::vision::Inkling2VisionAdapter inkling({14, 2, 64, 7, {.5f, .5f, .5f}, {.5f, .5f, .5f}});
    const std::pair<const interfaces::VisionAdapter*, int> cases[] = {
        {&qwen, 65536}, {&muse, 16384}, {&inkling, 16384}, {nullptr, INT32_MAX}};
    for (const auto& [adapter, rows] : cases) {
      const FakeModel model(adapter);
      Built b = build(model, -1, true, false, true);
      check(b.ok && b.plans.vision && b.plans.vision->phase == FLYX_PHASE_VISION && b.plans.vision->max_rows == rows,
            std::string("the vision plan of ") + (adapter ? adapter->name() : "a model with no image processor") +
                ": " + std::to_string(rows) + " patches (" +
                (b.plans.vision ? std::to_string(b.plans.vision->max_rows) : std::string("none")) + ")");
      plan::free_plans(&api, &b.plans);
    }
  }
  {
    Built b = build(chain, -1, true, false, true);
    check(b.ok && b.plans.prefill && b.plans.vision && b.plans.adaptive.size() == 1 && b.plans.adaptive[0],
          "the load lowers prefill, vision and adaptive rounds");
    check(b.ok && b.plans.widths == std::vector<int>{0, 3, 7, 15} && b.plans.given_widths == all_given(),
          "a drafter of the usual kind: plain decoding, its widths and lookup " + str(b.plans.widths));
    plan::free_plans(&api, &b.plans);
    b = build(chain, -1, true, false, false);
    check(!b.ok, "  one the backend refuses: the load fails (" + b.err + ")");
    plan::free_plans(&api, &b.plans);
  }
  {
    // The rows of the widest round a lowered plan runs (what a decode plan's pageable expert stage is priced for):
    // width + 1 of every lowered round, given, tree and adaptive alike; a width whose handle is null was not lowered.
    flyx_plan a{0, -1, 0}, b{3, kDrafterBlock, 0}, c{7, -1, 0}, d{11, kDrafterBlock, 0};
    plan::Plans p;
    check(p.widest_round_rows() == 0, "no lowered round: no round rows");
    p.widths = {0, 3};
    p.rounds = {&a, &b};
    check(p.widest_round_rows() == 4, "drafted rounds of 0 and 3: 4 rows");
    p.given_widths = {7, 63};
    p.given = {&c, nullptr};
    check(p.widest_round_rows() == 8, "a given round of 7 lowered, 63 not: 8 rows");
    p.tree_widths = {15};
    p.trees = {nullptr};
    check(p.widest_round_rows() == 8, "  a tree of 15 not lowered counts nothing");
    p.adaptive = {&d};
    p.adaptive_checkpoints = {{3, 11}};
    check(p.widest_round_rows() == 12, "an adaptive round stopping at 3 or 11 drafts: 12 rows");
    p.adaptive = {nullptr};
    check(p.widest_round_rows() == 8, "  not lowered: back to 8");
    Built built = build(chain, -1, true, false, true);
    int expect = 0;
    for (int w : built.plans.widths) expect = std::max(expect, w + 1);
    for (int w : built.plans.given_widths) expect = std::max(expect, w + 1);
    check(built.ok && built.plans.widest_round_rows() == expect && expect >= 16,
          "a built set: its widest drafted or given round's rows (" + std::to_string(expect) + ")");
    plan::free_plans(&api, &built.plans);
  }
  {
    // --width N --draft-trees: the drafter's tree of N drafts (at most FLYX_MAX_ROWS - 1) in place of its chain;
    // without trees, its chain of N; a tree of one draft is its chain; a backend that does not draft the tree: the
    // chain; out of memory lowering the tree: the load fails.
    auto one = [&](const Built& b, int width, bool tree) {
      return b.ok && b.plans.widths == std::vector<int>{width} && b.plans.drafter_trees == std::vector<bool>{tree} &&
             b.plans.rounds.size() == 1 && b.plans.rounds[0]->width == width &&
             (b.plans.rounds[0]->tree == FLYX_DRAFT_TREE) == tree;
    };
    Built b = build(chain, 11, false, true, true);
    check(one(b, 11, true), "--width 11 --draft-trees: the drafter's tree of 11 " + str(b.plans.widths));
    plan::free_plans(&api, &b.plans);
    b = build(chain, 11, false, false, true);
    check(one(b, 11, false), "--width 11 alone: its chain of 11");
    plan::free_plans(&api, &b.plans);
    b = build(chain, 40, false, true, true);
    check(one(b, FLYX_MAX_ROWS - 1, true), "--width 40 --draft-trees: a tree of FLYX_MAX_ROWS - 1 drafts at most");
    plan::free_plans(&api, &b.plans);
    b = build(chain, 1, false, true, true);
    check(one(b, 1, false), "--width 1 --draft-trees: a tree of one draft is the chain of one");
    plan::free_plans(&api, &b.plans);
    g_refuses_trees = true;
    b = build(chain, 11, false, true, true);
    check(one(b, 11, false), "a backend that drafts no tree for the drafter: its chain of 11");
    plan::free_plans(&api, &b.plans);
    g_refuses_trees = false;
    g_oom_plan = OptionalPlan::draft_tree;
    b = build(chain, 11, false, true, true);
    check(!b.ok && b.plans.oom, "out of memory lowering the pinned tree: the load fails");
    plan::free_plans(&api, &b.plans);
    g_oom_plan = OptionalPlan::none;
  }
  return flyx::test::finish("plans_test");
}
