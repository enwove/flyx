// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// ShapeExecutor against a fake backend: a shape is checked before anything moves, lands in one backend call,
// and the quotes and the program carry the order, width and sub_rows exactly.
#include <cstdio>
#include <cstring>
#include <vector>

#include "core/exec/shape_executor.h"

namespace {

using namespace flyx;

int failures = 0;
#define CHECK(cond)                                                       \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
      ++failures;                                                         \
    }                                                                     \
  } while (0)

struct Fake {
  std::vector<flyx_layer_residency> layers;
  uint8_t can[FLYX_WEIGHT_KINDS] = {1, 1, 1, 1};
  int residency_calls = 0;
  int apply_calls = 0;
  int refuse_apply = 0;  // the backend refuses the transaction (state untouched)
  flyx_memory_info live{};
  uint64_t workspace_bytes = 0;
  int lower_calls = 0;
  flyx_program last_workspace_program{};
  int last_lower_sub_rows = -1, last_lower_order = -1, last_lower_temporary = -1, last_lower_rows = -1;
  int max_pass_by_pass = 16384, min_sub_rows = 48;
  std::vector<flyx_node> nodes{{0, 0, 0, 0}};
} fake;

int residency_abilities(flyx_bmodel*, flyx_residency_abilities* out) {
  std::memset(out, 0, sizeof(*out));
  for (int k = 0; k < FLYX_WEIGHT_KINDS; ++k) out->can_move_at_runtime[k] = fake.can[k];
  out->layer_count = uint32_t(fake.layers.size());
  return 0;
}

int layer_residency(flyx_bmodel*, const flyx_layer_residency* target, uint32_t count, flyx_layer_residency* observed,
                    flyx_layer_residency_cost* cost) {
  ++fake.residency_calls;
  if (!target) {
    for (uint32_t i = 0; i < count; ++i) observed[i] = fake.layers[i];
    return 0;
  }
  ++fake.apply_calls;
  if (fake.refuse_apply || count != fake.layers.size()) return -1;
  std::memset(cost, 0, sizeof(*cost));
  for (uint32_t i = 0; i < count; ++i) {
    const bool kind_embed = i == 0, kind_head = i + 1 == count;
    const flyx_weight_kind kind = kind_embed ? FLYX_WEIGHT_EMBED : kind_head ? FLYX_WEIGHT_HEAD : FLYX_WEIGHT_DENSE_LAYER;
    if (target[i].dense_on_device != fake.layers[i].dense_on_device) {
      auto& move = target[i].dense_on_device ? cost->to_device[kind] : cost->to_host[kind];
      move.bytes += 1000 * (i + 1);
      move.ms += 1.5;
    }
    if (target[i].resident_experts != fake.layers[i].resident_experts) {
      auto& move = target[i].resident_experts > fake.layers[i].resident_experts ? cost->to_device[FLYX_WEIGHT_ROUTED_EXPERT]
                                                                                   : cost->to_host[FLYX_WEIGHT_ROUTED_EXPERT];
      move.bytes += 77;
      move.ms += 0.5;
    }
  }
  cost->ms = 9.0;
  for (uint32_t i = 0; i < count; ++i) fake.layers[i] = target[i];
  if (observed)
    for (uint32_t i = 0; i < count; ++i) observed[i] = fake.layers[i];
  return 0;
}

int prefill_workspace(flyx_bmodel*, const flyx_program* program, uint64_t* bytes, uint64_t* carried) {
  fake.last_workspace_program = *program;
  if (program->order == FLYX_PROGRAM_ORDER_PASS_BY_PASS && program->max_rows > fake.max_pass_by_pass) return -1;
  if (program->order == FLYX_PROGRAM_ORDER_LAYER_BY_LAYER && program->max_rows > program->sub_rows &&
      program->sub_rows < fake.min_sub_rows)
    return -1;
  *bytes = fake.workspace_bytes ? fake.workspace_bytes : uint64_t(program->max_rows) * 100;
  *carried = program->order == FLYX_PROGRAM_ORDER_LAYER_BY_LAYER ? 4096 : 0;
  return 0;
}

int lower(flyx_bmodel*, const flyx_program* program, flyx_plan** out) {
  ++fake.lower_calls;
  fake.last_lower_sub_rows = program->sub_rows;
  fake.last_lower_order = program->order;
  fake.last_lower_temporary = program->temporary;
  fake.last_lower_rows = program->max_rows;
  *out = reinterpret_cast<flyx_plan*>(&fake);
  return 0;
}

const char* last_error() { return "fake refusal"; }

int memory(flyx_bmodel*, flyx_memory_info* out) {
  *out = fake.live;
  return 0;
}

flyx_backend_api make_api() {
  flyx_backend_api api{};
  api.layer_residency = layer_residency;
  api.residency_abilities = residency_abilities;
  api.prefill_workspace = prefill_workspace;
  api.memory = memory;
  api.lower = lower;
  api.last_error = last_error;
  return api;
}

std::vector<LayerShape> as_shapes(const std::vector<flyx_layer_residency>& v) {
  std::vector<LayerShape> out;
  for (const auto& l : v) out.push_back({l.dense_on_device != 0, l.resident_experts});
  return out;
}

void reset() {
  fake.layers = {{1, 0}, {1, 8}, {1, 8}, {1, 8}, {1, 0}};  // embed, three layers, head
  for (auto& c : fake.can) c = 1;
  fake.residency_calls = fake.apply_calls = fake.refuse_apply = 0;
}

}  // namespace

int main() {
  const flyx_backend_api api = make_api();
  auto* bm = reinterpret_cast<flyx_bmodel*>(&fake);
  const ShapeExecutor ex(&api, bm, fake.nodes, /*device_reserve=*/0);

  // The facts: what moves at runtime and the residency now.
  reset();
  ResidencyFacts facts;
  std::string err;
  CHECK(ex.residency_facts(&facts, &err));
  CHECK(facts.available && facts.current.size() == 5);
  CHECK(facts.can_move(FLYX_WEIGHT_DENSE_LAYER) && facts.can_move(FLYX_WEIGHT_ROUTED_EXPERT));
  CHECK(facts.current[1] == (LayerShape{true, 8}));

  // A shape lands exactly, in one backend call: two dense layers streamed, experts dropped, embed streamed.
  {
    ForcedShape shape;
    shape.width = 32768;
    shape.order = interfaces::PrefillOrder::layer_by_layer;
    shape.sub_rows = 1024;
    shape.layers = shape_layers_from(facts.current, std::vector<int>{0, 2, 3}, 4);
    CHECK(shape.layers[0] == (LayerShape{false, 0}));
    CHECK(shape.layers[1] == (LayerShape{true, 4}));
    CHECK(shape.layers[2] == (LayerShape{false, 4}));
    std::string why;
    CHECK(ex.check(shape, facts, &why));
    fake.residency_calls = 0;
    ShapeMoveReport rep;
    CHECK(ex.apply_residency(shape.layers, &rep, &err));
    CHECK(fake.apply_calls == 1);
    CHECK(as_shapes(fake.layers) == shape.layers);
    CHECK(rep.moved && rep.wall_ms == 9.0);
    CHECK(rep.dense_layers_changed == 2 && rep.embed_changed && !rep.head_changed && rep.expert_layers_changed == 3);
    CHECK(rep.to_host[FLYX_WEIGHT_EMBED].bytes == 1000);
    CHECK(rep.to_host[FLYX_WEIGHT_DENSE_LAYER].bytes == 3000 + 4000);
    CHECK(rep.to_host[FLYX_WEIGHT_ROUTED_EXPERT].bytes == 3 * 77);
    CHECK(rep.dense_bytes() == 8000 && rep.expert_bytes() == 231);
    // The return is the same call from the other side.
    fake.apply_calls = 0;
    ShapeMoveReport back;
    CHECK(ex.apply_residency(facts.current, &back, &err));
    CHECK(fake.apply_calls == 1 && as_shapes(fake.layers) == facts.current);
    CHECK(back.bytes_to_device() == 8000 + 231 && back.bytes_to_host() == 0);
    // The residency it already is calls nothing.
    fake.apply_calls = 0;
    CHECK(ex.apply_residency(facts.current, &back, &err) && fake.apply_calls == 0 && !back.moved);
  }

  // Refusals come before anything moves.
  {
    reset();
    ex.residency_facts(&facts, &err);
    auto target = facts.current;
    target[2].dense_on_device = false;
    fake.can[FLYX_WEIGHT_DENSE_LAYER] = 0;
    ex.residency_facts(&facts, &err);
    CHECK(!ex.apply_residency(target, nullptr, &err) && fake.apply_calls == 0);
    CHECK(err.find("dense part") != std::string::npos);
    fake.can[FLYX_WEIGHT_DENSE_LAYER] = 1;
    fake.can[FLYX_WEIGHT_ROUTED_EXPERT] = 0;
    target = facts.current;
    target[1].resident_experts = 2;
    CHECK(!ex.apply_residency(target, nullptr, &err) && fake.apply_calls == 0);
    fake.can[FLYX_WEIGHT_ROUTED_EXPERT] = 1;
    target = facts.current;
    target[0].resident_experts = 1;  // embed has no experts
    CHECK(!ex.apply_residency(target, nullptr, &err) && fake.apply_calls == 0);
    target = facts.current;
    target.pop_back();  // a layer short
    CHECK(!ex.apply_residency(target, nullptr, &err) && fake.apply_calls == 0);
    target = facts.current;
    target[1].resident_experts = -1;
    CHECK(!ex.apply_residency(target, nullptr, &err) && fake.apply_calls == 0);
    // The backend's own refusal leaves the residency as it was.
    target = facts.current;
    target[3].dense_on_device = false;
    fake.refuse_apply = 1;
    const auto before = fake.layers;
    CHECK(!ex.apply_residency(target, nullptr, &err) && fake.apply_calls == 1);
    CHECK(as_shapes(fake.layers) == as_shapes(before));
    CHECK(err.find("fake refusal") != std::string::npos);
    fake.refuse_apply = 0;
  }

  // The rows: order, width and sub_rows are named exactly, and the program the backend sees carries them.
  {
    reset();
    ex.residency_facts(&facts, &err);
    ForcedShape s;
    s.width = 1024;
    std::string why;
    CHECK(ex.check(s, facts, &why));  // pass_by_pass, no layers named: the residency stays
    s.sub_rows = 512;
    CHECK(!ex.check(s, facts, &why));  // pass_by_pass takes 0 or the width
    s.sub_rows = 1024;
    CHECK(ex.check(s, facts, &why));
    PrefillWorkspaceQuote q;
    CHECK(ex.prefill_workspace(1024, interfaces::PrefillOrder::pass_by_pass, 1024, &q, &err));
    CHECK(fake.last_workspace_program.order == FLYX_PROGRAM_ORDER_PASS_BY_PASS && fake.last_workspace_program.sub_rows == 0);
    CHECK(q.device_bytes == 102400 && q.carried_bytes_per_row == 0);
    CHECK(ex.prefill_workspace(32768, interfaces::PrefillOrder::layer_by_layer, 2048, &q, &err));
    CHECK(fake.last_workspace_program.max_rows == 32768 && fake.last_workspace_program.sub_rows == 2048);
    CHECK(q.carried_bytes_per_row == 4096);
    // A sub-pass wider than the pass is the pass.
    CHECK(ex.prefill_workspace(1024, interfaces::PrefillOrder::layer_by_layer, 4096, &q, &err));
    CHECK(fake.last_workspace_program.sub_rows == 1024);
    s.order = interfaces::PrefillOrder::layer_by_layer;
    s.sub_rows = 0;
    CHECK(!ex.check(s, facts, &why) && why.find("sub_rows") != std::string::npos);
    // The wide pass_by_pass the backend refuses is refused by the check.
    ForcedShape wide;
    wide.width = 32768;
    CHECK(!ex.check(wide, facts, &why));
    // The legal sub_rows: the backend's own answer, the width among them.
    const int candidates[] = {16, 256, 512, 1024, 2048};
    const std::vector<int> legal = ex.legal_sub_rows(1024, candidates);
    CHECK((legal == std::vector<int>{256, 512, 1024}));
    // Lowering names the order, the sub_rows and a temporary plan.
    ForcedShape l;
    l.width = 32768;
    l.order = interfaces::PrefillOrder::layer_by_layer;
    l.sub_rows = 4096;
    flyx_plan* plan = nullptr;
    CHECK(ex.lower_prefill(l, true, &plan, &err) && plan);
    CHECK(fake.last_lower_order == FLYX_PROGRAM_ORDER_LAYER_BY_LAYER && fake.last_lower_sub_rows == 4096 &&
          fake.last_lower_temporary == 1 && fake.last_lower_rows == 32768);
  }

  {
    // The live post-move query already includes the session and shared workspace. A second request can
    // lose local-budget room with the same workspace, weights, and physical free memory.
    ForcedShape shape;
    shape.width = 16384;
    shape.order = interfaces::PrefillOrder::layer_by_layer;
    shape.sub_rows = 4096;
    fake.workspace_bytes = 3531603968;
    fake.live.total = 16771973120;
    fake.live.free = 4000000000;
    fake.live.reserve_floor = 440000000;
    const int before = fake.lower_calls;
    flyx_plan* handle = nullptr;
    CHECK(ex.lower_prefill(shape, true, &handle, &err) && handle && fake.lower_calls == before + 1);
    fake.live.reserve_floor = 680000000;
    CHECK(!ex.lower_prefill(shape, true, &handle, &err) && !handle && fake.lower_calls == before + 1);
    CHECK(err.find("shortfall 211603968 B") != std::string::npos);
    CHECK(err.find("3320000000 B available") != std::string::npos);
    fake.live.reserve_floor = fake.live.free - fake.workspace_bytes;
    CHECK(ex.lower_prefill(shape, true, &handle, &err) && handle && fake.lower_calls == before + 2);
    fake.live = {};
    fake.workspace_bytes = 0;
  }

  // A backend without residency hooks: nothing is available, and a named layer refuses.
  {
    flyx_backend_api bare = make_api();
    bare.layer_residency = nullptr;
    const ShapeExecutor none(&bare, bm, fake.nodes);
    ResidencyFacts f;
    CHECK(none.residency_facts(&f, &err) && !f.available);
    ForcedShape s;
    s.width = 256;
    s.layers = {{true, 0}};
    CHECK(!none.check(s, f, &err));
  }

  DecodeLayout d = DecodeLayout::return_to_default;
  CHECK(parse_decode_layout("stay_in_prefill", &d) && d == DecodeLayout::stay_in_prefill);
  CHECK(parse_decode_layout("planner", &d) && d == DecodeLayout::planner_choice);
  CHECK(!parse_decode_layout("sometimes", &d));

  if (failures == 0) std::puts("shape_executor_test: ok");
  return failures == 0 ? 0 : 1;
}
