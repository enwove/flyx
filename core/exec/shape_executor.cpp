// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/shape_executor.h"

#include <algorithm>
#include <chrono>
#include <cstring>

#include "core/os/os.h"
#include "core/plan/budget.h"
#include "core/plan/hand_plan.h"

namespace flyx {

namespace {

std::string backend_error(const flyx_backend_api* api, const char* what) {
  const char* detail = api && api->last_error ? api->last_error() : nullptr;
  return std::string(what) + ": " + (detail && *detail ? detail : "failed");
}

double steady_ms() {
  using Clock = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}

// The weight kind of entry i in a residency of n entries: embed first, head last, decoder layers between.
flyx_weight_kind kind_of(size_t i, size_t n) {
  if (i == 0) return FLYX_WEIGHT_EMBED;
  if (i + 1 == n) return FLYX_WEIGHT_HEAD;
  return FLYX_WEIGHT_DENSE_LAYER;
}

}  // namespace

const char* decode_layout_name(DecodeLayout d) {
  switch (d) {
    case DecodeLayout::return_to_default: return "return_to_default";
    case DecodeLayout::stay_in_prefill: return "stay_in_prefill";
    case DecodeLayout::planner_choice: return "planner_choice";
  }
  return "return_to_default";
}

bool parse_decode_layout(const std::string& text, DecodeLayout* out) {
  for (DecodeLayout d : {DecodeLayout::return_to_default, DecodeLayout::stay_in_prefill, DecodeLayout::planner_choice})
    if (text == decode_layout_name(d)) return *out = d, true;
  if (text == "default") return *out = DecodeLayout::return_to_default, true;
  if (text == "stay") return *out = DecodeLayout::stay_in_prefill, true;
  if (text == "planner") return *out = DecodeLayout::planner_choice, true;
  return false;
}

uint64_t ShapeMoveReport::bytes_to_host() const {
  uint64_t n = 0;
  for (const auto& k : to_host) n += k.bytes;
  return n;
}
uint64_t ShapeMoveReport::bytes_to_device() const {
  uint64_t n = 0;
  for (const auto& k : to_device) n += k.bytes;
  return n;
}
uint64_t ShapeMoveReport::dense_bytes() const {
  uint64_t n = 0;
  for (int k : {FLYX_WEIGHT_DENSE_LAYER, FLYX_WEIGHT_EMBED, FLYX_WEIGHT_HEAD}) n += to_host[k].bytes + to_device[k].bytes;
  return n;
}
uint64_t ShapeMoveReport::expert_bytes() const {
  return to_host[FLYX_WEIGHT_ROUTED_EXPERT].bytes + to_device[FLYX_WEIGHT_ROUTED_EXPERT].bytes;
}

void count_residency_changes(const std::vector<LayerShape>& from, const std::vector<LayerShape>& to,
                             ShapeMoveReport* out) {
  out->dense_layers_changed = out->expert_layers_changed = 0;
  out->embed_changed = out->head_changed = false;
  const size_t n = std::min(from.size(), to.size());
  for (size_t i = 0; i < n; ++i) {
    const bool dense = from[i].dense_on_device != to[i].dense_on_device;
    const bool experts = from[i].resident_experts != to[i].resident_experts;
    if (i == 0) {
      out->embed_changed = dense;
    } else if (i + 1 == n) {
      out->head_changed = dense;
    } else if (dense) {
      ++out->dense_layers_changed;
    }
    if (experts) ++out->expert_layers_changed;
  }
}

std::vector<LayerShape> shape_layers_from(const std::vector<LayerShape>& base, std::span<const int> streamed_layers,
                                          int max_resident_experts) {
  std::vector<LayerShape> out = base;
  for (int i : streamed_layers)
    if (i >= 0 && size_t(i) < out.size()) out[size_t(i)].dense_on_device = false;
  if (max_resident_experts >= 0)
    for (auto& l : out) l.resident_experts = std::min(l.resident_experts, max_resident_experts);
  return out;
}

bool ShapeExecutor::residency_facts(ResidencyFacts* out, std::string* err) const {
  *out = {};
  if (!api_ || !bm_ || !api_->layer_residency || !api_->residency_abilities) return true;
  uint64_t held = 0, cap = 0;
  if (api_->host_pinned && api_->host_pinned(&held, &cap) == 0) {
    out->pinned_process_bytes = held;
    if (cap) out->pinned_budget_bytes = cap;
  }
  if (api_->residency_abilities(bm_, &out->abilities) != 0) {
    if (err) *err = backend_error(api_, "residency_abilities");
    return false;
  }
  std::vector<flyx_layer_residency> observed(out->abilities.layer_count);
  if (!observed.empty() &&
      api_->layer_residency(bm_, nullptr, uint32_t(observed.size()), observed.data(), nullptr) != 0) {
    if (err) *err = backend_error(api_, "layer_residency (observe)");
    return false;
  }
  out->current.reserve(observed.size());
  for (const auto& o : observed) out->current.push_back({o.dense_on_device != 0, o.resident_experts});
  out->available = !observed.empty();
  return true;
}

bool ShapeExecutor::measure_layer_moves(const ResidencyFacts& facts, std::vector<LayerMove>* out,
                                        std::string* err) const {
  out->clear();
  if (!facts.available || !api_->measure_layer_move) return true;
  for (uint32_t i = 0; i < facts.current.size(); ++i) {
    LayerMove m;
    m.layer = i;
    if (api_->measure_layer_move(bm_, i, &m.cost) != 0) continue;  // not movable on this open model
    out->push_back(m);
  }
  if (out->empty() && err) *err = "the backend measured no layer's move";
  return true;
}

flyx_program ShapeExecutor::program_for(int width, interfaces::PrefillOrder order, int sub_rows) const {
  flyx_program p{FLYX_PHASE_PREFILL, 0, width, int32_t(nodes_.size()), nodes_.data()};
  p.cold_path = FLYX_PROGRAM_COLD_AUTO;
  if (order == interfaces::PrefillOrder::layer_by_layer) {
    p.order = FLYX_PROGRAM_ORDER_LAYER_BY_LAYER;
    // A sub-pass wider than the pass is the pass: one sub-pass a layer.
    p.sub_rows = std::min(sub_rows, width);
  } else {
    p.order = FLYX_PROGRAM_ORDER_PASS_BY_PASS;
    p.sub_rows = 0;
  }
  return p;
}

namespace {
bool shape_rows_ok(const ForcedShape& s, std::string* why) {
  if (s.width < 1) {
    if (why) *why = "shape width must be at least 1";
    return false;
  }
  if (s.order == interfaces::PrefillOrder::pass_by_pass) {
    if (s.sub_rows != 0 && s.sub_rows != s.width) {
      if (why) *why = "pass_by_pass takes sub_rows 0 or equal to the width (the same thing)";
      return false;
    }
  } else if (s.sub_rows < 1) {
    if (why) *why = "layer_by_layer needs an explicit sub_rows";
    return false;
  }
  return true;
}
}  // namespace

bool ShapeExecutor::prefill_workspace(int width, interfaces::PrefillOrder order, int sub_rows,
                                      PrefillWorkspaceQuote* out, std::string* err) const {
  ForcedShape probe;
  probe.width = width;
  probe.order = order;
  probe.sub_rows = sub_rows;
  if (!shape_rows_ok(probe, err)) return false;
  if (!api_ || !api_->prefill_workspace || !bm_) {
    if (err) *err = "the backend does not quote a prefill workspace";
    return false;
  }
  const flyx_program prog = program_for(width, order, sub_rows);
  *out = {};
  if (api_->prefill_workspace(bm_, &prog, &out->device_bytes, &out->carried_bytes_per_row) != 0) {
    if (err) *err = backend_error(api_, "prefill_workspace");
    return false;
  }
  return true;
}

std::vector<int> ShapeExecutor::legal_sub_rows(int width, std::span<const int> candidates) const {
  std::vector<int> legal;
  auto offer = [&](int c) {
    if (c < 1) return;
    c = std::min(c, width);
    if (!legal.empty() && legal.back() >= c) return;
    PrefillWorkspaceQuote q;
    if (prefill_workspace(width, interfaces::PrefillOrder::layer_by_layer, c, &q, nullptr)) legal.push_back(c);
  };
  for (int c : candidates) offer(c);
  offer(width);
  return legal;
}

bool ShapeExecutor::check(const ForcedShape& shape, const ResidencyFacts& facts, std::string* why) const {
  if (!shape_rows_ok(shape, why)) return false;
  if (api_ && api_->prefill_workspace) {
    PrefillWorkspaceQuote q;
    std::string err;
    if (!prefill_workspace(shape.width, shape.order, shape.sub_rows, &q, &err)) {
      if (why) *why = "workspace for the shape is refused: " + err;
      return false;
    }
  } else if (shape.order == interfaces::PrefillOrder::layer_by_layer) {
    if (why) *why = "the backend does not run layer_by_layer prefill";
    return false;
  }
  if (shape.layers.empty()) return true;
  return check_layers(shape.layers, facts, why);
}

bool ShapeExecutor::check_layers(const std::vector<LayerShape>& layers, const ResidencyFacts& facts,
                                 std::string* why) const {
  if (!facts.available) {
    if (why) *why = "the backend does not move layer residency";
    return false;
  }
  if (layers.size() != facts.current.size()) {
    if (why) {
      *why = "the shape names " + std::to_string(layers.size()) + " layers, the model has " +
             std::to_string(facts.current.size()) + " (embed, layers, head)";
    }
    return false;
  }
  const size_t n = layers.size();
  for (size_t i = 0; i < n; ++i) {
    const LayerShape& to = layers[i];
    const LayerShape& from = facts.current[i];
    const std::string at = "layer " + std::to_string(i) + ": ";
    if (to.resident_experts < 0) {
      if (why) *why = at + "negative resident experts";
      return false;
    }
    const flyx_weight_kind kind = kind_of(i, n);
    if ((i == 0 || i + 1 == n) && to.resident_experts != 0) {
      if (why) *why = at + "embed and head have no experts";
      return false;
    }
    if (to.dense_on_device != from.dense_on_device && !facts.can_move(kind)) {
      if (why) *why = at + "the backend cannot move this dense part at runtime";
      return false;
    }
    if (to.resident_experts != from.resident_experts && !facts.can_move(FLYX_WEIGHT_ROUTED_EXPERT)) {
      if (why) *why = at + "the backend cannot move routed experts at runtime";
      return false;
    }
  }
  return true;
}

bool ShapeExecutor::apply_residency(const std::vector<LayerShape>& layers, ShapeMoveReport* report,
                                    std::string* err) const {
  ShapeMoveReport local;
  ShapeMoveReport& rep = report ? *report : local;
  rep = ShapeMoveReport{};
  ResidencyFacts facts;
  if (!residency_facts(&facts, err)) return false;
  if (!facts.available) {
    if (err) *err = "the backend does not move layer residency";
    return false;
  }
  std::string why;
  if (!check_layers(layers, facts, &why)) {
    if (err) *err = why;
    return false;
  }
  count_residency_changes(facts.current, layers, &rep);
  if (layers == facts.current) return true;  // nothing differs: nothing is called
  std::vector<flyx_layer_residency> target(layers.size());
  for (size_t i = 0; i < layers.size(); ++i) target[i] = {layers[i].dense_on_device ? 1 : 0, layers[i].resident_experts};
  std::vector<flyx_layer_residency> observed(layers.size());
  flyx_layer_residency_cost cost{};
  const double t0 = steady_ms();
  if (api_->layer_residency(bm_, target.data(), uint32_t(target.size()), observed.data(), &cost) != 0) {
    if (err) *err = backend_error(api_, "layer_residency");
    return false;
  }
  rep.call_ms = steady_ms() - t0;
  rep.moved = true;
  for (int k = 0; k < FLYX_WEIGHT_KINDS; ++k) {
    rep.to_host[k] = {cost.to_host[k].bytes, cost.to_host[k].ms, cost.to_host[k].backing_bytes};
    rep.to_device[k] = {cost.to_device[k].bytes, cost.to_device[k].ms, cost.to_device[k].backing_bytes};
  }
  rep.wall_ms = cost.ms;
  // The residency the backend now holds is exactly the target.
  ResidencyFacts after;
  if (!residency_facts(&after, err)) return false;
  if (after.current != layers) {
    if (err) *err = "the backend reported a residency other than the one it applied";
    return false;
  }
  return true;
}

bool ShapeExecutor::graph_captures(uint64_t* captures, double* seconds) const {
  flyx_plan_facts pf{};
  if (!api_ || !api_->plan_facts || !bm_ || api_->plan_facts(bm_, &pf) != 0) return false;
  *captures = pf.graph_captures;
  *seconds = pf.capture_seconds;
  return true;
}

bool ShapeExecutor::lower_prefill(const ForcedShape& shape, bool temporary, flyx_plan** out, std::string* err) const {
  *out = nullptr;
  if (!shape_rows_ok(shape, err)) return false;
  if (temporary && api_->prefill_workspace && api_->memory) {
    PrefillWorkspaceQuote workspace;
    if (!prefill_workspace(shape.width, shape.order, shape.sub_rows, &workspace, err)) return false;
    flyx_memory_info live{};
    if (api_->memory(bm_, &live) != 0) {
      if (err) *err = backend_error(api_, "prefill device memory");
      return false;
    }
    if (live.total) {
      const uint64_t reserve = plan::paged_prefill_device_reserve(
          live.total, os::gpu_memory_paged(), device_reserve_, live.reserve_floor, live.granularity);
      const uint64_t effective_free = live.free + live.reclaimable_device;
      const uint64_t room =
          std::min(live.free, effective_free - std::min(effective_free, reserve));
      if (workspace.device_bytes > room) {
        if (err) *err = "prefill workspace shortfall " + std::to_string(workspace.device_bytes - room) +
                        " B: needs " + std::to_string(workspace.device_bytes) + " B with " + std::to_string(room) +
                        " B available (" + std::to_string(live.free) + " B physical free, " +
                        std::to_string(reserve) + " B device reserve after residency change)";
        return false;
      }
    }
  }
  flyx_program prog = program_for(shape.width, shape.order, shape.sub_rows);
  prog.temporary = temporary ? 1 : 0;
  if (api_->lower(bm_, &prog, out) != 0) {
    if (err) *err = backend_error(api_, "lower prefill");
    return false;
  }
  return true;
}

}  // namespace flyx
