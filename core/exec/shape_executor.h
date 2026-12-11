// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// ShapeExecutor: carries out a 2D shape the caller names, and chooses nothing.
//
// A shape is, per layer in execution order (embed, the target's layers, head), whether its dense weights are on the
// device and how many routed experts stay on it, and per pass the rows, the order (pass_by_pass or layer_by_layer)
// and, for layer_by_layer, the rows of a sub-pass.  The executor reads the current residency from the backend,
// refuses before moving anything unless every layer's target can be landed exactly, and then lands all of them in
// one backend call (flyx_backend_api::layer_residency).  It sizes the pass workspace with the backend's own quote
// (prefill_workspace) and lowers the prefill plan for the named order, width and sub_rows.
//
// The facts the planner reads (what can move at runtime, what a layer's move costs each way, what a workspace costs
// for a width, order and sub_rows) come from the same object, so planner and executor share one source.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "core/interfaces/layer_work.h"
#include "flyx/backend_abi.h"

namespace flyx {

// One layer of a shape.  Embed and head are layers too: they have no experts (resident_experts 0).
struct LayerShape {
  bool dense_on_device = true;
  int resident_experts = 0;
  bool operator==(const LayerShape&) const = default;
};

// What the decode rounds that follow a prefill run on.
enum class DecodeLayout {
  return_to_default,  // move back to the residency the shape started from, before the first round
  stay_in_prefill,    // decode on the prefill's residency
  planner_choice,     // the planner's own layout, applied by the caller: the executor leaves the residency as it is
};

const char* decode_layout_name(DecodeLayout d);
bool parse_decode_layout(const std::string& text, DecodeLayout* out);

// What a request is forced to run as.
struct ForcedShape {
  int width = 0;  // rows of one prefill pass
  interfaces::PrefillOrder order = interfaces::PrefillOrder::pass_by_pass;
  // layer_by_layer: rows of a sub-pass, required (sub_rows >= width is one sub-pass a layer).  pass_by_pass: 0 or
  // width (the same thing).
  int sub_rows = 0;
  // Per layer, in execution order, embed first and head last.  Empty: the residency stays as it is.
  std::vector<LayerShape> layers;
  DecodeLayout decode = DecodeLayout::return_to_default;
};

// What the backend can move while a model is open, and the residency it holds now.
struct ResidencyFacts {
  bool available = false;  // the backend has layer_residency and residency_abilities
  flyx_residency_abilities abilities{};
  std::optional<uint64_t> pinned_budget_bytes, pinned_process_bytes;
  std::vector<LayerShape> current;  // embed, layers, head
  bool can_move(flyx_weight_kind kind) const { return available && abilities.can_move_at_runtime[kind] != 0; }
};

// A layer's measured move in both directions (flyx_backend_api::measure_layer_move), nothing published.
struct LayerMove {
  uint32_t layer = 0;
  flyx_layer_residency_cost cost{};
};

// Bytes and time of one move kind, summed over what moved.
struct MoveKindCost {
  uint64_t bytes = 0;
  double ms = 0;
  uint64_t backing_bytes = 0;
};

// What one transaction moved, from the backend's own report, and what it recaptured.
struct ShapeMoveReport {
  MoveKindCost to_host[FLYX_WEIGHT_KINDS]{};
  MoveKindCost to_device[FLYX_WEIGHT_KINDS]{};
  double wall_ms = 0;  // the backend's own wall time for the transaction: reservations, drains, publication
  double call_ms = 0;  // the core's wall time around the call
  uint64_t graph_captures = 0;  // round graphs captured after the transaction (graph_captures() before and after)
  double graph_capture_ms = 0;
  int dense_layers_changed = 0;
  int expert_layers_changed = 0;
  bool embed_changed = false;
  bool head_changed = false;
  bool moved = false;  // false: the target was the current residency, nothing was called
  uint64_t bytes_to_host() const;
  uint64_t bytes_to_device() const;
  uint64_t dense_bytes() const;   // dense layers, embed and head, both ways
  uint64_t expert_bytes() const;  // routed experts, both ways
};

struct PrefillWorkspaceQuote {
  uint64_t device_bytes = 0;
  uint64_t carried_bytes_per_row = 0;  // the state held for every row of the pass between layers (device memory)
};

class ShapeExecutor {
 public:
  // `prefill_nodes` outlive the executor (Model::prefill_program()).
  ShapeExecutor(const flyx_backend_api* api, flyx_bmodel* bm, std::span<const flyx_node> prefill_nodes,
                int64_t device_reserve = -1)
      : api_(api), bm_(bm), nodes_(prefill_nodes), device_reserve_(device_reserve) {}

  // Whether the backend reports and applies per-layer residency, what can move at runtime, and the layers now.
  bool residency_facts(ResidencyFacts* out, std::string* err) const;

  // Measures every layer the backend can move, in both directions, without publishing (before any request opens).
  // The layers are those of `facts` (embed 0, layers 1.., head last); a layer the backend cannot measure is skipped.
  bool measure_layer_moves(const ResidencyFacts& facts, std::vector<LayerMove>* out, std::string* err) const;

  // The backend's exact quote for prefill passes of `width` rows in `order` with sub-passes of `sub_rows` rows
  // (pass_by_pass: sub_rows 0 or width).  False, *err: the backend refuses the combination.
  bool prefill_workspace(int width, interfaces::PrefillOrder order, int sub_rows, PrefillWorkspaceQuote* out,
                         std::string* err) const;

  // The sub-pass rows the backend quotes for a layer_by_layer pass of `width` rows, among `candidates` (ascending;
  // width itself is added when it is a legal sub-pass).  Nothing is chosen among them.
  std::vector<int> legal_sub_rows(int width, std::span<const int> candidates) const;

  // Whether `shape` can be run exactly: its width, order and sub_rows quote, and its layers differ from the current
  // residency only by moves the backend can make at runtime.  Moves nothing.  *why names the first refusal.
  bool check(const ForcedShape& shape, const ResidencyFacts& facts, std::string* why) const;

  // Lands `layers` as the residency in one backend call.  Refuses (false, *err) with nothing moved when check()
  // would; a backend refusal leaves the residency as it was (the ABI's contract).  After success, the residency
  // the backend reports equals `layers`.  The model must have no other open request.
  bool apply_residency(const std::vector<LayerShape>& layers, ShapeMoveReport* report, std::string* err) const;

  // Round graphs the backend has captured and the seconds they took, all so far (plan_facts): a caller subtracts
  // what it read before a transaction to bill the recapture the transaction caused.  False: the backend has none.
  bool graph_captures(uint64_t* captures, double* seconds) const;

  // After residency lands, checks that the temporary workspace fits beside the allocations still held, then lowers.
  bool lower_prefill(const ForcedShape& shape, bool temporary, flyx_plan** out, std::string* err) const;

  // The program `shape` names, for the backend's quote and lowering.
  flyx_program program_for(int width, interfaces::PrefillOrder order, int sub_rows) const;

 private:
  bool check_layers(const std::vector<LayerShape>& layers, const ResidencyFacts& facts, std::string* why) const;
  const flyx_backend_api* api_;
  flyx_bmodel* bm_;
  std::span<const flyx_node> nodes_;
  int64_t device_reserve_;
};

// Why two residencies differ: moves counted by kind (layers[0] embed, layers.back() head).
void count_residency_changes(const std::vector<LayerShape>& from, const std::vector<LayerShape>& to,
                             ShapeMoveReport* out);

// A residency from a default one: the dense part of the listed decoder layers (1..n; embed 0 and head n+1 too)
// streamed from host, and every layer's routed experts capped at `max_resident_experts` (negative: unchanged).
std::vector<LayerShape> shape_layers_from(const std::vector<LayerShape>& base, std::span<const int> streamed_layers,
                                          int max_resident_experts);

}  // namespace flyx
