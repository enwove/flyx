// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The command line's forced 2D shape (flyx bench --shape-*): what a request is forced to run as, and the facts the
// planner reads about the loaded model's executor.  The shape is applied by core/exec/forced_shape.cpp; this file
// only parses it and writes it down.
#pragma once

#include <functional>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "nlohmann/json.hpp"

namespace flyx::apps {

struct ShapeFlags {
  bool given = false;  // any --shape-* flag was on the command line (--shape-facts alone does not set it)
  bool facts = false;  // --shape-facts
  std::string facts_file;
  int width = 0;
  interfaces::PrefillOrder order = interfaces::PrefillOrder::pass_by_pass;
  int sub_rows = 0;
  // Layers whose dense part is streamed, in the executor's numbering: 0 embed, 1..n the target's layers, n+1 head.
  std::vector<int> stream;
  bool stream_embed = false, stream_head = false;
  int stream_last = 0;   // the last N target layers
  int experts = -1;      // resident routed experts a layer, at most (-1: as loaded)
  DecodeLayout decode = DecodeLayout::return_to_default;
};

// Recognizes a --shape-* flag (true: it was one, its value read through `next`); exits with a usage error otherwise.
bool shape_flag(const std::string& flag, const std::function<std::string()>& next, ShapeFlags* out);
std::string shape_flags_help();

// The shape the flags name, over the loaded model's current residency.
bool build_forced_shape(const Engine& e, const ShapeFlags& flags, ForcedShape* out, std::string* err);

nlohmann::json forced_shape_json(const ForcedShape& shape);
nlohmann::json forced_report_json(const Engine::ForcedShapeReport& report);
// What the executor can move at runtime, what each layer's move costs both ways (measured now: no request may be
// open), and the exact workspace quotes for a ladder of widths, orders and sub_rows.
nlohmann::json shape_facts_json(const Engine& e);

}  // namespace flyx::apps
