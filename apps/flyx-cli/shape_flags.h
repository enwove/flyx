// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Diagnostics for flyx bench --shape-facts and --shape-facts-file.
#pragma once

#include "core/exec/engine.h"
#include "nlohmann/json.hpp"

namespace flyx::apps {

// What the executor can move at runtime, what each layer's move costs both ways (measured now: no request may be
// open), and the exact workspace quotes for a ladder of widths, orders and sub_rows.
nlohmann::json shape_facts_json(const Engine& e);

}  // namespace flyx::apps
