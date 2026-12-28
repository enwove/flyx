// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The rows a pass hands from step to step that would leave the device between two uses, and what keeping each there
// saves.
#pragma once

#include <cstdint>
#include <vector>

#include "core/interfaces/resource_manifest.h"

namespace flyx::plan {

struct RowHold {
  int id = -1;
  uint64_t bytes = 0;
  uint64_t saved_bytes = 0;  // the write-backs and re-pulls holding it avoids
  int first_step = -1;       // its first and last use: what a hold occupies
  int last_step = -1;
  double saved_per_byte() const { return double(saved_bytes) / double(bytes); }
};

// Every row result some slice of which is used in more than one run of consecutive steps, most traffic saved per byte
// first.
std::vector<RowHold> row_hold_candidates(const interfaces::ResourceManifest& manifest);

}  // namespace flyx::plan
