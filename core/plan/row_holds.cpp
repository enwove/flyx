// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/row_holds.h"

#include <algorithm>
#include <cstddef>
#include <map>
#include <utility>

namespace flyx::plan {
namespace {

// One slice's uses, counted as they come.
struct SliceUses {
  int runs = 0;  // of consecutive steps
  uint64_t bytes = 0;
  int first_step = -1;
  int last_step = -1;
};

}  // namespace

std::vector<RowHold> row_hold_candidates(const interfaces::ResourceManifest& manifest) {
  std::map<std::pair<int, int>, SliceUses> slices;  // (object, slice)
  for (int s = 0; s < int(manifest.steps.size()); ++s) {
    for (const interfaces::StepUse& u : manifest.steps[size_t(s)].uses) {
      if (u.object < 0 || size_t(u.object) >= manifest.objects.size()) continue;
      if (manifest.objects[size_t(u.object)].kind != interfaces::ObjectKind::row_result) continue;
      const uint64_t bytes = u.bytes > 0 ? u.bytes : u.write_bytes;
      if (bytes == 0) continue;
      SliceUses& slice = slices[{u.object, u.slice}];
      if (slice.runs == 0) slice.first_step = s;
      if (slice.runs == 0 || slice.last_step + 1 < s) ++slice.runs;
      slice.last_step = s;
      slice.bytes = std::max(slice.bytes, bytes);
    }
  }

  std::vector<RowHold> out;  // ascending ids, one entry an object
  for (const auto& [key, slice] : slices) {
    if (slice.runs <= 1 || manifest.objects[size_t(key.first)].bytes == 0) continue;
    if (out.empty() || out.back().id != key.first) {
      out.push_back({key.first, manifest.objects[size_t(key.first)].bytes, 0, slice.first_step, slice.last_step});
    }
    RowHold& row = out.back();
    row.first_step = std::min(row.first_step, slice.first_step);
    row.last_step = std::max(row.last_step, slice.last_step);
    row.saved_bytes += uint64_t(slice.runs) * slice.bytes;  // its write-back, and a pull for each later run
  }
  std::sort(out.begin(), out.end(), [](const RowHold& a, const RowHold& b) {
    if (a.saved_per_byte() != b.saved_per_byte()) return a.saved_per_byte() > b.saved_per_byte();
    if (a.first_step != b.first_step) return a.first_step < b.first_step;
    return a.id < b.id;
  });
  return out;
}

}  // namespace flyx::plan
