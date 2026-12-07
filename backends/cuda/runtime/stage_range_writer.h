// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <string>
#include <vector>

#include "flyx/backend_abi.h"

namespace flyx::cuda {

// Collects distinct per-stage row ranges into flyx_startup_switch_info::stage_ranges
// (fixed 24-slot ABI 90 capacity) and records any distinct overflow instead of silently
// dropping trailing stages such as attn_o.
struct StageRangeWriter {
  static constexpr int32_t kCapacity = int32_t(std::size(flyx_startup_switch_info{}.stage_ranges));
  static_assert(kCapacity == 24, "ABI 90 stage_ranges capacity must remain 24");

  struct OverflowEntry {
    std::string stage_id;
    std::string kernel_name;
    int32_t row_lo = 0;
    int32_t row_hi = 0;
  };

  flyx_startup_switch_info* out = nullptr;
  std::vector<OverflowEntry> overflows;

  explicit StageRangeWriter(flyx_startup_switch_info* info) : out(info) {}

  bool push(const char* sid, const char* kname, int32_t lo, int32_t hi) {
    const char* stage = sid ? sid : "";
    const char* kernel = kname ? kname : "";
    for (int32_t i = 0; i < out->n_stage_ranges; ++i) {
      if (std::strcmp(out->stage_ranges[i].stage_id, stage) == 0 &&
          std::strcmp(out->stage_ranges[i].kernel_name, kernel) == 0 &&
          out->stage_ranges[i].row_lo == lo && out->stage_ranges[i].row_hi == hi) {
        return true;
      }
    }
    if (out->n_stage_ranges >= kCapacity) {
      for (const auto& ov : overflows) {
        if (ov.stage_id == stage && ov.kernel_name == kernel && ov.row_lo == lo && ov.row_hi == hi) {
          return false;
        }
      }
      overflows.push_back({stage, kernel, lo, hi});
      return false;
    }
    auto& sr = out->stage_ranges[out->n_stage_ranges++];
    std::snprintf(sr.stage_id, sizeof(sr.stage_id), "%s", stage);
    std::snprintf(sr.kernel_name, sizeof(sr.kernel_name), "%s", kernel);
    sr.row_lo = lo;
    sr.row_hi = hi;
    return true;
  }

  bool overflowed() const { return !overflows.empty(); }

  int32_t total_distinct() const { return out->n_stage_ranges + int32_t(overflows.size()); }

  std::string overflow_error() const {
    if (overflows.empty()) return {};
    const auto& first = overflows.front();
    return "startup_query_switches: stage_ranges capacity overflow (" + std::to_string(total_distinct()) + "/" +
           std::to_string(kCapacity) + "); dropped stage '" + first.stage_id + "' (kernel '" + first.kernel_name +
           "', rows [" + std::to_string(first.row_lo) + ", " + std::to_string(first.row_hi) + "])";
  }
};

}  // namespace flyx::cuda
