// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Where a paged K/V plane or ShortConv window range lives between passes (checkpoints, snapshots, resets), and where a
// restore writes it: the rules alone, on an object's facts (pure CPU, no CUDA), so a host test states them
// (tests/backends/cuda/runtime/paged/paged_home_test.cpp).  bind_kv.h applies them to the ObjectTable.
#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace flyx::cuda::paged {

// A range's value: on the device pages backing it now (a decode pin, a pool slot, a direct hold: what a round reads and
// writes), else in the host ranges a write-back or a restore committed (host_valid), else nowhere this sequence can read
// (never written, or another owner's bytes cleared at a claim).  Device first: while pages back a range, the kernels
// keep its value there, and a host copy beside it is at most as new.
enum class PagedHome : uint8_t { device, host, none };
inline PagedHome paged_home(bool device_mapped, bool host_valid) {
  return device_mapped ? PagedHome::device : host_valid ? PagedHome::host : PagedHome::none;
}

// Where a restore writes a range: the device pages when mapped; the host backing too when unmapped (the next pass pulls
// it from there) or when the object holds any host copy (a later publish replays host_valid onto the device: the
// restored bytes there, never an older copy over the device's).
struct PagedLoadTargets {
  bool device = false;
  bool host = false;
};
inline PagedLoadTargets paged_load_targets(bool device_mapped, bool any_host_copy) {
  return {device_mapped, !device_mapped || any_host_copy};
}

// The parts of [lo, hi) outside `valid` (sorted, disjoint [begin, end) intervals, as ObjectRecord::host_valid).
inline std::vector<std::pair<size_t, size_t>> paged_uncovered(const std::vector<std::pair<size_t, size_t>>& valid,
                                                              size_t lo, size_t hi) {
  std::vector<std::pair<size_t, size_t>> out;
  size_t at = lo;
  for (const auto& [b, e] : valid) {
    if (at >= hi) break;
    if (e <= at) continue;
    if (b >= hi) break;
    if (b > at) out.push_back({at, b});
    at = e > at ? e : at;
  }
  if (at < hi) out.push_back({at, hi});
  return out;
}

}  // namespace flyx::cuda::paged
