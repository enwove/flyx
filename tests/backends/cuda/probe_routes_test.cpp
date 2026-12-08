// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The routes of a startup probe of a mapped layer's MoE GEMMs (backends/cuda/runtime/probe_routes.h): only experts on
// the device, spread evenly, a row's experts apart.
#include "backends/cuda/runtime/probe_routes.h"
#include "backends/cuda/runtime/startup_clock.h"
#include "tests/common/check.h"

#include <algorithm>
#include <map>
#include <set>
#include <vector>

namespace {

using flyx::cuda::probe_routes;
using flyx::test::check;

// Inkling-2-Mini's shape: 256 experts of which the first 64 are on the device, 8 per row.
std::vector<uint8_t> first_n_on_device(size_t experts, size_t n) {
  std::vector<uint8_t> v(experts, 0);
  for (size_t e = 0; e < n; ++e) v[e] = 1;
  return v;
}

void names_only_experts_on_the_device() {
  // Resident experts need not be the first ones: the page holes any split leaves.
  std::vector<uint8_t> on(256, 0);
  for (size_t e : {3u, 17u, 18u, 40u, 41u, 99u, 130u, 200u, 201u, 255u}) on[e] = 1;
  const auto routes = probe_routes(on, 4096, 8);
  check(routes.size() == size_t(4096) * 8, "routes.size() == size_t(4096) * 8");
  for (int e : routes) check(e >= 0 && e < 256 && on[size_t(e)], "e >= 0 && e < 256 && on[size_t(e)]");
}

void spreads_pairs_evenly() {
  for (int rows : {1, 2, 17, 512, 4096}) {
    const auto on = first_n_on_device(256, 64);
    const auto routes = probe_routes(on, rows, 8);
    std::map<int, int> per_expert;
    for (int e : routes) ++per_expert[e];
    const int pairs = rows * 8;
    int lo = pairs, hi = 0;
    for (int e = 0; e < 64; ++e) {
      const int n = per_expert.count(e) ? per_expert[e] : 0;
      lo = std::min(lo, n);
      hi = std::max(hi, n);
    }
    check(hi - lo <= 1, "hi - lo <= 1");  // pairs / 64 or one more
    check(per_expert.size() == size_t(std::min(pairs, 64)), "per_expert.size() == size_t(std::min(pairs, 64))");
  }
}

void keeps_a_rows_experts_apart() {
  const auto routes = probe_routes(first_n_on_device(256, 64), 4096, 8);
  for (size_t r = 0; r < 4096; ++r) {
    std::set<int> row(routes.begin() + ptrdiff_t(r * 8), routes.begin() + ptrdiff_t(r * 8 + 8));
    check(row.size() == 8, "row.size() == 8");
  }
  // Fewer experts on the device than top_k: a row repeats one (the probe still times the kernel on resident pages).
  const auto few = probe_routes(first_n_on_device(256, 3), 4, 8);
  check(few.size() == 32, "few.size() == 32");
  for (int e : few) check(e >= 0 && e < 3, "e >= 0 && e < 3");
}

void refuses_nothing_on_the_device() {
  check(probe_routes(std::vector<uint8_t>(256, 0), 4096, 8).empty(), "probe_routes(std::vector<uint8_t>(256, 0), 4096, 8).empty()");
  check(probe_routes(first_n_on_device(256, 64), 0, 8).empty(), "probe_routes(first_n_on_device(256, 64), 0, 8).empty()");
  check(probe_routes(first_n_on_device(256, 64), 4096, 0).empty(), "probe_routes(first_n_on_device(256, 64), 4096, 0).empty()");
  check(probe_routes({}, 4096, 8).empty(), "probe_routes({}, 4096, 8).empty()");
}

void decode_probe_routes_use_resident_experts_at_both_work_sizes() {
  std::vector<uint8_t> on_device(128, 0);
  std::fill(on_device.begin() + 64, on_device.end(), 1);
  const auto smaller = probe_routes(on_device, 1, 2);
  const auto full = probe_routes(on_device, 1, 8);
  const auto wider = probe_routes(on_device, 2, 8);
  check(smaller == std::vector<int>({64, 65}) && full.size() == 8 && wider.size() == 16,
        "partial and full startup decode work use the requested pair counts");
  check(std::equal(smaller.begin(), smaller.end(), full.begin()) &&
            std::equal(full.begin(), full.end(), wider.begin()) &&
            std::all_of(wider.begin(), wider.end(), [&](int e) { return e >= 64 && e < 128; }),
        "larger decode samples extend the same resident-only route sequence");
}

void uses_device_staging_when_every_expert_is_cold() {
  const std::vector<uint8_t> cold(128, 0);
  for (int rows : {4096, 16384}) {
    const auto routes = probe_routes(cold, rows, 8, true);
    std::vector<int> counts(cold.size(), 0);
    for (int expert : routes) ++counts[size_t(expert)];
    check(std::all_of(counts.begin(), counts.end(), [&](int n) { return n == rows * 8 / int(cold.size()); }),
          "the held prompt projections distribute GPU work over all experts");
  }
}

// Item (e): with zero resident experts the decode probe stages S = min(top_k, n_experts) device slots and routes
// over them. Every routed pair must index only the staged device buffer, spread evenly, with a row's experts apart
// wherever the staged slots cover top_k.
void all_cold_staged_routes_index_only_staged_device_slots() {
  for (int staged : {1, 3, 8}) {
    const std::vector<uint8_t> slots(size_t(staged), 1);
    for (int rows : {1, 2, 16, 17}) {
      const auto routes = probe_routes(slots, rows, 8, true);
      check(routes.size() == size_t(rows) * 8, "staged routes cover rows * top_k pairs");
      for (int e : routes) check(e >= 0 && e < staged, "a staged route indexes only the staged device buffer");
      std::map<int, int> per_expert;
      for (int e : routes) ++per_expert[e];
      int lo = rows * 8, hi = 0;
      for (int e = 0; e < staged; ++e) {
        const int n = per_expert.count(e) ? per_expert[e] : 0;
        lo = std::min(lo, n);
        hi = std::max(hi, n);
      }
      check(hi - lo <= 1, "staged pairs spread evenly over the staged device slots");
      check(int(per_expert.size()) == std::min(rows * 8, staged), "staged pairs reach every staged slot in turn");
      if (staged >= 8) {
        for (int r = 0; r < rows; ++r) {
          std::set<int> row(routes.begin() + ptrdiff_t(r * 8), routes.begin() + ptrdiff_t(r * 8 + 8));
          check(row.size() == 8, "a row's staged experts stay apart where the staged slots cover top_k");
        }
      }
    }
  }
  // A single staged slot still times the kernel on a device operand, every pair on it.
  const auto one = probe_routes(std::vector<uint8_t>{1}, 4, 8, true);
  check(one.size() == 32 && std::all_of(one.begin(), one.end(), [](int e) { return e == 0; }),
        "one staged slot takes every pair");
}

void rejects_samples_outside_the_working_clock_band() {
  using namespace flyx::cuda;
  const flyx_startup_gpu_clocks reference{2900, 13801};
  const flyx_startup_gpu_clocks stable{2865, 13801};
  const flyx_startup_gpu_clocks low_sm{800, 13801}, low_memory{2900, 7001};
  check(clock_sample_admitted(reference, stable, reference), "ordinary SM boost-bin variation is accepted");
  check(!clock_sample_admitted(reference, low_sm, reference), "a ramping SM before the sample rejects it");
  check(!clock_sample_admitted(reference, reference, low_memory), "a memory clock drop after launch rejects it");
  check(!clock_sample_admitted(reference, reference, {-1, -1}), "missing readings cannot validate a known reference");
  check(clock_sample_admitted({-1, -1}, {-1, -1}, {-1, -1}), "GPU backends without NVML still measure");

  WorkingClockPlateau plateau({3090, 14001});
  check(!plateau.observe({787, 405}, 0) && !plateau.observe({787, 405}, 125) &&
            !plateau.observe(low_sm, 250) && !plateau.observe(low_memory, 375),
        "even steady idle readings cannot establish working clocks");
  check(!plateau.observe(stable, 400) && !plateau.observe(reference, 430) && plateau.observe(reference, 445),
        "both clocks must settle under sustained work before setting a reference");
}

}  // namespace

int main() {
  names_only_experts_on_the_device();
  spreads_pairs_evenly();
  keeps_a_rows_experts_apart();
  refuses_nothing_on_the_device();
  decode_probe_routes_use_resident_experts_at_both_work_sizes();
  uses_device_staging_when_every_expert_is_cold();
  all_cold_staged_routes_index_only_staged_device_slots();
  rejects_samples_outside_the_working_clock_band();
  return flyx::test::finish("probe_routes_test");
}
