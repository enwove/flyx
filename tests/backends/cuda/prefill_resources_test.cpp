// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/expert_order.h"
#include "backends/cuda/runtime/prefill_slab.h"
#include "backends/cuda/runtime/prefill_width.h"
#include "tests/common/check.h"

#include <algorithm>
#include <array>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace {

void session_construction() {
  struct Seq {
    struct {
      int gather_rows = 0;
    } own;
    size_t arena_dev_bytes = 0, arena_host_bytes = 0;
  } probe, seq;
  std::mutex prefill_mu;
  std::vector<unsigned long long> slab{1, 2, 3};
  size_t claimed = 0;
  bool shrank_during_allocation = false;
  flyx::cuda::build_sequence(prefill_mu, probe, seq, [&](Seq& s) {
    if (&s == &probe) {
      s.arena_dev_bytes = slab.size();
      return;
    }
    // Try a shrink while the allocator is between sizing its shared tail and claiming it.
    std::thread shrink([&] {
      std::unique_lock lock(prefill_mu, std::try_to_lock);
      if (!lock.owns_lock()) return;
      slab.resize(1);
      shrank_during_allocation = true;
    });
    shrink.join();
    claimed = std::min(s.arena_dev_bytes, slab.size());
  });
  check(!shrank_during_allocation && claimed == 3, "construction claims every slab page it sized");
}

void calibration_clear() {
  std::array placements{std::pair{0, 9}, std::pair{1, 6}};
  std::vector<std::function<void()>> clears;
  size_t ready = 0;  // the event still points to the completed calibration pass
  flyx::cuda::clear_calibration_routes(
      placements, [&](int& counts) { clears.emplace_back([&counts] { counts = 0; }); },
      [&] { ready = clears.size(); });
  // A non-blocking stream waits only through the recorded event, then writes the first user's routes.
  for (size_t i = 0; i < ready; ++i) clears[i]();
  placements[0].second += 2;
  placements[1].second += 3;
  for (size_t i = ready; i < clears.size(); ++i) clears[i]();
  check(placements[0].second == 2 && placements[1].second == 3, "the event orders all clears before new routes");
}

void refused_unmap() {
  std::array mapped{true, true, true, true};
  constexpr int refused = 123;
  auto restore = [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) mapped[i] = true;
  };
  const int result = flyx::cuda::unmap_prefill_tail(1, mapped.size(), [&](size_t i) {
    if (i == 2) return refused;
    mapped[i] = false;
    return 0;
  }, restore);
  check(result == refused, "a refused unmap fails the shrink");
  check(mapped == std::array{true, true, true, true}, "refused shrink preserves the original mapping");
}

void refused_release() {
  std::vector<unsigned long long> kept{1, 2, 3, 4};
  std::vector<unsigned long long> released;
  flyx::cuda::reclaim_prefill_tail(kept, 1, [&](unsigned long long h) {
    if (h == 3) return false;
    released.push_back(h);
    return true;
  });
  check(kept == std::vector<unsigned long long>{1, 2, 3}, "the failed release still counts against the slab");
  check(released == std::vector<unsigned long long>{4}, "reclaim preserves the unreleased prefix in order");
  flyx::cuda::reclaim_prefill_tail(kept, 1, [&](unsigned long long h) {
    released.push_back(h);
    return true;
  });
  check(kept == std::vector<unsigned long long>{1} && released == std::vector<unsigned long long>{4, 3, 2},
        "a retry releases each unused handle once and retains the held handle");
}

}  // namespace

int main() {
  session_construction();
  calibration_clear();
  refused_unmap();
  refused_release();
  return flyx::test::finish("prefill_resources");
}
