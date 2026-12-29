// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// How many K/V layers leave pinned host memory, and which (backends/cuda/runtime/spill_split.h).  No GPU.
#include "backends/cuda/runtime/spill_split.h"

#include <algorithm>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "tests/common/check.h"

using flyx::test::check;
using flyx::cuda::fewest_spilled;
using flyx::cuda::SpillBytes;
using flyx::cuda::spills_at;

namespace {

std::vector<int> spilled_layers(int layers, int count) {
  std::vector<int> out;
  for (int i = 0; i < layers; ++i)
    if (spills_at(i, layers, count)) out.push_back(i);
  return out;
}

// As many layers as asked, no two gaps between them more than a layer apart.
void spread_evenly() {
  bool counts = true, even = true;
  for (int layers = 1; layers <= 70; ++layers) {
    for (int count = -1; count <= layers + 2; ++count) {
      const std::vector<int> at = spilled_layers(layers, count);
      counts = counts && int(at.size()) == std::clamp(count, 0, layers);
      int least = layers, most = 0;
      for (size_t i = 1; i < at.size(); ++i) {
        least = std::min(least, at[i] - at[i - 1]);
        most = std::max(most, at[i] - at[i - 1]);
      }
      even = even && (at.size() < 3 || most - least <= 1);
    }
  }
  check(counts, "spread: exactly as many layers spill as asked, none below 0, every one past all");
  check(even, "spread: the gaps between them differ by a layer at most");
}

uint64_t pinned_bytes(const std::vector<SpillBytes>& layers, uint64_t always, uint64_t gather, int count) {
  uint64_t bytes = always;
  const std::vector<int> spilled = spilled_layers(int(layers.size()), count);
  for (size_t i = 0; i < layers.size(); ++i) {
    const bool out = std::find(spilled.begin(), spilled.end(), int(i)) != spilled.end();
    bytes += out ? layers[i].drain : layers[i].pinned;
  }
  return spilled.empty() ? bytes : bytes + gather;
}

void fewest_that_fit(std::mt19937_64& rng) {
  bool fits = true, fewest = true, whole = true;
  int none = 0, some = 0, all = 0;
  for (int round = 0; round < 20000; ++round) {
    std::vector<SpillBytes> layers(rng() % 12);
    for (SpillBytes& l : layers)
      if (rng() % 5) l = {rng() % 1000, rng() % (rng() % 3 ? 100 : 1500)};
    const uint64_t always = rng() % 500, gather = rng() % 400, budget = rng() % 6000;
    const int n = int(layers.size()), count = fewest_spilled(layers, always, gather, budget);
    bool any = false;
    for (int c = 0; c <= n; ++c) any = any || pinned_bytes(layers, always, gather, c) <= budget;
    whole = whole && (any || count == n);
    fits = fits && (!any || pinned_bytes(layers, always, gather, count) <= budget);
    for (int c = 0; c < count; ++c) fewest = fewest && pinned_bytes(layers, always, gather, c) > budget;
    ++(count == 0 ? none : count == n ? all : some);
  }
  check(fits, "split: the layers it spills bring the session within its budget where any number does");
  check(fewest, "split: no smaller number does");
  check(whole, "split: every layer spills where no number fits");
  check(none > 1000 && some > 1000 && all > 1000, "split: the random budgets meet all three answers");
}

void gather_counts_once_a_layer_spills() {
  const std::vector<SpillBytes> layers = {{100, 10}, {100, 10}, {100, 10}, {100, 10}};
  check(fewest_spilled(layers, 50, 200, 450) == 0, "gather: nothing spills, no gather is pinned");
  check(fewest_spilled(layers, 50, 200, 449) == 3, "gather: a byte short, the spilled layers pay for it first");
  check(fewest_spilled({}, 50, 200, 10) == 0, "gather: no layers, none spill");
}

}  // namespace

int main() {
  std::mt19937_64 rng(20261228);
  spread_evenly();
  fewest_that_fit(rng);
  gather_counts_once_a_layer_spills();
  return flyx::test::finish("spill_split_test");
}
