// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure-CPU unit and deterministic fuzz tests for SharedPoolAllocator (Class 4, zero CUDA).
#include "backends/cuda/runtime/paged/shared_pool_allocator.h"

#include <algorithm>
#include <cstdio>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

int g_failed = 0;
#define CHECK(cond)                                                                                     \
  do {                                                                                                  \
    if (!(cond)) {                                                                                      \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                              \
      ++g_failed;                                                                                       \
    }                                                                                                   \
  } while (0)

using namespace flyx::cuda::paged;

void verify_layout_invariants(const std::vector<SharedPoolItem>& items,
                              const std::unordered_map<int, SharedPoolSlot>& layout, size_t end_bytes,
                              size_t base_offset) {
  CHECK(layout.size() == items.size());
  std::vector<SharedPoolSlot> sorted;
  sorted.reserve(layout.size());
  for (const auto& it : items) {
    const auto f = layout.find(it.tid);
    CHECK(f != layout.end());
    if (f == layout.end()) continue;
    CHECK(f->second.tid == it.tid);
    CHECK(f->second.bytes == it.bytes);
    CHECK((f->second.offset & 255u) == 0);
    CHECK(f->second.offset >= base_offset);
    CHECK(f->second.offset + f->second.bytes <= end_bytes);
    sorted.push_back(f->second);
  }
  std::sort(sorted.begin(), sorted.end(), [](const SharedPoolSlot& a, const SharedPoolSlot& b) {
    return a.offset < b.offset;
  });
  for (size_t i = 1; i < sorted.size(); ++i) {
    CHECK(sorted[i - 1].offset + sorted[i - 1].bytes <= sorted[i].offset);
  }
}

void test_five_zone_cold_ordering() {
  std::vector<SharedPoolItem> items = {
      {10, 4480000, 4},   // core expert
      {11, 8460000, 2},   // coda expert
      {12, 30000000, 3},  // shared dense/head
      {13, 64000000, 1},  // kv/state
      {14, 260000000, 0}, // drafter
  };
  SharedPoolParams p;
  std::unordered_map<int, SharedPoolSlot> out;
  size_t end_b = 0;
  const bool inplace = SharedPoolAllocator::solve(items, nullptr, p, &out, &end_b);
  CHECK(!inplace);
  verify_layout_invariants(items, out, end_b, 0);
  CHECK(out[14].offset < out[13].offset);
  CHECK(out[13].offset < out[11].offset);
  CHECK(out[11].offset < out[12].offset);
  CHECK(out[12].offset < out[10].offset);
}

void test_cross_size_expert_swap_and_fuzz() {
  // Realistic Inkling-2-Mini decode pool: 1 drafter + 26 dense + 120 coda (8.46 MiB) + 800 core (4.48 MiB).
  constexpr size_t kCodaBytes = 8460288;
  constexpr size_t kCoreBytes = 4478984;
  constexpr size_t kDenseBytes = 29837184;
  constexpr size_t kDrafterBytes = 265000000;

  std::vector<SharedPoolItem> active;
  int next_tid = 1;
  active.push_back({next_tid++, kDrafterBytes, 0});
  for (int i = 0; i < 26; ++i) active.push_back({next_tid++, kDenseBytes, 3});
  std::vector<int> coda_pool, core_pool;
  for (int i = 0; i < 240; ++i) coda_pool.push_back(next_tid++);
  for (int i = 0; i < 1600; ++i) core_pool.push_back(next_tid++);

  std::unordered_set<int> cur_coda(coda_pool.begin(), coda_pool.begin() + 120);
  std::unordered_set<int> cur_core(core_pool.begin(), core_pool.begin() + 800);

  auto build_items = [&]() {
    std::vector<SharedPoolItem> res = active;
    for (int id : cur_coda) res.push_back({id, kCodaBytes, 2});
    for (int id : cur_core) res.push_back({id, kCoreBytes, 4});
    return res;
  };

  SharedPoolParams params;
  params.granule_bytes = size_t(2) << 20;
  std::unordered_map<int, SharedPoolSlot> prev;
  size_t end_b = 0;
  auto items = build_items();
  CHECK(!SharedPoolAllocator::solve(items, nullptr, params, &prev, &end_b));
  verify_layout_invariants(items, prev, end_b, 0);
  params.ceiling_hint = end_b;

  // Deterministic 50-step fuzz of mixed same-size + cross-size heat swaps (coda <-> ~2x core).
  std::mt19937 rng(42);
  size_t total_kept_unchanged = 0;
  size_t total_eligible_keep = 0;
  for (int step = 0; step < 50; ++step) {
    // Evict 4..10 coda & 15..40 core, replace with matching total byte budget (+- 1 core).
    const int drop_coda = int(rng() % 7) + 4;
    const int add_coda = std::max(0, drop_coda + (int(rng() % 5) - 2));
    const int drop_core = int(rng() % 25) + 15;
    const int byte_delta_coda = (drop_coda - add_coda) * int(kCodaBytes);
    const int add_core = std::max(0, drop_core + byte_delta_coda / int(kCoreBytes));

    std::vector<int> live_coda(cur_coda.begin(), cur_coda.end());
    std::vector<int> live_core(cur_core.begin(), cur_core.end());
    std::shuffle(live_coda.begin(), live_coda.end(), rng);
    std::shuffle(live_core.begin(), live_core.end(), rng);
    for (int i = 0; i < drop_coda && i < int(live_coda.size()); ++i) cur_coda.erase(live_coda[size_t(i)]);
    for (int i = 0; i < drop_core && i < int(live_core.size()); ++i) cur_core.erase(live_core[size_t(i)]);

    std::vector<int> free_coda, free_core;
    for (int id : coda_pool)
      if (!cur_coda.count(id)) free_coda.push_back(id);
    for (int id : core_pool)
      if (!cur_core.count(id)) free_core.push_back(id);
    std::shuffle(free_coda.begin(), free_coda.end(), rng);
    std::shuffle(free_core.begin(), free_core.end(), rng);
    for (int i = 0; i < add_coda && i < int(free_coda.size()); ++i) cur_coda.insert(free_coda[size_t(i)]);
    for (int i = 0; i < add_core && i < int(free_core.size()); ++i) cur_core.insert(free_core[size_t(i)]);

    items = build_items();
    std::unordered_map<int, SharedPoolSlot> next;
    size_t next_end = 0;
    const bool inplace = SharedPoolAllocator::solve(items, &prev, params, &next, &next_end);
    CHECK(inplace);
    verify_layout_invariants(items, next, next_end, 0);

    // Every shared dense/drafter slab must remain untouched!
    for (const auto& a : active) {
      CHECK(next[a.tid].offset == prev[a.tid].offset);
    }
    for (const auto& it : items) {
      const auto pit = prev.find(it.tid);
      if (pit != prev.end()) {
        ++total_eligible_keep;
        if (next[it.tid].offset == pit->second.offset) ++total_kept_unchanged;
      }
    }
    prev = std::move(next);
    params.ceiling_hint = std::max(params.ceiling_hint, next_end);
  }
  const double keep_ratio = double(total_kept_unchanged) / double(std::max<size_t>(total_eligible_keep, 1));
  CHECK(keep_ratio > 0.96);
}

}  // namespace

int main() {
  test_five_zone_cold_ordering();
  test_cross_size_expert_swap_and_fuzz();
  if (g_failed) {
    std::fprintf(stderr, "shared_pool_allocator_test: %d checks failed\n", g_failed);
    return 1;
  }
  std::printf("shared_pool_allocator_test: all checks passed\n");
  return 0;
}
