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

void test_monotonic_order_key_ordering() {
  // Dual-copy prefix (zone 0..2) precedes single-copy protected suffix (zone 7); within a zone, order_key places
  // tail layers (higher layer index -> smaller order_key) at lower offsets than early layers.
  std::vector<SharedPoolItem> items = {
      {1, 1700000, 7, (4ull << 48) | (uint64_t(0xFFFFu - 0u) << 32)},  // blk.0 single-copy (highest offset)
      {2, 1700000, 7, (4ull << 48) | (uint64_t(0xFFFFu - 10u) << 32)}, // blk.10 single-copy
      {3, 1700000, 2, (4ull << 48) | (uint64_t(0xFFFFu - 28u) << 32)}, // blk.28 dual-copy
      {4, 1700000, 2, (4ull << 48) | (uint64_t(0xFFFFu - 39u) << 32)}, // blk.39 dual-copy
      {5, 515000000, 1, (1ull << 48)},                                  // head dual-copy
      {6, 537000000, 0, (0ull << 48)},                                  // drafter dual-copy (offset 0)
  };
  SharedPoolParams p;
  std::unordered_map<int, SharedPoolSlot> out;
  size_t end_b = 0;
  CHECK(!SharedPoolAllocator::solve(items, nullptr, p, &out, &end_b));
  verify_layout_invariants(items, out, end_b, 0);
  CHECK(out[6].offset == 0);
  CHECK(out[6].offset < out[5].offset);
  CHECK(out[5].offset < out[4].offset);
  CHECK(out[4].offset < out[3].offset);
  CHECK(out[3].offset < out[2].offset);
  CHECK(out[2].offset < out[1].offset);
}

void test_stage4_front_prefix_slide_with_min_base_bump() {
  // Reproduces Qwen4 DFlash2 stay-home short prefill: drafter parts (zone 0) at offset 0, head (zone 1) right
  // behind them, then 40 layers of dense (>32 MiB) + uniform 1.7 MiB experts (zone 2) packed tightly.
  // When min_base grows (0 -> 56 MiB -> 64 MiB) and ~60 cold experts are evicted, Stage 4 slides only the
  // front prefix instead of cold-repacking the entire pool.
  constexpr size_t kDrafterPart = size_t(86) << 20;
  constexpr size_t kHeadBytes = size_t(520) << 20;
  constexpr size_t kDenseBytes = size_t(42) << 20;
  constexpr size_t kExpBytes = 1769472;
  std::vector<SharedPoolItem> items;
  int tid = 1;
  for (int i = 0; i < 6; ++i) items.push_back({tid++, kDrafterPart, 0, uint64_t(i)});
  items.push_back({tid++, kHeadBytes, 1, 1ull << 48});
  std::vector<int> exp_tids;
  for (int l = 39; l >= 0; --l) {
    const uint64_t lkey = (4ull << 48) | (uint64_t(0xFFFFu - uint32_t(l)) << 32);
    for (int e = 0; e < 30; ++e) {
      exp_tids.push_back(tid);
      items.push_back({tid++, kExpBytes, 2, lkey | uint64_t(e)});
    }
    items.push_back({tid++, kDenseBytes, 2, lkey | (1ull << 31)});
  }

  SharedPoolParams p;
  p.granule_bytes = size_t(2) << 20;
  std::unordered_map<int, SharedPoolSlot> layout0;
  size_t end0 = 0;
  CHECK(!SharedPoolAllocator::solve(items, nullptr, p, &layout0, &end0));
  verify_layout_invariants(items, layout0, end0, 0);

  // Prompt 1: min_base = 56 MiB, evict 40 cold experts scattered across layers (strict ceiling == end0).
  std::unordered_set<int> drop1;
  for (int i = 0; i < 40; ++i) drop1.insert(exp_tids[size_t(i * 25 + 10)]);
  std::vector<SharedPoolItem> items1;
  for (const auto& it : items) {
    if (!drop1.count(it.tid)) items1.push_back(it);
  }
  p.base_offset = size_t(56) << 20;
  p.ceiling_hint = end0;
  p.max_soft_ceiling = end0;
  std::unordered_map<int, SharedPoolSlot> layout1;
  size_t end1 = 0;
  CHECK(SharedPoolAllocator::solve(items1, &layout0, p, &layout1, &end1));
  verify_layout_invariants(items1, layout1, end1, p.base_offset);
  size_t kept_same = 0;
  for (const auto& it : items1) {
    if (layout1[it.tid].offset == layout0[it.tid].offset) ++kept_same;
  }
  CHECK(double(kept_same) / double(items1.size()) > 0.90);

  // Prompt 2: min_base grows slightly (56 -> 64 MiB), 6 more cold experts evicted.
  std::unordered_set<int> drop2 = drop1;
  for (int i = 0; i < 6; ++i) drop2.insert(exp_tids[size_t(i * 150 + 5)]);
  std::vector<SharedPoolItem> items2;
  for (const auto& it : items) {
    if (!drop2.count(it.tid)) items2.push_back(it);
  }
  p.base_offset = size_t(64) << 20;
  std::unordered_map<int, SharedPoolSlot> layout2;
  size_t end2 = 0;
  CHECK(SharedPoolAllocator::solve(items2, &layout1, p, &layout2, &end2));
  verify_layout_invariants(items2, layout2, end2, p.base_offset);
  size_t kept_same2 = 0;
  for (const auto& it : items2) {
    if (layout2[it.tid].offset == layout1[it.tid].offset) ++kept_same2;
  }
  CHECK(double(kept_same2) / double(items2.size()) > 0.90);
}

}  // namespace

int main() {
  test_five_zone_cold_ordering();
  test_monotonic_order_key_ordering();
  test_cross_size_expert_swap_and_fuzz();
  test_stage4_front_prefix_slide_with_min_base_bump();
  if (g_failed) {
    std::fprintf(stderr, "shared_pool_allocator_test: %d checks failed\n", g_failed);
    return 1;
  }
  std::printf("shared_pool_allocator_test: all checks passed\n");
  return 0;
}
