// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/expert_order.h"
#include "backends/cuda/runtime/paged/gather_reserve.h"
#include "backends/cuda/runtime/paged/pageable_stage.h"
#include "backends/cuda/runtime/prefill_slab.h"
#include "backends/cuda/runtime/prefill_width.h"
#include "tests/common/check.h"

#include <algorithm>
#include <array>
#include <functional>
#include <limits>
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

// The separate gate/up reserve (backends/cuda/runtime/paged/gather_reserve.h), as a first session reads it after
// the phase=0 probe and before the phase=1 flags: measured rates, not flags, and not the prefill plan's residency.
void separate_gather_reserve() {
  using flyx::cuda::paged::separate_gather_reserve_rows;
  // (eligible, measured, r1_save, multi_save, multi_rows, fits_r1, fits_multi, planned_rows)
  check(separate_gather_reserve_rows(true, true, true, false, 8, true, false, 8) == 1,
        "a measured separate saving reserves the single row");
  check(separate_gather_reserve_rows(true, true, false, true, 8, true, true, 8) == 8,
        "a measured multi saving alone reserves the probed multi width");
  check(separate_gather_reserve_rows(true, true, true, true, 8, true, true, 16) == 8,
        "a proven multi reserves at most the probed width, not every planned row");
  check(separate_gather_reserve_rows(true, true, true, true, 8, true, true, 4) == 4,
        "a proven multi never exceeds planned rows");
  check(separate_gather_reserve_rows(true, true, true, true, 8, true, false, 8) == 1,
        "a multi that does not fit the scratch falls back to the single row");
  check(separate_gather_reserve_rows(true, true, false, false, 8, true, false, 8) == 0,
        "measured with no saving reserves nothing");
  check(separate_gather_reserve_rows(true, false, false, false, 8, true, false, 8) == 1,
        "unmeasured until phase=1 reserves the single row only");
  check(separate_gather_reserve_rows(true, false, false, false, 8, true, false, 1) == 1,
        "the unmeasured single row fits a one-row plan");
  check(separate_gather_reserve_rows(false, true, true, true, 8, true, true, 8) == 0,
        "a structurally ineligible separate layer reserves nothing");
  check(separate_gather_reserve_rows(true, true, true, true, 8, false, true, 8) == 0,
        "copies past the reserved scratch reserve nothing");
  check(separate_gather_reserve_rows(true, true, true, true, 8, true, true, 0) == 0,
        "no planned rows reserve nothing");
}

// seq_size's dry build and the live build take the same gather_rows: build_sequence (prefill_width.h) copies the
// probe's reserve into the live sequence before its build, whose own reserve step then keeps it.
// After the decode publish the flags are the reserve (gather_reserve.h published_gather_reserve_rows): a layer the
// flags left off reserves nothing even where its class's measured rates would have reserved the multi width.
void published_gather_reserve() {
  using flyx::cuda::paged::published_gather_reserve_rows;
  using flyx::cuda::paged::separate_gather_reserve_rows;
  check(separate_gather_reserve_rows(true, true, true, true, 8, true, true, 8) == 8 &&
            published_gather_reserve_rows(false, false, 8) == 0,
        "published flags off: no reserve, though the rates alone would reserve 8 rows");
  check(published_gather_reserve_rows(true, false, 8) == 1, "published r1 only: the single row");
  check(published_gather_reserve_rows(true, true, 8) == 8 && published_gather_reserve_rows(false, true, 3) == 3,
        "published multi: the planned rows");
  check(published_gather_reserve_rows(true, true, 0) == 0 && published_gather_reserve_rows(true, false, -1) == 0,
        "no planned rows: nothing, flags or not");
}

// A decode round's pageable expert stage (pageable_stage.h): the packing, a layer's bound for a round's pairs, and the
// capacity that reuses what it holds and grows once to the bound, never to the model's whole pageable set.
void pageable_stage() {
  using namespace flyx::cuda::paged;
  check(pageable_stage_next(0, 300) == 300 && pageable_stage_next(300, 1000) == 1512 &&
            pageable_stage_next(1512, 256) == 1792,
        "stage: each group at the next 256-byte boundary");
  const std::vector<size_t> slabs{300, 1000, 256, 5000};
  check(pageable_stage_bound(slabs, 0) == 0 && pageable_stage_bound({}, 8) == 0 && pageable_stage_bound(slabs, -1) == 0,
        "bound: no pairs or no pageable group: nothing");
  check(pageable_stage_bound(slabs, 1) == 5120, "bound: one pair, the largest group only");
  check(pageable_stage_bound(slabs, 2) == 5120 + 1024, "bound: two pairs, the two largest groups");
  check(pageable_stage_bound(slabs, 4) == 5120 + 1024 + 512 + 256 && pageable_stage_bound(slabs, 64) == 6912,
        "bound: pairs past the groups take every pageable group once");
  // Every routing of up to `pairs` distinct groups, in every order, packs within the bound.
  for (int pairs = 1; pairs <= 4; ++pairs) {
    const size_t bound = pageable_stage_bound(slabs, pairs);
    size_t most = 0;
    for (unsigned mask = 1; mask < 16; ++mask) {
      std::vector<size_t> pick;
      for (unsigned i = 0; i < 4; ++i)
        if (mask & (1u << i)) pick.push_back(slabs[i]);
      if (int(pick.size()) > pairs) continue;
      std::sort(pick.begin(), pick.end());
      do {
        size_t end = 0;
        for (const size_t b : pick) end = pageable_stage_next(end, b);
        most = std::max(most, end);
      } while (std::next_permutation(pick.begin(), pick.end()));
    }
    check(most <= bound && bound - most < 256, "bound: every routing order packs within it, tight to a boundary");
  }
  // A layer of 64 one-MiB pageable groups: a round of 8 pairs holds 8 MiB, not the layer's 64.
  const std::vector<size_t> layer(64, size_t(1) << 20);
  check(pageable_stage_bound(layer, 8) == size_t(8) << 20, "bound: the round's pairs, not the layer's whole set");
  const size_t big = std::numeric_limits<size_t>::max() - 10;
  check(pageable_stage_bound({big, big}, 2) == std::numeric_limits<size_t>::max(), "bound: saturates, never wraps");
  // Capacity: reuse while a round fits; one growth straight to the bound for a wider round.
  check(pageable_stage_capacity(10000, 6000, 20000) == 10000, "capacity: a round that fits reuses the buffer");
  check(pageable_stage_capacity(0, 0, 0) == 0, "capacity: nothing staged, nothing held");
  size_t held = 0;
  int growths = 0;
  for (const size_t need : {size_t(1512), size_t(300), size_t(6144), size_t(5120), size_t(1024)}) {
    const size_t next = pageable_stage_capacity(held, need, pageable_stage_bound(slabs, 2));
    growths += int(next != held);
    held = next;
    check(held >= need, "capacity: never less than the round packs");
  }
  check(growths == 1 && held == 6144, "capacity: one growth to the two-pair bound, then reuse");
  check(pageable_stage_capacity(6144, 6912, pageable_stage_bound(slabs, 4)) == 6912,
        "capacity: a wider round grows once more, to its own bound");
}

void gather_rows_probe_to_live() {
  struct Seq {
    struct {
      int gather_rows = -1;
    } own;
    size_t arena_dev_bytes = 0, arena_host_bytes = 0;
  };
  for (const int want : {1, 4}) {
    Seq probe, seq;
    std::mutex prefill_mu;
    int live_saw = -1;
    flyx::cuda::build_sequence(prefill_mu, probe, seq, [&](Seq& s) {
      if (&s == &probe) {
        s.own.gather_rows = want;  // the dry build's reserve (max_paged_gather_rows)
        return;
      }
      live_saw = s.own.gather_rows;
    });
    check(probe.own.gather_rows == want && live_saw == want && seq.own.gather_rows == want,
          "the live build inherits the dry build's gather reserve");
  }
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
  separate_gather_reserve();
  published_gather_reserve();
  pageable_stage();
  gather_rows_probe_to_live();
  calibration_clear();
  refused_unmap();
  refused_release();
  return flyx::test::finish("prefill_resources");
}
