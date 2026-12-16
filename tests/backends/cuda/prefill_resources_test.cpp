// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/device_budget.h"
#include "backends/cuda/runtime/offload/expert_order.h"
#include "backends/cuda/runtime/paged/gather_reserve.h"
#include "backends/cuda/runtime/paged/pageable_stage.h"
#include "backends/cuda/runtime/prefill_width.h"
#include "tests/common/check.h"

#include <algorithm>
#include <array>
#include <cstdint>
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

// A session arena allocated beside PagedRuntime's DevicePool (backends/cuda/runtime/device_budget.h): the pool's idle
// granules go back to the driver only under pressure, only as many as the arena lacks, and only when that makes it fit.
void arena_idle_reclaim() {
  using flyx::cuda::idle_reclaim_bytes;
  using flyx::cuda::reclaim_idle_for;
  constexpr size_t kMiB = size_t(1) << 20, kGran = 2 * kMiB;

  check(idle_reclaim_bytes(300 * kMiB, 300 * kMiB, 800 * kMiB, kGran) == 0 &&
            idle_reclaim_bytes(100 * kMiB, 900 * kMiB, 800 * kMiB, kGran) == 0,
        "no pressure: the arena fits beside the spare room, nothing is reclaimed");
  check(idle_reclaim_bytes(300 * kMiB, 0, 0, kGran) == 0, "nothing idle: nothing to reclaim");
  check(idle_reclaim_bytes(301 * kMiB, 100 * kMiB, 800 * kMiB, kGran) == 202 * kMiB,
        "pressure: the 201 MiB shortfall, rounded up to whole granules");
  check(idle_reclaim_bytes(300 * kMiB, 100 * kMiB, 200 * kMiB, kGran) == 200 * kMiB,
        "a shortfall equal to the idle bytes takes them all");
  check(idle_reclaim_bytes(300 * kMiB, 100 * kMiB, 198 * kMiB, kGran) == 0,
        "idle bytes that cannot make it fit stay warm (the allocation is refused either way)");
  check(idle_reclaim_bytes(SIZE_MAX, SIZE_MAX - 1, 4 * kMiB, kGran) == kGran, "a byte short near the top: one granule");

  struct FakePool {
    size_t idle = 0, gran = kGran, trimmed_to = SIZE_MAX;
    int trims = 0;
    size_t free_bytes() const { return idle; }
    size_t granule() const { return gran; }
    void trim(size_t target) {
      ++trims;
      trimmed_to = target;
      idle = std::min(idle, target);
    }
  };
  int queries = 0;
  const auto spare_of = [&queries](size_t spare) {
    return [&queries, spare] {
      ++queries;
      return spare;
    };
  };

  FakePool empty;
  check(reclaim_idle_for(empty, 512 * kMiB, spare_of(0)) == 0 && empty.trims == 0 && queries == 0,
        "an empty pool costs no device query and no trim");
  FakePool warm{800 * kMiB};
  check(reclaim_idle_for(warm, 0, spare_of(0)) == 0 && queries == 0, "a zero-byte arena costs no device query");
  check(reclaim_idle_for(warm, 256 * kMiB, spare_of(1024 * kMiB)) == 0 && warm.trims == 0 &&
            warm.idle == 800 * kMiB && queries == 1,
        "no pressure: one query, the pool stays warm");
  check(reclaim_idle_for(warm, 512 * kMiB, spare_of(100 * kMiB)) == 412 * kMiB && warm.trims == 1 &&
            warm.trimmed_to == 388 * kMiB && warm.idle == 388 * kMiB,
        "pressure: only the 412 MiB the arena lacks leave the pool, the rest stays idle");
  check(reclaim_idle_for(warm, 512 * kMiB, spare_of(512 * kMiB)) == 0 && warm.trims == 1,
        "once it fits (the released room in spare), a second arena takes nothing more");
  check(reclaim_idle_for(warm, 1024 * kMiB, spare_of(0)) == 0 && warm.trims == 1 && warm.idle == 388 * kMiB,
        "a shortfall past every idle byte keeps the pool warm");
  bool refused = false;
  try {
    reclaim_idle_for(warm, 300 * kMiB, spare_of(100 * kMiB), 190 * kMiB);
  } catch (const flyx::cuda::OutOfDeviceMemory&) {
    refused = true;
  }
  check(refused && warm.trims == 1 && warm.idle == 388 * kMiB, "a deferred loan and arena cannot spend the same page");
  check(reclaim_idle_for(warm, 300 * kMiB, spare_of(100 * kMiB), 188 * kMiB) == 200 * kMiB &&
            warm.idle == 188 * kMiB, "an exact fit preserves the deferred loan");
}

void shared_device_budget() {
  using flyx::cuda::DeviceBudget;
  using flyx::cuda::active_device_limit;
  const DeviceBudget b{active_device_limit(64, 32, 23), 12, 6};
  check(b.fits() && b.arena_target(32, 2) == 16, "retention can use only two additional whole pages");
  check(b.idle_target(22, 16, 10, 2, true) == 0, "retained mappings consumed the warm-page budget");
  check(b.idle_target(18, 12, 10, 2, true) == 4, "compact mappings leave room for warm pages");
  check(b.idle_target(20, 12, 10, 2, true) == 2, "extra active loans reduce warm room");
  check(b.idle_target(14, 12, 0, 2, false) == 4, "keep a pass's still-unmapped workspace");
  check(b.idle_target(14, 12, 10, 2, true) == 8, "warm and mandatory idle pages share one cap");
  check(!DeviceBudget{active_device_limit(64, 17, 32), 12, 6}.fits(), "a mandatory peak above live room is refused");
  check(active_device_limit(64, 0, 0) == 0 && active_device_limit(64, SIZE_MAX, 0) == 64,
        "a live zero is binding and an absent plan ceiling still honors the pool cap");
  check(!DeviceBudget{SIZE_MAX, SIZE_MAX, 1}.fits(), "mandatory byte overflow cannot grant room");
}

}  // namespace

int main() {
  session_construction();
  separate_gather_reserve();
  published_gather_reserve();
  pageable_stage();
  gather_rows_probe_to_live();
  calibration_clear();
  arena_idle_reclaim();
  shared_device_budget();
  return flyx::test::finish("prefill_resources");
}
