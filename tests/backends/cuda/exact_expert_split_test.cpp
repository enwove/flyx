// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/exact_expert_split.h"
#include "backends/cuda/runtime/offload/expert_order.h"

#include <array>
#include <string>

#include "tests/common/check.h"

int main() {
  using flyx::cuda::exact_expert_hot;
  using flyx::cuda::exact_mapped_expert_count;
  using flyx::test::check;

  flyx_backend_api earlier{};
  earlier.abi_version = 90;
  earlier.struct_size = uint32_t(offsetof(flyx_backend_api, router_hits) + sizeof(earlier.router_hits));
  check(flyx_backend_abi_compatible(&earlier) && !flyx_backend_has_exact_load(&earlier),
        "the exact-load tail is optional for existing ABI 90 tables");

  std::array<flyx_block, 4> blocks{};
  for (int layer = 0; layer < 2; ++layer) {
    blocks[2 * layer].kind = FLYX_BLOCK_ATTN;
    auto& block = blocks[2 * layer + 1];
    block.kind = FLYX_BLOCK_MOE;
    block.moe.n_experts = 8;
    block.moe.top_k = 2;
    block.moe.gate_up = 2 * layer;
    block.moe.down = 2 * layer + 1;
  }
  flyx_model_desc desc{};
  desc.blocks = blocks.data();
  desc.n_blocks = int(blocks.size());
  desc.n_weights = 4;

  constexpr size_t granule = 65536;
  check(exact_mapped_expert_count(8, 7, granule, granule), "seven mapped experts fit page-aligned strides");
  check(exact_expert_hot(desc, std::array<int32_t, 2>{7, 7}) == std::vector<int>{7, 7, 7, 7},
        "CUDA plan keeps one cold expert in each layer instead of redistributing the two");
  check(exact_expert_hot(desc, std::array<int32_t, 2>{6, 8}) == std::vector<int>{6, 6, 8, 8},
        "CUDA plan honors an explicit nonuniform split");

  std::array<flyx::cuda::ExpertOrder, 2> order{flyx::cuda::ExpertOrder(8), flyx::cuda::ExpertOrder(8)};
  order[0].scores = {18, 12, 17, 16, 13, 15, 14, 11};
  order[1].scores = {3, 7, 1, 6, 2, 4, 5, 8};
  const std::array<flyx::cuda::ExpertProfileLayer, 2> profile{{
      {order[0].scores, granule, 7}, {order[1].scores, granule, 7}}};
  const auto exact = flyx::cuda::rank_profile_residency(profile, 14 * granule, true);
  check(exact == std::vector<size_t>{7, 7}, "exact warm profile keeps seven resident experts in each layer");
  for (size_t layer = 0; layer < order.size(); ++layer) {
    auto& experts = order[layer];
    experts.update(int(exact[layer]), experts.scores.data(), [](int, int) {}, true);
  }
  check(order[0].id.back() == 7 && order[1].id.back() == 2 && order[1].slot[7] < 7,
        "exact warm profile places the top seven of each layer in its resident slots");
  check(flyx::cuda::rank_profile_residency(profile, 14 * granule, false) == std::vector<size_t>{8, 6},
        "legacy warm profile still allocates the budget across layers");

  check(!exact_mapped_expert_count(8, 7, granule / 2, granule), "an unaligned partial split refuses preflight");
  bool refused = false;
  try {
    exact_expert_hot(desc, std::array<int32_t, 2>{9, 7});
  } catch (const std::runtime_error&) {
    refused = true;
  }
  check(refused, "an out-of-range per-layer expert count refuses");

  // A per-layer exact request lands on the quoted count or moves no page. Two expert shapes as in the Inkling file:
  // an NVFP4 layer (2,654,208-byte widest plane) and a Q8_0 layer (5,570,560-byte), 128 experts, 2 MiB pages.
  {
    using flyx::cuda::exact_plane_device_pages;
    using flyx::cuda::leading_resident_experts;
    using flyx::cuda::mapped_layer_resident_slots;
    using flyx::cuda::plane_wanted_pages;
    constexpr size_t page = size_t(2) << 20, experts = 128;
    struct Shape {
      const char* name;
      size_t widest, narrow;
      size_t quantum;
    };
    for (const Shape shape : {Shape{"NVFP4", 2654208, 1327104, 64}, Shape{"Q8_0", 5570560, 2818048, 32}}) {
      size_t quantum = 0;
      for (size_t c = 1; c < experts && !quantum; ++c)
        if (exact_mapped_expert_count(experts, c, shape.widest, page)) quantum = c;
      check(quantum == shape.quantum, std::string(shape.name) + " layer: the smallest count ending on a page is " +
                                          std::to_string(shape.quantum) + ", read from the layer's own strides");
      const size_t total[2] = {(experts * shape.widest + page - 1) / page, (experts * shape.narrow + page - 1) / page};
      const size_t strides[2] = {shape.widest, shape.narrow};
      // The request's pages by the formula, plane by plane.
      auto lands_on = [&](size_t want) {
        size_t pages[2];
        for (int i = 0; i < 2; ++i)
          pages[i] = exact_plane_device_pages(total[i], strides[i], shape.widest, experts, want, page);
        return leading_resident_experts(pages, strides, experts, page);
      };
      check(lands_on(shape.quantum) == shape.quantum && lands_on(2 * shape.quantum) == 2 * shape.quantum &&
                lands_on(experts) == experts && lands_on(0) == 0,
            std::string(shape.name) + " layer: aligned counts land on exactly the quoted experts");
      check(lands_on(shape.quantum / 2) != shape.quantum / 2,
            std::string(shape.name) + " layer: half a quantum lands elsewhere, so it is refused before a page moves");

      for (int plane = 0; plane < 2; ++plane) {
        const size_t home = total[plane];
        const size_t away = exact_plane_device_pages(home, strides[plane], shape.widest, experts, shape.quantum, page);
        std::vector<uint8_t> resident(home, 1);
        for (const size_t pg : flyx::cuda::exact_plane_move_order(home, away)) resident[pg] = 0;
        check(std::count(resident.begin(), resident.end(), 1) == away &&
                  std::all_of(resident.begin(), resident.begin() + away, [](uint8_t on_device) { return on_device; }),
              std::string(shape.name) + " layer: the loan keeps the same leading slots in each plane");
        const auto restore = flyx::cuda::exact_plane_move_order(away, home);
        check(std::is_sorted(restore.begin(), restore.end()), "a partial return restores the leading pages first");
        for (const size_t pg : restore) resident[pg] = 1;
        check(std::all_of(resident.begin(), resident.end(), [](uint8_t on_device) { return on_device; }),
              std::string(shape.name) + " layer: the return restores every page");
      }

      // The drift of the 5070 Ti run: pages left where an earlier change stopped (26 experts' worth) while the split the
      // pages were last set to names the full count. The formula's difference moves nothing and lands on 26; naming the
      // pages outright lands on the quote.
      const size_t quoted = 2 * shape.quantum;
      size_t held[2], relative[2], exact[2];
      for (int i = 0; i < 2; ++i) {
        held[i] = (26 * strides[i] + page - 1) / page;
        const size_t formula = exact_plane_device_pages(total[i], strides[i], shape.widest, experts, quoted, page);
        relative[i] = size_t(plane_wanted_pages(false, formula, formula, held[i], 0, 0));
        exact[i] = size_t(plane_wanted_pages(true, formula, formula, held[i], 0, 0));
      }
      check(leading_resident_experts(relative, strides, experts, page) < quoted,
            std::string(shape.name) + " layer: a plane that drifted below its formula stays below it when moved by difference");
      check(leading_resident_experts(exact, strides, experts, page) == quoted,
            std::string(shape.name) + " layer: the exact request names its pages and lands on the quoted " +
                std::to_string(quoted));
    }
    check(mapped_layer_resident_slots(5570560, experts, 32, page) == 32, "Q8_0 slots at one quantum");
  }

  // Unit-scoped (D, T) router_hits: counts MUST stay scoped to the active residency unit
  // and never leak or get reclassified across residency changes.
  {
    flyx::cuda::RouterHitUnitTracker tracker(4);
    const std::vector<int> slots = {0, 1, 2, 3};
    std::vector<uint8_t> res1 = {1, 1, 0, 0};  // experts 0,1 resident; 2,3 cold
    check(!tracker.on_residency_published(res1), "initial residency publish starts unit epoch cleanly");
    check(!tracker.on_residency_published(res1), "publishing identical residency preserves active unit");

    const uint32_t live1_a[4] = {10, 20, 3, 0};
    const uint32_t live1_b[4] = {90, 0, 4, 0};
    uint64_t d = 99, t = 99;
    std::array<uint64_t, 4> per{};
    check(tracker.summarize(
              slots, live1_a, live1_b, [&](size_t s) { return res1[s] != 0; }, &d, &t, per.data(), 4) == 0,
          "router_hits summarize succeeds for epoch 1");
    check(d == 1 && t == 7 && per[0] == 100 && per[2] == 7 && per[3] == 0,
          "epoch 1 reports only active-unit cold distinct/rows (D=1, T=7)");

    // Drain counts into unit_hits and add more cold hits in the same unit.
    for (size_t e = 0; e < 4; ++e) tracker.record_drained(e, uint64_t(live1_a[e]) + live1_b[e]);
    const uint32_t live1_more[4] = {0, 0, 0, 5};
    check(tracker.summarize(
              slots, live1_more, nullptr, [&](size_t s) { return res1[s] != 0; }, &d, &t, per.data(), 4) == 0,
          "router_hits summarize succeeds after drain in same unit");
    check(d == 2 && t == 12 && per[0] == 100 && per[2] == 7 && per[3] == 5,
          "drained + live in same unit yields D=2, T=12");

    // Residency changes: evict expert 0 to cold, promote expert 2 to resident.
    // Even if resident count stays identical, expert 0's previous 100 hits MUST NOT be
    // reclassified as cold under the new residency.
    std::vector<uint8_t> res2 = {0, 1, 1, 0};
    check(tracker.on_residency_published(res2), "residency change resets unit counters");
    check(tracker.summarize(
              slots, nullptr, nullptr, [&](size_t s) { return res2[s] != 0; }, &d, &t, per.data(), 4) == 0,
          "router_hits summarize succeeds immediately after residency reset");
    check(d == 0 && t == 0 && per == std::array<uint64_t, 4>{0, 0, 0, 0},
          "residency change zeros (D, T) and per_expert without leaking or reclassifying prior hits");

    // New hits in epoch 2 accumulate only within epoch 2.
    const uint32_t live2[4] = {6, 4, 2, 0};
    check(tracker.summarize(
              slots, live2, nullptr, [&](size_t s) { return res2[s] != 0; }, &d, &t, per.data(), 4) == 0,
          "router_hits summarize succeeds in epoch 2");
    check(d == 1 && t == 6 && per == std::array<uint64_t, 4>{6, 4, 2, 0},
          "epoch 2 (D, T) counts only new hits on newly cold expert 0");

    // Also verify baseline subtraction when device counters were not zeroed at transition.
    std::vector<uint8_t> res3 = {1, 0, 1, 0};
    std::vector<uint64_t> unzeroed_live = {6, 4, 2, 0};
    check(tracker.on_residency_published(res3, &unzeroed_live), "baseline snapshot recorded on transition");
    const uint32_t live3[4] = {6, 9, 2, 3};  // deltas: {0, 5, 0, 3}; both cold (1 and 3)
    check(tracker.summarize(
              slots, live3, nullptr, [&](size_t s) { return res3[s] != 0; }, &d, &t, per.data(), 4) == 0,
          "router_hits summarize succeeds with baseline delta");
    check(d == 2 && t == 8 && per == std::array<uint64_t, 4>{0, 5, 0, 3},
          "baseline subtraction isolates epoch 3 delta (D=2, T=8)");
    // Regression (Blocking 3): keep legacy monotonic device/recorded counters intact across
    // residency transitions (12 pre-move + 3 post-move => decode reads 15, delta = 3, no uint32 wrap)
    // while RouterHitUnitTracker isolates only the post-move +3 in (D, T) via baseline subtraction.
    {
      flyx::cuda::RouterHitUnitTracker tracker2(4);
      std::vector<uint8_t> init_res = {1, 1, 0, 0};
      check(!tracker2.on_residency_published(init_res), "initial baseline tracker publish starts epoch");
      std::array<uint32_t, 4> legacy_recorded = {0, 0, 12, 0};
      std::array<uint32_t, 4> device_decode = {0, 0, 12, 0};

      // Residency transition happens while h.device is NOT zeroed.
      std::vector<uint8_t> moved_res = {1, 0, 0, 1};
      check(tracker2.needs_residency_reset(moved_res), "residency change triggers baseline snapshot");
      std::vector<uint64_t> baseline_snapshot(4, 0);
      for (size_t e = 0; e < 4; ++e) baseline_snapshot[e] = device_decode[e];
      check(tracker2.on_residency_published(moved_res, &baseline_snapshot),
            "on_residency_published captures monotonic baseline without zeroing device counters");

      // Post-move decode adds 3 hits to expert 2 (resident=0) and 2 hits to expert 1 (now cold).
      device_decode[2] += 3;
      device_decode[1] += 2;
      const uint32_t delta2 = device_decode[2] - legacy_recorded[2];
      check(delta2 == 3u, "legacy record_decode delta stays exact (15 - 12 == 3, no uint32 underflow)");
      legacy_recorded = device_decode;

      uint64_t d2 = 99, t2 = 99;
      std::array<uint64_t, 4> per2{};
      check(tracker2.summarize(
                slots, nullptr, device_decode.data(), [&](size_t s) { return moved_res[s] != 0; }, &d2, &t2, per2.data(),
                4) == 0,
            "router_hits summarize succeeds with unzeroed monotonic device counters");
      check(d2 == 2 && t2 == 5 && per2 == std::array<uint64_t, 4>{0, 2, 3, 0},
            "unit-scoped (D, T) counts only post-move (+2, +3) hits");
    }
  }

  return flyx::test::finish("exact_expert_split_host");
}
