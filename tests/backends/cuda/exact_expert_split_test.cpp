// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/exact_expert_split.h"
#include "backends/cuda/runtime/offload/expert_order.h"

#include <array>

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
  return flyx::test::finish("exact_expert_split_host");
}
