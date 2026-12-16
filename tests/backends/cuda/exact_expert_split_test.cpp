// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/exact_expert_split.h"

#include <array>
#include <string>

#include "tests/common/check.h"

int main() {
  using flyx::cuda::exact_expert_hot;
  using flyx::cuda::exact_mapped_expert_count;
  using flyx::test::check;

  flyx_backend_api without{};
  without.abi_version = FLYX_BACKEND_ABI_VERSION;
  without.struct_size = uint32_t(sizeof(without));
  check(flyx_backend_abi_compatible(&without), "current ABI table is compatible");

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

  check(!exact_mapped_expert_count(8, 7, granule / 2, granule), "an unaligned partial split refuses preflight");
  bool refused = false;
  try {
    exact_expert_hot(desc, std::array<int32_t, 2>{9, 7});
  } catch (const std::runtime_error&) {
    refused = true;
  }
  check(refused, "an out-of-range per-layer expert count refuses");

  // One count a target layer, as the core's layer table has them: a layer whose MoE block runs an MLP beside its
  // experts (has_mlp: attention, that MLP, the experts) is one layer, not two, and a kv-shared MTP drafter's layers
  // (an attention and an MLP block each) are none.
  {
    std::array<flyx_block, 11> beside{};
    for (int layer = 0; layer < 2; ++layer) {
      beside[3 * layer].kind = FLYX_BLOCK_ATTN;
      beside[3 * layer + 1].kind = FLYX_BLOCK_MLP;
      auto& block = beside[3 * layer + 2];
      block.kind = FLYX_BLOCK_MOE;
      block.moe.n_experts = 8;
      block.moe.top_k = 2;
      block.moe.gate_up = 2 * layer;
      block.moe.down = 2 * layer + 1;
      block.moe.has_mlp = 1;
      block.moe.mlp = 3 * layer + 1;
      beside[6 + 2 * layer].kind = FLYX_BLOCK_ATTN;  // the drafter's layers
      beside[6 + 2 * layer + 1].kind = FLYX_BLOCK_MLP;
    }
    beside[10].kind = FLYX_BLOCK_KV_SHARED_MTP;
    beside[10].kv_shared_mtp.first_layer = 6;
    beside[10].kv_shared_mtp.layers = 2;
    flyx_model_desc with_drafter{};
    with_drafter.blocks = beside.data();
    with_drafter.n_blocks = int(beside.size());
    with_drafter.n_weights = 4;
    auto refusal = [&](std::span<const int32_t> split) {
      try {
        exact_expert_hot(with_drafter, split);
      } catch (const std::runtime_error& e) {
        return std::string(e.what());
      }
      return std::string();
    };
    check(exact_expert_hot(with_drafter, std::array<int32_t, 2>{7, 6}) == std::vector<int>{7, 7, 6, 6},
          "an MLP beside a layer's experts is in their layer, and a kv-shared MTP drafter's layers are no target's");
    check(refusal(std::array<int32_t, 1>{8}) == "exact expert split has too few target layers",
          "a count short of the layers with an MLP beside their experts refuses");
    check(refusal(std::array<int32_t, 3>{8, 8, 0}) == "exact expert split has too many target layers",
          "a count for a layer of a kv-shared MTP drafter refuses");
  }

  return flyx::test::finish("exact_expert_split_host");
}
