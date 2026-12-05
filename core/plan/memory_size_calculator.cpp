// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L2 byte-model helpers (see memory_size_calculator.h): first-principles
// validation and capacity-per-position math. The link-byte helpers themselves
// (joint_cache_shape, joint_host_bill, qsa_prior_row_bytes, joint_bytes,
// joint_candidate, joint_fit) stay defined in core/plan/joint_fit.cpp until
// PR 3/4 moves them, so the default-path object files stay untouched while
// Track B and Track A2 run in parallel; their declarations already live in
// the L2 header as the owned source of truth.
#include "core/plan/memory_size_calculator.h"

#include <cmath>

namespace flyx::plan {

uint64_t MemorySizeCalculator::exact_bytes_per_position() const {
  // Capacity book: exact K/V a position holds on the device, every
  // full-attention state, excluding the QSA layers' K/V and index keys (those
  // never stream position-at-a-time; they arrive by selection into a device
  // cache and are billed as traffic in qsa_round/qsa_prompt_bytes).
  if (qsa_bytes >= kv_bytes) return 0;
  return kv_bytes - qsa_bytes;
}

bool MemorySizeCalculator::valid(std::string* reason) const {
  auto refuse = [&](const std::string& msg) {
    if (reason) *reason = msg;
    return false;
  };
  if (moe_visits < 0) return refuse("negative moe_visits: visits per token must be >= 0");
  if (topk < 0) return refuse("negative topk: routed experts per token must be >= 0");
  if (experts < 0) return refuse("negative experts: routed experts per layer must be >= 0");
  if (topk > experts) return refuse("topk exceeds experts: routed subset cannot exceed the layer");
  if (!std::isfinite(expert_bytes) || expert_bytes < 0)
    return refuse("non-finite or negative expert_bytes: backend mean bytes unknown");
  if (states < 0) return refuse("negative states: full-attention states with a copy must be >= 0");
  if (capacity_padding <= 0)
    return refuse("non-positive capacity_padding: speculative positions must leave room");
  if (qsa_keep < 0) return refuse("negative qsa_keep: kept groups per QSA row must be >= 0");
  if (qsa_group < 0) return refuse("negative qsa_group: positions per QSA group must be >= 0");
  if (qsa_states < 0) return refuse("negative qsa_states: QSA states must be >= 0");
  if (qsa_layers < 0) return refuse("negative qsa_layers: QSA layers must be >= 0");
  if (!std::isfinite(qsa_group_bytes) || qsa_group_bytes < 0)
    return refuse("non-finite or negative qsa_group_bytes: backend group bytes unknown");
  if (qsa_tile_rows < 0) return refuse("negative qsa_tile_rows: fetch rows per tile must be >= 0");
  if (strata_denom < 0 || strata_least < 0 || strata_recent < 0 || strata_most < 0)
    return refuse("negative strata shape: tier bounds must be >= 0");
  if (pageable_heads < 0 || pageable_head_dim < 0 || pageable_element_bytes < 0)
    return refuse("negative pageable geometry: heads, head dim and element bytes must be >= 0");
  // Capacity vs traffic separation: qsa_bytes is the index-key part of kv_bytes
  // that never streams position-at-a-time; exact_bytes_per_position() already
  // clamps, so any sizes are representable. No prior is invented here.
  return true;
}

}  // namespace flyx::plan
