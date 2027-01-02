// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// How a load's sessions read their K/V caches, resolved once after the model's defaults and before the backend's open
// (Engine::kv_config_): the GPU/RAM tiers the options ask for, the method (exact, strata, auto), auto's switch and the
// low-bit copy's indexer the planner prices.  Session capacities can change without reinterpreting the options or the
// indexer's precision.
//
// FLYX_KV_AUTO's switch is a position (backend_abi.h): the user's strata_from; else, in a setup --auto takes with reads
// through the copy, the end of the GPU's part (split_at, UnifiedPlanner::exact_kv_positions' choice: the most
// positions that fit and make a round no slower, a drafter's bytes counted); else the one the open locks for every
// session (flyx_open_options::auto_from: --kv-gpu N where K/V may take host memory, else none inside any context).  The
// backend's sessions take the same one (take_method), and the planner never tries the copy below it
// (KvIndexerSpec::min_read_ctx), so the switch is fixed for the load: no round moves it.
// tests/core/exec/kv_read_config_test.cpp.
#pragma once

#include <algorithm>
#include <climits>
#include <cstdint>
#include <optional>
#include <utility>

#include "core/interfaces/kv_indexer.h"
#include "flyx/backend_abi.h"

namespace flyx::exec {

struct KvReadConfig {
  int gpu = -1, copy_gpu = -1;
  int64_t ram = -1;
  int method = FLYX_KV_READ_ALL, method_arg = 0;
  int strata_from = FLYX_STRATA_INHERIT;
  int copy_host = 0;  // the copies past copy_gpu a session with positions in host memory keeps there (sized at load)
  // --auto's reads through the copy: the load finds how many positions the GPU keeps (split_at).
  bool split_open = false;
  std::optional<interfaces::KvIndexerSpec> indexer;

  flyx_seq_layout layout(int ctx) const {
    flyx_seq_layout sl{};
    sl.max_ctx = ctx;
    sl.device_positions = gpu >= 0 ? std::min(ctx, gpu) : INT32_MAX;
    sl.method = method;
    sl.method_arg = method_arg;
    sl.strata_from = method == FLYX_KV_READ_ALL ? ctx : std::min(ctx, strata_from);
    if (sl.device_positions < ctx) sl.copy_host = copy_host;
    return sl;
  }

  // The switch the open locks for FLYX_KV_AUTO (flyx_open_options::auto_from).
  int open_auto_from() const { return gpu >= 0 && ram != 0 ? gpu : INT32_MAX; }
  // FLYX_KV_AUTO's switch: the user's strata_from (FLYX_STRATA_AT_ZERO: position 0), else the open's.
  int auto_switch() const {
    if (strata_from == FLYX_STRATA_AT_ZERO) return 0;
    return strata_from > 0 ? strata_from : open_auto_from();
  }

  // The low-bit copy's indexer, kept for the planner: under FLYX_KV_AUTO it is never read below the switch.
  void take_indexer(interfaces::KvIndexerSpec spec) {
    spec.min_read_ctx = method == FLYX_KV_AUTO ? auto_switch() : 0;
    indexer = std::move(spec);
  }

  // The first `positions` stay on the GPU and are read exactly, the rest lie in host memory and are read through the
  // copy: the switch is where the GPU's part ends, so no row reads host positions whole.
  void split_at(int positions) {
    gpu = positions;
    strata_from = positions > 0 ? positions : FLYX_STRATA_AT_ZERO;
    if (indexer) indexer->min_read_ctx = auto_switch();
  }

  // WorkBatch::force_kv_indexed for a load of `ctx` positions: no copy, exact; --kv-method strata, or auto's explicit
  // switch inside the context, the copy; else the planner's choice, which never takes the copy below auto's switch.
  std::optional<bool> force_indexed(int ctx) const {
    if (!indexer) return false;
    if (method == FLYX_KV_STRATA) return true;
    if (strata_from != FLYX_STRATA_INHERIT && auto_switch() < ctx) return true;
    return std::nullopt;
  }
};

}  // namespace flyx::exec
