// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The one-layer eager probe behind FLYX_KV_AUTO's measured switch (strata_profile.h): one attention layer of each
// shape whose cache keeps a low-bit copy, run eagerly (no graph, no whole round) on buffers of its own at the depths a
// schedule names, exact attention against strata attention, for each width, in paired reversed order.
#pragma once

#include <string>
#include <vector>

#include "backends/cuda/runtime/strata_profile.h"
#include "flyx/backend_abi.h"

struct flyx_bmodel;

namespace flyx::cuda {

// A layout's caches as the backend places them, from the dry build seq_size makes (alloc_state's own rules): the
// caches that keep a copy, which copies are in host memory, which K/V pageable, the copies' words and hot-pair caches,
// the device part at the mapping's granularity, the padded capacity and the copy ring's geometry.  The probe measures
// this placement, and a record of measurements names it.
struct ResolvedPlacement {
  struct Cache {
    int kv = -1;  // the model's cache (StateTable::kv)
    bool hosted = false, pageable = false, hot = false;
    int words = 0, bits = 0;
  };
  int cap = 0, device_positions = 0, copies = 0, copy_host = 0, kv_method = FLYX_KV_READ_ALL, strata_from = 0;
  int copy_ring = 0, copy_chunk_positions = 0, copy_chunks_cap = 0, stage_window = 0, stage_reach = 0;
  std::vector<Cache> caches;  // those keeping a copy, in the model's order
  bool pageable() const;      // any of them
  std::string text() const;   // every field, for a record's key
  // Every field but the switch's own (the method, the switch, the stagings' reach past it): what measurements of
  // the placement depend on, compared when they are asked about a layout (advise_switch).
  std::string geometry() const;
};
// runtime/state.cpp.  false and `why` where the layout does not build.
bool resolve_placement(flyx_bmodel* m, const flyx_seq_layout& l, ResolvedPlacement* out, std::string* why);

struct StrataProbe {
  std::vector<strata_profile::Width> widths;  // [0] plain decoding (rows 1), then the primary verify width(s)
  std::vector<int> depths;                    // strata_profile::schedule's: round_at first, then the deep ones
  int round_at = 0;
  double target_ms = strata_profile::kTargetMs, budget_ms = strata_profile::kBudgetMs;
  // The kernels' modules loaded alone (their launches captured, not run: load_graph_kernels), nothing measured: for a
  // load whose rounds read the copy although nothing was measured there.  Such a probe has no deadline (target_ms and
  // budget_ms unread): the modules load however long the host takes.
  bool warm_only = false;
};

// Measures `probe`'s depths for `layout` (FLYX_KV_AUTO, a copy kept), placed as `placed` (resolve_placement's), on
// `m`: fills `out` (the placement, the visits, their bytes a position, the host-to-device rates, a Point for each
// depth measured and each width, complete, wall_ms) and `warm_ms`, the time its kernels' first launches took (their
// modules loaded at first use), which is no part of its budget or of wall_ms.  Each sample's launches are queued
// behind a gate the host opens once they all are, so the GPU runs them back to back as a round's graph does.
// Starts no depth the deadline (budget_ms from its start, warm_ms later) would not leave room for; frees what it
// allocated and leaves every device buffer it borrowed as it found it.  false and `why` where nothing could be
// measured (no attention reads a copy, no memory for the short depth, a CUDA error): the advice then stays the
// fallback's.
bool probe_strata(flyx_bmodel* m, const flyx_seq_layout& layout, const ResolvedPlacement& placed,
                  const StrataProbe& probe, strata_profile::Evidence* out, double* warm_ms, std::string* why);

}  // namespace flyx::cuda
