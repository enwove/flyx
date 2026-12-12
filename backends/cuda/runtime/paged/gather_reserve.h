// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// How many gather rows a sequence reserves for a separately stored gate/up layer (bind_weights.cpp
// max_paged_gather_rows; the round that spends them is layers.cpp's sep_gather).  Plain C++: tested without a GPU
// (tests/backends/cuda/prefill_resources_test.cpp).
//
// A first session builds its sequence after the phase=0 publish that probes the separate class (its rates in
// PagedWeightsState::sep_gather) but before the phase=1 publish that enables its per-layer flags
// (update_paged_gather_flags), so the reserve cannot read the flags: it reads the measured rates and the layer's
// own eligibility.  Measured with no saving reserves nothing (never an unconditional full-model multi-row buffer);
// multi rows reserve only on a measured multi saving that fits the sequences' scratch, capped by the probed width
// and by planned_rows.  Unmeasured (no probe layer at phase=0: the probe waits for the first decode publish)
// reserves the single row only: its scratch is one round's pairs, priced in seq_size like any other reserve, and
// that bounded waste is the price of the first session reaching the path at all when the phase=1 flags enable it.
#pragma once

#include <algorithm>

namespace flyx::cuda::paged {

// The rows one eligible separate layer asks a sequence to reserve.  `eligible` is the caller's structural verdict
// (separate gate/up, not biased, paged groups and tables present, the shape paged_separate_gather_shape_refusal
// admits); `fits_r1` / `fits_multi` say the layer's copies for 1 / for the multi candidate fit the scratch the
// sequences size from mapped_experts().gather_bytes.  `measured` is the probe's per-class verdict (rates present),
// as distinct from a class no probe layer could time yet.
inline int separate_gather_reserve_rows(bool eligible, bool measured, bool r1_save, bool multi_save, int multi_rows,
                                        bool fits_r1, bool fits_multi, int planned_rows) {
  if (planned_rows <= 0 || !eligible || !fits_r1) return 0;
  if (measured && multi_save && fits_multi) return std::min(planned_rows, std::max(multi_rows, 2));
  if (measured) return r1_save ? 1 : 0;
  return 1;  // unmeasured until phase=1: the single row only, never the multi-row buffer
}

// After a decode publish (update_paged_gather_flags) a layer's flags are the decision: multi reserves the planned rows,
// r1 the single row, neither nothing (max_paged_gather_rows then skips the rates' reserve above for every layer).
inline int published_gather_reserve_rows(bool r1, bool multi, int planned_rows) {
  if (planned_rows <= 0) return 0;
  return multi ? planned_rows : (r1 ? 1 : 0);
}

}  // namespace flyx::cuda::paged
