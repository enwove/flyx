// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Class 2 (K/V planes and the ShortConv recurrent window) paged binding: find a visit's plane objects
// in the ObjectTable and hand their fixed device VAs to the sequence allocator, and fill decode's
// resident pins from the host write-backs. The executor makes no decisions here: the walk's lists map
// and copy these ranges, and this binding only names where the kernels' pointers live.
#pragma once

#include <cstddef>
#include <cstdint>

struct flyx_bmodel;

namespace flyx::cuda::paged {

struct PagedKvPlanes {
  uint8_t* k = nullptr;
  uint8_t* v = nullptr;
  float* ks = nullptr;
  float* vs = nullptr;
  bool bound = false;  // the visit's planes are ObjectTable objects (false: the old per-visit allocation)
};

// The visit's K/V plane VAs for `positions` slots of `plane_row` bytes (and `scale_row` per slot when
// fp8). Unbound (bound=false) when the model published no K/V objects for the visit. Throws when the
// objects exist but cannot hold the cache the sequence sized (a ring whose slots disagree with the
// manifest is a loud refusal at sequence creation, never a fault inside a kernel).
PagedKvPlanes paged_kv_planes(const flyx_bmodel* m, int visit, int64_t positions, size_t plane_row, bool fp8,
                              size_t scale_row, bool ring);

// The visit's ShortConv window VA (win_bytes the backend's win allocation takes), or nullptr when the
// visit is not covered. Throws on a size disagreement, as above.
uint8_t* paged_recurrent_win(const flyx_bmodel* m, int visit, size_t win_bytes);

// Called after every load_plan (class_bindings.h). A decode plan (phase 1) pins the visit K/V planes
// and ShortConv windows resident whole; this fills the pinned ranges from the host ranges the prefill
// write-backs committed, so the rounds read the prompt's K/V. No-op when nothing of this class is
// pinned (load and prefill publishes).
void bind_paged_kv(const flyx_bmodel* m);

}  // namespace flyx::cuda::paged
