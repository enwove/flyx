// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a layout's flyx_seq_layout::paged_kv (FLYX_PAGED_KV_*) asks of the model's paged K/V slots (the resource plan's
// kv_exact, kv_draft and recurrent_state objects, a set a session), and where each K/V cache then lives
// (FLYX_KV_HOME_*).  Plain C++: tested without a GPU (tests/backends/cuda/runtime/paged/kv_slot_policy_test.cpp).
#pragma once

#include "flyx/backend_abi.h"

namespace flyx::cuda::paged {

inline bool paged_kv_mode_known(int paged_kv) {
  return paged_kv == FLYX_PAGED_KV_LIVE || paged_kv == FLYX_PAGED_KV_OFF || paged_kv == FLYX_PAGED_KV_OWNER;
}

// A real build's flyx_seq::allow_paged_kv (seq_new_in): only an OWNER binds slots, its session's own, where the model
// has a paged runtime (`has_slots`: flyx_bmodel::paged).  A LIVE or OFF build, and a capture-only one, takes its own
// memory.
inline bool build_takes_slots(int paged_kv, bool capture_only, bool has_slots) {
  return paged_kv == FLYX_PAGED_KV_OWNER && !capture_only && has_slots;
}

// A dry sizing's flyx_seq::allow_paged_kv (seq_size, seq_kv_geometry), against the load template however many sessions
// are live: LIVE the slots wherever the model has them; OFF never; OWNER wherever the backend can page K/V at all
// (`can_page`: CUDA VMM), with or without the runtime yet.
inline bool dry_takes_slots(int paged_kv, bool has_slots, bool can_page) {
  switch (paged_kv) {
    case FLYX_PAGED_KV_LIVE: return has_slots;
    case FLYX_PAGED_KV_OWNER: return can_page;
    default: return false;
  }
}

// Where a K/V cache lives, from the build's own placement of it (alloc_state): `bound` its planes are the slots'
// objects; `eligible` it would bind them (the build may take the slots and nothing else keeps the cache off them);
// `qsa` a QSA layer's cache in host memory (qsa_hosted); `tiered` its positions past the device's part in host memory
// (a tiered view).  Under OWNER an eligible cache is the slots' before the resource plan made its objects.
inline int kv_home(int paged_kv, bool bound, bool eligible, bool qsa, bool tiered) {
  if (bound || (eligible && paged_kv == FLYX_PAGED_KV_OWNER)) return FLYX_KV_HOME_PAGED;
  if (qsa) return FLYX_KV_HOME_HOSTED_QSA;
  if (tiered) return FLYX_KV_HOME_TIERED;
  return FLYX_KV_HOME_ARENA;
}

}  // namespace flyx::cuda::paged
