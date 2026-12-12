// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a layout's flyx_seq_layout::paged_kv (ABI 113, FLYX_PAGED_KV_*) asks of the model's single-sequence paged K/V
// slots (slot_owner.h), and where each K/V cache then lives (FLYX_KV_HOME_*).  The claim itself stays SlotClaim's: this
// only says whether a build wants one, whether it must have it, and which answer a dry sizing assumes.  Plain C++:
// tested without a GPU (tests/backends/cuda/runtime/paged/kv_slot_policy_test.cpp).
#pragma once

#include "flyx/backend_abi.h"

namespace flyx::cuda::paged {

inline bool paged_kv_mode_known(int paged_kv) {
  return paged_kv == FLYX_PAGED_KV_LIVE || paged_kv == FLYX_PAGED_KV_OFF || paged_kv == FLYX_PAGED_KV_OWNER;
}

// A build's claim (seq_new_in): `wanted` the SlotClaim's argument, `required` that a claim not held is FLYX_ERR_BUSY
// rather than a build in the sequence's own memory.  `has_slots`: the model has a paged runtime (flyx_bmodel::paged),
// so slots to claim; without one there is nothing to claim or be busy over.  A capture-only build never claims.
struct SlotRequest {
  bool wanted = false;
  bool required = false;
};
inline SlotRequest slot_request(int paged_kv, bool capture_only, bool has_slots) {
  SlotRequest r;
  r.wanted = !capture_only && has_slots && paged_kv != FLYX_PAGED_KV_OFF;
  r.required = r.wanted && paged_kv == FLYX_PAGED_KV_OWNER;
  return r;
}

// A dry sizing's flyx_seq::allow_paged_kv (seq_size, seq_kv_geometry): LIVE what a build would claim now (the slots
// unless held: `claimed_now`, read under the owner's mutex, with a paged runtime); OFF never; OWNER a build that finds
// them free, wherever the backend can page K/V at all (`can_page`: CUDA VMM), with or without the runtime yet.
inline bool dry_takes_slots(int paged_kv, bool has_slots, bool claimed_now, bool can_page) {
  switch (paged_kv) {
    case FLYX_PAGED_KV_LIVE: return has_slots && !claimed_now;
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
