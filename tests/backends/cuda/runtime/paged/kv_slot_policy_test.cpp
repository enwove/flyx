// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a layout's flyx_seq_layout::paged_kv (ABI 113) asks of the paged K/V slots, as runtime/state.cpp's new_seq and
// seq_size apply it (backends/cuda/runtime/paged/kv_slot_policy.h): only an OWNER build binds them, a LIVE or OFF one
// takes its own memory; a dry sizing prices OWNER on the slots before a plan made them and LIVE on those there are;
// each cache's FLYX_KV_HOME_* follows the build's placement.  No GPU.
#include "backends/cuda/runtime/paged/kv_slot_policy.h"

#include <string>

#include "tests/common/check.h"

using flyx::test::check;
namespace paged = flyx::cuda::paged;

namespace {

void modes() {
  check(paged::paged_kv_mode_known(FLYX_PAGED_KV_LIVE) && paged::paged_kv_mode_known(FLYX_PAGED_KV_OFF) &&
            paged::paged_kv_mode_known(FLYX_PAGED_KV_OWNER),
        "LIVE, OFF and OWNER are modes");
  check(!paged::paged_kv_mode_known(-1) && !paged::paged_kv_mode_known(3) && !paged::paged_kv_mode_known(1 << 30),
        "a mode past OWNER, or below LIVE, is refused");
  check(FLYX_PAGED_KV_LIVE == 0, "a layout that names no mode is LIVE");

  for (bool capture : {false, true})
    for (bool has : {false, true}) {
      const std::string at = std::string(capture ? "capture-only" : "a session") + (has ? ", slots" : ", no slots");
      check(!paged::build_takes_slots(FLYX_PAGED_KV_LIVE, capture, has), at + ": a LIVE build takes its own memory");
      check(!paged::build_takes_slots(FLYX_PAGED_KV_OFF, capture, has), at + ": an OFF build takes its own memory");
      check(paged::build_takes_slots(FLYX_PAGED_KV_OWNER, capture, has) == (!capture && has),
            at + ": an OWNER build binds the slots wherever there are any");
    }

  for (bool has : {false, true})
    for (bool can_page : {false, true}) {
      const std::string at = std::string(has ? "slots" : "no slots") + (can_page ? ", VMM" : ", no VMM");
      check(paged::dry_takes_slots(FLYX_PAGED_KV_LIVE, has, can_page) == has,
            at + ": a LIVE dry sizing takes the slots there are");
      check(!paged::dry_takes_slots(FLYX_PAGED_KV_OFF, has, can_page),
            at + ": an OFF dry sizing never takes the slots");
      check(paged::dry_takes_slots(FLYX_PAGED_KV_OWNER, has, can_page) == can_page,
            at + ": an OWNER dry sizing takes them wherever the backend pages K/V at all");
    }
  check(!paged::dry_takes_slots(7, true, true) && !paged::build_takes_slots(7, false, true),
        "an unknown mode takes nothing (refused before it is read)");
}

void homes() {
  for (int mode : {FLYX_PAGED_KV_LIVE, FLYX_PAGED_KV_OFF, FLYX_PAGED_KV_OWNER}) {
    const std::string at = "mode " + std::to_string(mode);
    check(paged::kv_home(mode, true, true, false, false) == FLYX_KV_HOME_PAGED, at + ": bound planes are PAGED");
    check(paged::kv_home(mode, false, false, false, false) == FLYX_KV_HOME_ARENA, at + ": else the arena");
    check(paged::kv_home(mode, false, false, true, false) == FLYX_KV_HOME_HOSTED_QSA, at + ": a hosted QSA cache");
    check(paged::kv_home(mode, false, false, false, true) == FLYX_KV_HOME_TIERED, at + ": a cache in tiers");
  }
  check(paged::kv_home(FLYX_PAGED_KV_OWNER, false, true, false, false) == FLYX_KV_HOME_PAGED,
        "OWNER: an eligible cache is PAGED before the resource plan made its objects");
  check(paged::kv_home(FLYX_PAGED_KV_LIVE, false, true, false, false) == FLYX_KV_HOME_ARENA,
        "LIVE: an eligible cache without objects is where it went, the arena");
  check(paged::kv_home(FLYX_PAGED_KV_OFF, false, false, false, false) == FLYX_KV_HOME_ARENA,
        "OFF: never eligible, its real home");
  int8_t seen[5] = {};
  for (int i = 0; i < 16; ++i) {
    const int h = paged::kv_home(FLYX_PAGED_KV_OWNER, (i & 1) != 0, (i & 2) != 0, (i & 4) != 0, (i & 8) != 0);
    if (h >= 1 && h <= 4) seen[h] = 1;
    check(h != 0, "0 is never a home");
  }
  check(seen[1] && seen[2] && seen[3] && seen[4], "every FLYX_KV_HOME_* is reachable");
}

}  // namespace

int main() {
  modes();
  homes();
  return flyx::test::finish("kv_slot_policy_test");
}
