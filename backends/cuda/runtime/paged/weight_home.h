// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Where a paged weight's bytes are once a plan binds it: the rule alone, on an object's facts (pure CPU, no CUDA), so a
// host test states it (tests/backends/cuda/runtime/paged/weight_home_test.cpp).  check_weight_homes (weight_retier.cpp)
// applies it to every dense, embedding, head, drafter and expert-group object before it rebinds a pointer.
#pragma once

#include <cstdint>

namespace flyx::cuda::paged {

// A weight's copy under the plan being bound:
//   resident:  on the device, where the plan keeps it (a fixed VA, a pool slot);
//   host:      its host backing (a dual-copy weight, or one the plan streams or reads in place);
//   high_zone: a single-copy weight (its host copy released on a decode publish) that a phase-0 plan left in the shared
//              pool outside its arena (PagedRuntime::is_high_zone_vram_valid).  The plan's steps pull it from there by
//              device copies, or read it not at all: a decode-only part (DFlash2's selector codebooks, which no prefill
//              step uses) waits there for the next decode, which finds it valid in its slot, and a later plan that
//              leaves it nowhere saves it to the host first (PhaseSwitch's retirements);
//   unmoved:   the plan has no steps (a reservation), so nothing moves and no pointer is read;
//   none:      the plan would leave it with no copy anywhere.  bind_weights refuses such a plan.
// Whether its steps stream the weight does not matter: a high-zone weight is kept whether they pull it or not.
enum class WeightHome : uint8_t { resident, host, high_zone, unmoved, none };

inline WeightHome weight_home(bool resident, bool host_backed, bool high_zone_valid, bool plan_has_steps) {
  if (resident) return WeightHome::resident;
  if (host_backed) return WeightHome::host;
  if (!plan_has_steps) return WeightHome::unmoved;
  return high_zone_valid ? WeightHome::high_zone : WeightHome::none;
}

}  // namespace flyx::cuda::paged
