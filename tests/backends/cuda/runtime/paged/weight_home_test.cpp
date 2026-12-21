// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Where a paged weight's bytes are once a plan binds it (backends/cuda/runtime/paged/weight_home.h), the rule
// bind_weights applies before it moves anything:
//   - a resident weight is on the device whatever else holds; a host-backed one has its host copy;
//   - a plan with no steps (a reservation) moves nothing;
//   - a single-copy weight with no host copy that a prefill left in the shared pool's high zone is kept there whether
//     the plan's steps pull it or never read it -- the multi-turn case of a decode-only drafter part (DFlash2's
//     selector codebooks): its host copy released on turn 1's decode publish, unread by turn 2's prefill, and refused
//     as "session-resident with no host copy" while the rule asked for a pull;
//   - anywhere else the plan would lose its only copy, and is refused.
// And the turns of one such weight through decode, prefill and a later wider prefill.  No GPU.
#include "backends/cuda/runtime/paged/weight_home.h"

#include "tests/common/check.h"

using flyx::test::check;
using flyx::cuda::paged::WeightHome;
using flyx::cuda::paged::weight_home;

namespace {

void truth_table() {
  for (const bool host : {false, true}) {
    for (const bool hz : {false, true}) {
      for (const bool steps : {false, true}) {
        check(weight_home(/*resident=*/true, host, hz, steps) == WeightHome::resident,
              "a resident weight is on the device, with or without a host copy, in any plan");
        check(weight_home(false, /*host_backed=*/true, hz, steps) == WeightHome::host,
              "a host-backed weight the plan does not keep resident has its host copy");
      }
    }
  }
  check(weight_home(false, false, false, /*plan_has_steps=*/false) == WeightHome::unmoved,
        "a reservation (no steps) moves no hostless weight");
  check(weight_home(false, false, true, false) == WeightHome::unmoved,
        "a reservation moves no hostless weight in the high zone either");
  check(weight_home(false, false, /*high_zone_valid=*/true, true) == WeightHome::high_zone,
        "a hostless weight a prefill left in the high zone is kept there");
  check(weight_home(false, false, false, true) == WeightHome::none,
        "a hostless weight neither resident nor in the high zone would be lost: refused");
}

// One decode-only single-copy weight (never in prefill's manifest, so no prefill step pulls it) across turns, with
// the facts PagedRuntime gives at each bind.
void decode_only_weight_turns() {
  // Load: host-backed, a reservation plan.
  check(weight_home(false, true, false, false) == WeightHome::host, "load: the weight is on the host");
  // Turn 1 decode: resident; the publish then releases its host copy (single-copy), still resident.
  check(weight_home(true, true, false, true) == WeightHome::resident, "turn 1 decode: resident");
  check(weight_home(true, false, false, true) == WeightHome::resident,
        "turn 1 decode, host copy released: still resident");
  // Turn 2 prefill: its decode slot lies above the prefill arena, so the phase switch did not retire it.  Under the
  // old rule only a streamed (pulled) high-zone weight passed, and this one, read by no prefill step, was refused.
  check(weight_home(false, false, true, true) == WeightHome::high_zone,
        "turn 2 prefill: unread, hostless, kept in the high zone (was refused)");
  // Turn 2 decode: resident again in the slot it never left.
  check(weight_home(true, false, false, true) == WeightHome::resident, "turn 2 decode: resident again");
  // A later prefill whose arena covers the slot retires it with a device-to-host save first: host-backed.
  check(weight_home(false, true, false, true) == WeightHome::host,
        "a wider prefill saves it to the host before its slot is clobbered");
  // Had the phase switch neither kept nor saved it, the bind refuses rather than run without its bytes.
  check(weight_home(false, false, false, true) == WeightHome::none, "neither kept nor saved: refused");
}

}  // namespace

int main() {
  truth_table();
  decode_only_weight_turns();
  return flyx::test::finish("weight_home_test");
}
