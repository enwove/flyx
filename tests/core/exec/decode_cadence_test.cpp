// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The decode timing cadence keeps event timing at or under 1% of decode.
#include "core/exec/decode_cadence.h"

#include <cstdint>

#include "tests/common/check.h"

using namespace flyx;

namespace {

void test_decode_cadence_under_one_percent() {
  exec::DecodeCadenceController ctrl;
  // Fast decode (0.5 ms round) with 0.01 ms event overhead -> must stride >= 4 so overhead <= 0.5% <= 1%.
  ctrl.configure(0.01, 0.5);
  check(ctrl.current_stride() >= 4, "fast decode derives stride >= 4");
  check(ctrl.estimated_overhead_fraction() <= 0.01, "derived cadence keeps overhead <= 1%");

  int sampled = 0;
  for (uint64_t r = 0; r < 100; ++r) {
    if (ctrl.should_sample(r)) ++sampled;
  }
  check(sampled > 0 && sampled <= 25, "decode cadence samples bounded fraction of rounds");

  // Slow decode (10.0 ms round) with 0.01 ms event overhead -> stride 1 (0.1% <= 1%).
  ctrl.observe_round_ms(10.0);
  for (int i = 0; i < 30; ++i) ctrl.observe_round_ms(10.0);
  check(ctrl.current_stride() == 1, "slow decode samples every round while staying <= 1%");
  check(ctrl.estimated_overhead_fraction() <= 0.01, "slow decode overhead <= 1%");
}

}  // namespace

int main() {
  test_decode_cadence_under_one_percent();
  return flyx::test::finish("decode_cadence_test");
}
