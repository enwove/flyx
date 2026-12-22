// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The backend options the unified planner follows (core/exec/placement_options.h).
#include "core/exec/placement_options.h"
#include "tests/common/check.h"

using flyx::exec::placement_options;

int main() {
  const auto none = placement_options("");
  check(none.allow_host_compute && !none.force_host_compute && !none.disable_dense_cpu && none.pinned_host_mb == -1,
        "no option: the planner decides");
  check(!placement_options("expert_hybrid=0").allow_host_compute, "expert_hybrid=0 forbids host compute");
  check(!placement_options("expert_path=mapped").allow_host_compute, "... and expert_path=mapped");
  for (const char* on : {"expert_hybrid=1", "expert_hybrid=2", "expert_path=hybrid", "dense_cpu=1"})
    check(placement_options(on).force_host_compute, on);
  check(!placement_options("expert_hybrid=auto").force_host_compute, "expert_hybrid=auto leaves it to the planner");
  const auto off = placement_options("fusion=0,dense_cpu=0");
  check(off.disable_dense_cpu && off.allow_host_compute, "dense_cpu=0 concerns dense layers alone");
  check(placement_options("pinned_host_mb=2048").pinned_host_mb == 2048, "pinned_host_mb as given");
  check(placement_options("pinned_host_mb=0").pinned_host_mb == 0, "0: nothing pinned");
  for (const char* bad : {"pinned_host_mb=", "pinned_host_mb=-3", "pinned_host_mb=2g"})
    check(placement_options(bad).pinned_host_mb == -1, bad);
  return flyx::test::finish("placement_options_test");
}
