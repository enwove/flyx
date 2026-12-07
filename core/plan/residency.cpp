// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Per-layer residency & KV boundary seam definitions. See residency.h.
#include "core/plan/residency.h"

namespace flyx::plan {

ResplitResult resplit(const ResplitRequest& req, const SpeedTable& /*speed*/) {
  ResplitResult r;
  r.moved = false;
  r.implementation = resplit_implementation_name();
  r.reason = "v1_noop_admission_only";
  r.next = req.current;
  return r;
}

}  // namespace flyx::plan
