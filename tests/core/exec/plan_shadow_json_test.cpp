// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan_record_json omits P0's empty shape fields (shape_top, shape_refused,
// shape_anomalies) so the default telemetry payload is unchanged while P1
// has not wired the load path, and emits each key once populated.
#include <string>

#include "core/exec/plan_shadow.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

int main() {
  flyx::test::print_passes = true;

  {  // Empty P0 fields stay out of the record, compact or not.
    PlanRecord r;
    r.present = true;
    const std::string full = plan_record_json(r, false);
    check(full.find("shape_top") == std::string::npos, "empty shape_top emits no key (full)");
    check(full.find("shape_refused") == std::string::npos, "empty shape_refused emits no key (full)");
    check(full.find("shape_anomalies") == std::string::npos, "empty shape_anomalies emits no key (full)");
    const std::string compact = plan_record_json(r, true);
    check(compact.find("shape_top") == std::string::npos, "empty shape_top emits no key (compact)");
    check(compact.find("shape_refused") == std::string::npos, "empty shape_refused emits no key (compact)");
    check(compact.find("shape_anomalies") == std::string::npos, "empty shape_anomalies emits no key (compact)");
  }

  {  // Populated fields are emitted with their entries.
    PlanRecord r;
    r.present = true;
    plan::RankedShape s;
    s.placement_id = "L1/E8/D0/H0/S0/R1024";
    r.shape_top.push_back(s);
    plan::ShapeRefusal f;
    f.placement_id = "L1/E0/D0/H0/S0/R1024";
    f.reason = "no wall, compute, or bound quote for 1024 rows";
    r.shape_refused.push_back(f);
    plan::TimingAnomaly a;
    a.kind = plan::Measurements::Kind::compute_only;
    a.scope = "prefill_pass_compute";
    a.narrower_rows = 256;
    a.wider_rows = 512;
    a.narrower_ms_per_row = 10.0 / 256;
    a.wider_ms_per_row = 21.0 / 512;
    r.shape_anomalies.push_back(a);
    for (const bool compact : {false, true}) {
      const std::string j = plan_record_json(r, compact);
      check(j.find("\"shape_top\"") != std::string::npos &&
                j.find("L1/E8/D0/H0/S0/R1024") != std::string::npos,
            "populated shape_top is emitted with its placement_id");
      check(j.find("\"shape_refused\"") != std::string::npos &&
                j.find("no wall, compute, or bound quote") != std::string::npos,
            "populated shape_refused is emitted with its reason");
      check(j.find("\"shape_anomalies\"") != std::string::npos &&
                j.find("\"compute_only\"") != std::string::npos,
            "populated shape_anomalies is emitted with its kind");
    }
  }

  return flyx::test::finish("plan_shadow_json_test");
}
