// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan_record_json omits P0's empty candidate fields (top_candidates, rejected_candidates,
// wider_is_slower) so the default telemetry payload is unchanged while P1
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
    check(full.find("top_candidates") == std::string::npos, "empty top_candidates emits no key (full)");
    check(full.find("rejected_candidates") == std::string::npos, "empty rejected_candidates emits no key (full)");
    check(full.find("wider_is_slower") == std::string::npos, "empty wider_is_slower emits no key (full)");
    check(full.find("planner_comparison") == std::string::npos, "inactive planner_comparison emits no key (full)");
    const std::string compact = plan_record_json(r, true);
    check(compact.find("top_candidates") == std::string::npos, "empty top_candidates emits no key (compact)");
    check(compact.find("rejected_candidates") == std::string::npos, "empty rejected_candidates emits no key (compact)");
    check(compact.find("wider_is_slower") == std::string::npos, "empty wider_is_slower emits no key (compact)");
    check(compact.find("planner_comparison") == std::string::npos,
          "inactive planner_comparison emits no key (compact)");
    const std::string text = plan_record_text(r);
    check(text.find("planner_comparison") == std::string::npos, "inactive planner_comparison emits no text");
  }

  {  // Populated fields are emitted with their entries.
    PlanRecord r;
    r.present = true;
    plan::OffloadCandidate s;
    s.candidate_id = "L1/E8/D0/H0/S0/R1024";
    r.top_candidates.push_back(s);
    plan::RejectedCandidate f;
    f.candidate_id = "L1/E0/D0/H0/S0/R1024";
    f.reason = "no wall, compute, or bound quote for 1024 rows";
    r.rejected_candidates.push_back(f);
    plan::WiderIsSlower a;
    a.kind = plan::StartupMeasurements::Kind::compute_only;
    a.scope = "prefill_pass_compute";
    a.candidate_id = "L1/E0/D0/H0/S0";
    a.pass_pos = 0;
    a.narrower_rows = 256;
    a.wider_rows = 512;
    a.narrower_ms_per_row = 10.0 / 256;
    a.wider_ms_per_row = 21.0 / 512;
    r.wider_is_slower.push_back(a);
    for (const bool compact : {false, true}) {
      const std::string j = plan_record_json(r, compact);
      check(j.find("\"top_candidates\"") != std::string::npos &&
                j.find("L1/E8/D0/H0/S0/R1024") != std::string::npos,
            "populated top_candidates is emitted with its candidate_id");
      check(j.find("\"rejected_candidates\"") != std::string::npos &&
                j.find("no wall, compute, or bound quote") != std::string::npos,
            "populated rejected_candidates is emitted with its reason");
      check(j.find("\"wider_is_slower\"") != std::string::npos &&
                j.find("\"compute_only\"") != std::string::npos &&
                j.find("L1/E0/D0/H0/S0") != std::string::npos,
            "populated wider_is_slower is emitted with its kind and placement");
    }
  }

  {  // Active PlannerComparison is emitted; inactive stays omitted.
    PlanRecord r;
    r.present = true;
    r.planner_comparison.active = true;
    r.planner_comparison.old_choice = "mapped-1024";
    r.planner_comparison.new_choice = "L8/E4/D2048/H0/S1024/R1024";
    r.planner_comparison.agrees = false;
    for (const bool compact : {false, true}) {
      const std::string j = plan_record_json(r, compact);
      check(j.find("\"planner_comparison\"") != std::string::npos, "active planner_comparison emits its key");
      check(j.find("mapped-1024") != std::string::npos, "active planner_comparison emits old_choice");
      check(j.find("L8/E4/D2048/H0/S1024/R1024") != std::string::npos,
            "active planner_comparison emits new_choice");
      check(j.find("\"agrees\"") != std::string::npos, "active planner_comparison emits agrees");
    }
    const std::string text = plan_record_text(r);
    check(text.find("planner_comparison") != std::string::npos, "active planner_comparison emits text");
  }

  return flyx::test::finish("plan_shadow_json_test");
}
