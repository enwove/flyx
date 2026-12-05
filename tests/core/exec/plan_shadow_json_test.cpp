// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan_record_json omits the selector's empty candidate fields
// (top_candidates, rejected_candidates, wider_is_slower) so the default
// telemetry payload is unchanged while the load path has not wired the
// selector, and emits each key once populated.
#include <string>

#include "core/exec/plan_shadow.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

int main() {
  flyx::test::print_passes = true;

  {  // Empty selector fields stay out of the record, compact or not.
    PlanRecord r;
    r.present = true;
    const std::string full = plan_record_json(r, false);
    check(full.find("top_candidates") == std::string::npos, "empty top_candidates emits no key (full)");
    check(full.find("rejected_candidates") == std::string::npos, "empty rejected_candidates emits no key (full)");
    check(full.find("wider_is_slower") == std::string::npos, "empty wider_is_slower emits no key (full)");
    const std::string compact = plan_record_json(r, true);
    check(compact.find("top_candidates") == std::string::npos, "empty top_candidates emits no key (compact)");
    check(compact.find("rejected_candidates") == std::string::npos, "empty rejected_candidates emits no key (compact)");
    check(compact.find("wider_is_slower") == std::string::npos, "empty wider_is_slower emits no key (compact)");
  }

  {  // Populated fields are emitted with their entries.
    PlanRecord r;
    r.present = true;
    plan::OffloadCandidate s;
    s.candidate_id = "L2/E8/R1024";
    s.quote_epoch = 3;
    s.quote_id = "q7";
    s.whole_ms = 60.0;
    s.prefill_ms = 40.0;
    s.decode_ms = 15.0;
    s.switch_ms = 5.0;
    s.has_estimates = true;
    r.top_candidates.push_back(s);
    plan::RejectedCandidate f;
    f.candidate_id = "L0/E0/R1024";
    f.reason = "incomplete estimate: sync_ms unknown";
    r.rejected_candidates.push_back(f);
    plan::WiderIsSlower a;
    a.scope = "prefill";
    a.candidate_id = "L0/E0/R1024";
    a.pass_pos = 0;
    a.narrower_rows = 256;
    a.wider_rows = 256;
    a.stage_id = "attn_gpu";
    a.formula_ms = 10.0;
    a.measured_ms = 14.0;
    a.is_formula_gap = true;
    r.wider_is_slower.push_back(a);
    for (const bool compact : {false, true}) {
      const std::string j = plan_record_json(r, compact);
      check(j.find("\"top_candidates\"") != std::string::npos &&
                j.find("L2/E8/R1024") != std::string::npos &&
                j.find("\"quote_id\"") != std::string::npos && j.find("q7") != std::string::npos &&
                j.find("\"prefill\"") != std::string::npos && j.find("\"decode\"") != std::string::npos,
            "populated top_candidates is emitted with its candidate_id, string quote_id, and placements");
      check(j.find("\"rejected_candidates\"") != std::string::npos &&
                j.find("incomplete estimate") != std::string::npos,
            "populated rejected_candidates is emitted with its reason");
      check(j.find("\"wider_is_slower\"") != std::string::npos &&
                j.find("attn_gpu") != std::string::npos &&
                j.find("is_formula_gap") != std::string::npos,
            "populated wider_is_slower is emitted with its stage and gap flag");
    }
  }

  return flyx::test::finish("plan_shadow_json_test");
}
