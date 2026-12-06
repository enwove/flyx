// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan_record_json omits the selector's empty candidate fields
// (top_candidates, rejected_candidates, measured_time_diff) so the default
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
    check(full.find("measured_time_diff") == std::string::npos,
          "empty measured_time_diff emits no key (full)");
    const std::string compact = plan_record_json(r, true);
    check(compact.find("top_candidates") == std::string::npos, "empty top_candidates emits no key (compact)");
    check(compact.find("rejected_candidates") == std::string::npos, "empty rejected_candidates emits no key (compact)");
    check(compact.find("measured_time_diff") == std::string::npos,
          "empty measured_time_diff emits no key (compact)");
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
    plan::MeasuredTimeDiff n;
    n.compared_with = plan::MeasuredTimeDiff::ComparedWith::narrower_pass;
    n.scope = "prefill";
    n.candidate_id = "L0/E0/R1024";
    n.pass_pos = 0;
    n.stage_id = "attn_gpu";
    n.measured_ms = 30.72;
    n.ratio = 1.2;
    n.sample_count = 4;
    n.has_enough_samples = true;
    n.narrower_rows = 256;
    n.wider_rows = 512;
    n.narrower_ms_per_row = 0.05;
    n.wider_ms_per_row = 0.06;
    r.measured_time_diff.push_back(n);
    plan::MeasuredTimeDiff d;
    d.compared_with = plan::MeasuredTimeDiff::ComparedWith::formula;
    d.scope = "prefill";
    d.candidate_id = "L0/E0/R1024";
    d.pass_pos = 0;
    d.stage_id = "attn_gpu";
    d.formula_ms = 10.0;
    d.measured_ms = 14.0;
    d.ratio = 1.4;
    d.spread_ms = 0.5;
    d.sample_count = 4;
    d.has_enough_samples = true;
    plan::MeasuredTimeDiff cs;
    cs.compared_with = plan::MeasuredTimeDiff::ComparedWith::combined_steps;
    cs.scope = "prefill";
    cs.candidate_id = "L0/E0/R1024";
    cs.pass_pos = 0;
    cs.stage_id = "pass";
    cs.formula_ms = 12.0;
    cs.measured_ms = 16.0;
    cs.ratio = 16.0 / 12.0;
    cs.spread_ms = 0.5;
    cs.sample_count = 4;
    cs.has_enough_samples = true;
    r.measured_time_diff.push_back(cs);
    r.measured_time_diff.push_back(d);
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
      check(j.find("\"measured_time_diff\"") != std::string::npos &&
                j.find("\"narrower_pass\"") != std::string::npos &&
                j.find("\"combined_steps\"") != std::string::npos &&
                j.find("\"scheduled_ms\"") != std::string::npos &&
                j.find("\"formula\"") != std::string::npos &&
                j.find("attn_gpu") != std::string::npos && j.find("has_enough_samples") != std::string::npos,
            "populated measured_time_diff is emitted with compared_with, stage, and has_enough_samples");
    }
  }

  return flyx::test::finish("plan_shadow_json_test");
}
