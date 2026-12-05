// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan_record_json omits P0's empty candidate fields (top_candidates, rejected_candidates,
// wider_is_slower) so the default telemetry payload is unchanged while P1
// has not wired the load path, and emits each key once populated. The
// PlannerComparison stays unknown until the new planner produces a real
// result: opt-in without one emits null new_choice and null agrees with an
// unknown status, never copying old_choice and never agreeing true.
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

  {  // Opt-in without a real new-planner result stays unknown, never copying.
    PlanRecord r;
    r.present = true;
    r.planner_comparison.active = true;
    r.planner_comparison.old_choice = "mapped-1024";
    r.planner_comparison.new_choice = "";
    r.planner_comparison.agrees = std::nullopt;
    r.planner_comparison.status = "unknown";
    for (const bool compact : {false, true}) {
      const std::string j = plan_record_json(r, compact);
      check(j.find("\"planner_comparison\"") != std::string::npos, "unknown comparison emits its key");
      check(j.find("mapped-1024") != std::string::npos, "unknown comparison emits old_choice");
      check(j.find("\"new_choice\":null") != std::string::npos, "unknown comparison emits null new_choice");
      check(j.find("\"agrees\":null") != std::string::npos, "unknown comparison emits null agrees");
      check(j.find("\"unknown\"") != std::string::npos, "unknown comparison emits unknown status");
      check(j.find("mapped-1024\",\"new_choice\"") == std::string::npos ||
                j.find("mapped-1024") < j.find("\"new_choice\""),
            "unknown never copies old_choice into new_choice");
    }
    const std::string text = plan_record_text(r);
    check(text.find("planner_comparison") != std::string::npos, "unknown comparison emits text");
    check(text.find("unknown") != std::string::npos, "unknown text never claims agrees");
    check(text.find("agrees") == std::string::npos || text.find("unknown") != std::string::npos,
          "unknown text never reports agrees true");
  }

  {  // Real comparison with an actual new_choice emits agrees or differs.
    for (const bool agree : {true, false}) {
      PlanRecord r;
      r.present = true;
      r.planner_comparison.active = true;
      r.planner_comparison.old_choice = "mapped-1024";
      r.planner_comparison.new_choice = "L8/E4/D2048/H0/S1024/R1024";
      r.planner_comparison.agrees = agree;
      r.planner_comparison.status = agree ? "agrees" : "differs";
      for (const bool compact : {false, true}) {
        const std::string j = plan_record_json(r, compact);
        check(j.find("\"planner_comparison\"") != std::string::npos, "real comparison emits its key");
        check(j.find("mapped-1024") != std::string::npos, "real comparison emits old_choice");
        check(j.find("L8/E4/D2048/H0/S1024/R1024") != std::string::npos,
              "real comparison emits new_choice");
        check(j.find(agree ? "\"agrees\":true" : "\"agrees\":false") != std::string::npos,
              "real comparison emits boolean agrees");
      }
      const std::string text = plan_record_text(r);
      check(text.find(agree ? "agrees" : "differs") != std::string::npos, "real comparison emits text verdict");
    }
  }

  {  // P5: order and path telemetry keeps "passes" and "layer_major" strings.
    // Omitted with empty top_candidates so default OFF JSON stays unchanged.
    PlanRecord r;
    r.present = true;
    plan::OffloadCandidate pass;
    pass.candidate_id = "L1/E8/D0/H0/S0/R1024";
    pass.order = plan::PrefillOrder::pass_by_pass;
    pass.cold_path = plan::ColdExpertPath::gpu_reads_ram;
    plan::OffloadCandidate layer;
    layer.candidate_id = "L1/E8/D0/H0/S0/Olayer_by_layer/R1024";
    layer.order = plan::PrefillOrder::layer_by_layer;
    layer.cold_path = plan::ColdExpertPath::gpu_reads_ram;
    r.top_candidates.push_back(pass);
    r.top_candidates.push_back(layer);
    for (const bool compact : {false, true}) {
      const std::string j = plan_record_json(r, compact);
      check(j.find("\"order\":\"passes\"") != std::string::npos, "passes order emits its shadow string");
      check(j.find("\"order\":\"layer_major\"") != std::string::npos, "layer-major order emits its shadow string");
      check(j.find("L1/E8/D0/H0/S0/Olayer_by_layer/R1024") != std::string::npos,
            "layer-major id stays lossless beside its shadow string");
    }
    const std::string text = plan_record_text(r);
    check(text.find("passes") != std::string::npos && text.find("layer_major") != std::string::npos,
          "candidate text carries both shadow order strings");
  }

  {  // P6: request-boundary comparison with unavailable quotes stays null.
    // Real agrees and differs already covered above; unavailable keeps
    // new_choice null and agrees null with status unavailable, never copying.
    PlanRecord r;
    r.present = true;
    r.planner_comparison.active = true;
    r.planner_comparison.old_choice = "mapped-1024";
    r.planner_comparison.new_choice = "";
    r.planner_comparison.agrees = std::nullopt;
    r.planner_comparison.status = "unavailable";
    for (const bool compact : {false, true}) {
      const std::string j = plan_record_json(r, compact);
      check(j.find("\"planner_comparison\"") != std::string::npos, "unavailable comparison emits its key");
      check(j.find("\"new_choice\":null") != std::string::npos, "unavailable emits null new_choice");
      check(j.find("\"agrees\":null") != std::string::npos, "unavailable emits null agrees");
      check(j.find("\"unavailable\"") != std::string::npos, "unavailable emits unavailable status");
    }
    const std::string text = plan_record_text(r);
    check(text.find("unavailable") != std::string::npos, "unavailable text never claims agrees");
  }

  {  // P6: borrow candidate in shadow keeps its lossless /B target id.
    PlanRecord r;
    r.present = true;
    plan::OffloadCandidate b;
    b.candidate_id = "L1/E0/D0/H0/S0/Blend1/R256";
    b.order = plan::PrefillOrder::pass_by_pass;
    b.cold_path = plan::ColdExpertPath::gpu_reads_ram;
    r.top_candidates.push_back(b);
    for (const bool compact : {false, true}) {
      const std::string j = plan_record_json(r, compact);
      check(j.find("Blend1") != std::string::npos, "borrow shadow keeps its lossless borrow target");
    }
  }

  {  // Canonical placement comparison: display strings never compare.
    auto make_old = [] {
      plan::Forecast f;
      f.plan.prefill_path = plan::kMapped;
      f.plan.decode_path = plan::kMapped;
      f.plan.pass_rows = 1024;
      f.plan.lent_scratch = false;
      f.layout.device_positions = 0;
      f.layout.hosted = 0;
      f.layout.strata_from = 0;
      return f;
    };
    auto make_new = [] {
      plan::MemoryNeeded::CandidateQuote q;
      q.candidate_id = "L1/E8/D0/H0/S0/R1024";
      q.gpu_layers = 1;
      q.gpu_experts_per_layer = 8;
      q.device_positions = 0;
      q.hosted_copies = 0;
      q.kv_full_precision_rows = 0;
      q.order = plan::PrefillOrder::pass_by_pass;
      q.cold_path = plan::ColdExpertPath::gpu_reads_ram;
      q.rows_per_pass = 1024;
      q.borrow_target = std::nullopt;
      return q;
    };
    // Agrees despite different label vs ID strings.
    {
      const auto old = make_old();
      auto nq = make_new();
      const auto m = flyx::canonical_placements_match(old, 1, 8, plan::PrefillOrder::pass_by_pass, nq);
      check(m.has_value() && *m == true, "canonical agrees despite label vs id strings");
    }
    // Differs on rows.
    {
      auto old = make_old();
      auto nq = make_new();
      nq.rows_per_pass = 512;
      const auto m = flyx::canonical_placements_match(old, 1, 8, plan::PrefillOrder::pass_by_pass, nq);
      check(m.has_value() && *m == false, "canonical differs on rows");
    }
    // Differs on cold path.
    {
      auto old = make_old();
      auto nq = make_new();
      nq.cold_path = plan::ColdExpertPath::gpu_and_cpu;
      const auto m = flyx::canonical_placements_match(old, 1, 8, plan::PrefillOrder::pass_by_pass, nq);
      check(m.has_value() && *m == false, "canonical differs on cold path");
    }
    // Differs on KV (device positions).
    {
      auto old = make_old();
      auto nq = make_new();
      nq.device_positions = 512;
      const auto m = flyx::canonical_placements_match(old, 1, 8, plan::PrefillOrder::pass_by_pass, nq);
      check(m.has_value() && *m == false, "canonical differs on KV device positions");
    }
    // Differs on split prefill-decode path.
    {
      auto old = make_old();
      old.plan.decode_path = plan::kHybrid;
      auto nq = make_new();
      const auto m = flyx::canonical_placements_match(old, 1, 8, plan::PrefillOrder::pass_by_pass, nq);
      check(m.has_value() && *m == false, "canonical differs on split prefill-decode path");
    }
    // Differs on lent scratch.
    {
      auto old = make_old();
      old.plan.lent_scratch = true;
      auto nq = make_new();
      const auto m = flyx::canonical_placements_match(old, 1, 8, plan::PrefillOrder::pass_by_pass, nq);
      check(m.has_value() && *m == false, "canonical differs on lent scratch");
    }
    // Differs on order.
    {
      auto old = make_old();
      auto nq = make_new();
      nq.order = plan::PrefillOrder::layer_by_layer;
      const auto m = flyx::canonical_placements_match(old, 1, 8, plan::PrefillOrder::pass_by_pass, nq);
      check(m.has_value() && *m == false, "canonical differs on order");
    }
    // Unknown on kNoPath.
    {
      auto old = make_old();
      old.plan.prefill_path = plan::kNoPath;
      old.plan.decode_path = plan::kNoPath;
      auto nq = make_new();
      const auto m = flyx::canonical_placements_match(old, 1, 8, plan::PrefillOrder::pass_by_pass, nq);
      check(!m.has_value(), "canonical unknown on kNoPath");
    }
    // Unknown on negative layers/experts.
    {
      auto old = make_old();
      auto nq = make_new();
      check(!flyx::canonical_placements_match(old, -1, 8, plan::PrefillOrder::pass_by_pass, nq).has_value(),
            "canonical unknown on negative layers");
      check(!flyx::canonical_placements_match(old, 1, -1, plan::PrefillOrder::pass_by_pass, nq).has_value(),
            "canonical unknown on negative experts");
    }
  }

  return flyx::test::finish("plan_shadow_json_test");
}
