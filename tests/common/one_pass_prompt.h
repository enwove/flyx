// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Prompts for the tests of the residency solver, solved as the planner solves one (core/plan/prefill_search.cpp): with
// the host tiers the load gave the weights, and every candidate quoted by a PrefillPricing.  A test states a manifest,
// a time a step, the link's rates and the budgets; the pricing here is of a prompt whose only pass is that manifest.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/key_set.h"
#include "core/plan/manifest_objects.h"
#include "core/plan/prefill_passes.h"
#include "core/plan/prefill_pricing.h"
#include "core/plan/residency_solver.h"
#include "core/plan/walk_projection.h"

namespace flyx::test {

// The solver's input beside what only the pricing reads.  Defaults: every weight's host copy pinned
// (fixed_host_pageable empty), and no weight moving in or out before the pass (move_in_source empty).
struct OnePassPrompt : plan::ResidencySolverInput {
  plan::PrefillBudgets budgets;
  plan::PassWalkContract contract;  // how the pass is bound: its granule, its arena, its VMM costs
  plan::MoveInCost move_in_outside;
};

inline constexpr double kFlopsPerMs = double(1 << 20);  // a power of two: a step's time comes back exactly

// The machine whose rates are `s`'s.  Without a DDR rate the lanes share no cap: the measured joint window is far
// above them all.
inline plan::HardwareSpeeds hardware_of(const plan::PrefillStepSpeeds& s) {
  plan::HardwareSpeeds h;
  h.pcie_h2d_bytes_per_ms = s.pcie_h2d_bytes_per_ms;
  h.pcie_d2h_bytes_per_ms = s.pcie_d2h_bytes_per_ms;
  h.stage_bytes_per_ms = s.stage_bytes_per_ms;
  h.decode_copy_bytes_per_ms = s.decode_pageable_copy_bytes_per_ms;
  h.host_read_bytes_per_ms = s.pcie_mapped_bytes_per_ms > 0.0 ? s.pcie_mapped_bytes_per_ms : s.pcie_h2d_bytes_per_ms;
  h.host_pin_alloc_bytes_per_ms = s.host_pin_alloc_bytes_per_ms;
  h.vmm = s.vmm;
  h.gpu_hbm_bytes_per_ms = 1e15;
  h.gpu_compute_flops_per_ms = kFlopsPerMs;
  h.gemm_anchors = {plan::ComputeAnchor{1, kFlopsPerMs}};
  h.gpu_launch_overhead_ms = 0.0;
  plan::DdrContentionPoint joint;
  joint.gpu_read_bytes_per_ms = s.host_ddr_bytes_per_ms > 0.0 ? s.host_ddr_bytes_per_ms : 1e18;
  h.ddr_contention_curve = {joint};
  return h;
}

// A step's work: what takes its stated time.
inline plan::StepWorkEstimate work_of(const plan::PrefillStepSpeeds& s, int step) {
  plan::StepWorkEstimate w;
  w.launch_count = 0;
  w.compute_flops = s.step_compute_ms.at(size_t(step)) * kFlopsPerMs;
  return w;
}

// The step speeds the pricing derives for `m` from that machine and that work.
inline plan::PrefillStepSpeeds priced_speeds(const interfaces::ResourceManifest& m, const plan::PrefillStepSpeeds& s) {
  plan::PrefillStepSpeeds out;
  if (s.step_compute_ms.size() != m.steps.size() ||
      !plan::build_step_speeds_from_hardware(
          m, hardware_of(s), [&](int step, int, int64_t) { return work_of(s, step); }, &out, nullptr)) {
    return s;  // the solver or the pricing says what is wrong with them
  }
  return out;
}

namespace detail {

using Mask = std::vector<uint8_t>;

inline plan::KeySet keys_of_mask(const interfaces::ResourceManifest& m, const Mask& mask) {
  plan::KeySet keys;
  for (size_t i = 0; i < mask.size(); ++i) {
    if (mask[i]) keys.insert(plan::object_key_of(m.objects[i]));
  }
  return keys;
}

// What one shape's pricing points to.
struct OnePassPricing {
  plan::KeySet pageable, pinned, off_device, decode;
  std::optional<plan::PrefillPricing> pricing;
};

}  // namespace detail

// `shape` of the prompt priced as one pass over `m`, which is lent for the solve.
inline std::shared_ptr<const plan::PrefillPricing> price_as_one_pass(const OnePassPrompt& prompt,
                                                                     const plan::HandPlanShape& shape,
                                                                     const interfaces::ResourceManifest& m) {
  using detail::Mask;
  const bool joint = bool(prompt.build_speeds);
  // One entry an object: a mask of another length is the solver's to refuse, by name.
  const auto mask = [&](const plan::OtherPhaseMaskFn& build, const Mask& given) {
    Mask out = joint ? (build ? build(m) : Mask{}) : given;
    if (!out.empty()) out.resize(m.objects.size());
    return out;
  };
  plan::PrefillStepSpeeds speeds = prompt.speeds;
  if (joint) prompt.build_speeds(m, shape, &speeds, nullptr);
  const plan::HardwareSpeeds hardware = hardware_of(speeds);

  auto held = std::make_shared<detail::OnePassPricing>();
  held->pageable = detail::keys_of_mask(m, mask(prompt.build_fixed_host_pageable_mask, prompt.fixed_host_pageable));
  held->pinned = detail::keys_of_mask(m, mask(prompt.build_pinned_in_other_phase_mask, prompt.pinned_in_other_phase));
  held->off_device =
      detail::keys_of_mask(m, mask(prompt.build_other_phase_mask, prompt.moves_off_device_in_other_phase));
  held->decode =
      detail::keys_of_mask(m, mask(prompt.build_decode_resident_mask, prompt.decode_resident_in_other_phase));

  plan::PrefillPassInputs work;
  work.end = std::max(shape.rows, 1);
  plan::HandPlanShape whole;
  whole.rows = std::max(shape.rows, 1);
  plan::PrefillPassSplit split;
  std::string why;
  if (plan::PrefillPassSplit::make(work, whole, {}, &split, &why) != plan::PrefillSplitStatus::ok) return nullptr;

  plan::PrefillPricingInputs in;
  in.split = &split;
  in.pass_manifest = [&](const plan::PrefillPass&) {
    return std::shared_ptr<const interfaces::ResourceManifest>(&m, [](const interfaces::ResourceManifest*) {});
  };
  in.speeds = &hardware;
  in.estimate_step_work = [&](const interfaces::ResourceManifest&, int step, int, int64_t) {
    return work_of(speeds, step);
  };
  in.contract = prompt.contract;
  if (!in.contract.vmm) in.contract.vmm = speeds.vmm;
  in.budgets = prompt.budgets;
  if (prompt.budget_for_shape) in.budgets = prompt.budget_for_shape(shape).value_or(prompt.budgets);
  in.contract.carried_prefill_bytes = in.budgets.carried_prefill_bytes;
  in.facts.fixed = true;
  in.facts.fixed_pageable_keys = &held->pageable;
  in.facts.session_pinned_keys = &held->pinned;
  in.facts.other_phase_off_gpu_keys = &held->off_device;
  in.decode_resident_keys = &held->decode;
  in.decode_held_peak_bytes = prompt.decode_held_peak_bytes;
  in.move_in_source = [&](const interfaces::ResourceManifest&) {
    Mask codes = mask(prompt.build_move_in_source_mask, prompt.move_in_source);
    return codes.empty() ? Mask(m.objects.size(), plan::kMoveInUnpriced) : codes;
  };
  in.must_be_resident = [&](const interfaces::ResourceManifest&) {
    return mask(prompt.build_must_be_resident_mask, prompt.must_be_resident);
  };
  in.move_in_outside = [&](const interfaces::ResourceManifest&) { return prompt.move_in_outside; };
  held->pricing.emplace(in);
  return {held, &*held->pricing};
}

// Solves the prompt over its manifest, or over its candidate shapes where it builds manifests and speeds.  A pricing
// the test sets itself stands.
inline plan::ResidencySolverResult solve_one_pass(const OnePassPrompt& prompt) {
  using detail::Mask;
  plan::ResidencySolverInput in = prompt;
  in.price_move_in = true;
  in.emit_hand_plan_json = false;
  if (!in.build_prefill_pricing) {
    in.build_prefill_pricing = [&](const plan::HandPlanShape& shape, const interfaces::ResourceManifest& m) {
      return price_as_one_pass(prompt, shape, m);
    };
  }
  if (prompt.build_speeds) {
    in.build_speeds = [&](const interfaces::ResourceManifest& m, const plan::HandPlanShape& shape,
                          plan::PrefillStepSpeeds* out, std::string* err) {
      if (!prompt.build_speeds(m, shape, out, err)) return false;
      *out = priced_speeds(m, *out);
      return true;
    };
    if (!in.build_fixed_host_pageable_mask) {
      in.build_fixed_host_pageable_mask = [](const interfaces::ResourceManifest& m) {
        return Mask(m.objects.size(), 0);
      };
    }
    if (!in.build_move_in_source_mask) {
      in.build_move_in_source_mask = [](const interfaces::ResourceManifest& m) {
        return Mask(m.objects.size(), plan::kMoveInUnpriced);
      };
    }
  } else if (in.manifest) {
    in.speeds = priced_speeds(*in.manifest, prompt.speeds);
    const size_t objects = in.manifest->objects.size();
    if (in.fixed_host_pageable.empty()) in.fixed_host_pageable.assign(objects, 0);
    if (in.move_in_source.empty()) in.move_in_source.assign(objects, plan::kMoveInUnpriced);
  }
  return plan::solve_prefill_residency(in);
}

}  // namespace flyx::test
