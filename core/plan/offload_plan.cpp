// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// OffloadPlan identity (2D offload): definitions. See offload_plan.h.
#include "core/plan/offload_plan.h"

#include <cstdio>

namespace flyx::plan {
namespace {

const char* order_name(interfaces::PrefillOrder o) {
  return o == interfaces::PrefillOrder::layer_by_layer ? "layer" : "passes";
}

const char* cold_name(interfaces::ColdExpertPath c) {
  switch (c) {
    case interfaces::ColdExpertPath::gpu_and_cpu:
      return "hybrid";
    case interfaces::ColdExpertPath::cpu:
      return "cpu";
    case interfaces::ColdExpertPath::gpu_reads_ram:
    default:
      return "mapped";
  }
}

}  // namespace

std::string make_placement_id(const OffloadPlan& p) {
  char buf[128];
  std::snprintf(buf, sizeof(buf), "E%d/R%d/%s/%s%s", p.experts_per_layer, p.rows_per_pass, order_name(p.order),
                cold_name(p.cold_path), p.own_row_buffers ? "/own" : "");
  return buf;
}

}  // namespace flyx::plan
