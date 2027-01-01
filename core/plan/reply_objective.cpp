// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/reply_objective.h"

namespace flyx::plan {

bool parse_workload_kind(std::string_view text, WorkloadKind* out) {
  for (const WorkloadKind k : {WorkloadKind::automatic, WorkloadKind::chat, WorkloadKind::agent, WorkloadKind::batch})
    if (text == workload_kind_name(k)) return *out = k, true;
  return false;
}

const char* workload_kind_name(WorkloadKind kind) {
  switch (kind) {
    case WorkloadKind::chat: return "chat";
    case WorkloadKind::agent: return "agent";
    case WorkloadKind::batch: return "batch";
    case WorkloadKind::automatic: break;
  }
  return "auto";
}

ReplyObjective reply_objective(const WorkloadChoice& load, const WorkloadChoice& request, bool streams,
                               bool shows_output) {
  const WorkloadKind kind = workload_in_force(load, request);
  const auto weight_of = [&](WorkloadKind k) {
    const bool read_as_chat = k == WorkloadKind::chat || (k == WorkloadKind::automatic && streams);
    return read_as_chat ? kChatFirstOutputWeight : 0.0;
  };
  ReplyObjective out;
  out.queue_counts = kind != WorkloadKind::batch;
  if (!shows_output) return out;
  if (request.first_output_weight) out.first_output_weight = *request.first_output_weight;
  else if (request.kind) out.first_output_weight = weight_of(*request.kind);
  else if (load.first_output_weight) out.first_output_weight = *load.first_output_weight;
  else out.first_output_weight = weight_of(kind);
  return out;
}

ReportedObjective reported_objective(const WorkloadChoice& load) {
  const ReplyObjective streamed = reply_objective(load, {}, /*streams=*/true, /*shows_output=*/true);
  return {workload_in_force(load, {}), streamed.first_output_weight};
}

}  // namespace flyx::plan
