// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdexcept>
#include <string>

#include "flyx/backend_abi.h"
#include "tests/common/place_resident.h"
#include "tests/common/tiny_vlm.h"

namespace flyx::test {

// The tiny VLM's weights placed resident (place_resident.h): the embedding, one or two layers, the MTP drafter's
// context and layer, the head; prefill passes of 64 rows in the row buffers of a 128-row pass, rounds of one row.
// Throws with the backend's name.
inline ResidentPlans materialize_tiny_vlm(const flyx_backend_api* api, flyx_bmodel* bm, const TinyVlm& vlm,
                                          const std::string& name) {
  using namespace flyx::interfaces;
  const bool second_layer = vlm.has_gdn || vlm.attn2 >= 0;
  ResidentModel model;
  model.pass = vlm.prefill_program();
  model.objects = {{"embed", ObjectKind::embed_weights, OwnerKind::model, 0},
                   {"L0.dense", ObjectKind::dense_weights, OwnerKind::layer, 0}};
  if (second_layer) model.objects.push_back({"L1.dense", ObjectKind::dense_weights, OwnerKind::layer, 1});
  const int head = int(model.objects.size());
  model.objects.push_back({"head", ObjectKind::head_weights, OwnerKind::model, 1});
  model.objects.push_back({"mtp.ctx", ObjectKind::drafter_weights, OwnerKind::model, 0, 0});
  model.objects.push_back({"mtp.layer", ObjectKind::drafter_weights, OwnerKind::model, 0, 1});
  model.steps = {{StepKind::embed, "embed", -1, {0}}, {StepKind::layer, "L0", 0, {1}}};
  if (second_layer) model.steps.push_back({StepKind::layer, "L1", 1, {2}});
  model.steps.push_back({StepKind::drafter_context, "mtp", -1, {head + 1, head + 2}});
  model.steps.push_back({StepKind::head, "head", -1, {head}});
  ResidentPlans plans;
  const std::string error =
      place_resident(api, bm, model, {/*embed_block=*/0, /*workspace_rows=*/128, /*pass_rows=*/64,
                                      /*round_rows=*/1, /*context=*/256}, &plans);
  if (!error.empty()) throw std::runtime_error(name + ": " + error);
  return plans;
}

}  // namespace flyx::test
