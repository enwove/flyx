// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A small mixture-of-experts model as a resource manifest, for the tests of the planner's stages.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "core/interfaces/resource_manifest.h"

namespace flyx::test {

inline constexpr uint64_t kMiB = 1ull << 20;
inline constexpr int kLayers = 4, kExperts = 8;
// What a prompt pass needs a row beside its weights: a layer's workspace (on kWorkspaceBytes), and the rows' values.
inline constexpr uint64_t kWorkspaceBytes = 3 * kMiB, kWorkspaceRowBytes = 6144, kRowBytes = 2048;

struct SmallModel {
  std::shared_ptr<interfaces::ResourceManifest> m = std::make_shared<interfaces::ResourceManifest>();
  int embed = -1, head = -1, graph = -1, row_values = -1;
  int dense[kLayers], kv[kLayers], draft[kLayers], experts[kLayers][kExperts];
};

// embed, 4 x (32 MiB dense, 8 experts of 4 MiB with falling prior heat, 16 MiB of K/V and its 2 MiB low-bit copy),
// head.  With `prompt_rows`, the pass of a prompt from position 0, else a decode round.
inline SmallModel small_model(int prompt_rows = 0) {
  using namespace interfaces;
  SmallModel x;
  ResourceManifest& m = *x.m;
  const auto add = [&](const std::string& name, ObjectKind kind, OwnerKind owner, int index, uint64_t bytes,
                       int part = 0) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = {owner, index};
    o.part = part;
    o.bytes = bytes;
    o.persistent = kind == ObjectKind::kv_exact || kind == ObjectKind::kv_draft;
    return m.add_object(o);
  };
  const auto read = [&](ResourceStep& st, int id, uint64_t in_place = 0) {
    StepUse u;
    u.object = id;
    u.bytes = m.objects[size_t(id)].bytes;
    u.read_in_place_bytes = in_place;
    st.uses.push_back(u);
  };
  const auto step = [&](StepKind kind, int layer) -> ResourceStep& {
    ResourceStep st;
    st.kind = kind;
    st.physical_layer = st.visit = layer;
    if (prompt_rows > 0) {
      st.rows = prompt_rows;
      st.pos_begin = 0;
      st.phase = ManifestPhase::prefill;
    }
    m.steps.push_back(st);
    return m.steps.back();
  };
  x.embed = add("embed", ObjectKind::embed_weights, OwnerKind::model, 0, 8 * kMiB);
  for (int l = 0; l < kLayers; ++l) {
    const std::string at = "L" + std::to_string(l) + ".";
    x.dense[l] = add(at + "dense", ObjectKind::dense_weights, OwnerKind::layer, l, 32 * kMiB);
    for (int e = 0; e < kExperts; ++e) {
      const int id = x.experts[l][e] =
          add(at + "e" + std::to_string(e), ObjectKind::expert_group, OwnerKind::layer, l, 4 * kMiB, e);
      m.objects[size_t(id)].expert_first = uint32_t(e);
      m.objects[size_t(id)].expert_count = 1;
      m.objects[size_t(id)].prior_heat = double(kExperts - e);
    }
    x.kv[l] = add(at + "kv", ObjectKind::kv_exact, OwnerKind::visit, l, 16 * kMiB);
    x.draft[l] = add(at + "kv2", ObjectKind::kv_draft, OwnerKind::visit, l, 2 * kMiB);
  }
  x.head = add("head", ObjectKind::head_weights, OwnerKind::model, 0, 16 * kMiB);
  x.graph = add("graphs", ObjectKind::graph, OwnerKind::model, 0, 2 * kMiB);
  if (prompt_rows > 0)
    x.row_values = add("rows", ObjectKind::row_result, OwnerKind::model, 0, uint64_t(prompt_rows) * kRowBytes);
  read(step(StepKind::embed, -1), x.embed, 4096);
  for (int l = 0; l < kLayers; ++l) {
    ResourceStep& st = step(StepKind::layer, l);
    read(st, x.dense[l]);
    for (int id : x.experts[l]) read(st, id, kMiB);
    read(st, x.kv[l]);
    if (prompt_rows == 0) continue;
    read(st, x.row_values);
    WorkspaceOp op;
    op.bytes = kWorkspaceBytes + uint64_t(prompt_rows) * kWorkspaceRowBytes;
    st.workspace_ops.push_back(op);
  }
  read(step(StepKind::head, -1), x.head);
  return x;
}

}  // namespace flyx::test
