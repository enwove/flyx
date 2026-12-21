// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The resource plans of a backend that takes its weights through them (the CUDA backend's load), for a model of an
// embedding, one layer and a head (one_block.h's models): its weight objects (the embedding's, the layer's dense
// weights and, for an MoE layer, an expert group each of its experts, the head's), every one resident, for prefill
// passes and for rounds.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/resource_walk.h"
#include "include/flyx/backend_abi.h"

namespace flyx::test::cpu_ref {

struct Placed {
  flyx::plan::FlatResourcePlan prefill, round;
};

struct PlaceRows {
  int embed_block;  // the embedding's block, run alone to size the prefill workspace
  int pass_rows, round_rows, context;
  int experts = 0;  // the layer's routed experts (an MoE layer), an expert group each
};

// Reserves and places the model's weights (embedding, the layer's, head) and enters prefill; empty or the error.
inline std::string place_resident(const flyx_backend_api* api, flyx_bmodel* bm, const PlaceRows& rows, Placed* out) {
  using namespace flyx::interfaces;
  auto manifest = [&rows](const std::vector<uint64_t>* sizes) {
    ResourceManifest m;
    auto add = [&](const char* name, ObjectKind kind, OwnerKind owner, int index, int expert = -1) {
      ResourceObject o;
      o.name = name;
      o.kind = kind;
      o.owner = {owner, index};
      if (expert >= 0) o.part = expert, o.expert_first = uint32_t(expert), o.expert_count = 1;
      const size_t at = m.objects.size();
      o.bytes = sizes && at < sizes->size() && (*sizes)[at] > 0 ? (*sizes)[at] : uint64_t(1024);
      return m.add_object(o);
    };
    const int embed = add("embed", ObjectKind::embed_weights, OwnerKind::model, 0);
    const int layer = add("L0.dense", ObjectKind::dense_weights, OwnerKind::layer, 0);
    std::vector<int> experts;
    for (int e = 0; e < rows.experts; ++e)
      experts.push_back(add("L0.exp", ObjectKind::expert_group, OwnerKind::layer, 0, e));
    const int head = add("head", ObjectKind::head_weights, OwnerKind::model, 1);
    auto step = [&](StepKind kind, const char* name, int visit, std::vector<int> objects) {
      ResourceStep s;
      s.kind = kind;
      s.name = name;
      s.visit = visit;
      s.physical_layer = visit;
      for (const int object : objects)
        s.uses.push_back({object, 0, m.objects[size_t(object)].bytes, Access::read, 0, 0, 0, 0});
      m.steps.push_back(s);
    };
    step(StepKind::embed, "embed", -1, {embed});
    experts.insert(experts.begin(), layer);
    step(StepKind::layer, "L0", 0, experts);
    step(StepKind::head, "head", -1, {head});
    return m;
  };
  auto resident = [](const ResourceManifest& m) {
    flyx::plan::WalkPlan wp = flyx::plan::floor_plan(m);
    wp.keep.assign(m.objects.size(), flyx::plan::Keep::resident);
    return wp;
  };
  auto failed = [&](const char* what) { return std::string(what) + ": " + api->last_error(); };
  ManifestRequest req{};
  req.phase = ManifestPhase::prefill;
  req.rows = req.pass_rows = rows.pass_rows;
  req.context = rows.context;
  const flyx_node embed{FLYX_NODE_RUN, rows.embed_block, 0, 0};
  flyx_program pass{};
  pass.phase = FLYX_PHASE_PREFILL;
  pass.max_rows = rows.pass_rows;
  pass.n_nodes = 1;
  pass.nodes = &embed;
  pass.order = FLYX_PROGRAM_ORDER_PASS_BY_PASS;
  uint64_t workspace = 0, carried_per_row = 0;
  if (api->prefill_workspace(bm, &pass, &workspace, &carried_per_row) != 0) return failed("prefill_workspace");
  // the objects' sizes as the backend holds them, then the plans of those
  const ResourceManifest probe_manifest = manifest(nullptr);
  const flyx::plan::WalkPlan probe_wp = resident(probe_manifest);
  const auto probe_walk = flyx::plan::walk(probe_manifest, probe_wp);
  std::vector<uint64_t> sizes(probe_manifest.objects.size(), 0);
  auto probe = flyx::plan::flatten_resource_plan(probe_manifest, probe_walk, req, workspace, nullptr, &probe_wp,
                                                 nullptr);
  flyx_res_layout reserve = probe.make_layout();
  reserve.out_object_bytes = sizes.data();
  if (api->reserve_resources(bm, &reserve) != 0) return failed("reserve_resources");
  const ResourceManifest m = manifest(&sizes);
  const flyx::plan::WalkPlan wp = resident(m);
  const auto walked = flyx::plan::walk(m, wp);
  out->prefill = flyx::plan::flatten_resource_plan(m, walked, req, workspace, nullptr, &wp, nullptr);
  const flyx_res_layout place = out->prefill.make_layout();
  if (api->place_weights(bm, &place) != 0) return failed("place_weights");
  if (api->enter_prefill(bm, out->prefill.c_pass()) != 0) return failed("enter_prefill");
  ManifestRequest round = req;
  round.phase = ManifestPhase::decode;
  round.rows = round.pass_rows = round.round_rows = rows.round_rows;
  out->round = flyx::plan::flatten_resource_plan(m, walked, round, 0, nullptr, &wp, nullptr);
  return {};
}

}  // namespace flyx::test::cpu_ref
