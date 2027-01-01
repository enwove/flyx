// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The resource plans of a backend that takes its weights through them (the CUDA backend's load), every weight object
// resident: the objects' room reserved at the sizes the backend gives them, the weights placed, prefill entered, and
// the plans of prefill passes and of rounds.  A test names its objects and the steps that read them; the one-layer
// form does it for an embedding, one layer and a head (one_block.h's models).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/exec/step_workspaces.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/resource_walk.h"
#include "include/flyx/backend_abi.h"

namespace flyx::test {

struct ResidentPlans {
  flyx::plan::FlatResourcePlan prefill, decode;
};

struct ResidentObject {
  const char* name;
  flyx::interfaces::ObjectKind kind;
  flyx::interfaces::OwnerKind owner;
  int index;
  int part = 0;
  int expert = -1;  // an expert group of this one routed expert
};

struct ResidentStep {
  flyx::interfaces::StepKind kind;
  const char* name;
  int visit;                 // and its physical layer: -1 for a step of the model's
  std::vector<int> objects;  // read whole, indices into ResidentModel::objects
};

struct ResidentModel {
  std::vector<ResidentObject> objects;
  std::vector<ResidentStep> steps;
  std::vector<flyx_node> pass;  // the prefill program whose steps these are
};

struct ResidentRows {
  int embed_block;     // the embedding's block, run alone in a pass-by-pass program to size the prefill workspace
  int workspace_rows;  // that program's rows
  int pass_rows, round_rows, context;
};

// Reserves and places the model's weights and enters prefill; empty or the error.
inline std::string place_resident(const flyx_backend_api* api, flyx_bmodel* bm, const ResidentModel& model,
                                  const ResidentRows& rows, ResidentPlans* out) {
  using namespace flyx::interfaces;
  auto manifest = [&model, pass_rows = rows.pass_rows](const std::vector<uint64_t>* sizes) {
    ResourceManifest m;
    for (const ResidentObject& object : model.objects) {
      ResourceObject o;
      o.name = object.name;
      o.kind = object.kind;
      o.owner = {object.owner, object.index};
      o.part = object.part;
      if (object.expert >= 0) o.expert_first = uint32_t(object.expert), o.expert_count = 1;
      const size_t at = m.objects.size();
      o.bytes = sizes && at < sizes->size() && (*sizes)[at] > 0 ? (*sizes)[at] : uint64_t(1024);
      m.add_object(o);
    }
    for (const ResidentStep& step : model.steps) {
      ResourceStep s;
      s.kind = step.kind;
      s.name = step.name;
      s.visit = step.visit;
      s.physical_layer = step.visit;
      s.rows = pass_rows;
      for (const int object : step.objects)
        s.uses.push_back({object, 0, m.objects[size_t(object)].bytes, Access::read, 0, 0, 0, 0});
      m.steps.push_back(s);
    }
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
  pass.max_rows = rows.workspace_rows;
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
  // a pass's steps run in workspaces of its plan's, a round's in its sequence's row buffers
  ResourceManifest pass_steps = m;
  flyx::exec::StepWorkspaces workspaces;
  workspaces.open(flyx::exec::StepWorkspaces::of_backend(api, bm, model.pass));
  if (std::string why; !workspaces.state(&pass_steps, &why)) return why;
  out->prefill = flyx::plan::flatten_resource_plan(pass_steps, flyx::plan::walk(pass_steps, wp), req, workspace,
                                                   nullptr, &wp, nullptr);
  const flyx_res_layout place = out->prefill.make_layout();
  if (api->place_weights(bm, &place) != 0) return failed("place_weights");
  if (api->enter_prefill(bm, out->prefill.c_pass()) != 0) return failed("enter_prefill");
  ManifestRequest round = req;
  round.phase = ManifestPhase::decode;
  round.rows = round.pass_rows = round.round_rows = rows.round_rows;
  out->decode = flyx::plan::flatten_resource_plan(m, flyx::plan::walk(m, wp), round, 0, nullptr, &wp, nullptr);
  return {};
}

struct OneLayerRows {
  int embed_block;
  int pass_rows, round_rows, context;  // the prefill workspace sized for a pass of pass_rows
  int experts = 0;                     // the layer's routed experts (an MoE layer), an expert group each
};

// An embedding, one layer (its dense weights and its experts) and a head, `pass` their prefill program, placed as
// above.
inline std::string place_resident(const flyx_backend_api* api, flyx_bmodel* bm, const std::vector<flyx_node>& pass,
                                  const OneLayerRows& rows, ResidentPlans* out) {
  using namespace flyx::interfaces;
  ResidentModel model;
  model.pass = pass;
  model.objects = {{"embed", ObjectKind::embed_weights, OwnerKind::model, 0},
                   {"L0.dense", ObjectKind::dense_weights, OwnerKind::layer, 0}};
  ResidentStep layer{StepKind::layer, "L0", 0, {1}};
  for (int e = 0; e < rows.experts; ++e) {
    layer.objects.push_back(int(model.objects.size()));
    model.objects.push_back({"L0.exp", ObjectKind::expert_group, OwnerKind::layer, 0, e, e});
  }
  const int head = int(model.objects.size());
  model.objects.push_back({"head", ObjectKind::head_weights, OwnerKind::model, 1});
  model.steps = {{StepKind::embed, "embed", -1, {0}}, layer, {StepKind::head, "head", -1, {head}}};
  const ResidentRows resident{rows.embed_block, rows.pass_rows, rows.pass_rows, rows.round_rows, rows.context};
  return place_resident(api, bm, model, resident, out);
}

}  // namespace flyx::test
