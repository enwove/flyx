// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdexcept>
#include <string>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/formula/footprint.h"
#include "flyx/backend_abi.h"

namespace flyx::test {

struct TinyVlmPlans {
  flyx::plan::FlatResourcePlan prefill;
  flyx::plan::FlatResourcePlan decode;
};

inline TinyVlmPlans materialize_tiny_vlm(const flyx_backend_api* api, flyx_bmodel* bm, bool second_attn,
                                  const std::string& name) {
  using namespace flyx::interfaces;
  auto check = [](bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
  };
  auto make_manifest = [&](const std::vector<uint64_t>* sizes) {
    ResourceManifest m;
    auto add = [&](const char* nm, ObjectKind kind, OwnerKind ok, int idx, int part = 0) {
      ResourceObject o;
      o.name = nm;
      o.kind = kind;
      o.owner = {ok, idx};
      o.part = part;
      const size_t pos = m.objects.size();
      o.bytes = sizes && pos < sizes->size() && (*sizes)[pos] > 0 ? (*sizes)[pos] : uint64_t(1024);
      return m.add_object(o);
    };
    const int emb = add("embed", ObjectKind::embed_weights, OwnerKind::model, 0);
    const int d0 = add("L0.dense", ObjectKind::dense_weights, OwnerKind::layer, 0);
    const int d1 = second_attn ? add("L1.dense", ObjectKind::dense_weights, OwnerKind::layer, 1) : -1;
    const int hd = add("head", ObjectKind::head_weights, OwnerKind::model, 1);
    const int dr0 = add("mtp.ctx", ObjectKind::drafter_weights, OwnerKind::model, 0, 0);
    const int dr1 = add("mtp.layer", ObjectKind::drafter_weights, OwnerKind::model, 0, 1);
    auto step = [&](StepKind k, const char* nm, int l, std::initializer_list<int> objs) {
      ResourceStep s;
      s.kind = k;
      s.name = nm;
      s.visit = l;
      s.physical_layer = l;
      for (int id : objs) s.uses.push_back({id, 0, m.objects[size_t(id)].bytes, Access::read, 0, 0, 0, 0});
      m.steps.push_back(s);
    };
    step(StepKind::embed, "embed", -1, {emb});
    step(StepKind::layer, "L0", 0, {d0});
    if (second_attn) step(StepKind::layer, "L1", 1, {d1});
    step(StepKind::drafter_context, "mtp", -1, {dr0, dr1});
    step(StepKind::head, "head", -1, {hd});
    return m;
  };
  ManifestRequest req{};
  req.phase = ManifestPhase::prefill;
  req.rows = req.pass_rows = 64;
  req.context = 256;
  // The row buffers of a 128-row pass-by-pass prefill (the quote reads the program's width and order alone).
  const flyx_node embed{FLYX_NODE_RUN, 0, 0, 0};
  flyx_program pass{};
  pass.phase = FLYX_PHASE_PREFILL;
  pass.max_rows = 128;
  pass.n_nodes = 1;
  pass.nodes = &embed;
  pass.order = FLYX_PROGRAM_ORDER_PASS_BY_PASS;
  uint64_t workspace = 0, carried_per_row = 0;
  check(api->prefill_workspace(bm, &pass, &workspace, &carried_per_row) == 0,
        name + ": prefill workspace: " + std::string(api->last_error()));
  ResourceManifest m0 = make_manifest(nullptr);
  flyx::plan::WalkPlan wp0 = flyx::plan::floor_plan(m0);
  wp0.keep.assign(m0.objects.size(), flyx::plan::Keep::resident);
  const auto wr0 = flyx::plan::walk(m0, wp0);
  std::vector<uint64_t> probed(m0.objects.size(), 0);
  auto flat3 = flyx::plan::flatten_resource_plan(m0, wr0, req, workspace, nullptr, &wp0, nullptr);
  flyx_res_layout reserve_layout = flat3.make_layout();
  reserve_layout.out_object_bytes = probed.data();
  check(api->reserve_resources(bm, &reserve_layout) == 0,
        name + ": reserve_resources: " + std::string(api->last_error()));
  ResourceManifest m = make_manifest(&probed);
  flyx::plan::WalkPlan wp = flyx::plan::floor_plan(m);
  wp.keep.assign(m.objects.size(), flyx::plan::Keep::resident);
  const auto wr = flyx::plan::walk(m, wp);
  TinyVlmPlans out;
  out.prefill = flyx::plan::flatten_resource_plan(m, wr, req, workspace, nullptr, &wp, nullptr);
  const flyx_res_layout place_layout = out.prefill.make_layout();
  check(api->place_weights(bm, &place_layout) == 0,
        name + ": place_weights: " + std::string(api->last_error()));
  check(api->enter_prefill(bm, out.prefill.c_pass()) == 0,
        name + ": enter_prefill: " + std::string(api->last_error()));
  ManifestRequest dreq = req;
  dreq.phase = ManifestPhase::decode;
  dreq.rows = dreq.pass_rows = dreq.round_rows = 1;
  out.decode = flyx::plan::flatten_resource_plan(m, wr, dreq, 0, nullptr, &wp, nullptr);
  return out;
}

}  // namespace flyx::test
