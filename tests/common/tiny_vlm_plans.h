// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdexcept>
#include <string>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/resource_walk.h"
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
  flyx_prefill_workspace ws{};
  check(api->prefill_workspace_budget(bm, 128, FLYX_PROGRAM_ORDER_PASS_BY_PASS, &ws) == 0,
        name + ": prefill workspace");
  ResourceManifest m0 = make_manifest(nullptr);
  flyx::plan::WalkPlan wp0 = flyx::plan::floor_plan(m0);
  wp0.keep.assign(m0.objects.size(), flyx::plan::Keep::resident);
  const auto wr0 = flyx::plan::walk(m0, wp0);
  std::vector<uint64_t> probed(m0.objects.size(), 0);
  auto flat3 = flyx::plan::flatten_resource_plan(m0, wr0, req, ws.workspace_bytes, nullptr, &wp0, nullptr);
  flat3.mutable_c_plan()->phase = 3u;
  flat3.mutable_c_plan()->out_object_bytes = probed.data();
  check(api->set_resource_plan(bm, flat3.c_plan()) == 0,
        name + ": phase-3 reserve: " + std::string(api->last_error()));
  ResourceManifest m = make_manifest(&probed);
  flyx::plan::WalkPlan wp = flyx::plan::floor_plan(m);
  wp.keep.assign(m.objects.size(), flyx::plan::Keep::resident);
  const auto wr = flyx::plan::walk(m, wp);
  TinyVlmPlans out;
  out.prefill = flyx::plan::flatten_resource_plan(m, wr, req, ws.workspace_bytes, nullptr, &wp, nullptr);
  out.prefill.mutable_c_plan()->phase = 2u;
  check(api->set_resource_plan(bm, out.prefill.c_plan()) == 0,
        name + ": phase-2 materialize: " + std::string(api->last_error()));
  out.prefill.mutable_c_plan()->phase = 0u;
  check(api->set_resource_plan(bm, out.prefill.c_plan()) == 0,
        name + ": phase-0 publish: " + std::string(api->last_error()));
  ManifestRequest dreq = req;
  dreq.phase = ManifestPhase::decode;
  dreq.rows = dreq.pass_rows = dreq.round_rows = 1;
  out.decode = flyx::plan::flatten_resource_plan(m, wr, dreq, 0, nullptr, &wp, nullptr);
  out.decode.mutable_c_plan()->phase = 1u;
  return out;
}

}  // namespace flyx::test
