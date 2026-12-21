// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a model's resource manifest says a request needs, step by step, as JSON (CPU only; no backend runs).
//
//   resource_report MODEL [--rows N] [--pass-rows N] [--order pass|layer] [--sub-rows N] [--context C] [--spec]
//       [--decode ROUND_ROWS] [--kv-draft] [--kv16] [--placement today|floor|resident] [--experts N] [--hold]
//       [--gather-rows N] [--drafter FILE] --json OUT
//
// The walk (core/plan/resource_walk.h) goes through the manifest's steps in order under a placement:
//   today     the CUDA backend's fixed placement: dense weights, K/V, head and drafter on the card, the
//             first N experts of every layer resident (--experts, a multiple of the residency grid) and the others
//             read in place from host memory, the embedding read from host memory, row results lent between producer
//             and last reader.
//   floor     every object in host memory and streamed: only the current step's pieces, the next step's pieces and
//             the step's workspace are on the card.
//   resident  every object resident.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>

#include "core/interfaces/model.h"
#include "core/modelfile/modelfile.h"
#include "core/plan/hand_plan.h"
#include "core/plan/resource_walk.h"
#include "nlohmann/json.hpp"

using namespace flyx;
using nlohmann::json;
using interfaces::ObjectKind;

namespace {

const char* kind_name(ObjectKind k) {
  switch (k) {
    case ObjectKind::dense_weights: return "dense_weights";
    case ObjectKind::expert_group: return "expert_group";
    case ObjectKind::embed_weights: return "embed_weights";
    case ObjectKind::head_weights: return "head_weights";
    case ObjectKind::drafter_weights: return "drafter_weights";
    case ObjectKind::kv_exact: return "kv_exact";
    case ObjectKind::kv_draft: return "kv_draft";
    case ObjectKind::recurrent_state: return "recurrent_state";
    case ObjectKind::row_result: return "row_result";
    case ObjectKind::feature_tap: return "feature_tap";
    case ObjectKind::staging: return "staging";
    case ObjectKind::graph: return "graph";
  }
  return "?";
}

const char* step_kind_name(interfaces::StepKind k) {
  switch (k) {
    case interfaces::StepKind::layer: return "layer";
    case interfaces::StepKind::embed: return "embed";
    case interfaces::StepKind::head: return "head";
    case interfaces::StepKind::drafter_context: return "drafter_context";
    case interfaces::StepKind::drafter_round: return "drafter_round";
  }
  return "?";
}

const char* keep_name(plan::Keep k) {
  switch (k) {
    case plan::Keep::resident: return "resident";
    case plan::Keep::streamed: return "streamed";
    case plan::Keep::lent: return "lent";
    case plan::Keep::host_read: return "host_read";
  }
  return "?";
}

json pieces_json(const interfaces::ResourceManifest& m, const std::vector<plan::Piece>& list) {
  json a = json::array();
  for (const auto& p : list)
    a.push_back({{"object", m.objects[size_t(p.object)].name}, {"slice", p.slice}, {"bytes", p.bytes}});
  return a;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: resource_report MODEL [options] --json OUT (see the file's head)\n");
    return 2;
  }
  std::string model = argv[1], out, placement = "today", drafter, plan_file;
  interfaces::ManifestRequest req;
  int experts_resident = 24;
  bool hold = false;
  req.rows = 32768;
  req.context = 33280;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--rows") req.rows = std::atoi(next().c_str());
    else if (a == "--pass-rows") req.pass_rows = std::atoi(next().c_str());
    else if (a == "--order") req.order = next() == "layer" ? interfaces::ManifestOrder::layer_by_layer : interfaces::ManifestOrder::pass_by_pass;
    else if (a == "--sub-rows") req.sub_rows = std::atoi(next().c_str());
    else if (a == "--context") req.context = std::atoll(next().c_str());
    else if (a == "--spec") req.speculation = true;
    else if (a == "--decode") { req.phase = interfaces::ManifestPhase::decode; req.round_rows = std::atoi(next().c_str()); }
    else if (a == "--kv-draft") req.kv_draft = true;
    else if (a == "--kv16") req.kv_format = flyx::kv_storage::KvFormat::binary16;
    else if (a == "--kv") {
      const std::string v = next();
      if (v == "fp8") req.kv_format = flyx::kv_storage::KvFormat::fp8;
      else if (v == "nvfp4") req.kv_format = flyx::kv_storage::KvFormat::nvfp4;
      else if (v == "16") req.kv_format = flyx::kv_storage::KvFormat::binary16;
      else { std::fprintf(stderr, "unknown --kv %s (fp8, nvfp4 or 16)\n", v.c_str()); return 2; }
    }
    else if (a == "--placement") placement = next();
    else if (a == "--experts") experts_resident = std::atoi(next().c_str());
    else if (a == "--hold") hold = true;
    else if (a == "--gather-rows") req.gather_rows = std::atoi(next().c_str());
    else if (a == "--drafter") drafter = next();
    else if (a == "--plan") plan_file = next();
    else if (a == "--json") out = next();
    else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
  }
  if (out.empty()) { std::fprintf(stderr, "--json OUT is required\n"); return 2; }

  ModelFile file;
  std::string err;
  std::vector<std::string> companions;
  if (!drafter.empty()) companions.push_back(drafter);
  if (!file.open(model, &err, {}, companions)) {
    std::fprintf(stderr, "error: %s\n", err.c_str());
    return 1;
  }
  interfaces::ModelOptions mo;
  mo.speculative = req.speculation;
  mo.vision = false;
  auto opened = interfaces::open_model(file, mo, &err);
  if (!opened) {
    std::fprintf(stderr, "error: %s\n", err.c_str());
    return 1;
  }
  plan::HandPlan hp;
  if (!plan_file.empty()) {
    if (!plan::load_hand_plan_file(plan_file, &hp, &err)) {
      std::fprintf(stderr, "error: %s\n", err.c_str());
      return 1;
    }
    req = plan::hand_plan_request(hp, req);
    placement = hp.name.empty() ? plan_file : hp.name;
  }
  const auto manifest = opened->resource_manifest(req);
  if (manifest.steps.empty()) {
    std::fprintf(stderr, "error: this model declares no resource manifest\n");
    return 1;
  }

  plan::WalkPlan wp;
  if (!plan_file.empty()) {
    if (!plan::build_hand_plan_walk(hp, manifest, &wp, &err)) {
      std::fprintf(stderr, "error: %s\n", err.c_str());
      return 1;
    }
  } else {
    wp.keep.resize(manifest.objects.size());
    for (const auto& o : manifest.objects) {
      plan::Keep k = plan::Keep::resident;
      if (placement == "floor") {
        k = plan::Keep::streamed;
      } else if (placement == "today") {
        switch (o.kind) {
          case ObjectKind::expert_group: k = o.part * req.expert_group < experts_resident ? plan::Keep::resident : plan::Keep::host_read; break;
          case ObjectKind::embed_weights: k = plan::Keep::host_read; break;
          case ObjectKind::row_result:
          case ObjectKind::feature_tap: k = plan::Keep::lent; break;
          default: k = plan::Keep::resident;
        }
      }
      wp.keep[size_t(o.id)] = k;
    }
    if (hold) wp.hold_between_uses.assign(manifest.objects.size(), 1);
  }
  plan::WalkOptions wo;
  wo.detail = true;
  const auto r = plan::walk(manifest, wp, wo);
  if (!r.valid) {
    std::fprintf(stderr, "error: walk: %s\n", r.error ? r.error : "invalid");
    return 1;
  }

  json j;
  j["model"] = model;
  j["placement"] = placement;
  j["request"] = {{"rows", req.rows}, {"pass_rows", req.pass_rows}, {"sub_rows", req.sub_rows},
                  {"order", req.order == interfaces::ManifestOrder::layer_by_layer ? "layer_by_layer" : "pass_by_pass"},
                  {"context", req.context}, {"speculation", req.speculation},
                  {"phase", req.phase == interfaces::ManifestPhase::prefill ? "prefill" : "decode"},
                  {"round_rows", req.round_rows}, {"experts_resident", experts_resident}, {"hold", hold}};
  j["peak_step"] = r.peak_step;
  j["peak_bytes"] = r.peak_bytes;
  j["stream_arena_bytes"] = r.stream_arena_bytes;
  j["peak_transient_bytes"] = r.peak_transient_bytes;
  j["arena_packing_waste_bytes"] = r.arena_packing_waste_bytes;
  j["arena_peak_step"] = r.arena_peak_step;
  j["arena_peak_bytes"] = r.arena_peak_bytes;
  j["held_peak_step"] = r.held_peak_step;
  j["held_peak_bytes"] = r.held_peak_bytes;
  j["host_peak_step"] = r.host_peak_step;
  j["host_peak_bytes"] = r.host_peak_bytes;
  j["host_bytes_ever_needed"] = r.host_bytes_ever_needed;
  {
    json by_kind = json::object();
    static const ObjectKind kinds[] = {ObjectKind::dense_weights, ObjectKind::expert_group, ObjectKind::embed_weights,
                                       ObjectKind::head_weights,    ObjectKind::drafter_weights, ObjectKind::kv_exact,
                                       ObjectKind::kv_draft,       ObjectKind::recurrent_state, ObjectKind::row_result,
                                       ObjectKind::feature_tap,    ObjectKind::staging,        ObjectKind::graph};
    for (size_t k = 0; k < 12; ++k)
      if (r.host_peak_by_kind[k] > 0) by_kind[kind_name(kinds[k])] = r.host_peak_by_kind[k];
    j["host_peak_by_kind"] = by_kind;
  }
  j["resident_bytes"] = r.resident_bytes;
  j["h2d_total"] = r.h2d_total;
  j["d2h_total"] = r.d2h_total;
  j["host_read_total"] = r.host_read_total;
  j["pull_before_first"] = pieces_json(manifest, r.pull_before_first);
  json objects = json::array();
  for (const auto& o : manifest.objects)
    objects.push_back({{"id", o.id}, {"name", o.name}, {"kind", kind_name(o.kind)}, {"owner_kind", int(o.owner.kind)},
                       {"owner", o.owner.index}, {"bytes", o.bytes}, {"slices", o.slices}, {"part", o.part},
                       {"keep", keep_name(wp.keep[size_t(o.id)])}});
  j["objects"] = objects;
  json steps = json::array();
  for (size_t s = 0; s < manifest.steps.size(); ++s) {
    const auto& st = manifest.steps[s];
    const auto& w = r.steps[s];
    json js = {{"index", s}, {"name", st.name}, {"kind", step_kind_name(st.kind)}, {"visit", st.visit},
               {"layer", st.physical_layer}, {"chunk", st.chunk}, {"slice", st.slice}, {"rows", st.rows},
               {"live_bytes", w.live_bytes}, {"arena_live_bytes", w.arena_live_bytes}, {"held_bytes", w.held_bytes},
               {"resident", w.resident_bytes},
               {"lent", w.lent_bytes}, {"streamed", w.streamed_bytes}, {"prefetch", w.prefetch_bytes},
               {"workspace", w.workspace_bytes},
               {"workspace_carry", st.workspace_carry_bytes}, {"h2d_before", w.h2d_before}, {"d2h_after", w.d2h_after},
               {"host_read", w.host_read_bytes}};
    json ops = json::array();
    for (const auto& op : st.workspace_ops) {
      json items = json::array();
      for (const auto& it : op.items) items.push_back({{"name", it.name}, {"bytes", it.bytes}});
      ops.push_back({{"name", op.name}, {"bytes", op.bytes}, {"items", items}});
    }
    js["workspace_ops"] = ops;
    // live bytes by kind of object (the workspace apart): what the audit compares an allocation class against
    json by_kind = json::object();
    for (const auto& item : w.live)
      if (item.object >= 0) by_kind[kind_name(item.kind)] = by_kind.value(kind_name(item.kind), uint64_t(0)) + item.bytes;
    js["live_by_kind"] = by_kind;
    json items = json::array();  // every live piece: [object, slice, how, prefetch, bytes]
    for (const auto& item : w.live)
      if (item.object >= 0)
        items.push_back({manifest.objects[size_t(item.object)].name, item.slice, keep_name(item.how), item.prefetch, item.bytes});
    js["live_items"] = items;
    js["pull_for_next"] = pieces_json(manifest, w.pull_for_next);
    js["release"] = pieces_json(manifest, w.release);
    js["write_back"] = pieces_json(manifest, w.write_back);
    steps.push_back(std::move(js));
  }
  j["steps"] = steps;
  // the peak step's every live item, by object and owner
  json peak = json::array();
  if (r.peak_step >= 0)
    for (const auto& item : r.steps[size_t(r.peak_step)].live)
      peak.push_back({{"object", item.object >= 0 ? manifest.objects[size_t(item.object)].name : std::string("workspace")},
                      {"kind", item.object >= 0 ? kind_name(item.kind) : "workspace"}, {"slice", item.slice},
                      {"how", keep_name(item.how)}, {"prefetch", item.prefetch}, {"bytes", item.bytes}});
  j["peak_live"] = peak;
  json gaps = json::array();
  for (const auto& g : r.gaps)
    gaps.push_back({{"object", manifest.objects[size_t(g.piece.object)].name}, {"from", g.from}, {"to", g.to},
                    {"bytes", g.piece.bytes}, {"hold_byte_steps", g.hold_byte_steps}, {"repull_h2d", g.repull_h2d},
                    {"repull_d2h", g.repull_d2h}});
  j["gaps"] = gaps;
  std::ofstream(out) << j.dump(1);
  std::printf("%zu objects, %zu steps; peak %llu B at step %d (%s)\n", manifest.objects.size(), manifest.steps.size(),
              (unsigned long long)r.peak_bytes, r.peak_step,
              r.peak_step >= 0 ? manifest.steps[size_t(r.peak_step)].name.c_str() : "-");
  return 0;
}
