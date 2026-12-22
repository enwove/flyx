// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The manifests a unified load reserves fixed VAs and publishes from (Engine::reserve_load_resource_vas,
// Engine::publish_load_resource_manifest): the primary prefill pass, the optional layer-by-layer prefill and the decode
// round.  The VA capacity round (capacity_round_rows) is asked first; on the tree route a model that refuses it is asked
// the round a request without a drafter runs (one row), so a model stating only that round still loads and one stating
// the wide round keeps it.  On the tree route a required manifest (prefill, decode) that is empty or refused fails the
// load with the model's reason; the optional layer-by-layer shape may be refused.  Off the tree route (a model's own
// resource_manifest) an empty prefill publishes nothing, as before.
#pragma once

#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "core/interfaces/options.h"
#include "core/interfaces/resource_manifest.h"

namespace flyx::exec {

// The backend's chosen precision wins over the original request after an elastic refit. Before
// open (and for backends without the query), use the same aliases as the loader.
inline bool draft_needs_q8_workspace(std::string_view active, std::string_view requested) {
  interfaces::DraftWeightsMode mode{};
  if (!active.empty() && interfaces::parse_draft_weights(active, &mode, nullptr, nullptr) &&
      mode != interfaces::DraftWeightsMode::kAuto)
    return mode == interfaces::DraftWeightsMode::kQ8;
  return interfaces::parse_draft_weights(requested, &mode, nullptr, nullptr) &&
         mode == interfaces::DraftWeightsMode::kQ8;
}

// The manifest states something to reserve or publish: objects, and no refusal.
inline bool manifest_stated(const interfaces::ResourceManifest& m) { return m.refusal.empty() && !m.objects.empty(); }

inline std::string manifest_unstated_reason(const interfaces::ResourceManifest& m) {
  return m.refusal.empty() ? std::string("the model states no objects for it") : m.refusal;
}

// The only-refusal empty manifest a refused shape publishes (resource_manifest.h: a refusal states no objects or
// steps, and nothing is priced, walked or published from it). Callers that stamp a failure on a generated manifest
// return this instead, so no generated data rides along under a refusal.
inline interfaces::ResourceManifest refused_manifest(std::string why) {
  interfaces::ResourceManifest m;
  m.refusal = std::move(why);
  return m;
}

struct LoadManifests {
  interfaces::ResourceManifest prefill;  // pass by pass at the load's widest prefill
  bool stated = false;                   // prefill is stated: there is something to reserve and publish
  interfaces::ResourceManifest lbl;      // layer-by-layer prefill where asked (empty where refused)
  int lbl_sub_rows = 0;                  // sub-batch rows asked of lbl (0: not asked)
  std::string lbl_refusal;               // why the asked layer-by-layer shape is not stated (optional: not an error)
  interfaces::ResourceManifest decode;   // the decode round load residency and the VA capacity take
  int decode_round_rows = 0;             // rows of decode's round (0: not asked)
  std::string capacity_refusal;          // why the capacity round was refused where the one-row round replaced it
  std::string error;                     // non-empty: a required manifest of the tree route is missing; fail the load
};

// Sub-batch width for the load's optional layer-by-layer prefill manifest (build_load_manifests):
//   * When primary_rows < context (e.g. a hosted QSA ring's rows_cap or the backend's launch ceiling bounds a
//     pass-by-pass pass below the session context), a layer-by-layer pass can still span up to `context` rows in
//     sub-batches of at most `primary_rows`, so reserve row_result / feature_tap / workspace VAs for the full
//     context with sub_rows = primary_rows (which stays within the ring / launch cap).
//   * When primary_rows >= context, primary already covers the full context in pass_by_pass; keep the 8192-row
//     sub-batch LBL probe above 8192 rows for load-time pinned headroom estimation.
inline int load_lbl_sub_rows(int primary_rows, int64_t context) {
  if (primary_rows <= 0) return 0;
  if (int64_t(primary_rows) < context) return primary_rows;
  return primary_rows > 8192 ? 8192 : 0;
}

using BuildManifestFn = std::function<interfaces::ResourceManifest(const interfaces::ManifestRequest&)>;

// primary: the prefill request (phase prefill, pass by pass).  lbl_sub_rows > 0 also asks the layer-by-layer shape of
// those sub-batch rows.  capacity_round_rows: the widest decode round the fixed VAs must hold.
inline LoadManifests build_load_manifests(const interfaces::ManifestRequest& primary, bool tree_route, int lbl_sub_rows,
                                          int capacity_round_rows, const BuildManifestFn& build) {
  LoadManifests out;
  out.prefill = build(primary);
  if (!manifest_stated(out.prefill)) {
    if (tree_route) {
      out.error = "prefill manifest (" + std::to_string(primary.rows) +
                  " rows): " + manifest_unstated_reason(out.prefill);
    }
    return out;
  }
  out.stated = true;
  if (lbl_sub_rows > 0) {
    interfaces::ManifestRequest lbl_req = primary;
    lbl_req.order = interfaces::ManifestOrder::layer_by_layer;
    // A layer-by-layer pass can span up to the session context (past pass_by_pass's single-launch row cap),
    // so reserve row_result / feature_tap VAs for the full context width while slicing sub-passes at lbl_sub_rows.
    const int lbl_rows = int(std::min<int64_t>(std::max<int64_t>(primary.context, primary.rows), INT32_MAX));
    lbl_req.rows = lbl_rows;
    lbl_req.pass_rows = lbl_rows;
    lbl_req.sub_rows = std::min(lbl_sub_rows, lbl_rows);
    out.lbl_sub_rows = lbl_req.sub_rows;
    out.lbl = build(lbl_req);
    if (!manifest_stated(out.lbl)) {
      out.lbl_refusal = manifest_unstated_reason(out.lbl);
      if (!out.lbl.refusal.empty()) out.lbl = {};  // a refusal is never absorbed
    }
  }
  interfaces::ManifestRequest dec_req = primary;
  dec_req.phase = interfaces::ManifestPhase::decode;
  dec_req.order = interfaces::ManifestOrder::pass_by_pass;
  dec_req.rows = 0;
  dec_req.pass_rows = 0;
  dec_req.sub_rows = 0;
  dec_req.round_rows = capacity_round_rows;
  out.decode = build(dec_req);
  out.decode_round_rows = capacity_round_rows;
  if (!tree_route || manifest_stated(out.decode)) return out;
  const std::string capacity_why = manifest_unstated_reason(out.decode);
  const std::string capacity_at = "decode manifest (a round of " + std::to_string(capacity_round_rows) + " rows): ";
  if (primary.speculation || capacity_round_rows <= 1) {
    out.error = capacity_at + capacity_why;
    out.decode = {};
    return out;
  }
  // No drafter: the round decode runs is one row (the anchor alone).
  dec_req.round_rows = 1;
  out.decode = build(dec_req);
  out.decode_round_rows = 1;
  if (!manifest_stated(out.decode)) {
    out.error = capacity_at + capacity_why + "; decode manifest (a round of 1 row): " +
                manifest_unstated_reason(out.decode);
    out.decode = {};
    return out;
  }
  out.capacity_refusal = capacity_why;
  return out;
}

// The backend's prefill workspace floor (flyx_backend_api::prefill_workspace_minimum, ABI 113), as the pure
// question a manifest answers without a backend model beside it: rows, enclosing rows and step kind in, the
// fewest total workspace bytes (carry plus largest op) out, 0 for no raise. Built by the engine from its open
// backend model; a test's mock is the same shape.
using PrefillWorkspaceMinimumFn =
    std::function<int(int32_t rows, int32_t enclosing_rows, int32_t step_kind, uint64_t* out_bytes)>;

// Raise every prefill step of `m` to the floor `query` names for its shape, before anything walks or packs it:
// a step the walk prices under its ops' real carve would be refused at the pass, or worse, packed over. The
// floor is a total, so the raise is max(declared, floor) with the carry kept where it is: only the shortfall
// lands on the step's largest op (its items grow by the same bytes), never on top of the carry a second time.
// Pass-by-pass enclosing rows are 0 (the pass is the step); layer-by-layer they are the step's chunk total,
// summed from the manifest's own slices so a chunk's narrow tail slice is enclosed by its own chunk, not the
// widest. Asked once per unique (rows, enclosing, kind); decode steps and rounds are never asked. All floors
// are asked before any step moves, so a refusal leaves the manifest as generated (the caller refuses it with
// `err`). No query, a non-prefill request, a refused or empty manifest: untouched, as before.
inline bool apply_prefill_workspace_minimums(interfaces::ResourceManifest& m, const interfaces::ManifestRequest& req,
                                             const PrefillWorkspaceMinimumFn& query, std::string* err) {
  if (!query || req.phase != interfaces::ManifestPhase::prefill || !m.refusal.empty() || m.steps.empty())
    return true;
  // A layer-by-layer chunk's rows: the slices a chunk was cut into, once each (every visit of a slice states
  // the same rows), from the manifest itself: the request's pass width alone cannot name a tail chunk's total.
  std::map<int, int64_t> chunk_rows;
  if (req.order == interfaces::ManifestOrder::layer_by_layer) {
    std::map<std::pair<int, int>, int> slice_rows;
    for (const auto& st : m.steps) {
      if (st.chunk < 0 || st.rows <= 0) continue;
      int& slot = slice_rows[{st.chunk, st.slice}];
      if (st.rows > slot) slot = st.rows;
    }
    for (const auto& [at, rows] : slice_rows) chunk_rows[at.first] += rows;
  }
  const auto enclosing_rows_of = [&](const interfaces::ResourceStep& st) -> int32_t {
    if (req.order != interfaces::ManifestOrder::layer_by_layer) return 0;
    const auto it = chunk_rows.find(st.chunk);
    if (it == chunk_rows.end() || it->second <= 0) return st.rows;
    return it->second > std::numeric_limits<int32_t>::max() ? std::numeric_limits<int32_t>::max()
                                                             : int32_t(it->second);
  };
  // interfaces::StepKind's values are flyx_res_step_kind's (the walk flattens one into the other), so the
  // kind crosses as the plain integer the ABI speaks.
  std::vector<uint64_t> floors(m.steps.size(), 0);
  std::map<std::tuple<int32_t, int32_t, int32_t>, uint64_t> quoted;
  for (size_t i = 0; i < m.steps.size(); ++i) {
    const interfaces::ResourceStep& st = m.steps[i];
    if (st.rows <= 0 || st.kind == interfaces::StepKind::drafter_round) continue;
    if (st.pos_begin >= 0 && st.phase == interfaces::ManifestPhase::decode) continue;
    const int32_t rows = st.rows;
    const int32_t enclosing = enclosing_rows_of(st);
    const int32_t kind = int32_t(st.kind);
    const auto key = std::tuple{rows, enclosing, kind};
    auto [slot, fresh] = quoted.try_emplace(key, 0);
    if (fresh) {
      const int rc = query(rows, enclosing, kind, &slot->second);
      if (rc != 0) {
        if (err)
          *err = "the backend refused the prefill workspace minimum for rows=" + std::to_string(rows) +
                 " enclosing rows=" + std::to_string(enclosing) + " step kind=" + std::to_string(kind) +
                 " (query returned " + std::to_string(rc) + ")";
        return false;
      }
    }
    floors[i] = slot->second;
  }
  for (size_t i = 0; i < m.steps.size(); ++i) {
    // The raises that cannot land (an op, or carry plus its largest op, already at the byte ceiling): refused
    // before any step moves. workspace_bytes() is carry + widest, so a carry that wraps it would make the floor
    // comparison below (and any later walk peak) read a wrapped total, and a raise from that wrapped declared
    // would claim the floor while the true total is past the ceiling.
    const interfaces::ResourceStep& st = m.steps[i];
    if (st.workspace_ops.empty()) continue;
    uint64_t widest = 0;
    for (const auto& op : st.workspace_ops) widest = op.bytes > widest ? op.bytes : widest;
    if (st.workspace_carry_bytes > std::numeric_limits<uint64_t>::max() - widest) {
      if (err) *err = "the prefill workspace minimum overflows a step's workspace";
      return false;
    }
    if (floors[i] <= st.workspace_bytes()) continue;
    if (floors[i] - st.workspace_bytes() > std::numeric_limits<uint64_t>::max() - widest) {
      if (err) *err = "the prefill workspace minimum overflows a step's workspace";
      return false;
    }
  }
  for (size_t i = 0; i < m.steps.size(); ++i) {
    const uint64_t floor = floors[i];
    if (floor == 0) continue;
    interfaces::ResourceStep& st = m.steps[i];
    const uint64_t declared = st.workspace_bytes();
    if (floor <= declared) continue;
    if (st.workspace_ops.empty()) {
      const uint64_t op = floor - st.workspace_carry_bytes;
      st.workspace_ops.push_back({"backend prefill workspace minimum", op, {{"backend prefill workspace minimum", op}}});
      continue;
    }
    size_t widest = 0;
    for (size_t k = 1; k < st.workspace_ops.size(); ++k)
      if (st.workspace_ops[k].bytes > st.workspace_ops[widest].bytes) widest = k;
    auto& op = st.workspace_ops[widest];
    const uint64_t shortfall = floor - declared;  // checked not to overflow above
    op.bytes += shortfall;
    op.items.push_back({"backend prefill workspace minimum", shortfall});
  }
  return true;
}

}  // namespace flyx::exec
