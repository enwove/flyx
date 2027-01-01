// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The manifests a unified load reserves fixed VAs and publishes from (Engine::reserve_load_resource_vas,
// Engine::place_load_weights): the primary prefill pass, the optional layer-by-layer prefill and the decode
// round.  The VA capacity round (capacity_round_rows) is asked first; on the tree route a model that refuses it is asked
// the round a request without a drafter runs (one row), so a model stating only that round still loads and one stating
// the wide round keeps it.  On the tree route a required manifest (prefill, decode) that is empty or refused fails the
// load with the model's reason; the optional layer-by-layer shape may be refused.  Off the tree route (a model's own
// resource_manifest) an empty prefill publishes nothing, as before.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "core/interfaces/resource_manifest.h"

namespace flyx::exec {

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

}  // namespace flyx::exec
