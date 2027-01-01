// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The decode layout of a model whose head is tied to its embedding (Qwen3.5-4B's, Gemma 4's): the head's step reads
// the embed object's table whole every round (EmbedRead::whole_table), so the table is worth its place on the card as
// a head of its own would be, not as an embedding's few gathered rows.  On a synthetic decode manifest (a 256 MiB
// table, four 64 MiB dense layers, a head holding its norm alone) the device budget shrinks until something must stay
// in host memory: the first to go is a dense layer, never the table; a head that reads only its own matrix leaves the
// table to go first.  Without a drafter no placement reads the draft share a round is stamped with, nor the weights
// of a drafter the manifest states beside the model's: shares 1 and 0 give one layout at every budget down to the
// first that leaves a dense layer or the table off the card (the share only keys the decode layout cache).  CPU only,
// synthetic inputs (no device, no weights).
#include <algorithm>
#include <cstdint>
#include <string>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/unified_planner.h"
#include "tests/common/check.h"

using namespace flyx;
using namespace flyx::interfaces;
using namespace flyx::plan;
using flyx::test::check;

namespace {

constexpr int kLayers = 4;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kTable = 256 * kMiB, kDense = 64 * kMiB, kHeadOwn = 2 * kMiB;
constexpr uint64_t kDrafterContext = 96 * kMiB, kDrafterDraft = 128 * kMiB;

// tied: the head step reads the embed object whole; else the head object holds a matrix of the table's size.
// drafter: a drafter's weights beside the model's, with the steps that read them as a drafting load's manifest states
// them: a context part larger than a dense layer, which its context step reads every round unless that step may wait
// for a round that drafts, and a draft part its round reads.
ResourceManifest build_manifest(const ManifestRequest& req, bool tied, bool drafter = false) {
  ResourceManifest m;
  m.visits = kLayers;
  const int rows = std::max(req.rows, 1);
  const int64_t ctx = std::max<int64_t>(req.context, rows);
  auto add = [&](std::string name, ObjectKind kind, ObjectOwner owner, uint64_t bytes, int part = 0) {
    ResourceObject o;
    o.kind = kind;
    o.owner = owner;
    o.scope = default_object_scope(kind);
    o.session_id = (o.scope == ObjectScope::session) ? req.session_id : 0;
    o.name = std::move(name);
    o.bytes = bytes;
    o.part = part;
    o.persistent = (kind == ObjectKind::kv_exact);
    return m.add_object(std::move(o));
  };
  const int emb = add("embed", ObjectKind::embed_weights, {OwnerKind::model, 0}, kTable);
  const int head = add("head", ObjectKind::head_weights, {OwnerKind::model, 0}, tied ? kHeadOwn : kTable);
  const uint64_t row_bytes = uint64_t(rows) * 4096ull * 2ull;
  const int row = add("rows", ObjectKind::row_result, {OwnerKind::region, 0}, row_bytes);
  const uint64_t kv_bytes = std::max<uint64_t>(uint64_t(ctx) * 4096ull, 1ull << 20);

  ResourceStep embed;
  embed.kind = StepKind::embed;
  embed.name = "embed";
  embed.rows = rows;
  embed.uses.push_back(StepUse{emb, 0, kTable, Access::read, 0, uint64_t(rows) * 4096ull});
  embed.uses.push_back(StepUse{row, 0, row_bytes, Access::write, row_bytes});
  m.steps.push_back(std::move(embed));
  for (int p = 0; p < kLayers; ++p) {
    const int dense = add("L" + std::to_string(p) + ".dense", ObjectKind::dense_weights, {OwnerKind::layer, p}, kDense);
    const int kv = add("V" + std::to_string(p) + ".kv", ObjectKind::kv_exact, {OwnerKind::visit, p}, kv_bytes);
    ResourceStep s;
    s.kind = StepKind::layer;
    s.name = "v" + std::to_string(p);
    s.visit = p;
    s.physical_layer = p;
    s.rows = rows;
    s.uses.push_back(StepUse{row, 0, row_bytes, Access::read_write, row_bytes});
    s.uses.push_back(StepUse{dense, 0, kDense, Access::read, 0, 0});
    s.uses.push_back(StepUse{kv, 0, kv_bytes, Access::read_write, uint64_t(rows) * 4096ull, 0});
    m.steps.push_back(std::move(s));
  }
  ResourceStep h;
  h.kind = StepKind::head;
  h.name = "head";
  h.rows = rows;
  h.uses.push_back(StepUse{row, 0, row_bytes, Access::read, 0, 0});
  h.uses.push_back(StepUse{head, 0, tied ? kHeadOwn : kTable, Access::read, 0, 0});
  if (tied) h.uses.push_back(StepUse{emb, 0, kTable, Access::read, 0, kTable});
  m.steps.push_back(std::move(h));
  if (drafter) {
    const ObjectOwner model{OwnerKind::model, 0};
    const int context_part = add("drafter context part", ObjectKind::drafter_weights, model, kDrafterContext, 0);
    const int draft_part = add("drafter draft part", ObjectKind::drafter_weights, model, kDrafterDraft, 1);
    m.objects[size_t(context_part)].read_by_context = true;
    m.objects[size_t(context_part)].context_may_wait = true;
    ResourceStep context;
    context.kind = StepKind::drafter_context;
    context.name = "drafter context";
    context.rows = rows;
    context.uses.push_back(StepUse{context_part, 0, kDrafterContext, Access::read, 0, 0});
    m.steps.push_back(std::move(context));
    ResourceStep round;
    round.kind = StepKind::drafter_round;
    round.name = "drafter round";
    round.rows = rows;
    round.uses.push_back(StepUse{context_part, 0, kDrafterContext, Access::read, 0, 0});
    round.uses.push_back(StepUse{draft_part, 0, kDrafterDraft, Access::read, 0, 0});
    m.steps.push_back(std::move(round));
  }
  return m;
}

HardwareSpeeds speeds() {
  HardwareSpeeds sp;
  sp.pcie_h2d_bytes_per_ms = 25.0e6;
  sp.pcie_d2h_bytes_per_ms = 25.0e6;
  sp.stage_bytes_per_ms = 15.0e6;
  sp.decode_copy_bytes_per_ms = 25.0e6;
  sp.host_read_bytes_per_ms = 25.0e6;
  sp.gpu_hbm_bytes_per_ms = 400.0e6;
  sp.gpu_compute_flops_per_ms = 70.0e9;
  sp.gpu_attn_flops_per_ms = 60.0e9;
  sp.gemm_anchors = {{1, 8.0e9}, {64, 40.0e9}, {512, 60.0e9}, {4096, 70.0e9}};
  return sp;
}

struct Placement {
  bool ok = false;
  bool table = false;        // the embed object on the card
  int dense = 0;             // dense layers on the card
  int drafter_parts = 0;     // drafter parts on the card
  uint64_t layout_hash = 0;  // the plan's (UnifiedPlan::layout_hash)
};

// A round that drafts nothing (WorkBatch::speculation false) stamped with `draft_share`.  `drafter`: the manifest
// states a drafter's weights (build_manifest's), its context step waiting once in 64 rows (context_read_rows).
Placement place(bool tied, uint64_t device_bytes, double draft_share = 1.0, bool drafter = false) {
  const HardwareSpeeds sp = speeds();
  PlanRequest req;
  req.speeds = &sp;
  req.build_manifest = [tied, drafter](const ManifestRequest& mr) { return build_manifest(mr, tied, drafter); };
  req.work.rows = 1;
  req.work.pos_begin = 1024;
  req.work.max_ctx = 4096;
  req.work.is_decode_round = true;
  req.work.draft_share = draft_share;
  req.work.context_read_rows = drafter ? 64 : 0;
  req.state.budgets.device_bytes = device_bytes;
  req.state.budgets.pinned_bytes = 8192 * kMiB;
  req.state.budgets.ram_bytes = 16384 * kMiB;
  req.state.active_classes_mask = ~0u;
  UnifiedPlanner planner;
  const UnifiedPlan p = planner.solve_decode_layout(req, 1024, false);
  Placement out;
  if (!p.ok || p.layers.size() != size_t(kLayers) + 2) return out;
  out.ok = true;
  out.layout_hash = p.layout_hash;
  out.table = p.layers.front().dense_on_device;
  for (size_t l = 1; l + 1 < p.layers.size(); ++l) out.dense += p.layers[l].dense_on_device ? 1 : 0;
  for (const ResourceObject& o : p.manifest->objects)
    if (o.kind == ObjectKind::drafter_weights && p.walk_plan.keep[size_t(o.id)] == Keep::resident) ++out.drafter_parts;
  return out;
}

// From a budget that holds every weight down to the first that does not: what leaves the card first.
void first_to_leave(bool tied) {
  const std::string what = tied ? "tied head: " : "head of its own: ";
  uint64_t budget = 2048 * kMiB;
  const Placement all = place(tied, budget);
  check(all.ok && all.table && all.dense == kLayers, what + "a roomy card holds every weight");
  Placement first;
  for (budget -= 16 * kMiB; budget > 64 * kMiB; budget -= 16 * kMiB) {
    first = place(tied, budget);
    if (!first.ok || !first.table || first.dense < kLayers) break;
  }
  check(first.ok, what + "a layout at the first budget that does not hold every weight");
  if (tied)
    check(first.table && first.dense == kLayers - 1,
          what + "a dense layer leaves the card first; the table every round reads whole stays");
  else
    check(!first.table && first.dense == kLayers,
          what + "the embedding's table, a few rows a round, leaves the card first");
}

// No drafter (WorkBatch::speculation false): a round stamped with draft share 1 and one stamped with 0 are placed
// alike, the drafter's weights the manifest states unread (off the card), from a budget that holds every weight of the
// model down to the first that leaves a dense layer or the table off the card.
void share_is_not_read_without_a_drafter(bool tied) {
  const std::string what = tied ? "tied head: " : "head of its own: ";
  for (uint64_t budget = 2048 * kMiB; budget > 64 * kMiB; budget -= 16 * kMiB) {
    const Placement one = place(tied, budget, 1.0, /*drafter=*/true), zero = place(tied, budget, 0.0, true);
    check(one.ok && zero.ok && one.layout_hash == zero.layout_hash && one.table == zero.table &&
              one.dense == zero.dense && one.drafter_parts == 0 && zero.drafter_parts == 0,
          what + "draft shares 1 and 0 place alike on " + std::to_string(budget / kMiB) +
              " MiB, the drafter's weights unread");
    if (!one.ok || !one.table || one.dense < kLayers) break;
  }
}

}  // namespace

int main() {
  first_to_leave(true);
  first_to_leave(false);
  share_is_not_read_without_a_drafter(true);
  share_is_not_read_without_a_drafter(false);
  return flyx::test::finish("tied_head_decode_test");
}
