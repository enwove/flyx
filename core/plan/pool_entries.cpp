// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/pool_entries.h"

#include <algorithm>

#include "core/plan/manifest_objects.h"
#include "core/plan/pool_gaps.h"

namespace flyx::plan::pool {

using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

namespace {

Zone zone_of(const ResourceObject& o) {
  switch (o.kind) {
    case ObjectKind::drafter_weights: return kDrafter;
    case ObjectKind::embed_weights: return kEmbed;
    case ObjectKind::head_weights: return kHead;
    default: return o.owner.kind == OwnerKind::layer ? kLayer : kHead;
  }
}

}  // namespace

std::string collect_entries(const ResourceManifest& m, const PoolLayoutRequest& req, std::vector<int>* fixed_objects,
                            std::vector<PackEntry>* entries) {
  const size_t n = m.objects.size();
  if (req.alignment == 0 || (req.alignment & (req.alignment - 1)) != 0)
    return "pool alignment " + std::to_string(req.alignment) + " is not a power of two";
  if (!req.heat.empty() && req.heat.size() != n) return "heat does not match the manifest's objects";
  if (!req.fixed_va.empty() && req.fixed_va.size() != n) return "fixed_va does not match the manifest's objects";

  std::vector<uint8_t> seen(n, 0);
  entries->reserve(req.objects.size());
  for (int id : req.objects) {
    if (id < 0 || size_t(id) >= n) return "object id " + std::to_string(id) + " is outside the manifest";
    if (seen[size_t(id)]++) return "object id " + std::to_string(id) + " is requested twice";
    const ResourceObject& o = m.objects[size_t(id)];
    if (o.id != id) return "manifest object " + std::to_string(id) + " carries id " + std::to_string(o.id);
    if (pool_layout_fixed_kind(o.kind) || (!req.fixed_va.empty() && req.fixed_va[size_t(id)] != 0)) {
      fixed_objects->push_back(id);
      continue;
    }
    if (!is_weight_object_kind(o.kind)) return "object '" + o.name + "' is not a kind a decode phase pool holds";
    if (o.bytes == 0) continue;
    const Zone z = zone_of(o);
    entries->push_back({id, z, z == kLayer ? o.owner.index : 0, o.kind == ObjectKind::expert_group ? 0 : 1,
                        req.heat.empty() ? 0.0 : req.heat[size_t(id)], o.expert_first});
  }
  if (!std::is_sorted(fixed_objects->begin(), fixed_objects->end()))
    std::sort(fixed_objects->begin(), fixed_objects->end());
  return {};
}

void sort_entries(std::vector<PackEntry>& entries, bool by_heat) {
  std::sort(entries.begin(), entries.end(), [by_heat](const PackEntry& a, const PackEntry& b) {
    if (a.zone != b.zone) return a.zone < b.zone;
    if (a.layer != b.layer) return a.layer > b.layer;  // L_{N-1} lowest, L_0 highest
    if (a.sub != b.sub) return a.sub < b.sub;
    if (a.sub == 0) {
      if (by_heat && a.heat != b.heat) return a.heat < b.heat;  // coldest lowest
      if (a.expert_first != b.expert_first) return a.expert_first > b.expert_first;
    }
    return a.id < b.id;
  });
}

bool pack_entries_from(const ResourceManifest& m, std::vector<PackEntry>& entries, bool by_heat, uint64_t start,
                       uint64_t align, std::vector<PoolSlotLayout>* out) {
  sort_entries(entries, by_heat);
  out->clear();
  out->reserve(entries.size());
  uint64_t cursor = start;
  for (const PackEntry& e : entries) {
    const uint64_t bytes = m.objects[size_t(e.id)].bytes;
    const uint64_t off = align_up(cursor, align);
    if (off < cursor || off + bytes < off) return false;
    out->push_back({e.id, off, bytes, false});
    cursor = off + bytes;
  }
  return true;
}

PoolLayout refused(std::string why) {
  PoolLayout l;
  l.valid = false;
  l.error = std::move(why);
  return l;
}

}  // namespace flyx::plan::pool
