// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/pool_layout.h"

#include <algorithm>
#include <stdexcept>
#include <unordered_map>

namespace flyx::plan {

using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

namespace {

bool packable_kind(ObjectKind k) {
  return k == ObjectKind::dense_weights || k == ObjectKind::expert_group || k == ObjectKind::embed_weights ||
         k == ObjectKind::head_weights || k == ObjectKind::drafter_weights;
}

// Watermark zones, lowest offset first.
enum Zone : int { kDrafter = 0, kHead = 1, kLayer = 2, kEmbed = 3 };

Zone zone_of(const ResourceObject& o) {
  switch (o.kind) {
    case ObjectKind::drafter_weights: return kDrafter;
    case ObjectKind::embed_weights: return kEmbed;
    case ObjectKind::head_weights: return kHead;
    default: return o.owner.kind == OwnerKind::layer ? kLayer : kHead;
  }
}

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }

bool overlaps(uint64_t lo, uint64_t hi, const PoolSlotLayout& s) { return lo < s.offset + s.bytes && s.offset < hi; }

PoolLayout refused(std::string why) {
  PoolLayout l;
  l.valid = false;
  l.error = std::move(why);
  return l;
}

}  // namespace

const PoolSlotLayout* PoolLayout::find(int object_id) const {
  for (const PoolSlotLayout& s : slots)
    if (s.object_id == object_id) return &s;
  return nullptr;
}

bool pool_layout_fixed_kind(ObjectKind kind) {
  return kind == ObjectKind::kv_exact || kind == ObjectKind::kv_draft || kind == ObjectKind::recurrent_state;
}

PoolLayout build_pool_layout(const ResourceManifest& m, const PoolLayoutRequest& req) {
  const size_t n = m.objects.size();
  if (req.alignment == 0 || (req.alignment & (req.alignment - 1)) != 0)
    return refused("pool alignment " + std::to_string(req.alignment) + " is not a power of two");
  if (!req.heat.empty() && req.heat.size() != n) return refused("heat does not match the manifest's objects");
  if (!req.fixed_va.empty() && req.fixed_va.size() != n) return refused("fixed_va does not match the manifest's objects");

  struct Entry {
    int id;
    Zone zone;
    int layer;   // descending within kLayer
    int sub;     // within a layer: expert groups (0) below dense weights (1)
    double heat;
    uint32_t expert_first;
  };
  PoolLayout out;
  std::vector<uint8_t> seen(n, 0);
  std::vector<Entry> entries;
  entries.reserve(req.objects.size());
  for (int id : req.objects) {
    if (id < 0 || size_t(id) >= n) return refused("object id " + std::to_string(id) + " is outside the manifest");
    if (seen[size_t(id)]++) return refused("object id " + std::to_string(id) + " is requested twice");
    const ResourceObject& o = m.objects[size_t(id)];
    if (o.id != id) return refused("manifest object " + std::to_string(id) + " carries id " + std::to_string(o.id));
    if (pool_layout_fixed_kind(o.kind) || (!req.fixed_va.empty() && req.fixed_va[size_t(id)] != 0)) {
      out.fixed_objects.push_back(id);
      continue;
    }
    if (!packable_kind(o.kind)) return refused("object '" + o.name + "' is not a kind a decode phase pool holds");
    if (o.bytes == 0) continue;
    const Zone z = zone_of(o);
    entries.push_back({id, z, z == kLayer ? o.owner.index : 0, o.kind == ObjectKind::expert_group ? 0 : 1,
                       req.heat.empty() ? 0.0 : req.heat[size_t(id)], o.expert_first});
  }
  std::sort(out.fixed_objects.begin(), out.fixed_objects.end());
  const bool by_heat = !req.heat.empty();
  std::sort(entries.begin(), entries.end(), [by_heat](const Entry& a, const Entry& b) {
    if (a.zone != b.zone) return a.zone < b.zone;
    if (a.layer != b.layer) return a.layer > b.layer;  // L_{N-1} lowest, L_0 highest
    if (a.sub != b.sub) return a.sub < b.sub;
    if (a.sub == 0) {
      if (by_heat && a.heat != b.heat) return a.heat < b.heat;  // coldest lowest
      if (a.expert_first != b.expert_first) return a.expert_first > b.expert_first;
    }
    return a.id < b.id;
  });
  out.slots.reserve(entries.size());
  uint64_t cursor = 0;
  for (const Entry& e : entries) {
    const uint64_t bytes = m.objects[size_t(e.id)].bytes;
    const uint64_t offset = align_up(cursor, req.alignment);
    if (offset < cursor || offset + bytes < offset) return refused("the pool layout overflows 64-bit offsets");
    out.slots.push_back({e.id, offset, bytes, false});
    cursor = offset + bytes;
  }
  out.end_bytes = cursor;
  return out;
}

std::string validate_pool_layout(const ResourceManifest& m, const PoolLayout& layout, uint64_t alignment) {
  if (!layout.valid) return "the layout was refused: " + layout.error;
  if (alignment == 0 || (alignment & (alignment - 1)) != 0) return "alignment is not a power of two";
  std::vector<uint8_t> seen(m.objects.size(), 0);
  uint64_t prev_end = 0, dual_bytes = 0;
  for (size_t i = 0; i < layout.slots.size(); ++i) {
    const PoolSlotLayout& s = layout.slots[i];
    const std::string at = "slot " + std::to_string(i);
    if (s.object_id < 0 || size_t(s.object_id) >= m.objects.size()) return at + " names no manifest object";
    if (seen[size_t(s.object_id)]++) return at + " repeats object " + std::to_string(s.object_id);
    const ResourceObject& o = m.objects[size_t(s.object_id)];
    if (pool_layout_fixed_kind(o.kind)) return at + " packs persistent state '" + o.name + "' that keeps a fixed VA";
    if (!packable_kind(o.kind)) return at + " packs '" + o.name + "', not a decode pool kind";
    if (s.bytes != o.bytes || s.bytes == 0) return at + " bytes differ from object '" + o.name + "'";
    if (s.offset % alignment != 0) return at + " is not aligned";
    if (s.offset < prev_end) return at + " overlaps or precedes the slot before it";
    if (s.dual_copy) {
      if (s.offset + s.bytes > layout.dual_copy_boundary) return at + " is dual_copy above the boundary";
      dual_bytes += s.bytes;
    }
    prev_end = s.offset + s.bytes;
  }
  if (prev_end != layout.end_bytes) return "end_bytes is not the last slot's end";
  if (dual_bytes != layout.dual_copy_bytes) return "dual_copy_bytes is not the sum of dual_copy slots";
  for (int id : layout.fixed_objects) {
    if (id < 0 || size_t(id) >= m.objects.size()) return "a fixed object names no manifest object";
    if (seen[size_t(id)]) return "object " + std::to_string(id) + " is both fixed and packed";
  }
  return {};
}

void tag_dual_copy(PoolLayout& layout, uint64_t boundary) {
  layout.dual_copy_boundary = boundary;
  layout.dual_copy_bytes = 0;
  for (PoolSlotLayout& s : layout.slots) {
    s.dual_copy = s.offset + s.bytes <= boundary;
    if (s.dual_copy) layout.dual_copy_bytes += s.bytes;
  }
}

std::vector<ClobberEntry> clobber_list(const PoolLayout& decode_layout, const std::vector<StepArenaWrite>& writes) {
  const auto& slots = decode_layout.slots;
  std::vector<int> first_step(slots.size(), -1);
  for (const StepArenaWrite& w : writes) {
    if (w.step < 0) throw std::invalid_argument("clobber_list: a write has a negative step");
    if (w.hi <= w.lo) continue;
    // Slots are ascending and disjoint: the first one that ends past w.lo is the first that can overlap.
    auto it = std::upper_bound(slots.begin(), slots.end(), w.lo,
                               [](uint64_t lo, const PoolSlotLayout& s) { return lo < s.offset + s.bytes; });
    for (; it != slots.end() && it->offset < w.hi; ++it) {
      if (!overlaps(w.lo, w.hi, *it)) continue;
      int& f = first_step[size_t(it - slots.begin())];
      if (f < 0 || w.step < f) f = w.step;
    }
  }
  std::vector<std::pair<int, size_t>> hit;  // (first step, slot index): slot index orders by offset
  for (size_t i = 0; i < slots.size(); ++i)
    if (first_step[i] >= 0) hit.push_back({first_step[i], i});
  std::sort(hit.begin(), hit.end());
  std::vector<ClobberEntry> out;
  out.reserve(hit.size());
  for (const auto& [step, i] : hit)
    out.push_back({slots[i].object_id, step, slots[i].dual_copy ? ClobberAction::drop : ClobberAction::evict});
  return out;
}

void compute_in_place_promotions(const PoolLayout& decode_layout, const std::vector<StepArenaWrite>& writes,
                                 std::vector<StreamedPull>& pulls) {
  std::unordered_map<int, const PoolSlotLayout*> slot_of;
  slot_of.reserve(decode_layout.slots.size());
  for (const PoolSlotLayout& s : decode_layout.slots) slot_of.emplace(s.object_id, &s);
  for (StreamedPull& p : pulls) {
    p.promote_in_place = false;
    const auto it = slot_of.find(p.object_id);
    if (it == slot_of.end()) continue;  // (a) not decode-resident
    const PoolSlotLayout& s = *it->second;
    if (p.arena_offset != s.offset || p.piece_offset != 0 || p.bytes < s.bytes) continue;  // (b)
    bool overwritten = false;  // (c)
    for (const StepArenaWrite& w : writes) {
      if (w.hi <= w.lo || !overlaps(w.lo, w.hi, s)) continue;
      if (w.step > p.step || (w.step == p.step && w.object_id != p.object_id)) {
        overwritten = true;
        break;
      }
    }
    p.promote_in_place = !overwritten;
  }
}

}  // namespace flyx::plan
