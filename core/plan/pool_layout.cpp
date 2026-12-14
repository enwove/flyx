// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/pool_layout.h"

#include <algorithm>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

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

struct PackEntry {
  int id;
  Zone zone;
  int layer;  // descending within kLayer
  int sub;    // within a layer: expert groups (0) below dense weights (1)
  double heat;
  uint32_t expert_first;
};

// Validates `req` and partitions requested objects into fixed_objects (ascending id) and watermark-sorted packable
// entries.  Returns an empty string on success.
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
    if (!packable_kind(o.kind)) return "object '" + o.name + "' is not a kind a decode phase pool holds";
    if (o.bytes == 0) continue;
    const Zone z = zone_of(o);
    entries->push_back({id, z, z == kLayer ? o.owner.index : 0, o.kind == ObjectKind::expert_group ? 0 : 1,
                        req.heat.empty() ? 0.0 : req.heat[size_t(id)], o.expert_first});
  }
  std::sort(fixed_objects->begin(), fixed_objects->end());
  const bool by_heat = !req.heat.empty();
  std::sort(entries->begin(), entries->end(), [by_heat](const PackEntry& a, const PackEntry& b) {
    if (a.zone != b.zone) return a.zone < b.zone;
    if (a.layer != b.layer) return a.layer > b.layer;  // L_{N-1} lowest, L_0 highest
    if (a.sub != b.sub) return a.sub < b.sub;
    if (a.sub == 0) {
      if (by_heat && a.heat != b.heat) return a.heat < b.heat;  // coldest lowest
      if (a.expert_first != b.expert_first) return a.expert_first > b.expert_first;
    }
    return a.id < b.id;
  });
  return {};
}

// Computes aligned free intervals [lo, hi) inside [floor, ceiling) around sorted disjoint `occupied` slots.
std::vector<std::pair<uint64_t, uint64_t>> free_gaps(const std::vector<std::pair<uint64_t, uint64_t>>& occupied,
                                                     uint64_t floor, uint64_t ceiling, uint64_t align) {
  std::vector<std::pair<uint64_t, uint64_t>> gaps;
  uint64_t cursor = align_up(floor, align);
  for (const auto& [lo, hi] : occupied) {
    if (hi <= cursor) continue;
    if (lo >= ceiling) break;
    if (lo > cursor) gaps.push_back({cursor, lo});
    cursor = align_up(hi, align);
    if (cursor >= ceiling) break;
  }
  if (cursor < ceiling) gaps.push_back({cursor, ceiling});
  return gaps;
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
  PoolLayout out;
  std::vector<PackEntry> entries;
  if (std::string err = collect_entries(m, req, &out.fixed_objects, &entries); !err.empty()) return refused(err);
  out.slots.reserve(entries.size());
  uint64_t cursor = 0;
  for (const PackEntry& e : entries) {
    const uint64_t bytes = m.objects[size_t(e.id)].bytes;
    const uint64_t offset = align_up(cursor, req.alignment);
    if (offset < cursor || offset + bytes < offset) return refused("the pool layout overflows 64-bit offsets");
    out.slots.push_back({e.id, offset, bytes, false});
    cursor = offset + bytes;
  }
  out.end_bytes = cursor;
  return out;
}

PoolLayout update_pool_layout(const ResourceManifest& m, const PoolLayoutRequest& req, const PoolLayout* prev,
                              uint64_t ceiling_bytes) {
  if (!prev || !prev->valid || prev->slots.empty()) return build_pool_layout(m, req);
  PoolLayout out;
  std::vector<PackEntry> entries;
  if (std::string err = collect_entries(m, req, &out.fixed_objects, &entries); !err.empty()) return refused(err);
  if (entries.empty()) return out;

  const uint64_t align = req.alignment;
  uint64_t packed_bytes = 0;
  for (const PackEntry& e : entries) packed_bytes += align_up(m.objects[size_t(e.id)].bytes, align);
  const uint64_t eff_ceiling = ceiling_bytes > 0 ? ceiling_bytes : std::max(prev->end_bytes, packed_bytes);
  if (eff_ceiling < packed_bytes) return build_pool_layout(m, req);

  std::unordered_map<int, const PoolSlotLayout*> prev_by_id;
  prev_by_id.reserve(prev->slots.size());
  for (const PoolSlotLayout& s : prev->slots) prev_by_id.emplace(s.object_id, &s);

  std::vector<PoolSlotLayout> kept;
  std::vector<int> incoming;
  kept.reserve(entries.size());
  for (const PackEntry& e : entries) {
    const uint64_t bytes = m.objects[size_t(e.id)].bytes;
    const auto it = prev_by_id.find(e.id);
    if (it != prev_by_id.end() && it->second->bytes == bytes && (it->second->offset % align) == 0 &&
        it->second->offset + bytes <= eff_ceiling) {
      kept.push_back({e.id, it->second->offset, bytes, false});
    } else {
      incoming.push_back(e.id);
    }
  }
  // Drop any overlapping slots from a malformed `prev` into `incoming`.
  std::sort(kept.begin(), kept.end(), [](const PoolSlotLayout& a, const PoolSlotLayout& b) {
    return a.offset < b.offset;
  });
  {
    std::vector<PoolSlotLayout> clean;
    clean.reserve(kept.size());
    uint64_t prev_end = 0;
    for (const PoolSlotLayout& s : kept) {
      if (s.offset >= prev_end) {
        clean.push_back(s);
        prev_end = s.offset + s.bytes;
      } else {
        incoming.push_back(s.object_id);
      }
    }
    kept.swap(clean);
  }

  auto try_place = [&](const std::vector<PoolSlotLayout>& cur_kept, std::vector<int> to_place,
                       std::vector<PoolSlotLayout>* merged_out) -> bool {
    std::vector<std::pair<uint64_t, uint64_t>> occ;
    occ.reserve(cur_kept.size());
    for (const PoolSlotLayout& s : cur_kept) occ.push_back({s.offset, s.offset + s.bytes});
    auto gaps = free_gaps(occ, 0, eff_ceiling, align);
    std::sort(to_place.begin(), to_place.end(), [&](int a, int b) {
      const uint64_t ba = m.objects[size_t(a)].bytes, bb = m.objects[size_t(b)].bytes;
      return ba != bb ? ba > bb : a < b;
    });
    std::vector<PoolSlotLayout> placed;
    placed.reserve(to_place.size());
    for (int id : to_place) {
      const uint64_t bytes = m.objects[size_t(id)].bytes;
      size_t best = gaps.size();
      uint64_t best_len = UINT64_MAX;
      for (size_t gi = 0; gi < gaps.size(); ++gi) {
        const uint64_t len = gaps[gi].second - gaps[gi].first;
        if (len >= bytes && len < best_len) {
          best = gi;
          best_len = len;
        }
      }
      if (best == gaps.size()) return false;
      const uint64_t off = gaps[best].first;
      placed.push_back({id, off, bytes, false});
      const uint64_t next_lo = align_up(off + bytes, align);
      if (next_lo < gaps[best].second) {
        gaps[best].first = next_lo;
      } else {
        gaps.erase(gaps.begin() + ptrdiff_t(best));
      }
    }
    merged_out->clear();
    merged_out->reserve(cur_kept.size() + placed.size());
    merged_out->insert(merged_out->end(), cur_kept.begin(), cur_kept.end());
    merged_out->insert(merged_out->end(), placed.begin(), placed.end());
    std::sort(merged_out->begin(), merged_out->end(),
              [](const PoolSlotLayout& a, const PoolSlotLayout& b) { return a.offset < b.offset; });
    return true;
  };

  auto finish = [&](std::vector<PoolSlotLayout> slots) {
    out.slots = std::move(slots);
    out.end_bytes = out.slots.empty() ? 0 : (out.slots.back().offset + out.slots.back().bytes);
    return out;
  };

  std::vector<PoolSlotLayout> merged;
  if (try_place(kept, incoming, &merged)) return finish(std::move(merged));

  // Same-size interior hole closing: pull tail kept slots down into same-size interior holes so scattered holes
  // coalesce into one contiguous free span at the slab boundary (handles cross-size MoE swaps in O(delta) moves).
  {
    std::vector<PoolSlotLayout> compacted = kept;
    for (size_t iter = 0; iter < compacted.size(); ++iter) {
      std::sort(compacted.begin(), compacted.end(),
                [](const PoolSlotLayout& a, const PoolSlotLayout& b) { return a.offset < b.offset; });
      std::vector<std::pair<uint64_t, uint64_t>> occ;
      occ.reserve(compacted.size());
      for (const PoolSlotLayout& s : compacted) occ.push_back({s.offset, s.offset + s.bytes});
      const uint64_t cur_end = compacted.empty() ? 0 : (compacted.back().offset + compacted.back().bytes);
      auto gaps = free_gaps(occ, 0, cur_end, align);
      bool moved_any = false;
      for (const auto& [g_lo, g_hi] : gaps) {
        const uint64_t g_len = g_hi - g_lo;
        // Find the highest-offset kept slot strictly above g_lo whose aligned size evenly divides g_len.
        for (size_t i = compacted.size(); i-- > 0;) {
          if (compacted[i].offset <= g_lo) break;
          const uint64_t sb = align_up(compacted[i].bytes, align);
          if (sb > 0 && sb <= g_len && (g_len % sb) == 0) {
            compacted[i].offset = g_lo;
            moved_any = true;
            break;
          }
        }
        if (moved_any) break;
      }
      if (!moved_any) break;
      std::sort(compacted.begin(), compacted.end(),
                [](const PoolSlotLayout& a, const PoolSlotLayout& b) { return a.offset < b.offset; });
      if (try_place(compacted, incoming, &merged)) return finish(std::move(merged));
    }
    kept.swap(compacted);
  }

  // Bounded tail slide: vacate up to min(kept/4, 24) highest-offset kept slots to absorb straddling slack.
  const size_t max_pops = std::min(kept.size() / 4, size_t(24));
  for (size_t pop = 0; pop < max_pops && !kept.empty(); ++pop) {
    incoming.push_back(kept.back().object_id);
    kept.pop_back();
    if (try_place(kept, incoming, &merged)) return finish(std::move(merged));
  }

  return build_pool_layout(m, req);
}

PoolLayout build_prefill_resident_slots(const ResourceManifest& m, const PoolLayoutRequest& req, uint64_t arena_bytes,
                                        const PoolLayout* decode_layout, uint64_t ceiling_bytes,
                                        uint64_t hard_ceiling_bytes) {
  PoolLayout out;
  std::vector<PackEntry> entries;
  if (std::string err = collect_entries(m, req, &out.fixed_objects, &entries); !err.empty()) return refused(err);
  if (entries.empty()) return out;

  const uint64_t align = req.alignment;
  const uint64_t floor = align_up(arena_bytes, align);
  const uint64_t eff_hard = hard_ceiling_bytes;
  std::vector<PoolSlotLayout> stationary;
  std::vector<PackEntry> displaced;
  stationary.reserve(entries.size());
  for (const PackEntry& e : entries) {
    const uint64_t bytes = m.objects[size_t(e.id)].bytes;
    if (decode_layout && decode_layout->valid) {
      if (const PoolSlotLayout* s = decode_layout->find(e.id);
          s && s->bytes == bytes && s->offset >= floor && (s->offset % align) == 0 &&
          (eff_hard == 0 || s->offset + bytes <= eff_hard)) {
        stationary.push_back({e.id, s->offset, bytes, s->dual_copy});
        continue;
      }
    }
    displaced.push_back(e);
  }
  std::sort(stationary.begin(), stationary.end(),
            [](const PoolSlotLayout& a, const PoolSlotLayout& b) { return a.offset < b.offset; });

  std::vector<PoolSlotLayout> placed = stationary;
  auto build_occ = [&](const std::vector<PoolSlotLayout>& cur, bool include_decode) {
    std::vector<std::pair<uint64_t, uint64_t>> occ;
    occ.reserve(cur.size() + (include_decode && decode_layout ? decode_layout->slots.size() : 0));
    for (const PoolSlotLayout& s : cur) occ.push_back({s.offset, s.offset + s.bytes});
    if (include_decode && decode_layout && decode_layout->valid) {
      for (const PoolSlotLayout& s : decode_layout->slots) {
        if (s.offset + s.bytes > floor) occ.push_back({s.offset, s.offset + s.bytes});
      }
    }
    std::sort(occ.begin(), occ.end());
    std::vector<std::pair<uint64_t, uint64_t>> merged;
    for (const auto& iv : occ) {
      if (!merged.empty() && iv.first <= merged.back().second) {
        merged.back().second = std::max(merged.back().second, iv.second);
      } else {
        merged.push_back(iv);
      }
    }
    return merged;
  };

  const uint64_t dec_end = (decode_layout && decode_layout->valid) ? decode_layout->end_bytes : 0;
  for (const PackEntry& e : displaced) {
    const uint64_t bytes = m.objects[size_t(e.id)].bytes;
    uint64_t chosen = UINT64_MAX;
    // Prefer a free gap in [floor, dec_end) disjoint from surviving decode slots so prefill never unnecessarily
    // clobbers a warm decode weight without growing the pool past dec_end.
    if (dec_end > floor) {
      const auto avoid_gaps = free_gaps(build_occ(placed, /*include_decode=*/true), floor, dec_end, align);
      for (const auto& [lo, hi] : avoid_gaps) {
        if (hi - lo >= bytes) {
          chosen = lo;
          break;
        }
      }
    }
    if (chosen == UINT64_MAX) {
      const auto occ = build_occ(placed, /*include_decode=*/false);
      uint64_t cursor = floor;
      for (const auto& [lo, hi] : occ) {
        if (hi <= cursor) continue;
        if (cursor + bytes <= lo) break;
        cursor = align_up(hi, align);
      }
      chosen = cursor;
    }
    if (chosen + bytes < chosen) return refused("the prefill pool layout overflows 64-bit offsets");
    placed.push_back({e.id, chosen, bytes, false});
  }

  std::sort(placed.begin(), placed.end(),
            [](const PoolSlotLayout& a, const PoolSlotLayout& b) { return a.offset < b.offset; });
  uint64_t end_b = placed.empty() ? 0 : (placed.back().offset + placed.back().bytes);

  // If appending a large displaced object (e.g., head on a short prompt) overflowed `ceiling_bytes`, slide the
  // minimum lowest stationary prefix above `floor` into interior holes inside [floor, ceiling) via largest-first
  // best-fit, stepping up slightly within `eff_hard` if a sub-slot fragmentation sliver blocks an exact fit.
  if (ceiling_bytes > 0 && end_b > ceiling_bytes) {
    auto try_fit_ceiling = [&](const std::vector<PoolSlotLayout>& kept_slots, std::vector<int> ids, uint64_t ceil,
                               std::vector<PoolSlotLayout>* merged_out) -> bool {
      auto gaps = free_gaps(build_occ(kept_slots, /*include_decode=*/false), floor, ceil, align);
      std::sort(ids.begin(), ids.end(), [&](int a, int b) {
        const uint64_t ba = m.objects[size_t(a)].bytes, bb = m.objects[size_t(b)].bytes;
        return ba != bb ? ba > bb : a < b;
      });
      std::vector<PoolSlotLayout> added;
      added.reserve(ids.size());
      for (int id : ids) {
        const uint64_t bytes = m.objects[size_t(id)].bytes;
        size_t best = gaps.size();
        uint64_t best_len = UINT64_MAX;
        for (size_t gi = 0; gi < gaps.size(); ++gi) {
          const uint64_t len = gaps[gi].second - gaps[gi].first;
          if (len >= bytes && len < best_len) {
            best = gi;
            best_len = len;
          }
        }
        if (best == gaps.size()) return false;
        const uint64_t off = gaps[best].first;
        added.push_back({id, off, bytes, false});
        const uint64_t next_lo = align_up(off + bytes, align);
        if (next_lo < gaps[best].second) gaps[best].first = next_lo;
        else gaps.erase(gaps.begin() + ptrdiff_t(best));
      }
      merged_out->clear();
      merged_out->reserve(kept_slots.size() + added.size());
      merged_out->insert(merged_out->end(), kept_slots.begin(), kept_slots.end());
      merged_out->insert(merged_out->end(), added.begin(), added.end());
      std::sort(merged_out->begin(), merged_out->end(),
                [](const PoolSlotLayout& a, const PoolSlotLayout& b) { return a.offset < b.offset; });
      return true;
    };

    auto try_slide_under = [&](uint64_t ceil, std::vector<PoolSlotLayout>* out_slots) -> bool {
      std::vector<int> to_fit;
      to_fit.reserve(displaced.size() + 64);
      uint64_t front_need = 0;
      for (const PackEntry& e : displaced) {
        to_fit.push_back(e.id);
        front_need += align_up(m.objects[size_t(e.id)].bytes, align);
      }
      if (try_fit_ceiling(stationary, to_fit, ceil, out_slots)) return true;
      if (stationary.empty()) return false;
      // Slide lowest stationary slots past [floor, floor + front_need) so displaced large weights (e.g., drafter +
      // head on short prompts) open a contiguous front span while displaced small experts settle into interior holes.
      constexpr uint64_t kLargeNonExpertBytes = uint64_t(4) << 20;
      constexpr uint64_t kLargeAnyBytes = uint64_t(16) << 20;
      size_t drop_n = 0;
      while (drop_n < stationary.size() && stationary[drop_n].offset < floor + front_need) {
        const int sid = stationary[drop_n].object_id;
        const ResourceObject& so = m.objects[size_t(sid)];
        const uint64_t sb = align_up(so.bytes, align);
        to_fit.push_back(sid);
        if (sb >= kLargeAnyBytes || (so.kind != ObjectKind::expert_group && sb >= kLargeNonExpertBytes)) {
          front_need += sb;
        }
        ++drop_n;
      }
      if (drop_n == 0) return false;
      std::vector<PoolSlotLayout> tail_kept(stationary.begin() + ptrdiff_t(drop_n), stationary.end());
      if (try_fit_ceiling(tail_kept, to_fit, ceil, out_slots)) return true;
      // If interior holes still straddle slightly, slide up to 32 additional lowest stationary slots.
      for (size_t extra = 0; extra < 32 && drop_n < stationary.size(); ++extra, ++drop_n) {
        to_fit.push_back(stationary[drop_n].object_id);
        tail_kept.assign(stationary.begin() + ptrdiff_t(drop_n + 1), stationary.end());
        if (try_fit_ceiling(tail_kept, to_fit, ceil, out_slots)) return true;
      }
      return false;
    };

    std::vector<uint64_t> cand_ceils;
    auto push_ceil = [&](uint64_t c) {
      if (eff_hard > 0 && c > eff_hard) c = eff_hard;
      if (c > 0 && (cand_ceils.empty() || c > cand_ceils.back())) cand_ceils.push_back(c);
    };
    push_ceil(ceiling_bytes);
    for (uint64_t pad : {uint64_t(4) << 20, uint64_t(16) << 20, uint64_t(64) << 20}) {
      if (ceiling_bytes <= UINT64_MAX - pad) push_ceil(ceiling_bytes + pad);
    }
    if (eff_hard > 0) push_ceil(eff_hard);

    std::vector<PoolSlotLayout> fitted;
    for (uint64_t cand : cand_ceils) {
      if (try_slide_under(cand, &fitted)) {
        placed = std::move(fitted);
        end_b = placed.empty() ? 0 : (placed.back().offset + placed.back().bytes);
        break;
      }
    }
  }

  // Only perform a full dense watermark repack when the layout still violates the hard VRAM ceiling.
  if (eff_hard > 0 && end_b > eff_hard) {
    std::vector<PoolSlotLayout> dense;
    dense.reserve(entries.size());
    uint64_t cursor = floor;
    for (const PackEntry& e : entries) {
      const uint64_t bytes = m.objects[size_t(e.id)].bytes;
      const uint64_t off = align_up(cursor, align);
      if (off < cursor || off + bytes < off) return refused("the prefill pool layout overflows 64-bit offsets");
      dense.push_back({e.id, off, bytes, false});
      cursor = off + bytes;
    }
    if (cursor < end_b) {
      placed = std::move(dense);
      end_b = cursor;
    }
  }

  out.slots = std::move(placed);
  out.end_bytes = end_b;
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
