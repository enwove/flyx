// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/move_in_source.h"

#include <algorithm>

#include "core/plan/manifest_objects.h"
#include "core/plan/plan_contents.h"

namespace flyx::plan {

using interfaces::ResourceManifest;
using interfaces::ResourceObject;

MoveInSource::MoveInSource(const RuntimeStateSnapshot& st, uint64_t granule_bytes)
    : src_(st.active_weights.get()),
      active_mask_(st.active_classes_mask),
      session_resident_(&st.session_resident_keys),
      gran_(granule_bytes),
      weights_on_disk_(st.weights_on_disk) {
  if (!src_ || weights_on_disk_) return;
  for (const auto& [k, e] : src_->resident) {
    if (!retires(k)) continue;
    all_.leave_bytes += e.bytes;
    all_.unmap_granules += granules(e.bytes);
    if (e.single_copy) {
      all_.d2h_bytes += e.bytes;
      ++all_single_;
    }
    ++all_.left_objects;
  }
}

std::vector<uint8_t> MoveInSource::codes(const ResourceManifest& m) const {
  std::vector<uint8_t> out(m.objects.size(), kMoveInNoDeviceCopy);
  auto next = src_ ? src_->resident.begin() : nullptr;  // a manifest names the weights in the bound plan's order
  for (const ResourceObject& o : m.objects) {
    if (o.id < 0 || size_t(o.id) >= out.size() || !is_weight_object_kind(o.kind)) continue;
    const uint32_t bit = 1u << uint32_t(o.kind);
    uint8_t& code = out[size_t(o.id)];
    if ((active_mask_ & bit) == 0) {
      code = kMoveInUnpriced;  // the runtime does not migrate this class
    } else if (weights_on_disk_) {
      code = kMoveInDisk;  // cold load from Disk: initial placement directly into target tier pays 0 RAM->VRAM move-in
    } else if (!src_ || (src_->known_classes_mask & bit) == 0) {
      code = kMoveInUnknown;  // never assumed resident: no fact from seeds or a previous plan's intent
    } else if (const auto it = src_->resident.find_next(object_key_of(o), &next); it != src_->resident.end()) {
      code = it->second.single_copy ? kMoveInDeviceOnly : kMoveInDeviceCopy;
    }
  }
  return out;
}

std::vector<uint8_t> MoveInSource::must_be_resident(const ResourceManifest& m) const {
  return session_resident_->empty() ? std::vector<uint8_t>{} : build_key_mask(m, *session_resident_);
}

MoveInCost MoveInSource::outside(const ResourceManifest& m) const {
  MoveInCost c;
  if (!src_ || weights_on_disk_) return c;
  MoveInCost named;
  int named_single = 0;
  auto next = src_->resident.begin();
  for (const ResourceObject& o : m.objects) {
    const uint64_t k = object_key_of(o);
    if (!retires(k)) continue;
    const auto it = src_->resident.find_next(k, &next);
    if (it == src_->resident.end()) continue;
    named.leave_bytes += it->second.bytes;
    named.unmap_granules += granules(it->second.bytes);
    if (it->second.single_copy) {
      named.d2h_bytes += it->second.bytes;
      ++named_single;
    }
    ++named.left_objects;
  }
  auto rest = [](uint64_t all, uint64_t part) -> uint64_t { return all > part ? all - part : uint64_t{0}; };
  c.leave_bytes = rest(all_.leave_bytes, named.leave_bytes);
  c.unmap_granules = rest(all_.unmap_granules, named.unmap_granules);
  c.d2h_bytes = rest(all_.d2h_bytes, named.d2h_bytes);
  c.left_objects = std::max(0, all_.left_objects - named.left_objects);
  c.estimated = all_single_ > named_single;  // a single-copy resident leaves whole: an estimate
  return c;
}

MoveInCost MoveInSource::price(const ResourceManifest& m, const WalkPlan& wp, const HardwareSpeeds& speeds,
                               bool packed) const {
  MoveInCost c = count_move_in(m, wp, codes(m), must_be_resident(m), outside(m), gran_, packed);
  c.ms = price_move_in_ms(c, speeds);
  return c;
}

bool MoveInSource::retires(uint64_t key) const {
  if (session_resident_->count(key) != 0) return false;
  const uint64_t kind = key >> 56;
  return kind >= 32 || ((active_mask_ >> kind) & 1u) != 0;
}

}  // namespace flyx::plan
