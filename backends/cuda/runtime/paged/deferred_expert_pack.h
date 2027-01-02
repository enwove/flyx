// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Where migrate_weights packs a deferred MoE layer (the unified load: bind registered its experts without loading
// them) straight from the file: each projection's destination (WeightLoader::expert_into) in the expert_group
// objects the plan made (each group's own offsets, a short or uneven group among them), checked against the layer's
// description before a byte is written.  Plain C++: no CUDA.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/cuda/loader/expert_destination.h"
#include "backends/cuda/loader/paged_expert_layout.h"
#include "backends/cuda/runtime/paged/paged_group_offsets.h"

namespace flyx::cuda::paged {

// One expert_group object of a deferred layer: logical experts [first_expert, first_expert + count) at base (a host
// slab the CPU writes, or a resident object's device memory).
struct DeferredGroupTarget {
  uint8_t* base = nullptr;
  bool device = false;
  int first_expert = 0, count = 0;
  size_t slab_bytes = 0;  // the object's bytes: its packed planes and the zeroed rest
};

// The projections expert_into lays a deferred layer's experts by: gate|up (or a separately stored gate), a separately
// stored up (separate only), and down.
struct DeferredLayerDestinations {
  bool separate = false;
  ExpertDestination gate_up, up, down;
};

// Refuses a layer the packer cannot write into groups: a projection with E8M0 exponent planes (which a group does not
// carry).
inline void check_deferred_layer_packs(const PagedExpertLayer& layer, const std::string& name) {
  const PagedExpertProjection* parts[3] = {&layer.gate_up, layer.separate ? &layer.up : nullptr, &layer.down};
  for (const PagedExpertProjection* p : parts) {
    if (!p) continue;
    if (p->weights.empty())
      throw std::logic_error("paged bind_weights: deferred experts of '" + name + "' name no weight");
    if (p->layout.e8_row || p->shape.e8)
      throw std::logic_error("paged bind_weights: deferred experts of '" + name +
                             "' carry E8M0 exponent planes, which expert_group objects do not hold");
  }
}

// A byte range [offset, offset + bytes) of a group object.
struct ObjectRange {
  size_t offset = 0, bytes = 0;
};

// The bytes of a group object of `count` experts that expert_into writes: every projection's payload, block scales and
// per-expert scales, in ascending order.
inline std::vector<ObjectRange> deferred_group_planes(const PagedExpertLayer& layer, int count) {
  const PagedGroupGeometry g = layer.group(count);
  std::vector<ObjectRange> planes;
  auto add = [&](size_t offset, size_t stride) {
    if (stride) planes.push_back({offset, size_mul(size_t(count), stride)});
  };
  auto projection = [&](const PagedProjectionBytes& b, const PagedPlaneOffsets& at) {
    add(at.data, b.data);
    add(at.scales, b.scales);
    if (b.rs) add(at.rs, sizeof(float));
  };
  projection(g.gu, g.offsets.gu);
  if (g.separate) projection(g.up, g.offsets.up);
  projection(g.dn, g.offsets.dn);
  std::sort(planes.begin(), planes.end(), [](const ObjectRange& a, const ObjectRange& b) { return a.offset < b.offset; });
  return planes;
}

// The rest of an object of `object_bytes`: its alignment gaps between planes and its tail past them (the object's
// logical bytes above its packed bytes), which the packer zeroes so whole-object copies are deterministic.  Refuses
// planes that overlap or leave the object.
inline std::vector<ObjectRange> object_gaps(const std::vector<ObjectRange>& planes, size_t object_bytes) {
  std::vector<ObjectRange> gaps;
  size_t at = 0;
  for (const ObjectRange& p : planes) {
    if (p.offset < at || size_add(p.offset, p.bytes) > object_bytes)
      throw std::logic_error("paged bind_weights: a group's planes overlap or leave its object");
    if (p.offset > at) gaps.push_back({at, p.offset - at});
    at = p.offset + p.bytes;
  }
  if (object_bytes > at) gaps.push_back({at, object_bytes - at});
  return gaps;
}

// Each projection's destination in `groups`: every expert of the layer exactly once, groups back to back from expert 0
// in ascending order (the last, or any, may hold fewer: each at its own offsets), each with an object of at least its
// packed bytes.  The strides and per-expert scales are the
// description's (paged_group_geometry: the same for every count).
inline DeferredLayerDestinations deferred_layer_destinations(const PagedExpertLayer& layer,
                                                             const std::vector<DeferredGroupTarget>& groups,
                                                             const std::string& name) {
  check_deferred_layer_packs(layer, name);
  const int E = layer.gate_up.experts;
  if (E <= 0) throw std::logic_error("paged bind_weights: deferred experts of '" + name + "' without experts");
  if (groups.empty()) throw std::logic_error("paged bind_weights: deferred experts of '" + name + "' without groups");
  DeferredLayerDestinations d;
  d.separate = layer.separate;
  const PagedGroupGeometry strides = layer.group(1);
  auto start = [](ExpertDestination& dest, const PagedProjectionBytes& p) {
    dest.data_stride = p.data;
    dest.scales_stride = p.scales;
    dest.rs = p.rs;
  };
  start(d.gate_up, strides.gu);
  if (d.separate) start(d.up, strides.up);
  start(d.down, strides.dn);
  int next = 0;
  for (const DeferredGroupTarget& g : groups) {
    if (!g.base)
      throw std::logic_error("paged bind_weights: deferred experts of '" + name + "' in a group without an object");
    if (g.count <= 0 || g.first_expert != next || g.count > E - next)
      throw std::logic_error("paged bind_weights: deferred experts of '" + name + "': group [" +
                             std::to_string(g.first_expert) + ", +" + std::to_string(g.count) +
                             ") does not follow expert " + std::to_string(next) + " of " + std::to_string(E));
    const PagedGroupOffsets o = layer.group(g.count).offsets;
    if (g.slab_bytes < o.bytes)
      throw std::logic_error("paged bind_weights: deferred experts of '" + name + "': an object of " +
                             std::to_string(g.slab_bytes) + " bytes for a group of " +
                             std::to_string(o.bytes));
    auto target = [&g](const PagedPlaneOffsets& at) {
      return ExpertGroupTarget{g.base, g.device, g.first_expert, g.count, at};
    };
    d.gate_up.groups.push_back(target(o.gu));
    if (d.separate) d.up.groups.push_back(target(o.up));
    d.down.groups.push_back(target(o.dn));
    next += g.count;
  }
  if (next != E)
    throw std::logic_error("paged bind_weights: deferred experts of '" + name + "': groups cover " +
                           std::to_string(next) + " of " + std::to_string(E) + " experts");
  // What expert_into checks again before it reads: a destination the packed projection takes.
  auto check = [&](const ExpertDestination& dest, const PagedProjectionBytes& p) {
    check_expert_destination(dest, size_t(E), p.data, p.scales, p.rs, name.c_str());
  };
  check(d.gate_up, strides.gu);
  if (d.separate) check(d.up, strides.up);
  check(d.down, strides.dn);
  return d;
}

}  // namespace flyx::cuda::paged
