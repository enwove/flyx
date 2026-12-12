// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Where migrate_weights packs a deferred MoE layer (expert_pack=publish: bind registered its experts without loading
// them) straight from the file: each projection's destination (WeightLoader::expert_into) in the expert_group
// objects the plan made, built from the groups as migrate_weights laid them (each group's own offsets, a short or
// uneven group among them), checked against the layer's description before a byte is written.  Plain C++: no CUDA.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/cuda/loader/expert_destination.h"
#include "backends/cuda/loader/paged_expert_layout.h"
#include "backends/cuda/runtime/offload/paged_group_offsets.h"

namespace flyx::cuda::paged {

// One expert_group object of a deferred layer: logical experts [first_expert, first_expert + count) at base (a host
// slab the CPU writes, or a resident object's device memory), and the offsets its layout carries (the layout
// describe_paged_group gave migrate_weights for its count).
struct DeferredGroupTarget {
  uint8_t* base = nullptr;
  bool device = false;
  int first_expert = 0, count = 0;
  size_t slab_bytes = 0;  // the object's bytes: its packed planes and the zeroed rest
  PagedGroupOffsets offsets;
};

// The projections expert_into lays a deferred layer's experts by: gate|up (or a separately stored gate), a separately
// stored up (separate only), and down.
struct DeferredLayerDestinations {
  bool separate = false;
  ExpertDestination gate_up, up, down;
};

// Refuses offsets of a group that are not the description's for its count (layer.group(count)): a group laid by
// another geometry than the one the packer writes would read wrong, so nothing is written.
inline void check_deferred_group_offsets(const PagedExpertLayer& layer, int count, const PagedGroupOffsets& have,
                                         const std::string& name) {
  const PagedGroupOffsets want = layer.group(count).offsets;
  const bool same = have.gu_data == want.gu_data && have.gu_scales == want.gu_scales && have.gu_rs == want.gu_rs &&
                    have.up_data == want.up_data && have.up_scales == want.up_scales && have.up_rs == want.up_rs &&
                    have.dn_data == want.dn_data && have.dn_scales == want.dn_scales && have.dn_rs == want.dn_rs &&
                    have.bytes == want.bytes && have.has_rs == want.has_rs;
  if (!same)
    throw std::logic_error("paged bind_weights: deferred experts of '" + name + "' (" + std::to_string(count) +
                           " experts): the group's layout differs from the layer description's");
}

// Refuses a layer the packer cannot write into groups: a projection of bf16 rows (expert_into packs NVFP4 and GGML
// blocks alone) or with E8M0 exponent planes (which a group does not carry).
inline void check_deferred_layer_packs(const PagedExpertLayer& layer, const std::string& name) {
  const PagedExpertProjection* parts[3] = {&layer.gate_up, layer.separate ? &layer.up : nullptr, &layer.down};
  for (const PagedExpertProjection* p : parts) {
    if (!p) continue;
    if (p->weights.empty())
      throw std::logic_error("paged bind_weights: deferred experts of '" + name + "' name no weight");
    if (p->layout.format == ExpertLayout::bf16_rows)
      throw std::logic_error("paged bind_weights: deferred experts of '" + name +
                             "' are bf16 rows, which only a load into planes of their own takes");
    if (p->layout.e8_row || p->shape.e8)
      throw std::logic_error("paged bind_weights: deferred experts of '" + name +
                             "' carry E8M0 exponent planes, which expert_group objects do not hold");
  }
}

// A byte range [offset, offset + bytes) of a group object.
struct ObjectRange {
  size_t offset = 0, bytes = 0;
};

// The bytes of a group object of `count` experts at `o` (the description's offsets for its count) that expert_into
// writes: every projection's payload, block scales and per-expert scales, in ascending order.
inline std::vector<ObjectRange> deferred_group_planes(const PagedExpertLayer& layer, int count,
                                                      const PagedGroupOffsets& o) {
  const PagedGroupGeometry g = layer.group(count);
  std::vector<ObjectRange> planes;
  auto add = [&](size_t offset, size_t stride) {
    if (stride) planes.push_back({offset, size_mul(size_t(count), stride)});
  };
  auto projection = [&](const PagedProjectionBytes& b, size_t data, size_t scales) {
    add(data, b.data);
    add(scales, b.scales);
  };
  projection(g.gu, o.gu_data, o.gu_scales);
  if (g.separate) projection(g.up, o.up_data, o.up_scales);
  projection(g.dn, o.dn_data, o.dn_scales);
  if (g.gu.rs) add(o.gu_rs, sizeof(float));
  if (g.separate && g.up.rs) add(o.up_rs, sizeof(float));
  if (g.dn.rs) add(o.dn_rs, sizeof(float));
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
// packed bytes, its offsets the description's for its count.  The strides and per-expert scales are the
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
    check_deferred_group_offsets(layer, g.count, g.offsets, name);
    if (g.slab_bytes < g.offsets.bytes)
      throw std::logic_error("paged bind_weights: deferred experts of '" + name + "': an object of " +
                             std::to_string(g.slab_bytes) + " bytes for a group of " +
                             std::to_string(g.offsets.bytes));
    auto target = [&g](size_t data, size_t scales, size_t rs) {
      ExpertGroupTarget t;
      t.base = g.base;
      t.device = g.device;
      t.first_expert = g.first_expert;
      t.count = g.count;
      t.data_off = data;
      t.scales_off = scales;
      t.rs_off = rs;
      return t;
    };
    d.gate_up.groups.push_back(target(g.offsets.gu_data, g.offsets.gu_scales, g.offsets.gu_rs));
    if (d.separate) d.up.groups.push_back(target(g.offsets.up_data, g.offsets.up_scales, g.offsets.up_rs));
    d.down.groups.push_back(target(g.offsets.dn_data, g.offsets.dn_scales, g.offsets.dn_rs));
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
