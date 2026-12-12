// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Where WeightLoader::expert_into lays one MoE projection's packed experts: straight into the planes of the paged
// expert_group objects that hold them (paged_group_offsets), expert e of a group at its plane + (e - first) x stride,
// in logical expert order, with no whole-layer plane in between.  Plain C++: the splitting is tested without a GPU.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/cuda/runtime/checked_size.h"
#include "backends/cuda/runtime/offload/paged_group_offsets.h"

namespace flyx::cuda {

// One expert_group object's planes of one projection: logical experts [first_expert, first_expert + count) of the
// layer, laid at base (host memory the CPU writes; device memory when device, written by copies on the loader's
// staging stream).  The offsets are the object's planes of this projection (PagedGroupOffsets' gu_*, up_* or dn_*).
struct ExpertGroupTarget {
  uint8_t* base = nullptr;
  bool device = false;
  int first_expert = 0, count = 0;
  size_t data_off = 0, scales_off = 0, rs_off = 0;
};

// One projection's destination: every expert of the layer, in groups that follow one another from expert 0 (the last
// one may hold fewer); bytes an expert of its payload and of its block scales (ExpertLayout's rows of an expert times
// payload_row and scales_row: describe_paged_group's strides), and whether it takes a float32 scale an expert at rs_off.
struct ExpertDestination {
  size_t data_stride = 0, scales_stride = 0;
  bool rs = false;
  std::vector<ExpertGroupTarget> groups;
};

// The projection of a layer's group object a destination names: gate|up (or a separately stored gate), a separately
// stored up, or down.
enum class GroupProjection { gate_up, up, down };

// A group object's start, in host memory or (device) in device memory.
struct ExpertGroupBase {
  uint8_t* base = nullptr;
  bool device = false;
};

// One projection's destination in the objects of a layer of n_experts experts split in groups of group_experts (the
// last one holding the rest): group g's experts g x group_experts on, at bases[g], its offsets paged_group_offsets'
// of its own count, as bind_weights lays a short last group (describe_paged_group(count)).  up: a separately stored
// up's bytes (null for a gate|up layer; GroupProjection::up needs it).
inline ExpertDestination expert_group_destination(int n_experts, int group_experts,
                                                  const std::vector<ExpertGroupBase>& bases,
                                                  const PagedProjectionBytes& gu, const PagedProjectionBytes* up,
                                                  const PagedProjectionBytes& dn, GroupProjection which) {
  if (n_experts <= 0 || group_experts <= 0)
    throw std::invalid_argument("expert destination: invalid expert or group count");
  const size_t groups = (size_t(n_experts) + size_t(group_experts) - 1) / size_t(group_experts);
  if (bases.size() != groups)
    throw std::invalid_argument("expert destination: " + std::to_string(bases.size()) + " group bases for " +
                                std::to_string(groups) + " groups");
  if (which == GroupProjection::up && !up)
    throw std::invalid_argument("expert destination: an up projection of a layer without a separately stored up");
  const PagedProjectionBytes& p = which == GroupProjection::gate_up ? gu : which == GroupProjection::up ? *up : dn;
  ExpertDestination d;
  d.data_stride = p.data;
  d.scales_stride = p.scales;
  d.rs = p.rs;
  for (size_t g = 0; g < groups; ++g) {
    const int first = int(g) * group_experts;
    const int count = std::min(group_experts, n_experts - first);
    const PagedGroupOffsets o = paged_group_offsets(count, gu, up, dn);
    ExpertGroupTarget t;
    t.base = bases[g].base;
    t.device = bases[g].device;
    t.first_expert = first;
    t.count = count;
    switch (which) {
      case GroupProjection::gate_up: t.data_off = o.gu_data, t.scales_off = o.gu_scales, t.rs_off = o.gu_rs; break;
      case GroupProjection::up: t.data_off = o.up_data, t.scales_off = o.up_scales, t.rs_off = o.up_rs; break;
      case GroupProjection::down: t.data_off = o.dn_data, t.scales_off = o.dn_scales, t.rs_off = o.dn_rs; break;
    }
    d.groups.push_back(t);
  }
  return d;
}

// Refuses a destination that does not take the projection as the loader packs it: every one of n_experts experts in
// exactly one group, the groups in ascending order back to back from expert 0, each with an object; the strides the
// packed layout's; a scale an expert exactly where the projection has them.
inline void check_expert_destination(const ExpertDestination& d, size_t n_experts, size_t data_stride,
                                     size_t scales_stride, bool rs, const char* name) {
  auto refuse = [name](const std::string& why) {
    throw std::invalid_argument(std::string(name ? name : "experts") + ": expert destination " + why);
  };
  if (d.data_stride != data_stride || d.scales_stride != scales_stride)
    refuse("strides " + std::to_string(d.data_stride) + "/" + std::to_string(d.scales_stride) +
           " differ from the packed experts' " + std::to_string(data_stride) + "/" + std::to_string(scales_stride));
  if (d.rs != rs) refuse(rs ? "without the experts' per-expert scales" : "with per-expert scales the experts lack");
  if (d.groups.empty()) refuse("without groups");
  size_t next = 0;
  for (const ExpertGroupTarget& g : d.groups) {
    if (!g.base) refuse("with a group without an object");
    if (g.count <= 0 || g.first_expert < 0 || size_t(g.first_expert) != next)
      refuse("whose groups do not follow one another from expert 0 (expert " + std::to_string(g.first_expert) +
             " where " + std::to_string(next) + " comes next)");
    next = size_add(next, size_t(g.count));
  }
  if (next != n_experts)
    refuse("covering " + std::to_string(next) + " of " + std::to_string(n_experts) + " experts");
}

// Rows r0 .. r0 + nr - 1 of a projection in logical order (rows_per_expert an expert) as runs that each lie in one
// group: fn(group, its first row among the group's, its first row among r0's, rows).  A group's rows lie back to back
// in each of its planes, so a run is one copy a plane (bytes rows x the plane's bytes a row).
template <class Fn>
void for_each_group_run(const ExpertDestination& d, size_t rows_per_expert, size_t r0, size_t nr, Fn&& fn) {
  const size_t end = size_add(r0, nr);
  for (const ExpertGroupTarget& g : d.groups) {
    const size_t g0 = size_mul(size_t(g.first_expert), rows_per_expert);
    const size_t g1 = size_add(g0, size_mul(size_t(g.count), rows_per_expert));
    if (g1 <= r0) continue;
    if (g0 >= end) break;
    const size_t a = std::max(r0, g0), b = std::min(end, g1);
    fn(g, a - g0, a - r0, b - a);
  }
}

}  // namespace flyx::cuda
