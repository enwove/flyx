// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>

#include "backends/cuda/runtime/checked_size.h"

namespace flyx::cuda {

// One projection's planes in a paged expert_group object, bytes an expert: its payload, its block scales, and whether
// it holds a float32 scale an expert (ExpertMat::rs).
struct PagedProjectionBytes {
  size_t data = 0, scales = 0;
  bool rs = false;
};

// Where each plane of `group_experts` experts starts in one expert_group object, and the object's bytes.  up_*: a
// separately stored up's planes (zero where the layer stacks gate|up in one matrix).
struct PagedGroupOffsets {
  size_t gu_data = 0, gu_scales = 0, gu_rs = 0;
  size_t up_data = 0, up_scales = 0, up_rs = 0;
  size_t dn_data = 0, dn_scales = 0, dn_rs = 0;
  size_t bytes = 0;
  bool has_rs = false;
};

// The planes in the order gate|up (or gate) payload, its scales, [up payload, up scales,] the per-expert scales
// [gate|up (or gate), [up,] down], down payload, down scales: all that the first GEMMs read lies ahead of the down
// payload, so that they can start on an expert whose down planes are still on their way (expert_cache_beside).  Every
// plane after the first starts 16-byte aligned (the kernels' vector loads), a down payload behind per-expert scales
// 256-byte aligned (its rows' cache lines), and the object takes a multiple of 256 bytes, so objects of one expert
// packed back to back in a host slab, the staging buffer or a coalesced arena run start on 256-byte boundaries.  A
// plane of no bytes adds neither bytes nor alignment, and a gate|up matrix without its own per-expert scales starts
// down's at the same offset (the shared has_rs reads one table for both).
inline PagedGroupOffsets paged_group_offsets(int group_experts, const PagedProjectionBytes& gu,
                                             const PagedProjectionBytes* up, const PagedProjectionBytes& dn) {
  if (group_experts <= 0) throw std::invalid_argument("paged expert_group: invalid group_experts");
  const size_t G = size_t(group_experts);
  auto align_up = [](size_t v, size_t a) { return size_add(v, a - 1) & ~(a - 1); };
  PagedGroupOffsets o;
  size_t off = 0;
  auto plane = [&](size_t stride, size_t& at) {
    if (off && stride) off = align_up(off, 16);
    at = off;
    off = size_add(off, size_mul(G, stride));
  };
  plane(gu.data, o.gu_data);
  plane(gu.scales, o.gu_scales);
  if (up) {
    plane(up->data, o.up_data);
    plane(up->scales, o.up_scales);
  }
  o.has_rs = gu.rs || dn.rs || (up && up->rs);
  if (o.has_rs) {
    off = align_up(off, 16);
    auto gains = [&](bool present, size_t& at) {
      at = off;
      if (present) off = size_add(off, G * sizeof(float));
    };
    gains(gu.rs, o.gu_rs);
    if (up) gains(up->rs, o.up_rs);
    gains(dn.rs, o.dn_rs);
    off = align_up(off, 256);
  }
  plane(dn.data, o.dn_data);
  plane(dn.scales, o.dn_scales);
  o.bytes = align_up(off, 256);
  return o;
}

// One projection of a mapped MoE layer, every expert's planes, as the paged group reads it: from an opened layer's
// matrices and mapped planes (ExpertAddressSpace::describe_paged_group) or from the model description before any open
// (paged_expert_layout.h).  Both reach the strides, offsets and refusals below through paged_group_geometry alone.
struct PagedProjectionShape {
  int experts = 0, rows = 0;                // ExpertMat::n_experts and N (a stack: every part's rows an expert)
  size_t payload = 0, scales = 0;           // the layer's bytes in its payload and block-scale planes
  bool data = false, scale_plane = false;   // whether it has those planes at all
  bool e8 = false;                          // E8M0 exponent planes (MXFP4 blocks that take MXFP8 inputs)
  bool rs = false;                          // a float32 scale an expert (ExpertMat::rs)
};

// A paged expert_group object of `group_experts` experts: each projection's bytes an expert and where its planes start.
struct PagedGroupGeometry {
  bool separate = false;
  PagedProjectionBytes gu, up, dn;  // up: a separately stored up's (zero where the layer stacks gate|up)
  PagedGroupOffsets offsets;
};

// The group of `group_experts` experts of a layer whose projections are `gu` (gate|up, or the gate where `separate`),
// `up` (a separately stored up: null where the layer does not map one) and `dn`.  A projection's bytes an expert are
// its layer's planes over the gate's expert count.  A separately stored up takes planes of its own in every group, read
// by GEMMs of its own: what those planes cannot carry is refused rather than packed into a group that reads wrong.
inline PagedGroupGeometry paged_group_geometry(int group_experts, const PagedProjectionShape& gu, bool separate,
                                               const PagedProjectionShape* up, const PagedProjectionShape& dn,
                                               bool biased) {
  if (group_experts <= 0) throw std::invalid_argument("paged expert_group: invalid group_experts");
  const int E = gu.experts;
  if (E <= 0) throw std::logic_error("paged expert_group: a mapped layer without experts");
  const size_t n_exp = size_t(E);
  if (separate) {
    auto whole = [n_exp](const PagedProjectionShape& p) {
      return p.data && p.payload && p.payload % n_exp == 0 && (!p.scale_plane || (p.scales && p.scales % n_exp == 0));
    };
    const char* why = nullptr;
    if (!up) why = "an up whose weight the layer does not map";
    else if (up->experts != E || dn.experts != E) why = "projections of different expert counts";
    else if (up->rows != gu.rows) why = "a gate and an up of different widths";
    else if (!whole(gu) || !whole(*up) || !whole(dn)) why = "a projection whose planes are not all mapped";
    else if (gu.e8 || up->e8 || dn.e8) why = "E8M0 exponent planes (MXFP8 inputs)";
    else if (gu.rs != up->rs || gu.rs != dn.rs) why = "per-expert scales on some of its projections alone";
    else if (biased) why = "expert biases";
    if (why)
      throw std::runtime_error(std::string("paged expert_group: a separately stored gate and up with ") + why +
                               " is not supported");
  }
  PagedGroupGeometry g;
  g.separate = separate;
  g.gu = {gu.payload / n_exp, gu.scales / n_exp, gu.rs};
  g.dn = {dn.payload / n_exp, dn.scales / n_exp, dn.rs};
  if (separate) g.up = {up->payload / n_exp, up->scales / n_exp, up->rs};
  g.offsets = paged_group_offsets(group_experts, g.gu, separate ? &g.up : nullptr, g.dn);
  return g;
}

}  // namespace flyx::cuda
