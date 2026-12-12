// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <stdexcept>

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

// The planes in the order gate|up (or gate) payload, its scales, [up payload, up scales,] down payload, down scales,
// then the per-expert scales [gate|up (or gate), [up,] down].  Every plane after the first starts 16-byte aligned
// (the kernels' vector loads), and the object takes a multiple of 256 bytes, so objects of one expert packed back to
// back in a host slab, the staging buffer or a coalesced arena run start on 256-byte boundaries.  Without `up` the
// offsets are the gate|up layout's: a plane of no bytes adds neither bytes nor alignment, and a gate|up matrix without
// its own per-expert scales starts down's at the same offset (the shared has_rs reads one table for both).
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
  plane(dn.data, o.dn_data);
  plane(dn.scales, o.dn_scales);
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
  }
  o.bytes = align_up(off, 256);
  return o;
}

}  // namespace flyx::cuda
