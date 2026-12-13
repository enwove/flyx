// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/loader/expert_planes.h"

#include <stdexcept>

namespace flyx::cuda {
void PagedGroupLayout::bind(PagedExpertGroup& pg, uint8_t* base, int count) const {
  if (described && (count <= 0 || !base))
    throw std::invalid_argument("PagedGroupLayout::bind: a described group needs its object and its experts");
  auto place = [&](ExpertMat& mat, const ExpertMat& tmpl, const ExpertMatPlanes& planes, size_t data_off,
                   size_t scales_off, size_t rs_off) {
    // The opened layer's templates: every plane they point at moves to the object (rs where the group has one).
    const ExpertMatPlanes p = described ? planes : ExpertMatPlanes::of(tmpl);
    mat = tmpl;
    mat.n_experts = count;
    if (p.blk_data) mat.blk.rows = count * mat.N;
    if (described) {
      // groups carry payload, scales and per-expert scales; E8M0 exponents never (paged_group_layout refuses them)
      if (p.blk_e8) throw std::logic_error("PagedGroupLayout::bind: a group carries no E8M0 exponent plane");
      if (p.rs && !has_rs) throw std::logic_error("PagedGroupLayout::bind: per-expert scales the group does not hold");
      mat.w = nullptr, mat.q = nullptr, mat.s = nullptr, mat.rs = nullptr;
      mat.blk.data = nullptr, mat.blk.scales = nullptr, mat.blk.e8 = nullptr;
    }
    if (p.w) mat.w = reinterpret_cast<bf16*>(base + data_off);
    if (p.q) mat.q = base + data_off;
    if (p.blk_data) mat.blk.data = base + data_off;
    if (p.s) mat.s = base + scales_off;
    if (p.blk_scales) mat.blk.scales = reinterpret_cast<const uint16_t*>(base + scales_off);
    if (has_rs && p.rs) mat.rs = reinterpret_cast<float*>(base + rs_off);
  };
  place(pg.gate_up, gu_template, gu_planes, gu_data_off, gu_scales_off, gu_rs_off);
  place(pg.down, dn_template, dn_planes, dn_data_off, dn_scales_off, dn_rs_off);
  if (separate) place(pg.up, up_template, up_planes, up_data_off, up_scales_off, up_rs_off);
  else pg.up = ExpertMat{};
}

}  // namespace flyx::cuda
