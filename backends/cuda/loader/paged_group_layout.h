// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

// The ExpertMat fields WeightLoader::expert_mat sets on an expert matrix's planes (expert_mat_at, which expert_mat
// itself builds its matrices with), and from them a paged expert_group's layout made from the model description alone
// (paged_group_layout): the templates bind_paged_group_mats binds to a group's object, with every field but an
// address, before any open and without a MappedExpertPair.

#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/cuda/loader/layout.h"
#include "backends/cuda/loader/loader.h"
#include "backends/cuda/loader/paged_expert_layout.h"
#include "backends/cuda/loader/expert_planes.h"

namespace flyx::cuda {

// The planes expert_mat gives a matrix of `layout`: NVFP4 payload, scales and per-expert scales (expert_mat uploads
// them for every NVFP4 matrix, 1 where the file has none); packed blocks' payload, their binary16 scales where a row
// has some, E8M0 exponents where they take MXFP8 inputs, per-expert scales where the file has them; bf16 rows and
// per-expert scales where the file has them.
inline ExpertMatPlanes expert_mat_planes(const ExpertLayout& layout) {
  ExpertMatPlanes p;
  p.rs = layout.expert_scales != 0;
  switch (layout.format) {
    case ExpertLayout::nvfp4:
      p.q = true;
      p.s = true;
      break;
    case ExpertLayout::ggml_blocks:
      p.blk_data = true;
      p.blk_scales = layout.scales_row != 0;
      p.blk_e8 = layout.e8_row != 0;
      break;
    case ExpertLayout::bf16_rows:
      p.w = true;
      break;
  }
  return p;
}

// One matrix's planes: where expert_mat put them, or none (a template described before any open).
struct ExpertPlaneAt {
  const uint8_t* data = nullptr;  // NVFP4 q, packed blocks' payloads or bf16 rows
  const uint8_t* scales = nullptr;
  const uint8_t* e8 = nullptr;
  const float* rs = nullptr;
};

// The matrix of `n_experts` experts, N rows an expert, that expert_mat makes of a weight of `dtype` and `activations`
// (flyx_weight::activations: packed blocks' input rounding, block_mat) laid as `layout` at `at`: the one place its
// fields are set, so a group's template carries exactly what the loader's matrix carries.
inline ExpertMat expert_mat_at(const ExpertLayout& layout, int dtype, int activations, int n_experts, int N,
                               const ExpertPlaneAt& at = {}) {
  if (n_experts < 0 || N < 0 || (N && n_experts > INT_MAX / N))
    throw std::runtime_error("invalid MoE expert matrix dimensions");
  const ExpertMatPlanes p = expert_mat_planes(layout);
  ExpertMat em{};
  em.n_experts = n_experts;
  em.N = N;
  if (p.q) em.q = at.data;
  if (p.s) em.s = at.scales;
  if (p.w) em.w = reinterpret_cast<const bf16*>(at.data);
  if (layout.format == ExpertLayout::ggml_blocks) {
    em.blk = block_mat(at.data, p.blk_scales ? reinterpret_cast<const uint16_t*>(at.scales) : nullptr, dtype,
                       n_experts * N, activations);
    em.blk.e8 = p.blk_e8 ? at.e8 : nullptr;
  }
  if (p.rs) em.rs = at.rs;
  return em;
}

// An expert matrix and the planes it has: `mat` alone does not say them where it has no address yet.
struct ExpertMatFormat {
  ExpertMat mat;
  ExpertMatPlanes planes;
  bool blocks(int dtype) const { return planes.blk_data && mat.blk.dtype == dtype; }
  bool same_kernel(const ExpertMatFormat& o) const {
    return planes.blk_data == o.planes.blk_data && planes.q == o.planes.q && planes.w == o.planes.w &&
           (!planes.blk_data || mat.blk.dtype == o.mat.blk.dtype);
  }
};
// A MoE block's expert matrices: gate|up (or the gate stored apart), down, and the up stored apart.  A paged layer's
// are read off its description: its block's have no address until a plan binds its groups, and a missing address is no
// format.  What a load asks of the experts' format before their weights are placed is asked of these.
inline std::vector<ExpertMatFormat> expert_formats(const MoeBlock& moe) {
  std::vector<ExpertMatFormat> out;
  if (const PagedExpertLayer* const l = moe.described_experts.get()) {
    for (const PagedExpertProjection* p : {&l->gate_up, &l->down, l->separate ? &l->up : nullptr})
      if (p) out.push_back({expert_mat_at(p->layout, p->dtype, p->activations, p->experts, p->rows),
                            expert_mat_planes(p->layout)});
    return out;
  }
  for (const ExpertMat* w : {&moe.gate_up, &moe.down, moe.separate_gate_up ? &moe.up : nullptr})
    if (w) out.push_back({*w, ExpertMatPlanes::of(*w)});
  return out;
}

namespace detail {

// What a projection's planes in a group may be: the packer's (WeightLoader::expert_into) refusals, before any read.
inline void check_group_projection(const PagedExpertProjection& p, const char* which) {
  auto refuse = [which](const char* why) {
    throw std::runtime_error(std::string("paged expert group ") + which + ": " + why);
  };
  if (p.layout.e8_row) refuse("cannot carry E8M0 exponent planes (MXFP4 with MXFP8 inputs)");
  const ExpertMatPlanes planes = expert_mat_planes(p.layout);
  // the planes the geometry lays out are the ones the template's binding sets
  if (planes.data() != p.shape.data || planes.scales() != p.shape.scale_plane || planes.rs != p.shape.rs ||
      p.shape.e8)
    throw std::logic_error(std::string("paged expert group ") + which + ": planes and geometry disagree");
}

}  // namespace detail

// The expert_group layout of `group_experts` of a mapped layer's experts (a layer's last group may hold fewer), from
// its description alone: paged_group_geometry's strides and offsets (layer.group), and templates whose fields are
// expert_mat's (expert_mat_at) on no address, their planes in *_planes (PagedGroupLayout::described).  The groups'
// biases are the layer's (MoeBlock's act.bias and down_b, beside its experts, not in their objects); a separate gate
// and up with biases is refused by the geometry, as describe_paged_group refuses it.
// Refused, as WeightLoader::expert_into refuses to pack them: E8M0 exponent planes, a group of no experts or of more
// than the layer has.
inline PagedGroupLayout paged_group_layout(const PagedExpertLayer& layer, int group_experts) {
  if (group_experts <= 0 || group_experts > layer.gate_up.experts)
    throw std::invalid_argument("paged expert group of " + std::to_string(group_experts) + " experts of a layer of " +
                                std::to_string(layer.gate_up.experts));
  detail::check_group_projection(layer.gate_up, layer.separate ? "gate" : "gate|up");
  detail::check_group_projection(layer.down, "down");
  if (layer.separate) detail::check_group_projection(layer.up, "up");
  const PagedGroupGeometry g = layer.group(group_experts);
  auto group_template = [group_experts](const PagedExpertProjection& p) {
    return expert_mat_at(p.layout, p.dtype, p.activations, group_experts, p.rows);
  };
  PagedGroupLayout lo;
  lo.described = true;
  lo.gu_template = group_template(layer.gate_up);
  lo.gu_planes = expert_mat_planes(layer.gate_up.layout);
  lo.dn_template = group_template(layer.down);
  lo.dn_planes = expert_mat_planes(layer.down.layout);
  lo.gu_data_stride = g.gu.data;
  lo.gu_scales_stride = g.gu.scales;
  lo.dn_data_stride = g.dn.data;
  lo.dn_scales_stride = g.dn.scales;
  lo.biased = layer.biased;
  if (g.separate) {
    lo.separate = true;
    lo.up_template = group_template(layer.up);
    lo.up_planes = expert_mat_planes(layer.up.layout);
    lo.up_data_stride = g.up.data;
    lo.up_scales_stride = g.up.scales;
  }
  const PagedGroupOffsets& o = g.offsets;
  lo.gu_data_off = o.gu_data;
  lo.gu_scales_off = o.gu_scales;
  lo.gu_rs_off = o.gu_rs;
  lo.up_data_off = o.up_data;
  lo.up_scales_off = o.up_scales;
  lo.up_rs_off = o.up_rs;
  lo.dn_data_off = o.dn_data;
  lo.dn_scales_off = o.dn_scales;
  lo.dn_rs_off = o.dn_rs;
  lo.has_rs = o.has_rs;
  lo.group_bytes = o.bytes;
  return lo;
}

// The same from the model description: the layer bind makes of MoE block `f` (paged_expert_layer).
inline PagedGroupLayout paged_group_layout(const flyx_weight* weights, int n_weights,
                                                               const flyx_moe_block& f, bool packed_blocks,
                                                               int group_experts) {
  return paged_group_layout(paged_expert_layer(weights, n_weights, f, packed_blocks), group_experts);
}

}  // namespace flyx::cuda
