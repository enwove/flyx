// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

// A mapped MoE layer's paged expert_group geometry from the model description alone, before any open: the projection
// matrices WeightLoader::expert_mat lays out for a mapped layer (expert_layout over flyx_weight, packed_blocks) and the
// groups ExpertAddressSpace::describe_paged_group makes of them (paged_group_geometry, shared by both).  A packer that
// writes experts straight into expert_group objects takes its strides and offsets from here.

#include <climits>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/cuda/loader/layout.h"
#include "backends/cuda/runtime/paged/paged_group_offsets.h"
#include "flyx/backend_abi.h"

namespace flyx::cuda {

struct ExpertMat;  // kernels/launchers/moe.cuh

// One projection's matrix as expert_mat builds it on mapped pages: every expert, `rows` rows an expert.
struct PagedExpertProjection {
  std::vector<int> weights;   // the stored weights it stacks in row order (gate then up stacked at load), else one
  ExpertLayout layout;        // every expert's planes (layout.rows: experts x rows)
  int dtype = 0, activations = 0;
  int experts = 0, rows = 0;  // ExpertMat::n_experts and N
  PagedProjectionShape shape;
};

// A mapped MoE layer: gate|up (or the gate where `separate`), a separately run up, and down, as bind.cpp's moe()
// chooses them.
struct PagedExpertLayer {
  bool separate = false;  // gate and up run apart (flyx_moe_block::separate_gate_up)
  bool stacked = false;   // gate and up stored apart, stacked at load as one gate|up matrix (gpt-oss's)
  bool biased = false;    // its experts have biases (MappedExpertPair::biased)
  PagedExpertProjection gate_up, up, down;  // up: `separate` only

  // The expert_group object of `group_experts` experts (a layer's last group may hold fewer): the same strides, offsets
  // and refusals as describe_paged_group on the opened layer.
  PagedGroupGeometry group(int group_experts) const {
    return paged_group_geometry(group_experts, gate_up.shape, separate, separate ? &up.shape : nullptr, down.shape,
                                biased);
  }
};

// The matrix expert_mat makes of `parts` (one weight, or gate and up stacked at load: their rows expert by expert):
// expert_layout of the first, over every part's rows, under expert_mat's agreement checks.
inline PagedExpertProjection paged_expert_projection(const flyx_weight* weights, int n_weights,
                                                     const std::vector<int>& parts, bool packed_blocks) {
  if (parts.empty()) throw std::logic_error("paged expert projection without weights");
  for (const int w : parts)
    if (w < 0 || w >= n_weights || !weights[w].t) throw std::runtime_error("missing MoE weight");
  const flyx_weight& first = weights[parts.front()];
  PagedExpertProjection p;
  p.weights = parts;
  p.layout = expert_layout(first, packed_blocks);
  const flyx_tensor_view& v = *first.t;
  size_t rows = 0;
  for (const int x : parts) {
    const flyx_tensor_view& u = *weights[x].t;
    // expert_mat's: a stack's parts agree in dtype, experts, width and whether they carry per-expert scales (gate's
    // taken for the stack's, first_scales)
    if (u.ndim != 3 || u.dtype != v.dtype || u.shape[0] != v.shape[0] || u.shape[2] != v.shape[2] ||
        bool(weights[x].scale2) != bool(first.scale2) || u.shape[1] <= 0)
      throw std::runtime_error(std::string(u.name ? u.name : "weight") +
                               ": experts stacked with another dtype, shape or scale");
    rows = size_add(rows, size_t(u.shape[1]));
  }
  if (rows > size_t(INT_MAX)) throw std::runtime_error("invalid MoE expert matrix dimensions");
  p.dtype = v.dtype;
  p.activations = first.activations;
  p.experts = int(v.shape[0]);
  p.rows = int(rows);
  p.layout.rows = size_mul(size_t(p.experts), rows);
  // the planes expert_mat allocates on the layer's mapped pages, each of its bytes over every expert
  p.shape.experts = p.experts;
  p.shape.rows = p.rows;
  p.shape.payload = p.layout.payload_bytes();
  p.shape.scales = p.layout.scale_bytes();
  p.shape.data = p.shape.payload != 0;
  p.shape.scale_plane = p.shape.scales != 0;
  p.shape.e8 = p.layout.e8_row != 0;
  p.shape.rs = p.layout.expert_scales != 0;
  return p;
}

// The layer bind makes of `f` on mapped pages (bind.cpp's moe, bind_mapped_moe): gate|up stored as one matrix, gate
// and up run apart, or gate and up stacked at load.
inline PagedExpertLayer paged_expert_layer(const flyx_weight* weights, int n_weights, const flyx_moe_block& f,
                                           bool packed_blocks) {
  if ((f.gate_up >= 0) == (f.gate >= 0) || (f.gate >= 0) != (f.up >= 0))
    throw std::runtime_error("an MoE block names its gate and up fused or apart, one way");
  PagedExpertLayer l;
  l.separate = f.separate_gate_up != 0;
  if (l.separate && f.gate < 0) throw std::runtime_error("an MoE block runs a gate and up apart it does not name");
  l.stacked = f.gate_up < 0 && !l.separate;
  l.biased = f.gate_b >= 0 || f.up_b >= 0 || f.down_b >= 0;
  if (f.gate_up >= 0) {
    l.gate_up = paged_expert_projection(weights, n_weights, {f.gate_up}, packed_blocks);
  } else if (l.separate) {
    l.gate_up = paged_expert_projection(weights, n_weights, {f.gate}, packed_blocks);
    l.up = paged_expert_projection(weights, n_weights, {f.up}, packed_blocks);
  } else {
    l.gate_up = paged_expert_projection(weights, n_weights, {f.gate, f.up}, packed_blocks);
  }
  l.down = paged_expert_projection(weights, n_weights, {f.down}, packed_blocks);
  // the mapped planes hold the block's experts (ExpertAddressSpace::attach counts its planes by them)
  for (const PagedExpertProjection* p : {&l.gate_up, &l.down, l.separate ? &l.up : &l.down})
    if (p->experts != f.n_experts) throw std::runtime_error("an MoE block's expert count differs from its weights'");
  return l;
}

}  // namespace flyx::cuda
