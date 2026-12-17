// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "backends/cuda/blocks.h"

namespace flyx::cuda {
// GGUF NVFP4 blocks (36 bytes: four E4M3 scales, then 32 bytes of codes, per 64 values) split into the kernels'
// planes: `blocks` blocks' codes at qo, their scales at so (AVX2 where the CPU has it, the same bytes either way).
void pack_expert_nvfp4(const uint8_t* in, size_t blocks, uint8_t* qo, uint8_t* so);
// The planes an ExpertMat holds, which its pointers say once bound: NVFP4's q and s, packed blocks' data, scales and
// E8M0 exponents, bf16 rows' w, and the per-expert float32 scales rs.  A paged group's binding sets these and no other.
struct ExpertMatPlanes {
  bool w = false, q = false, s = false, blk_data = false, blk_scales = false, blk_e8 = false, rs = false;
  static ExpertMatPlanes of(const ExpertMat& m) {
    ExpertMatPlanes p;
    p.w = m.w != nullptr;
    p.q = m.q != nullptr;
    p.s = m.s != nullptr;
    p.blk_data = m.blk.data != nullptr;
    p.blk_scales = m.blk.scales != nullptr;
    p.blk_e8 = m.blk.e8 != nullptr;
    p.rs = m.rs != nullptr;
    return p;
  }
  bool data() const { return w || q || blk_data; }
  bool scales() const { return s || blk_scales; }
  bool operator==(const ExpertMatPlanes&) const = default;
};

struct PagedGroupLayout {
  ExpertMat gu_template, dn_template;
  size_t gu_data_stride = 0, gu_scales_stride = 0;
  size_t dn_data_stride = 0, dn_scales_stride = 0;
  size_t gu_data_off = 0, gu_scales_off = 0, gu_rs_off = 0;
  size_t dn_data_off = 0, dn_scales_off = 0, dn_rs_off = 0;
  size_t group_bytes = 0;
  bool has_rs = false;
  bool biased = false;
  bool gather_r1 = false;
  bool gather_multi = false;
  // separate: gate (gu_*) and up (up_*) are stored apart (MappedExpertPair::separate), each with planes of its own
  // in the group (paged_group_offsets: gate's, then up's, then down's), up never read as the second half of a
  // gate|up matrix.  A gate|up layer's offsets are those of a layout without up's planes.
  bool separate = false;
  ExpertMat up_template;
  size_t up_data_stride = 0, up_scales_stride = 0;
  size_t up_data_off = 0, up_scales_off = 0, up_rs_off = 0;
  // How bind() places the templates' planes in a group's object.  Not described (describe_paged_group's templates,
  // the opened layer's matrices): every plane a template points at.  described (paged_group_layout, from the model
  // description before any open): the templates carry every field but no address; their planes are *_planes, the
  // ones expert_mat would have set (expert_mat_planes).  Readers that test a template's pointers for its kind
  // (bind_weights' cold_cpu_mat_dtype) read the bound group's matrices or *_planes on a described layout.
  bool described = false;
  ExpertMatPlanes gu_planes, up_planes, dn_planes;
  // A group's matrices of `count` experts bound to its object at `base`: gate|up (or a separately stored gate),
  // down, and a separately stored up on planes of its own (else none).  bind_weights' bind_paged_group_mats.
  void bind(PagedExpertGroup& pg, uint8_t* base, int count) const;
};

}  // namespace flyx::cuda
