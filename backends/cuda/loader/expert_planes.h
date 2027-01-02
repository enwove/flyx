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

// How a group of a paged layer's experts lies in its object (paged_group_layout, from the model description before any
// open): each projection's matrix with every field but an address, and where its planes start.
struct PagedGroupLayout {
  struct Projection {
    ExpertMatFormat format;
    PagedProjectionPlanes at;
  };
  // up: stored and read apart from the gate (separate), never as the second half of a gate|up matrix; else none.
  Projection gate_up, up, down;
  bool separate = false;
  bool has_rs = false;
  size_t bytes = 0;
  // A layer's matrices of `experts` experts, their planes those of the group at `base`.
  void bind(MoeBlock& moe, uint8_t* base, int experts) const;
};

}  // namespace flyx::cuda
