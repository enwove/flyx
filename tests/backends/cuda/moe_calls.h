// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The expert GEMMs' calls as the tests and benches write them: a call's operands in a line, and by name what else it has:
//   moe_gate_up(x, ldx, W, eidx, rows, top_k, I, K, act, fuse_act, out, ld_out, sc, L,
//               [&](MoeGateUp& p) { p.q8_ready = true; });
#pragma once

#include <cstdint>

#include "backends/cuda/kernels/launchers/moe.cuh"

namespace flyx::cuda {

struct MoeCallAsIs {
  template <class Call>
  void operator()(Call&) const {}
};

template <class With = MoeCallAsIs>
int moe_gate_up(const float* x, int ldx, const ExpertMat& W, const int* eidx, int rows, int top_k, int I, int K,
                const MoeAct& act, bool fuse_act, float* out, int ld_out, const MoeScratch* sc, const Launch& L,
                With with = {}) {
  MoeGateUp p;
  p.x = x, p.ldx = ldx;
  p.W = W;
  p.eidx = eidx, p.rows = rows, p.top_k = top_k, p.I = I, p.K = K;
  p.act = act, p.fuse_act = fuse_act;
  p.out = out, p.ld_out = ld_out;
  with(p);
  return moe_gate_up(p, sc, L);
}

template <class With = MoeCallAsIs>
bool moe_down(const float* act, int ld_act, const ExpertMat& W, const int* eidx, const float* ew, int rows, int top_k,
              int H, int K, float* out, int ld_out, bool accumulate, const MoeScratch* sc, const Launch& L,
              With with = {}) {
  MoeDown p;
  p.act = act, p.ld_act = ld_act;
  p.W = W;
  p.eidx = eidx, p.ew = ew, p.rows = rows, p.top_k = top_k, p.H = H, p.K = K;
  p.out = out, p.ld_out = ld_out, p.accumulate = accumulate;
  with(p);
  return moe_down(p, sc, L);
}

// A buffer's 8-bit activations of `pairs` rows, their values then their scales (none: none).
inline MoeQ8Out moe_act8_in(uint8_t* buf, int pairs, int I) {
  return buf ? moe_q8_out_in(reinterpret_cast<float*>(buf), pairs, I, /*mins=*/false) : MoeQ8Out{};
}

}  // namespace flyx::cuda
