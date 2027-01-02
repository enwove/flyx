// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the kernels of relative attention share (rel_attention_pass.cu, rel_attention.cu).
#pragma once

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/launchers/kv.cuh"
#include "backends/cuda/kernels/launchers/rel_attention.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {

// ---- rel_attention: FlashAttention prefill (tensor cores) + GQA/split float32 decode ------
__device__ __forceinline__ int rel_splits_used(int span, int max_splits) {
  return min(max_splits, max(1, (span + 63) / 64));
}

// A piece of an FP8 key tile as the kernels of head dim 128 move it through registers: 16 dimensions of K and of V at
// one position of a KV head, with the position's scales.
struct RelFarPiece {
  uint4 k, v;
  float ks, vs;
};
// K's half of a piece (v 0) or V's: dims col .. col + 15 at position pos, or zeros (`has` false).
template <int HD>
__device__ __forceinline__ void rel_fetch(const KvRef& kv, int v, int nkv, int kvh, int pos, int col, bool has,
                                          uint4& values, float& scale) {
  values = make_uint4(0, 0, 0, 0), scale = 0.f;
  if (!has) return;
  const int cell = kv.slot_of(pos);
  const size_t head = size_t(cell) * nkv + kvh;
  values = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(v ? kv.v : kv.k) + head * HD + col);
  scale = (v ? kv.vscales(cell) : kv.kscales(cell))[head];
}
// Eight e4m3 values (lo's four, then hi's) times scale, each product rounded to binary16.
__device__ __forceinline__ uint4 fp8x8_to_f16(uint32_t lo, uint32_t hi, float scale) {
  float f[8];
  e4m3x4_to_float(lo, f);
  e4m3x4_to_float(hi, f + 4);
  return make_uint4(pack_f16(f[0] * scale, f[1] * scale), pack_f16(f[2] * scale, f[3] * scale),
                    pack_f16(f[4] * scale, f[5] * scale), pack_f16(f[6] * scale, f[7] * scale));
}
// The piece's values times their scales, as the other kernels convert them (e4m3x4_to_float, a product rounded to
// binary16), into row r of tile set buf's K and V tiles, dimensions col .. col + 15.
template <class Tiles>
__device__ __forceinline__ void rel_far_store(const RelFarPiece& c, Tiles Ks, Tiles Vs, int buf, int r, int col) {
  *reinterpret_cast<uint4*>(&Ks[buf][r][col]) = fp8x8_to_f16(c.k.x, c.k.y, c.ks);
  *reinterpret_cast<uint4*>(&Vs[buf][r][col]) = fp8x8_to_f16(c.v.x, c.v.y, c.vs);
  *reinterpret_cast<uint4*>(&Ks[buf][r][col + 8]) = fp8x8_to_f16(c.k.z, c.k.w, c.ks);
  *reinterpret_cast<uint4*>(&Vs[buf][r][col + 8]) = fp8x8_to_f16(c.v.z, c.v.w, c.vs);
}

// A prompt pass on tensor cores (rel_attention_pass.cu), for head dims 32, 64, 128 and 256.  false: not a launch the
// kernels take, and nothing ran.
template <int HD, bool FP8>
bool launch_rel_flash(const float* q, const float* r, KvRef kv, const float* rel_bias, const float* sink, int ld_sink,
                      const float* gate, int ld_gate, int nh, int nkv, int d_rel, int rel_extent, int window, int rows,
                      float scale, const DevParams* P, float* out, int ld_out, const Launch& L, int pos_add,
                      const RelWindow& win, bool q8 = false);

}  // namespace flyx::cuda
