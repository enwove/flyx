// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// NVFP4 experts' rounds on 8-bit inputs (option moe_nvfp4_rounds=q8): the 3D NVFP4 planes as a block type of the
// GGML block MoE kernels' dp4a tile (moe_blocks_impl.cuh), so rounds and prompt passes of 16 rows or fewer compute as
// llama.cpp's MMVQ does over GGML's NVFP4 and as a CPU can reproduce: the inputs the GGML rounds stage
// (moe_stage_q8, rmsnorm_moe_q8: per 32 values d = m / 127, q = the nearest integer of value / d), each 16-value group's
// exact integer sum of doubled e2m1 codes times those inputs, one fmaf(float(sum), d * (e4m3 scale / 2), lane) a
// group, lane l of a warp taking the 32-value units l, l + 32, ... in ascending K, the xor tree 1, 2, 4, 8, 16, then
// the expert's gain.  Only the dp4a kernels and the hybrid's finish are compiled for the type: longer prompt passes
// keep the tensor cores (moe_nvfp4_rounds_kind), and a wide round of more than 16 rows takes the dp4a tile's tasks.
#include "backends/cuda/kernels/moe_blocks_impl.cuh"

namespace flyx::cuda {
namespace {

// 32 weights a block of the planes (the view moe.cu's nvfp4_q8_view makes of an NVFP4 ExpertMat): their 16 code bytes
// at Q + 16 b of the row (byte j: weights 2 j and 2 j + 1, the low nibble first), their two e4m3 scales (weights
// 0..15, then 16..31) at S + 2 b, read as one 16-bit word of the scales plane.  A code is its e2m1 value doubled as
// an int8 (kvalues_mxfp4: 0, 1, 2, 3, 4, 6, 8, 12 and their negatives, the MXFP4 table), a factor e4m3 / 2 in float32
// (exact, as e4m3_bf16x2 decodes the byte): a weight is code x factor, the planes' value, before the expert's gain.
struct FNvfp4Planes {
  static constexpr int kDtype = FLYX_DT_GGML_NVFP4, kValues = 32, kBytes = 18, kSkip = 0, kStride = 16;
  static constexpr int kScales = 1, kS0 = -1, kS1 = -1, kPlanes = 1;
  static constexpr int kFlatRun = 0;
  static constexpr int kSub = 16;
  static constexpr bool kHeadInScales = true;  // a unit reads its two scales (block_unit passes their word)
  struct Local {
    uint16_t pairs8[256];  // a code byte's two weights as int8, the low nibble's first
  };
  static __device__ __forceinline__ void tables(const Tables& T, Local& L) { fetch(L.pairs8, T.pair_mxfp4_s8, 256); }
  struct Unit {
    uint4 q;
    uint32_t s;
  };
  static __device__ __forceinline__ Unit unit(const uint8_t* p, const uint16_t* d, int) { return {ld128(p), *d}; }
  static __device__ __forceinline__ void unit_codes(const Tables&, const Local& L, const Unit& u, int, uint32_t* w) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t v = word(u.q, j);
      w[2 * j] = uint32_t(L.pairs8[v & 0xFFu]) | uint32_t(L.pairs8[(v >> 8) & 0xFFu]) << 16;
      w[2 * j + 1] = uint32_t(L.pairs8[(v >> 16) & 0xFFu]) | uint32_t(L.pairs8[v >> 24]) << 16;
    }
  }
  static __device__ __forceinline__ void unit_factors(const Unit& u, int, float, float, float* f, float* m) {
    f[0] = 0.5f * __low2float(e4m3_bf16x2(u.s & 0xFFu));
    f[1] = 0.5f * __low2float(e4m3_bf16x2((u.s >> 8) & 0xFFu));
    m[0] = m[1] = 0.f;
  }
};

using F = FNvfp4Planes;

// The staged rounds' kernels only: every caller stages the rows in 8 bits (moe_bank_gate_up, rmsnorm_moe_q8) and
// groups two or more rows into the dp4a tile's tasks, never into the tensor cores' (MoeBlockOps::rounds_only).  The
// original tiles: the type has no measured moe_dp4a configurations.
void nvfp4_q8_gu(const float*, int, const ExpertMat& W, const int* eidx, int rows, int top_k, int I, int K,
                 float situ_beta, float situ_linear_beta, bool fuse_act, float* out, int ld_out, const MoeScratch* sc,
                 int max_tiles, int mma, int, cudaStream_t st, bf16* act_bf16, bool exact_situ) {
  if (mma || !W.blk.q8 || !sc || !sc->q8_a || sc->q8_capacity() < size_t(rows) * size_t(K) ||
      (rows > 1 && (!sc->tasks || max_tiles <= 0)))
    throw std::logic_error("moe_gate_up: NVFP4 rounds in 8 bits take staged rows on the dp4a tile");
  const Tables T = block_tables();
  if (fuse_act)
    launch_dp4a_q8<F, true, false>(tables::kMoeDp4aOriginal, T, W, I, K, eidx, rows, top_k, situ_beta,
                                    situ_linear_beta, out, ld_out, sc, max_tiles, st, act_bf16, exact_situ);
  else
    launch_dp4a_q8<F, false, false>(tables::kMoeDp4aOriginal, T, W, I, K, eidx, rows, top_k, situ_beta,
                                     situ_linear_beta, out, ld_out, sc, max_tiles, st, nullptr);
}

bool nvfp4_q8_down(const float*, int, const ExpertMat& W, const int* eidx, const float*, int rows, int top_k, int H,
                   int K, float*, int, bool, const MoeScratch* sc, int max_tiles, int mma, int, cudaStream_t st) {
  if (mma || !W.blk.q8 || !sc || !sc->q8_a || !sc->down_buf ||
      sc->q8_capacity() < size_t(rows) * size_t(top_k) * size_t(K) || (rows > 1 && (!sc->tasks || max_tiles <= 0)))
    throw std::logic_error("moe_down: NVFP4 rounds in 8 bits take staged rows on the dp4a tile");
  launch_dp4a_q8<F, false, true>(tables::kMoeDp4aOriginal, block_tables(), W, H, K, eidx, rows, top_k, 0.f, 0.f,
                                 sc->down_buf, H, sc, max_tiles, st, nullptr);
  return true;
}

}  // namespace

const MoeBlockOps* moe_block_ops_nvfp4(int dtype) {
  static const MoeBlockOps ops{false, false, &nvfp4_q8_gu, &nvfp4_q8_down, &moe_blocks_hybrid_finish<F>, true};
  return dtype == F::kDtype ? &ops : nullptr;
}

}  // namespace flyx::cuda
