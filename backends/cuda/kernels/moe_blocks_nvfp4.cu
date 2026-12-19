// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// NVFP4 experts' rounds on 8-bit inputs (option moe_nvfp4_rounds=q8): the 3D NVFP4 planes as a block type of the
// GGML block MoE kernels (moe_blocks_impl.cuh), so rounds and prompt passes of 16 rows or fewer compute as
// llama.cpp's MMVQ does over GGML's NVFP4 and as a CPU can reproduce: the inputs the GGML rounds stage
// (moe_stage_q8, rmsnorm_moe_q8: per 32 values d = m / 127, q = the nearest integer of value / d), each 16-value group's
// exact integer sum of doubled e2m1 codes times those inputs, one fmaf(float(sum), d * (e4m3 scale / 2), lane) a
// group, lane l of a warp taking the 32-value units l, l + 32, ... in ascending K, the xor tree 1, 2, 4, 8, 16, then
// the expert's gain.  All tasks up to 16 rows (bm = 16) execute in a single coalesced dp4a launch (q8out with
// sequential gate/up passes and SMEM activation caching at <= 64 regs / 2 CTAs per SM; dp4a_half for down K <= 512
// with dynamic SMEM activation caching for nb >= 3), decoding each NVFP4 weight block once across all rows in the
// task with 0-ULP bit-identity to R=1.  Longer prompt passes keep the tensor cores (moe_nvfp4_rounds_kind).
#include "backends/cuda/kernels/moe_blocks_impl.cuh"

namespace flyx::cuda {
namespace {

__device__ __forceinline__ uint32_t ldg_stream_u16(const void* p) {
  uint16_t v;
  asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return uint32_t(v);
}

// 32 weights a block of the planes (the view moe.cu's nvfp4_q8_view makes of an NVFP4 ExpertMat): their 16 code bytes
// at Q + 16 b of the row (byte j: weights 2 j and 2 j + 1, the low nibble first), their two e4m3 scales (weights
// 0..15, then 16..31) at S + 2 b, read as one 16-bit word of the scales plane.  A code is its e2m1 value doubled as
// an int8 (kvalues_mxfp4: 0, 1, 2, 3, 4, 6, 8, 12 and their negatives, the MXFP4 table), a factor e4m3 / 2 in float32
// (exact, as e4m3_bf16x2 decodes the byte): a weight is code x factor, the planes' value, before the expert's gain.
struct FNvfp4Planes {
  static constexpr int kDtype = FLYX_DT_GGML_NVFP4, kValues = 32, kStride = 16;
  static constexpr int kScales = 1, kFlatRun = 0, kSub = 16;
  static constexpr bool kHeadInScales = true;     // a unit reads its e4m3 scales (block_unit passes d)
  static constexpr bool kNoLocalTable = true;     // register prmt.b32 decode: no shared tables or barrier
  static constexpr bool kNoExternalScale = true;  // unit() already carries both e4m3 scales in Unit::s
  struct Local {};
  static __device__ __forceinline__ void tables(const Tables&, Local&) {}
  // Four e2m1 nibbles in sel[15:0] -> four doubled signed int8s (kvalues_mxfp4).  prmt.b32 sign-extends bit 7 of the
  // selected byte when bit 3 of its selector nibble is 1; since every byte of both LUT pairs has bit 7 == 0, `p`
  // holds positive codes (0 where sign=1) and `n` holds (neg_code & 0x7F) (0 where sign=0, bit 6 == 1 iff non-zero
  // negative), so restoring bit 7 from bit 6 yields exact two's-complement int8s with zero shared memory.
  static __device__ __forceinline__ uint32_t decode4_e2m1_s8(uint32_t sel, uint32_t sel_xor) {
    const uint32_t p = pick(0x03020100u, 0x0C080604u, sel);
    const uint32_t n = pick(0x7D7E7F00u, 0x74787A7Cu, sel_xor);
    const uint32_t t = p | n;
    return t | ((t << 1) & 0x80808080u);
  }
  // Exact float32 bits of 0.5f * __low2float(e4m3_bf16x2(b)) for all 256 byte values (0x7F/0xFF -> +/-240.f).
  static __device__ __forceinline__ float e4m3_half_f32(uint32_t b) {
    const uint32_t mag = b & 0x7Fu;
    const uint32_t u = mag >= 8u ? ((mag << 20) + (119u << 23)) : __float_as_uint(float(mag) * 0.0009765625f);
    return __uint_as_float(u | ((b & 0x80u) << 24));
  }
  // Per-thread dp4a view: all 16 code bytes + both e4m3 scales via non-allocating streaming loads.
  struct Unit {
    uint4 q;
    uint32_t s;
  };
  static __device__ __forceinline__ Unit unit(const uint8_t* p, const uint16_t* d, int) {
    return {ldg_stream(p), ldg_stream_u16(d)};
  }
  template <class L>
  static __device__ __forceinline__ void unit_codes(const Tables&, const L&, const Unit& u, int, uint32_t* w) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t v = word(u.q, j);
      const uint32_t vx = v ^ 0x88888888u;
      w[2 * j] = decode4_e2m1_s8(v, vx);
      w[2 * j + 1] = decode4_e2m1_s8(v >> 16, vx >> 16);
    }
  }
  static __device__ __forceinline__ void unit_factors(const Unit& u, int, float, float, float* f, float* m) {
    f[0] = e4m3_half_f32(u.s & 0xFFu);
    f[1] = e4m3_half_f32((u.s >> 8) & 0xFFu);
    m[0] = m[1] = 0.f;
  }
};

using F = FNvfp4Planes;

// The staged rounds' kernels: every caller stages the rows in 8 bits (moe_bank_gate_up, rmsnorm_moe_q8).  For R <= 4
// or forced moe_dp4a >= 0, tasks use bm = 4; for R >= 5 with default moe_dp4a (mma = 16, bm = 16), all tasks (nb =
// 1..16) execute in a single coalesced dp4a / dp4a_half / q8out launch without bm = 4 expert-read splitting.
void nvfp4_q8_gu(const float*, int, const ExpertMat& W, const int* eidx, int rows, int top_k, int I, int K,
                 MoeAct mact, bool fuse_act, float* out, int ld_out, const MoeScratch* sc, int max_tiles, int mma,
                 int dp4a, const Launch& L, bf16* act_bf16, bool exact_situ, BankRange bank, const ExpertMat* W_up,
                 const ExpertGroupTable* gt, const ExpertGroupTable* gt_up) {
  if ((mma != 0 && mma != 16) || (mma == 16 && rows < 2) || !W.blk.q8 || !sc || !sc->q8_a ||
      sc->q8_capacity() < size_t(rows) * size_t(K) || (rows > 1 && (!sc->tasks || max_tiles <= 0)))
    throw std::logic_error("moe_gate_up: NVFP4 rounds in 8 bits take staged rows on the dp4a tiles");
  // The tile's instances here apply SiTU's two betas alone (kernels.cuh moe_act_base): bind.cpp refuses the clamped
  // SwiGLU and gate|up biases on NVFP4 planes in q8 rounds
  if (fuse_act && !moe_act_base(mact))
    throw std::logic_error("moe_gate_up: NVFP4 rounds in 8 bits with the clamped SwiGLU or gate|up biases");
  const Tables T = block_tables();
  if (mma == 16) {
    if (fuse_act)
      launch_dp4a_q8<F, true, false, false, 16>(dp4a, T, W, I, K, eidx, rows, top_k, mact, out, ld_out, sc, max_tiles,
                                                L, act_bf16, exact_situ, bank, W_up, gt, gt_up);
    else
      launch_dp4a_q8<F, false, false, false, 16>(dp4a, T, W, I, K, eidx, rows, top_k, mact, out, ld_out, sc, max_tiles,
                                                 L, nullptr, false, bank, nullptr, gt);
    return;
  }
  if (fuse_act)
    launch_dp4a_q8<F, true, false>(dp4a, T, W, I, K, eidx, rows, top_k, mact, out, ld_out, sc, max_tiles, L, act_bf16,
                                   exact_situ, bank, W_up, gt, gt_up);
  else
    launch_dp4a_q8<F, false, false>(dp4a, T, W, I, K, eidx, rows, top_k, mact, out, ld_out, sc, max_tiles, L, nullptr,
                                    false, bank, nullptr, gt);
}

void nvfp4_q8_gu_q8out(const float*, int, const ExpertMat& W, const int* eidx, int rows, int top_k, int I, int K,
                       MoeAct mact, MoeQ8Out q8_out, const MoeScratch* sc, int max_tiles, const Launch& L,
                       bool exact_situ, BankRange bank, const ExpertMat* W_up, const ExpertGroupTable* gt,
                       const ExpertGroupTable* gt_up) {
  if (!W.blk.q8 || !sc || !sc->q8_a || !q8_out.q8_a || !q8_out.q8_d || (I % 32 != 0) ||
      sc->q8_capacity() < size_t(rows) * size_t(K) || (rows > 1 && (!sc->tasks || max_tiles <= 0)))
    throw std::logic_error("moe_gate_up_q8out: NVFP4 rounds in 8 bits take staged rows with I % 32 == 0");
  if (!moe_act_base(mact))
    throw std::logic_error("moe_gate_up_q8out: NVFP4 rounds in 8 bits with the clamped SwiGLU or gate|up biases");
  launch_dp4a_q8_q8out<F, 2, 16>(block_tables(), W, I, K, eidx, rows, top_k, mact, q8_out, sc, max_tiles, L,
                                 exact_situ, bank, W_up, gt, gt_up);
}

// down_buf's pairs: the weighted sum after it adds the down biases.
bool nvfp4_q8_down(const float*, int, const ExpertMat& W, const int* eidx, const float*, int rows, int top_k, int H,
                   int K, float*, int, bool, const MoeScratch* sc, int max_tiles, int mma, int dp4a, const Launch& L,
                   BankRange bank, const float*, const ExpertGroupTable* gt, bool pdl_preload) {
  if ((mma != 0 && mma != 16) || (mma == 16 && rows < 2) || !W.blk.q8 || !sc || !sc->q8_a || !sc->down_buf ||
      sc->q8_capacity() < size_t(rows) * size_t(top_k) * size_t(K) || (rows > 1 && (!sc->tasks || max_tiles <= 0)))
    throw std::logic_error("moe_down: NVFP4 rounds in 8 bits take staged rows on the dp4a tiles");
  if (mma == 16) {
    launch_dp4a_q8<F, false, true, false, 16>(dp4a, block_tables(), W, H, K, eidx, rows, top_k, MoeAct{}, sc->down_buf,
                                              H, sc, max_tiles, L, nullptr, false, bank, nullptr, gt, nullptr,
                                              pdl_preload);
    return true;
  }
  launch_dp4a_q8<F, false, true>(dp4a, block_tables(), W, H, K, eidx, rows, top_k, MoeAct{}, sc->down_buf, H, sc,
                                 max_tiles, L, nullptr, false, bank, nullptr, gt, nullptr, pdl_preload);
  return true;
}

}  // namespace

const MoeBlockOps* moe_block_ops_nvfp4(int dtype) {
  static const MoeBlockOps ops{false, false, &nvfp4_q8_gu, &nvfp4_q8_down, &moe_blocks_hybrid_finish<F>,
                               &moe_blocks_hybrid_finish_down<F>, true, nullptr, &nvfp4_q8_gu_q8out};
  return dtype == F::kDtype ? &ops : nullptr;
}

}  // namespace flyx::cuda
