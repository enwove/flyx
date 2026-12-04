// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A round's expert gate|up on the CPU with the GPU kernel's bits (the hybrid cold experts, weight-offload.md): the
// unfused moe_dp4a_tile of moe_blocks_impl.cuh, for the block types whose codes and factors it decodes as the GPU
// does.  The GPU splits K into 32-weight groups, lane s takes groups s, s + 32, ... in ascending order and adds each
// group's exact integer product of 8-bit codes and 8-bit inputs as fmaf(float(dot), dx * f, acc) (two such for
// 16-weight sub-groups; Q8_0's f is its block's binary16 scale), then sums the 32 lanes by xor 1, 2, 4, 8, 16 and
// multiplies by the expert's gain.  NVFP4 experts follow the rounds' vector kernel instead (k_moe_nvfp4_vec,
// moe_nvfp4_rounds=vec): float32 inputs, lane s takes the 16-value groups s, s + 32, ..., each group's sum a chain of
// fmaf(e2m1 value, input, sum) in value order, added as fmaf(sum, e4m3 scale, acc), then the same tree and gain.
// FLYX_DT_GGML_NVFP4 is the same planes under the rounds' 8-bit inputs (moe_nvfp4_rounds=q8, moe_blocks_nvfp4.cu): the
// dp4a tile's order, each 32-value group's two 16-value halves' exact integer sums of doubled e2m1 codes and 8-bit
// inputs as fmaf(float(sum), dx * (e4m3 scale / 2), acc), low half first.  This file does the same operations in the
// same order; an instruction set changes only how the integer products are formed and how many lanes or columns go
// at once.
#pragma once

#include <cstddef>
#include <cstdint>

#include "backends/cuda/runtime/offload/expert_store.h"

namespace flyx::cuda {

constexpr int kCpuGateUpMaxK = 32768;

// Whether the CPU gives the GPU's gate|up bits for this block type (IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, Q4_K,
// Q8_0 and FLYX_DT_GGML_NVFP4, 3D NVFP4 experts under the q8 rounds, on 8-bit inputs; FLYX_DT_NVFP4, those experts
// under the vector rounds, on float32 inputs).
bool cpu_gate_up_type(int dtype);
// Bytes of a 256-weight span's payload in the GPU's layout (the file's blocks less their scales, except Q4_K which
// keeps its 144-byte blocks intact; NVFP4: 128 bytes of e2m1 codes), and of its scales (binary16: one for IQ, two for
// Q4_K, eight for Q8_0; NVFP4: sixteen e4m3 bytes).
int cpu_gate_up_stride(int dtype);
int cpu_gate_up_scale_bytes(int dtype);
// Whether the type's inputs are float32 rows (NVFP4) rather than 8-bit ones.
bool cpu_gate_up_f32(int dtype);

struct CpuGateUpJob {
  int dtype = 0, K = 0;
  const uint8_t* payload = nullptr;  // the expert's first weight row: rows of K / 256 payload spans, as the GPU has them
  const void* scales = nullptr;      // their scales (cpu_gate_up_scale_bytes a span), rows in the same order
  float gain = 1.f;                  // the expert's gain (ExpertMat::rs), 1 without one
  const int8_t* x = nullptr;         // 8-bit inputs, [*][K] (moe_stage_q8)
  const float* dx = nullptr;         // their groups' scales, [*][K / 32]
  const float* xf = nullptr;         // NVFP4: float32 inputs, [*][K]
  int rows = 0;
  const int* x_rows = nullptr;       // the inputs row r takes (nullptr: row r)
  const int* out_rows = nullptr;     // where row r goes in out (nullptr: row r)
  float* out = nullptr;              // out[out row * ld_out + column]
  size_t ld_out = 0;
};

// Weight rows [c0, c1) of the expert against every input row.  isa: the widest instruction set to use (scalar, AVX2,
// or AVX-512 with VNNI); every one gives the same bits, the scalar form's.
void cpu_gate_up(const CpuGateUpJob& job, int c0, int c1, CpuIsa isa);
// Exact SiTU/SwiGLU (situ_exact::situ) on one gate|up row of length 2*I followed by k_moe_stage_q8<false> rounding into
// I int8 values and I/32 float32 group scales (bit-identical to GPU moe_situ=exact + moe_stage_q8).
void cpu_situ_exact_stage_q8(const float* gu, int I, float beta, float linear_beta, int8_t* x_q8, float* x_dx);
// The widest instruction set cpu_gate_up can use here: avx512 when the CPU and the OS have AVX-512 F, BW and VNNI.
CpuIsa cpu_gate_up_isa();

// Per-matrix representation for hybrid cold-expert eligibility (shared between pre-open graph sizing and live
// ExpertAddressSpace::start_hybrid so both agree on stacked, separate gate/up, NVFP4, and packed GGML layers).
struct HybridMatDesc {
  bool packed = false;        // packed GGML blocks (ExpertMat::packed() / ExpertLayout::ggml_blocks)
  bool q8 = false;            // 8-bit activations (m.blk.q8 / w.activations == FLYX_ACT_Q8)
  bool nvfp4_planes = false;  // NVFP4 payload+scale planes (m.q && m.s / ExpertLayout::nvfp4)
  int dtype = 0;              // raw block dtype when packed (m.blk.dtype / t.dtype)
  int rows = 0;               // per-expert output rows N (g.N, up.N, d.N)
};

struct HybridLayerEligibility {
  bool gate_up = false;
  bool down = false;
  int gate_dtype = 0;
  int up_dtype = 0;
  int down_dtype = 0;
};

inline HybridLayerEligibility hybrid_layer_eligibility(bool separate, int hidden, const HybridMatDesc& gate,
                                                       const HybridMatDesc& up, const HybridMatDesc& down,
                                                       bool nvfp4_vec, bool nvfp4_q8, int expert_hybrid,
                                                       bool situ_exact) {
  HybridLayerEligibility out{};
  if (expert_hybrid <= 0) return out;
  auto resolve_dtype = [&](const HybridMatDesc& m) -> int {
    if (m.packed) return m.q8 ? m.dtype : 0;
    if (m.nvfp4_planes && (nvfp4_vec || nvfp4_q8)) return nvfp4_q8 ? FLYX_DT_GGML_NVFP4 : FLYX_DT_NVFP4;
    return 0;
  };
  const int dtype = resolve_dtype(gate);
  const int up_dtype = separate ? resolve_dtype(up) : dtype;
  if (!cpu_gate_up_type(dtype) ||
      (separate && (!cpu_gate_up_type(up_dtype) || cpu_gate_up_f32(up_dtype) != cpu_gate_up_f32(dtype) ||
                    up.rows != gate.rows)) ||
      hidden <= 0 || hidden % 256 != 0 || hidden > kCpuGateUpMaxK) {
    return out;
  }
  out.gate_up = true;
  out.gate_dtype = dtype;
  out.up_dtype = up_dtype;
  if (expert_hybrid >= 1 && situ_exact && !cpu_gate_up_f32(dtype) && (!separate || up_dtype == dtype)) {
    const bool down_nvfp4 = !down.packed && down.nvfp4_planes && nvfp4_q8;
    const int down_dtype = down.packed ? down.dtype : (down_nvfp4 ? FLYX_DT_GGML_NVFP4 : 0);
    const int I = separate ? gate.rows : gate.rows / 2;
    const bool down_ok = down_dtype == FLYX_DT_GGML_NVFP4 || down_dtype == FLYX_DT_GGML_Q8_0 ||
                         down_dtype == FLYX_DT_GGML_Q4_K || down_dtype == FLYX_DT_GGML_IQ3_XXS;
    const int down_align = (down_dtype == FLYX_DT_GGML_NVFP4 || down_dtype == FLYX_DT_GGML_Q8_0) ? 32 : 256;
    if (down_ok && (down_nvfp4 || (down.packed && down.q8)) && (separate || gate.rows == 2 * I) && I > 0 &&
        I % down_align == 0 && I <= kCpuGateUpMaxK) {
      out.down = true;
      out.down_dtype = down_dtype;
    }
  }
  return out;
}

}  // namespace flyx::cuda
