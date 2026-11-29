// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A round's expert gate|up on the CPU with the GPU kernel's bits (the hybrid cold experts, weight-offload.md): the
// unfused moe_dp4a_tile of moe_blocks_impl.cuh, for the block types whose codes and factors it decodes as the GPU
// does.  The GPU splits K into 32-weight groups, lane s takes groups s, s + 32, ... in ascending order and adds each
// group's exact integer product of 8-bit codes and 8-bit inputs as fmaf(float(dot), dx * f, acc) (two such for
// 16-weight sub-groups), then sums the 32 lanes by xor 1, 2, 4, 8, 16 and multiplies by the expert's gain.  This file
// does the same operations in the same order; an instruction set changes only how the integer products are formed.
#pragma once

#include <cstddef>
#include <cstdint>

#include "backends/cuda/runtime/offload/expert_store.h"

namespace flyx::cuda {

// Whether the CPU gives the GPU's gate|up bits for this block type (IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS).
bool cpu_gate_up_type(int dtype);
// Bytes of one 256-weight block's payload in the GPU's packed layout (the file's block less its binary16 scale).
int cpu_gate_up_stride(int dtype);

struct CpuGateUpJob {
  int dtype = 0, K = 0;
  const uint8_t* payload = nullptr;  // the expert's first weight row: rows of K / 256 payload blocks, as packed
  const uint16_t* scales = nullptr;  // their binary16 block scales, K / 256 a row, rows in the same order
  float gain = 1.f;                  // the expert's gain (ExpertMat::rs), 1 without one
  const int8_t* x = nullptr;         // 8-bit inputs, [*][K] (moe_stage_q8)
  const float* dx = nullptr;         // their groups' scales, [*][K / 32]
  int rows = 0;
  const int* x_rows = nullptr;       // the inputs row r takes (nullptr: row r)
  const int* out_rows = nullptr;     // where row r goes in out (nullptr: row r)
  float* out = nullptr;              // out[out row * ld_out + column]
  size_t ld_out = 0;
};

// Weight rows [c0, c1) of the expert against every input row.  isa: the widest instruction set to use (scalar, AVX2,
// or AVX-512 with VNNI); every one gives the same bits.
void cpu_gate_up(const CpuGateUpJob& job, int c0, int c1, CpuIsa isa);
// The widest instruction set cpu_gate_up can use here: avx512 when the CPU and the OS have AVX-512 F, BW and VNNI.
CpuIsa cpu_gate_up_isa();

}  // namespace flyx::cuda
