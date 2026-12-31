// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The cold dots' x86 kernels by instruction set, between the dispatchers (cold_dot.cpp, cold_q8.cpp) and the sets.
//
// Each set is its own translation unit built for that set (CMake: cold_*_avx2.cpp and cold_q8_avxvnni.cpp for AVX2 with
// FMA and F16C, cold_*_avx512.cpp for AVX-512 F/BW/DQ/VL), so the compiler encodes everything in it (intrinsics, scalar
// float, spills, the std::fma it fuses into one instruction instead of a library call) in VEX or EVEX form; MSVC builds
// a file without /arch in legacy SSE around the intrinsics and calls fmaf for std::fma.  The dispatchers are built for
// baseline x86-64 and enter a set only once cold_cpu() found it, so one binary still runs on any x86-64 CPU.  To keep
// that true a set's file runs nothing before it is entered (no dynamic initializers: tables it needs come from the
// dispatchers' files) and keeps its helpers in an unnamed namespace, so the linker never takes a set's copy of an
// inline function for the baseline's.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "backends/cuda/runtime/offload/expert_store.h"

#if defined(__x86_64__) || defined(_M_X64)
#define FLYX_COLD_X86 1
#endif

namespace flyx::cuda::cold_simd {

constexpr int kMaxTile = 8;  // input rows that share one decode of a weight row

// A tile's input rows as the split-plane kernels read them, packed once a call (Q8Set::pack): each row's bytes back to
// back, its group scales, and the sums of each group's two halves.  The kernels read weight codes with an unsigned
// offset (NVFP4 and MXFP4 as code + 12, Q8_0 on VNNI as code + 128) and subtract offset x the halves' sums, so every
// integer sum stays exact.  Groups past the row are zeros up to a whole kPackUnits: a kernel's last step reads no input
// past the buffer, and its zero sums times zero scales leave the float32 streams as they were (no stream is ever -0).
constexpr int kPackUnits = 16;
struct Packed {
  const int8_t* q[kMaxTile];    // 32 bytes a group
  const float* d[kMaxTile];     // the group's scale
  const int32_t* lo[kMaxTile];  // the sum of the group's first 16 bytes
  const int32_t* hi[kMaxTile];  // the sum of its last 16
};
inline int packed_units(int cols) { return (cols / 32 + kPackUnits - 1) / kPackUnits * kPackUnits; }
inline size_t packed_row_bytes(int cols) { return size_t(packed_units(cols)) * (32 + 3 * 4); }
// Split planes (payload codes, then their scales): one weight row against up to kMaxTile packed input rows.
using SplitTile = void (*)(const uint8_t* codes, const uint8_t* scales, const Packed& in, int cols, float* out);
using SplitTiles = std::array<SplitTile, kMaxTile>;
using Pack = void (*)(const ColdQ8* const* in, int n, int cols, uint8_t* buffer, Packed* out);

// situ_exact::situ of n gate and up values (whole eights; cold_situ_exact).
using Situ = void (*)(const float* gate, const float* up, int n, float beta, float linear_beta, float* out);
// situ_exact::relu2 of n values (whole eights); false where a result is not finite (cold_relu2).
using Relu2 = bool (*)(const float* v, int n, float limit, float* out);

// A single MXFP4 input row. Returns false without writing the output when it needs the general signed Q8 tile.
using Mxfp4Nonnegative = bool (*)(const uint8_t* codes, size_t code_stride, const uint8_t* scales, size_t scale_stride,
                                  int count, const ColdQ8* x, int cols, uint8_t* buffer, float gain, float* out);

// One instruction set's kernels (cold_q8*.cpp): every tile gives each row the scalar forms' bits.
struct Q8Set {
  QuantDot nvfp4;
  QuantDot q8_0;
  const SplitTiles* nvfp4_split;
  const SplitTiles* q8_0_split;
  const SplitTiles* mxfp4_split;
  Pack pack;
  Situ situ;
  Relu2 relu2;
  Mxfp4Nonnegative mxfp4_nonnegative = nullptr;
};

// The cold_dot.cpp kernels of one instruction set: one row, or 2, 4 or 8 rows sharing one decode of a weight row.
using RowsF32 = void (*)(const uint8_t* row, const float* const* in, int cols, float* out);
using RowsQ8 = void (*)(const uint8_t* row, const ColdQ8* const* in, int cols, float* out);
struct FloatKernels {
  FloatDot one = nullptr;
  RowsF32 rows[3] = {};  // 2, 4, 8 (Q4_K on AVX2 alone: the split-plane projection's)
};
struct QuantKernels {
  QuantDot one = nullptr;
  RowsQ8 rows[3] = {};
};

// A row of bfloat16 weights against up to kMaxTile input rows packed for the set (cold_bf16.cpp); `ahead` is the row
// read next, fetched meanwhile.
using Bf16Tile = void (*)(const uint8_t* row, const uint8_t* ahead, const float* const* packed, int cols, float* sums);
using Bf16Tiles = std::array<Bf16Tile, kMaxTile>;

// The weight rows an L2-sized strip holds: a strip is read from DRAM once and then from L2 for every further tile of
// input rows (the per-core L2 of current x86 parts is 1 to 2 MiB; half of the smallest leaves room for the inputs).
inline int l2_strip_rows(size_t row_bytes) {
  constexpr size_t kStripBytes = size_t(512) << 10;
  return row_bytes ? int(std::max<size_t>(1, kStripBytes / row_bytes)) : 1;
}

// Tables the sets read, made at start-up by the dispatchers' files.
const float* half_e4m3();       // cold_q8.cpp: ggml's NVFP4 e4m3 scale halved, 0x7F as zero
const float* fp4_codes();       // cold_dot.cpp: e2m1 values (kvalues_mxfp4 / 2)
const float* fp4_scales_nv();   // cold_dot.cpp: NVFP4 e4m3 scale bytes (sign ignored), 0x7F as zero
const float* fp4_scales_mx();   // cold_dot.cpp: MXFP4 e8m0 bytes, halved

#ifdef FLYX_COLD_X86
// cold_q8_avx2.cpp, cold_q8_avxvnni.cpp (null where the compiler has no AVX-VNNI), cold_q8_avx512.cpp.
const Q8Set* q8_avx2();
const Q8Set* q8_avxvnni();
const Q8Set* q8_avx512();
const Q8Set* q8_avx512_vnni();
void quantize_q8_0_avx2(const float* x, ColdQ8* out, int groups);

// cold_dot_avx2.cpp and cold_dot_avx512.cpp.
void round_groups_avx2(const float* input, ColdQ8* bytes, int cols);
FloatKernels float_avx2(int dtype);    // every cold_float_kernel type (cols a multiple of 8)
FloatKernels float_avx512(int dtype);  // NVFP4, Q2_0, MXFP4, IQ4_NL (cols a multiple of 64)
QuantKernels iq_avx2(int dtype);       // IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS against ColdQ8
QuantKernels iq_avx512_vnni(int dtype);
// cold_bf16_avx2.cpp and cold_bf16_avx512.cpp.
const Bf16Tiles* bf16_avx2();
const Bf16Tiles* bf16_avx512();
#endif

}  // namespace flyx::cuda::cold_simd
