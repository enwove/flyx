// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A Q8_0 head held as two planes of its codes (BlockMat::planes, head_planes.cu): the top six bits of every code in
// one, the low two bits in the other, the same bytes as the codes.  A round that chooses among its few largest logits
// reads the high plane of every row of the head and both planes of the few rows that can still be among them
// (head_screen_logits); everything else that reads the head reads both planes, with the bits it has on the codes as
// blocks_pack lays them out.
#pragma once

#include <cstddef>
#include <cstdint>

#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {

// Whether a weight of block type `dtype` and width K can be held as planes: Q8_0, K a multiple of 32 up to
// kHeadPlanesMostK (the screen keeps two sums a group of each of a round's rows in shared memory).
constexpr int kHeadPlanesMostK = 16384;
bool head_planes_fit(int dtype, int K);
// Host: `rows` rows of `units` groups of Q8_0 codes as blocks_pack lays them out (32 bytes a group) into the planes, in
// place.
void head_planes_pack(uint8_t* payload, size_t rows, int units);

// gemm_blocks_staged, embed_blocks and dots_blocks on a head held as planes: the bits they give on its codes as
// blocks_pack lays them out.  The rows staged in 8 bits as a round's (1..FLYX_MAX_WIDE_ROWS rows, or a pass's rows
// with Launch::round_rows) or as a pass's (more than 16 rows without): k_round_blocks_q8's sums (dp4a up to 8 rows;
// above, the tensor cores 16 rows a launch, or dp4a 8 where K / 32 is odd; a wide round's parts as
// gemm_blocks_staged's, round_parts, a part of more than 16 rows one launch that reads the head once where the split
// kernel's would run), or k_gemm_blocks_q8's at the shape's runs of K.
void head_planes_gemm(const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L);
void head_planes_embed(const int* tokens, const BlockMat& W, int H, float* x, int rows, cudaStream_t st);
void head_planes_dots(const BlockMat& W, int K, const int* idx, const int* count, float* out, size_t ld, int cap,
                      const float* x, int ldx, int rows, cudaStream_t st, const Launch* L);

// What a screen takes beyond the GEMM's: bounds, scratch of 2 head_screen_parts(V) floats a row; G, a captured round's
// request (null: every row chooses greedily).
int head_screen_parts(int V);
struct HeadScreen {
  float* bounds = nullptr;
  const DevGen* G = nullptr;
};
// The logits choose_rows needs of a round's rows (1..kHeadScreenRows, staged in 8 bits as a round's) on a head W held
// as planes: y [rows][ld] = what gemm_blocks_staged gives (of W's first V tokens) for every token the request can
// choose, -inf for the others, where it chooses greedily or among a top_k of up to 64 with no mask; every logit for
// any other request (each kernel reads G and returns at once where the request does not take it, so one graph serves
// them all).  A round of more rows takes the GEMM on the tensor cores: the screen's products of every row on the dp4a
// units cost more there than the low plane's bytes it saves.
constexpr int kHeadScreenRows = 8;
void head_screen_logits(const BlockMat& W, int K, int V, int rows, float* y, int ld, const HeadScreen& s,
                        const Launch& L);

}  // namespace flyx::cuda
