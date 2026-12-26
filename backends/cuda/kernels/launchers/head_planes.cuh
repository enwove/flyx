// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A Q8_0 head held as two planes of its codes (BlockMat::planes, head_planes.cu): the top six bits of every code in
// one, the low two bits in the other, the same bytes as the codes.  A greedy round's choice reads the high plane of
// every row of the head and both planes of the few rows that can still be the argmax (head_screen_pick); everything
// else that reads the head reads both planes, with the bits it has on the codes as blocks_pack lays them out.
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
// place; and back.
void head_planes_pack(uint8_t* payload, size_t rows, int units);
void head_planes_unpack(uint8_t* payload, size_t rows, int units);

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

// The scratch of a pick of V tokens: bounds, head_screen_parts(V) floats a row; part_v / part_i, a value and an
// index a row per kHeadPickChunk tokens.  The screen carves a compact per-row candidate list (up to
// min(kHeadCandCap, ld / 2) pairs of token id and upper bound) inside hi [rows][ld], with 3 * rows zero-between-
// launches counters in Scratch::round_count (candidate count, monotonic ordered lower bound, overflow flag).
constexpr int kHeadPickChunk = 4096;
constexpr int kHeadCandCap = 16384;
int head_screen_parts(int V);
struct HeadPick {
  float* bounds = nullptr;
  float* part_v = nullptr;
  int* part_i = nullptr;
  int* choice = nullptr;  // [rows]: the greedy token of each row
  // A captured round's request (null: every row chooses greedily): the screen where its rows choose the largest logit
  // with no mask (screens(G)), else the logits, for choose_rows told the round was screened to choose from.  Each
  // kernel reads G and returns at once where the request does not take it, so one graph serves every request.
  const DevGen* G = nullptr;
};
// The greedy choice of each of a round's rows (1..kHeadScreenRows, staged in 8 bits as a round's, gemm_blocks_staged's
// inputs) on a head W held as planes: the token of the largest logit gemm_blocks_staged would give, the lowest of
// equal ones, 0 where none is a number (argmax_rows' rule).  1..8 rows run on dp4a (k_head_screen); 9..16 rows run on
// the integer tensor cores (k_head_screen_mma when K / 32 is even, or two dp4a slices when odd).  hi [rows][ld]
// (ld >= V) is reused as per-row compact candidate scratch (not the logits); on candidate overflow, an out-of-range
// input scale, or cap == 0, k_head_pick falls back seamlessly to an exact full-V scan.  With p.G, where the request
// does not screen: choice untouched and hi the logits gemm_blocks_staged gives (of W's first V tokens).  The rows
// come from L's scratch, as do 3 * rows zero-between-launches words in Scratch::round_count, which k_head_pick resets
// back to zero.
constexpr int kHeadScreenRows = 16;
void head_screen_pick(const BlockMat& W, int K, int V, int rows, float* hi, int ld, const HeadPick& p, const Launch& L);

}  // namespace flyx::cuda
