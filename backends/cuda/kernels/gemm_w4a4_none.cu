// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Builds without sm_120: no W4A4 prefill GEMM nor its fused norm, no FP4-input expert GEMM, no TMA Q8_0 GEMM, no
// per-row INT8 GEMM and no wide-tile NVFP4 decode GEMM (gemm_w4a4.cu, norm_nvfp4.cu, moe_w4a4.cu, gemm_q8_tma.cu,
// gemm_i8_row_tma.cu, gemm_decode_nvfp4_tma.cu need sm_120a; the NVFP4 configurations run k_gemm_skinny_fp4 instead,
// the same bits).
#include <cstdlib>

#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/kernels/gdn_prefill_fast.cuh"
#include "backends/cuda/kernels/gemm_i8_block_tma.cuh"
#include "backends/cuda/kernels/gemm_i8_row_tma.cuh"
#include "backends/cuda/kernels/hc_prefill_fast.cuh"
#include "backends/cuda/kernels/launchers/gemm.cuh"
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/moe_prefill_fast.cuh"

namespace flyx::cuda {

bool gemm_w4a4_supported() { return false; }
void quantize_rows_nvfp4(const float*, int, int, int, uint8_t*, uint8_t*, float*, cudaStream_t) { std::abort(); }
void quantize_rows_nvfp4_bf16(const bf16*, int, int, int, const float*, uint8_t*, uint8_t*, float*, cudaStream_t) {
  std::abort();
}
bool rmsnorm_nvfp4_takes(int) { return false; }
void rmsnorm_nvfp4(const float*, int, const float*, float, float, int, int, uint8_t*, uint8_t*, float*, float*,
                   cudaStream_t) {
  std::abort();
}
void rmsnorm_nvfp4(const bf16*, int, const float*, float, float, int, int, uint8_t*, uint8_t*, float*, float*,
                   cudaStream_t) {
  std::abort();
}
void gemm_w4a4(const uint8_t*, const uint8_t*, const float*, const uint8_t*, const uint8_t*, const float*, int, int,
               float*, int, int, bool, cudaStream_t, int, bf16*, float*, bf16*, int) {
  std::abort();
}
bool moe_w4a4_supported() { return false; }
bool gemm_q8_0_tma_supported() { return false; }
bool gemm_q8_0_tma(const int8_t*, const float*, const uint8_t*, const uint16_t*, int, int, float*, int, int, bool, int,
                   cudaStream_t, int) {
  return false;
}
bool gemm_q8_0_tma_bf16(const int8_t*, const float*, const uint8_t*, const uint16_t*, bf16*, int, int, int, int, int,
                        cudaStream_t, int) {
  return false;
}
bool gemm_q8_0_tma_hc_mix(const int8_t*, const float*, const uint8_t*, const uint16_t*, const float*, const float*,
                          float, const float*, const float*, float*, int, int, int, int, int, cudaStream_t) {
  return false;
}
bool gemm_q8_0_tma_hc_mix_wide16(const int8_t*, const float*, const uint8_t*, const uint16_t*, const bf16*,
                                 const float*, float, const float*, float*, int, int, int, int, int, cudaStream_t,
                                 int8_t*, float*) {
  return false;
}
bool gemm_i8_row_tma_hc_mix_wide16(const int8_t*, const float*, const uint8_t*, const uint16_t*, const bf16*,
                                   const float*, float, const float*, float*, int, int, int, int, int8_t*, float*,
                                   cudaStream_t, int8_t*, float*, int) {
  return false;
}
bool gemm_i8_row_tma_supported() { return false; }
bool gemm_fp4_tma_supported() { return false; }
bool gemm_fp4_tma(const bf16*, const uint8_t*, const uint8_t*, const float*, int, int, float*, int, int, bool,
                  const Fp4Config&, const Launch&) {
  return false;
}
bool gemm_fp4_tma_glu(const bf16*, const uint8_t*, const uint8_t*, const float*, int, int, bf16*, int, int, bool,
                      const Fp4Config&, const Launch&) {
  return false;
}
bool i8_row_repack_w_q8_0(const uint8_t*, const uint16_t*, int, int, int8_t*, float*, cudaStream_t) { return false; }
bool i8_row_repack_a_q8_0(const int8_t*, const float*, int, int, int8_t*, float*, cudaStream_t) { return false; }
bool i8_row_quant_f32(const float*, int, int, int8_t*, float*, cudaStream_t) { return false; }
bool rmsnorm_i8(const float*, int, const float*, float, float, int, int, const I8Rows&, const Launch&) { return false; }
bool swiglu_i8(const float*, int, int, int, int, const I8Rows&, const Launch&) { return false; }
void i8_quant(const float*, int, int, int, const I8Rows&, const Launch&) { std::abort(); }
bool gemm_i8_block_takes(int, int) { return false; }
void gemm_i8_block_tma(const int8_t*, const float*, const BlockMat&, int, float*, int, int, bool, const Launch&, int) {
  std::abort();
}
bool gemm_i8_row_tma(const int8_t*, const float*, const int8_t*, const float*, int, int, float*, int, int, bool,
                     cudaStream_t, int) {
  return false;
}
bool gemm_i8_row_tma_bf16(const int8_t*, const float*, const int8_t*, const float*, bf16*, int, int, int, int,
                          cudaStream_t, int) {
  return false;
}
bool gemm_i8_row_tma_q8w(const int8_t*, const float*, const uint8_t*, const uint16_t*, int, int, float*, bf16*, int,
                         int, bool, const I8RowSplit&, cudaStream_t, int, int) {
  return false;
}
bool gemm_i8_row_tma_hc_down(const int8_t*, const float*, const uint8_t*, const uint16_t*, int, int, int, int8_t*,
                             float*, float*, const I8RowSplit&, float*, int8_t*, float*, float*, int, cudaStream_t,
                             int) {
  return false;
}
void moe_quant_a4(const float*, int, int, int, uint8_t*, const Launch&) { std::abort(); }
void moe_quant_a4_bf16(const bf16*, int, int, int, uint8_t*, const Launch&) { std::abort(); }
void moe_quant_a4_4over6(const float*, int, int, int, uint8_t*, const Launch&) { std::abort(); }
void moe_quant_a4_4over6(const bf16*, int, int, int, uint8_t*, const Launch&) { std::abort(); }
void moe_quant_a4_4over6_i8(const float*, int, int, int, uint8_t*, int8_t*, float*, const Launch&) { std::abort(); }
void moe_w4a4(bool, bool, const uint8_t*, int, const ExpertMat&, int, int, int, const MoeAct&, bool, float*, int,
              const MoeScratch*, int, const Launch&, bool, int) {
  std::abort();
}
void moe_w4a4_fast_grouped(bool, bool, const uint8_t*, int, const ExpertMat&, const ExpertGroupTable&, int, int, int,
                           const MoeAct&, bool, float*, int, const MoeScratch*, int, const Launch&, int, bool, bool,
                           int, const ExpertGroupTable*) {
  std::abort();
}

}  // namespace flyx::cuda
