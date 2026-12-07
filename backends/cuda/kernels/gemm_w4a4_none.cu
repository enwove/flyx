// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Builds without sm_120: no W4A4 prefill GEMM, no FP4-input expert GEMM and no TMA Q8_0 GEMM (gemm_w4a4.cu,
// moe_w4a4.cu, gemm_q8_tma.cu need sm_120a).
#include <cstdlib>

#include "backends/cuda/kernels/kernels.cuh"

namespace flyx::cuda {

bool gemm_w4a4_supported() { return false; }
void quantize_rows_nvfp4(const float*, int, int, int, uint8_t*, uint8_t*, float*, cudaStream_t) { std::abort(); }
void quantize_rows_nvfp4_bf16(const bf16*, int, int, int, const float*, uint8_t*, uint8_t*, float*, cudaStream_t) {
  std::abort();
}
void gemm_w4a4(const uint8_t*, const uint8_t*, const float*, const uint8_t*, const uint8_t*, const float*, int, int,
               float*, int, int, bool, cudaStream_t, int, bf16*, float*, bf16*) {
  std::abort();
}
bool moe_w4a4_supported() { return false; }
bool gemm_q8_0_tma_supported() { return false; }
bool gemm_q8_0_tma(const int8_t*, const float*, const uint8_t*, const uint16_t*, int, int, float*, int, int, bool, int,
                   cudaStream_t) {
  return false;
}
bool gemm_q8f_large_supported() { return false; }
bool gemm_q8f_large(const int8_t*, const float*, const int8_t*, const float*, int, int, float*, int, int, bool,
                    cudaStream_t) {
  return false;
}
bool gemm_q8f_large_glu_q8(const int8_t*, const float*, const int8_t*, const float*, int, int, int8_t*, float*, int,
                           cudaStream_t) {
  return false;
}
size_t moe_a4_bytes(int, int) { return 0; }
void moe_quant_a4(const float*, int, int, int, uint8_t*, const Launch&) { std::abort(); }
void moe_w4a4(bool, bool, const uint8_t*, int, const ExpertMat&, int, int, int, const MoeAct&, bool, float*, int,
              const MoeScratch*, int, const Launch&, bool) {
  std::abort();
}

}  // namespace flyx::cuda
