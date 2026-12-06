// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <functional>
#include <vector>

#include "backends/cuda/runtime/offload/expert_archive.h"

struct flyx_bmodel;
namespace flyx::cuda {
class RowPool;
struct Pass;
struct MoeBlock;
struct MoeScratch;
struct ExpertMat;

struct ColdQ8 {
  int8_t q[32];
  float d;
};

// Bound the pinned buffers and scratch by chunk size, independently of prompt length.
struct ColdShape {
  static constexpr int chunk = FLYX_MAX_ROWS;
  size_t bank_bytes = 0, archive_bytes = 0;
  // Option prefill_layer_major: the largest cold bank for gate or stacked gate|up (0), down (1), and separate up
  // (2), each staged whole for all of the pass's sub-passes (hybrid_hold_prefill).
  size_t layer_bytes[3] = {};
  size_t slot_bytes(int i) const {
    if (i == 2) return bounce ? 0 : layer_bytes[i];
    return bounce ? bank_bytes : std::max(bank_bytes, layer_bytes[i]);
  }
  size_t staging_bytes() const { return size_add(size_add(slot_bytes(0), slot_bytes(1)), slot_bytes(2)); }
  bool bounce = false;
  size_t inputs = 0, pairs = 0, outputs = 0, activations = 0;
  void include(int hidden, int inter, int top_k) {
    size_t count = size_mul(chunk, size_t(top_k));
    pairs = std::max(pairs, count);
    inputs = std::max(inputs, size_mul(chunk, size_t(hidden)));
    outputs = std::max(outputs, size_mul(count, size_t(hidden)));
    activations = std::max(activations, size_mul(count, size_t(inter)));
  }
  size_t device_bytes() const {
    return size_add(size_mul(size_add(outputs, size_mul(2, pairs)), sizeof(float)), staging_bytes());
  }
  size_t quant_bytes() const { return size_mul((inputs + 31) / 32 + (activations + 31) / 32, sizeof(ColdQ8)); }
  size_t pinned_bytes() const {
    const size_t staging_host = bounce ? staging_bytes() : archive_bytes;
    return size_add(pairs ? sizeof(uint32_t) : 0,
                    size_add(size_mul(size_add(inputs, outputs), sizeof(float)),
                             size_add(size_mul(pairs, sizeof(int)), staging_host)));
  }
  size_t pageable_bytes() const {
    return size_add(bounce ? archive_bytes : 0,
                    size_add(quant_bytes(), size_add(size_mul(activations, sizeof(float)), size_mul(pairs, sizeof(int)))));
  }
};

enum class CpuIsa { scalar, avx2, avx512 };
inline CpuIsa cpu_isa_limit(int bits) {
  return bits >= 512 ? CpuIsa::avx512 : bits >= 256 ? CpuIsa::avx2 : CpuIsa::scalar;
}

// The hybrid workers' fast whole-expert CPU dots (cold_q8.cpp / cold_dot.cpp, Gate 4): block types read from the
// mapped pages' split planes (payload codes, then their scales) in a fixed ascending K order (Gate 4: KL stays close
// across placements and paths; no GPU-bits claim). Every other block type stays on the GPU (refusal path). The byte
// counts below are layout facts used for mailbox buffer sizing and bounds checks.
constexpr int kColdFastMaxK = 32768;  // a wider visit exceeds the in-graph mailbox the pool was sized for
inline bool cold_fast_dot_type(int dtype) {
  switch (dtype) {
    case FLYX_DT_GGML_IQ1_S:
    case FLYX_DT_GGML_IQ2_XXS:
    case FLYX_DT_GGML_IQ2_XS:
    case FLYX_DT_GGML_IQ2_S:
    case FLYX_DT_GGML_IQ3_XXS:
    case FLYX_DT_GGML_Q4_K:
    case FLYX_DT_GGML_Q8_0:
    case FLYX_DT_NVFP4:
    case FLYX_DT_GGML_NVFP4: return true;
    default: return false;
  }
}
inline int cold_fast_block_align(int dtype) {
  switch (dtype) {
    case FLYX_DT_GGML_Q8_0: return 32;
    case FLYX_DT_NVFP4:
    case FLYX_DT_GGML_NVFP4: return 64;
    case FLYX_DT_GGML_Q4_K:
    case FLYX_DT_GGML_IQ1_S:
    case FLYX_DT_GGML_IQ2_XXS:
    case FLYX_DT_GGML_IQ2_XS:
    case FLYX_DT_GGML_IQ2_S:
    case FLYX_DT_GGML_IQ3_XXS: return 256;
    default: return 0;
  }
}
inline bool cold_hybrid_down_type(int dtype) {
  return dtype == FLYX_DT_GGML_NVFP4 || dtype == FLYX_DT_GGML_Q8_0 || dtype == FLYX_DT_GGML_Q4_K ||
         dtype == FLYX_DT_GGML_IQ3_XXS;
}
// Whether the type's mailbox rows are float32 (3D NVFP4 vector rounds) rather than staged 8-bit rows.
inline bool cold_fast_f32_input(int dtype) { return dtype == FLYX_DT_NVFP4; }
inline size_t cold_row_payload_bytes(int dtype, int K) {
  switch (dtype) {
    case FLYX_DT_GGML_IQ1_S: return size_t(K / 256) * 48;
    case FLYX_DT_GGML_IQ2_XXS: return size_t(K / 256) * 64;
    case FLYX_DT_GGML_IQ2_XS: return size_t(K / 256) * 72;
    case FLYX_DT_GGML_IQ2_S: return size_t(K / 256) * 80;
    case FLYX_DT_GGML_IQ3_XXS: return size_t(K / 256) * 96;
    case FLYX_DT_GGML_Q4_K: return size_t(K / 256) * 144;
    case FLYX_DT_GGML_Q8_0: return size_t(K);
    case FLYX_DT_NVFP4:
    case FLYX_DT_GGML_NVFP4: return size_t(K) / 2;
    default: return 0;
  }
}
inline size_t cold_row_scale_bytes(int dtype, int K) {
  switch (dtype) {
    case FLYX_DT_GGML_IQ1_S:
    case FLYX_DT_GGML_IQ2_XXS:
    case FLYX_DT_GGML_IQ2_XS:
    case FLYX_DT_GGML_IQ2_S:
    case FLYX_DT_GGML_IQ3_XXS: return size_t(K / 256) * 2;
    case FLYX_DT_GGML_Q4_K: return size_t(K / 256) * 4;
    case FLYX_DT_GGML_Q8_0: return size_t(K / 32) * 2;
    case FLYX_DT_NVFP4:
    case FLYX_DT_GGML_NVFP4: return size_t(K) / 16;
    default: return 0;
  }
}

using QuantDot = float (*)(const uint8_t*, const ColdQ8*, int);
void prepare_cold_q8(const float* input, ColdQ8* out, int cols, CpuIsa limit = CpuIsa::avx512);
void round_cold_q8(float* input, int cols, CpuIsa limit);

using FloatDot = float (*)(const uint8_t*, const float*, int);

// The cold dots' CPU: AVX2 with FMA; VEX AVX-VNNI; AVX-512 F, BW and DQ; AVX-512 VNNI; each with the operating
// system's vector state.
struct ColdCpu {
  bool avx2 = false, avx_vnni = false, avx512 = false, vnni = false;
};
const ColdCpu& cold_cpu();
const float* cold_half_values();  // every binary16 bit pattern's value as float32

// The widest SIMD the fast dots use here (cold_dot.cpp picks the kernels; scalar where the CPU has none).
inline CpuIsa cold_fast_isa() {
  const ColdCpu& cpu = cold_cpu();
  if (cpu.avx512 || cpu.vnni) return CpuIsa::avx512;
  if (cpu.avx2) return CpuIsa::avx2;
  return CpuIsa::scalar;
}

struct ActRows {
  const int* slots;
  int n_rows, divisor, cols, dtype;
  const float* values;
  const ColdQ8* quant;
  float gain;
  FloatDot float_dot;
  QuantDot quant_dot;
};
using ExpertKernel = void (*)(const uint8_t* weights, size_t stride, int begin, int end, const ActRows& x, float* out,
                              size_t ld_out);

QuantDot cold_q8_kernel(int dtype, CpuIsa max_isa = CpuIsa::avx512, ExpertKernel* shared = nullptr);
FloatDot cold_float_kernel(int dtype, int cols, CpuIsa limit, ExpertKernel* shared = nullptr);

// expert_cpu_kernels=1 (cold_q8.cpp): GGUF NVFP4 and Q8_0 in llama.cpp's CPU arithmetic.  The inputs are ggml's Q8_0
// blocks (quantize_ggml_q8_0: per 32 values d = binary16(m / 127), q = the nearest integer, ties to even, of
// value * (127 / m)); the dots are ggml's NVFP4 x Q8_0 (AVX-512 order) and Q8_0 x Q8_0 sums.  The scalar function
// defines the bits, which every instruction set and every tile of up to eight input rows give.  Null for another type,
// or a row that is not whole blocks.  vnni = false keeps AVX-512 CPUs with VNNI on the BW kernels (tests).
void quantize_ggml_q8_0(const float* input, ColdQ8* out, int cols, CpuIsa limit = CpuIsa::avx512);
QuantDot cold_ggml_kernel(int dtype, int cols, CpuIsa limit, ExpertKernel* shared = nullptr, bool vnni = true);
float cold_ggml_dot_scalar(int dtype, const uint8_t* row, const ColdQ8* x, int cols);
// One hybrid worker's dot (cold_dot.cpp): the row's split planes (payload codes, then their scales) interleaved into
// file blocks in `scratch` (at least cold_fast_scratch_bytes(cols)), then dotted against float `input` in float32, in
// a fixed ascending K order. Only cold_fast_dot_type dtypes (whole 32/64-value blocks); 0.f otherwise (the pool
// refuses such visits, so the GPU computes them). `limit` caps the SIMD used (the pool's expert_simd).
// The hybrid workers' fast integer split-plane kernels (cold_q8.cpp): read Q8_0 and mapped GGML_NVFP4 split planes
// directly with zero per-column copy or float32 dequantize, tiled across up to 8 ColdQ8 input rows at a time.
bool cold_split_q8_project(int dtype, const uint8_t* payload, size_t payload_stride, const uint8_t* scales,
                           size_t scale_stride, int c0, int c1, int cols, const ColdQ8* const* in, const int* out_rows,
                           int n_rows, float gain, float* out, size_t ld_out, CpuIsa limit = CpuIsa::avx512);
float cold_split_q8_dot(int dtype, const uint8_t* codes, const uint8_t* scales, const ColdQ8* x, int cols,
                        CpuIsa limit = CpuIsa::avx512);
// The hybrid workers' fast split-plane kernels for the remaining hybrid dtypes (cold_dot.cpp): Q4_K (zero-copy),
// IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS (ColdQ8 SIMD or scalar), and FLYX_DT_NVFP4 (float32 vector SIMD).
bool cold_split_fast_project(int dtype, const uint8_t* payload, size_t payload_stride, const uint8_t* scales,
                             size_t scale_stride, int c0, int c1, int cols, const ColdQ8* const* q8_in,
                             const float* const* f32_in, const int* out_rows, int n_rows, float gain, float* out,
                             size_t ld_out, uint8_t* scratch, CpuIsa limit = CpuIsa::avx512);
// One hybrid worker's float-input split-plane dot (cold_dot.cpp): supports all 9 cold_fast_dot_type dtypes over mapped
// split planes (payload codes, then scales) in ascending K order; returns 0.f on unsupported dtype or unaligned cols.
float cold_fast_dot(int dtype, const uint8_t* codes, const uint8_t* scales, const float* input, int cols,
                    uint8_t* scratch, CpuIsa limit = CpuIsa::avx512);
inline size_t cold_fast_scratch_bytes(int cols) { return size_t((cols + 31) / 32) * 34 + 32; }
// The CPU path's gate|up activation of n columns as situ_exact.h computes it (moe_situ=exact: within 8 ulp of float64);
// built where nothing fuses its roundings (cold_q8.cpp).
void cold_situ_exact(const float* gate, const float* up, int n, float beta, float linear_beta, float* out);

// Pageable, model-owned copy of the cold experts' file blocks and per-expert scales. The ABI caller may
// unmap the source immediately after open.
struct ColdMatrix {
  int first, cold_count, rows, cols, dtype;
  size_t stride;
  bool q8, a16h, nvfp4;
  CpuIsa max_isa = CpuIsa::avx512;
  QuantDot quant_dot = nullptr;
  FloatDot float_dot = nullptr;
  ExpertKernel kernel = nullptr, shared_kernel = nullptr;
  // ggml: GGUF NVFP4, and Q8_0 on 8-bit inputs, in llama.cpp's CPU arithmetic (cold_ggml_kernel), the default with
  // expert_cpu_kernels; the inputs then go through quantize_ggml_q8_0 rather than prepare.
  bool ggml = false;
  // exact_situ: the gate|up activation as situ_exact.h computes it (moe_situ=exact, within 8 ulp of float64).
  bool exact_situ = false;
  bool uses_quant() const { return quant_dot != nullptr; }
  // fast: expert_cpu_kernels; exact: moe_situ=exact. (expert_cpu_order=gpu and expert_cpu_planes were removed with
  // the GPU-bits reproduction kernels in Gate 4: the options still parse as deprecated no-ops, the CPU path always
  // uses its own arithmetic now.)
  void resolve(int simd, bool integer, bool fast = false, bool exact = false);
  std::vector<uint8_t> data;
  std::vector<float> scales;
  ExpertBankLayout bank{};
  std::vector<uint8_t> archive;
  uint8_t* archive_pinned = nullptr;
  size_t archive_size_ = 0;
  uint8_t* archive_data() { return archive_pinned ? archive_pinned : archive.data(); }
  const uint8_t* archive_data() const { return archive_pinned ? archive_pinned : archive.data(); }
  size_t archive_bytes() const { return archive_size_; }
  struct DevicePlanes {
    void* payload = nullptr;
    void* scale = nullptr;
    float* gains = nullptr;
  } resident;
  void exchange(int hot_slot, int cold_slot, int total, uint8_t* bounce);
  void pack_banks(const flyx_weight& w, const ExpertLayout& layout, size_t all, uint8_t* pinned = nullptr,
                  size_t most = 0);
  ColdMatrix(const flyx_weight& w, int hot, const ExpertLayout& layout, bool keep_data = true);
  size_t bytes() const { return data.size() + scales.size() * sizeof(float) + archive.size(); }
  void prepare(float* input, bool vector_nvfp4) const;
  // The 8-bit inputs of quant_dot: ggml's Q8_0 blocks (ggml) or the GPU's q8 groups (prepare_cold_q8).
  void quantize(const float* input, ColdQ8* out) const;
  struct Groups {
    const int* ids;      // physical expert for each routed slot
    const int* slots;    // cold slots grouped by expert
    const int* offsets;  // group count plus one entries
    int count, top_k;
  };
  void project_tile(int expert, int r0, int r1, const int* slots, int count, int divisor, const float* values,
                    const ColdQ8* quant, float* out, size_t ld_out) const;
  void project(RowPool& pool, const Groups& groups, bool gate_up, float beta, float linear_beta, const float* values,
               const ColdQ8* quant, float* output, const ColdMatrix* up = nullptr, const float* up_values = nullptr,
               const ColdQ8* up_quant = nullptr) const;
  // Output columns [j0, j1) of one group's expert (SiTU columns for gate|up), for every row of the group.
  void project_columns(const Groups& groups, int group, int j0, int j1, bool gate_up, float beta, float linear_beta,
                       const float* values, const ColdQ8* quant, float* output, const ColdMatrix* up = nullptr,
                       const float* up_values = nullptr, const ColdQ8* up_quant = nullptr) const;
};

// One layer visit's cold experts on ColdPool (expert_cpu_pool): every expert's gate|up columns, then its down rows,
// in small tasks of one batch; an expert's down tasks start once its gate|up tasks are done and the last of them has
// prepared the down inputs (prepare_down(slot) for each of its slots), so the visit has no barrier between the two
// projections.  Each output is the one ColdMatrix::project computes.
struct ColdVisit {
  const ColdMatrix* gate_up;
  const ColdMatrix* down;
  ColdMatrix::Groups groups;
  float beta, linear_beta;
  const float* values;
  const ColdQ8* quant;
  float* act;  // gate|up's output, down's input
  const ColdQ8* down_quant;
  float* output;
  std::function<void(int slot)> prepare_down;
  const ColdMatrix* up = nullptr;
  const float* up_values = nullptr;
  const ColdQ8* up_quant = nullptr;
};
class ColdPool;
void cold_visit(ColdPool& pool, const ColdVisit& visit);

float cold_dot_limited(int dtype, const uint8_t* row, const float* input, int cols, CpuIsa max_isa);
float cold_dot(int dtype, const uint8_t* row, const float* input, int cols);
float cold_dot_scalar(int dtype, const uint8_t* row, const float* input, int cols);
// A decode round's visit whose sum waits on the GPU for the host's word leaves its host side to the driver
// (cold_driver.h) and returns.
void hybrid_experts(const Pass& ps, const MoeBlock& f, const MoeScratch* sc, float* out, bool accumulate, bool fused);
// A layer-major pass's MoE node on the CPU path (plan.cpp, LayerMajor): the layer's cold gate|up experts and its down
// experts each staged as one bank (every bank's payloads, then scales, then gains, from the archive), once for all
// its sub-passes, whose hybrid_experts calls launch each projection once over them (the bits of a launch a bank: a
// pair's sums do not depend on the experts beside it); false where the staging's slots do not hold them or stage
// through a bounce buffer (then each sub-pass stages its banks).  release: after the node, the slots the last sub-pass
// did not release.
bool hybrid_hold_prefill(const Pass& ps, const MoeBlock& f);
void hybrid_release_prefill(const Pass& ps, const MoeBlock& f);

}  // namespace flyx::cuda
