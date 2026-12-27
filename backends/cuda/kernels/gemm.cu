// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// GEMM dispatch (path by rows and shape, configuration from the tuning tables), NVFP4 quantization.
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/launchers/gemm.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/rows.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "flyx/gemm_tables.inc"
#include "backends/cuda/kernels/gemm_internal.h"

namespace flyx::cuda {
namespace {

// ---- NVFP4 copy of a bf16 matrix ---------------------------------------------------------
__device__ __forceinline__ float e4m3_value(uint8_t b) {
  const int e = (b >> 3) & 0xF, m = b & 7;
  const float v = e == 0 ? m * 0.125f * 0.015625f : (1.f + m * 0.125f) * exp2f(float(e - 7));
  return (b & 0x80) ? -v : v;
}

// grid N; block 256.  Row n: RS[n] = max|W[n]| / (6 * 448) keeps the block
// scales in e4m3 range; each block of 16 gets scale e4m3(max / 6 / RS[n]) and
// codes e2m1(w / (scale * RS[n])), both rounded to nearest.
__global__ void k_quantize_nvfp4(const bf16* __restrict__ W, int K, uint8_t* __restrict__ Q, uint8_t* __restrict__ S,
                                 float* __restrict__ RS) {
  pdl_trigger();
  const int n = blockIdx.x;
  const bf16* w = W + size_t(n) * K;
  float amax = 0.f;
  for (int k = threadIdx.x; k < K; k += blockDim.x) amax = fmaxf(amax, fabsf(__bfloat162float(w[k])));
  amax = block_max(amax);
  const float rs = amax > 0.f ? amax / (6.f * 448.f) : 1.f;
  if (threadIdx.x == 0) RS[n] = rs;
  for (int b = threadIdx.x; b < K / 16; b += blockDim.x) {
    float v[16], bmax = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) {
      v[e] = __bfloat162float(w[b * 16 + e]);
      bmax = fmaxf(bmax, fabsf(v[e]));
    }
    const uint8_t sc = __nv_cvt_float_to_fp8(bmax / 6.f / rs, __NV_SATFINITE, __NV_E4M3);
    const float scale = e4m3_value(sc) * rs, inv = scale > 0.f ? 1.f / scale : 0.f;
    S[size_t(n) * (K / 16) + b] = sc;
#pragma unroll
    for (int e = 0; e < 16; e += 2)
      Q[size_t(n) * (K / 2) + b * 8 + e / 2] = uint8_t(e2m1_nearest(v[e] * inv) | (e2m1_nearest(v[e + 1] * inv) << 4));
  }
}

// ---- Q8_0 copy of a bf16 matrix -----------------------------------------------------------
// A thread a block of 32 weights: d = binary16(max |w| / 127), q = round(w / d) (|q| <= 127), the codes as the
// kernels hold a Q8_0 block's payload (32 bytes) and d in the scales' plane; weight = d q.
__global__ void k_quantize_q8_0(const bf16* __restrict__ W, size_t blocks, uint8_t* __restrict__ payload,
                                uint16_t* __restrict__ scales) {
  const size_t b = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= blocks) return;
  const bf16* w = W + b * 32;
  float v[32], amax = 0.f;
#pragma unroll
  for (int e = 0; e < 32; ++e) {
    v[e] = __bfloat162float(w[e]);
    amax = fmaxf(amax, fabsf(v[e]));
  }
  const __half dh = __float2half_rn(amax / 127.f);
  const float d = __half2float(dh), inv = d > 0.f ? 1.f / d : 0.f;
  scales[b] = __half_as_ushort(dh);
  uint32_t words[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint32_t word = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int q = max(-127, min(127, __float2int_rn(v[4 * i + j] * inv)));
      word |= uint32_t(uint8_t(int8_t(q))) << (8 * j);
    }
    words[i] = word;
  }
  uint4* out = reinterpret_cast<uint4*>(payload + b * 32);
  out[0] = make_uint4(words[0], words[1], words[2], words[3]);
  out[1] = make_uint4(words[4], words[5], words[6], words[7]);
}

}  // namespace

void quantize_q8_0(const bf16* W, int N, int K, uint8_t* payload, uint16_t* scales, cudaStream_t st) {
  const size_t blocks = size_t(N) * (K / 32);
  k_quantize_q8_0<<<unsigned((blocks + 255) / 256), 256, 0, st>>>(W, blocks, payload, scales);
}

namespace {

// k_gemm_skinny_mt's format (17..64 rows, a bf16_mt configuration): a round's in three parts.
constexpr int kFmtBf16Rows = 3;

// The rule of this GPU's table (or one it inherits) for the shape and row count, or null.
const tables::Rule* shape_rule(int sku, int fmt, int N, int K, int rows) {
  for (int s = sku; s >= 0; s = tables::kSkus[s].parent)
    for (int i = 0; i < tables::kRuleCount; ++i) {
      const auto& r = tables::kRules[i];
      if (r.sku == s && r.fmt == fmt && r.n == N && r.k == K && rows >= r.lo && rows <= r.hi) return &r;
    }
  return nullptr;
}

// The rule for a bf16 shape no table lists: the first of the family's that takes its rows and its shape, or
// null outside 1..16 rows.
const tables::Bf16Rule* unlisted_bf16_rule(int sku, int N, int K, int rows) {
  const int s = tables::rules_sku(sku, tables::kFamilyBf16);
  for (const auto& r : tables::kBf16Rows)
    if (r.sku == s && rows >= r.lo && rows <= r.hi && N > r.n_min && N <= r.n_max && K > r.k_min && K <= r.k_max)
      return &r;
  return nullptr;
}

// A 1..16-row bf16 GEMM as table `sku` launches it: its rule's configuration, and its carveout, the least that keeps
// its occupancy (l1) or the driver's, as the rule says (Rule::l1), else as the table's default does.
struct SkinnyPick {
  int cfg;
  bool l1;
};
SkinnyPick pick_skinny(int sku, int N, int K, int rows, bool listed = true) {
  int cfg = 0, l1 = -1;
  if (const auto* r = listed ? shape_rule(sku, 0, N, K, rows) : nullptr) cfg = r->cfg, l1 = r->l1;
  else if (const auto* f = unlisted_bf16_rule(sku, N, K, rows)) cfg = f->cfg, l1 = f->l1;
  return {cfg, l1 >= 0 ? l1 == 1 : gemm_tuning_skinny_l1(sku)};
}

// The configuration for one GEMM: the table of this GPU (or the one it
// inherits) for the shape, else the rules for shapes no table lists (this
// GPU's, else the defaults).  Never depends on anything but the table, the
// format, the shape and the row count.  listed = false: as a shape no table lists.
int pick_config(int sku, int fmt, int N, int K, int rows, bool listed = true) {
  if (fmt == 0) return pick_skinny(sku, N, K, rows, listed).cfg;
  if (const auto* r = listed ? shape_rule(sku, fmt, N, K, rows) : nullptr) return r->cfg;
  if (fmt == 1) {
    const int s = tables::rules_sku(sku, tables::kFamilyNvfp4);
    for (const auto& r : tables::kNvfp4Rules)
      if (r.sku == s) return K % 128 == 0 ? r.k128 : r.k64;
  }
  if (fmt == kFmtBf16Rows) {
    const int s = tables::rules_sku(sku, tables::kFamilyBf16Rows);
    for (const auto& r : tables::kBf16RowsRules)
      if (r.sku == s && rows >= r.lo && rows <= r.hi) return r.cfg;
    std::abort();  // the generator checks that the rules cover 17..64 rows
  }
  const auto* r = unlisted_bf16_rule(sku, N, K, rows);
  return r ? r->cfg : 0;
}

}  // namespace

bool device_supported() { return compiled_arch() > 0; }

void quantize_nvfp4(const bf16* W, int N, int K, uint8_t* Q, uint8_t* S, float* RS, cudaStream_t st) {
  k_quantize_nvfp4<<<N, 256, 0, st>>>(W, K, Q, S, RS);
}

namespace {
// The pipelined kernel needs K % 32, an even row stride and room in the bf16 scratch.
bool tc_fits(const float* x, int ldx, int K) {
  return K % 32 == 0 && ldx % 2 == 0 && (reinterpret_cast<uintptr_t>(x) % 8) == 0;
}
}  // namespace

int gemm_tuning_for(const char* device_name, int cc, bool* by_arch) {
  int sku = -1;
  for (int s = 0; s < tables::kSkuCount; ++s)
    for (int d = 0; d < tables::kSkus[s].n_devices; ++d)
      if (std::strcmp(tables::kSkus[s].devices[d], device_name) == 0) sku = s;
  if (by_arch) *by_arch = false;
  for (int i = 0; sku < 0 && i < tables::kArchTableCount; ++i)
    if (tables::kArchTables[i].cc == cc) {
      sku = tables::kArchTables[i].sku;
      if (by_arch) *by_arch = true;
    }
  return sku;
}

int gemm_tuning_named(const char* name) {
  for (int s = 0; s < tables::kSkuCount; ++s)
    if (std::strcmp(tables::kSkus[s].name, name) == 0) return s;
  return -1;
}

std::string gemm_tuning_names() {
  std::string all;
  for (int s = 0; s < tables::kSkuCount; ++s) all += (s ? ", " : "") + std::string(tables::kSkus[s].name);
  return all.empty() ? "none" : all;
}

#ifndef FLYX_TUNE_CANDIDATES
#define FLYX_TUNE_CANDIDATES 1
#endif

const char* gemm_tuning_name(int tuning) { return tuning >= 0 ? tables::kSkus[tuning].name : nullptr; }

bool gemm_tuning_compiled_for(int tuning, int cc) {
#if FLYX_TUNE_CANDIDATES
  (void)tuning, (void)cc;
  return true;
#else
  if (tuning < 0 || tuning >= tables::kSkuCount) return true;
  // sm_80's cubin also runs sm_86's tables, and sm_89's where the build has no sm_89 cubin (tables::bucket_runs)
  const int sa = tables::kSkuArch[tuning];
  return sa == 0 || sa == cc || (cc == 80 && tables::bucket_runs(tables::arch_bucket(80), sa));
#endif
}

int gemm_w4a4_cfg(int tuning, int M, int K) {
  const int from = tuning >= 0 && tuning < tables::kSkuCount ? tables::kW4a4TmaRows[tuning] : -1;
  return from > 0 && M >= from && K % 256 == 0 ? 4 : -1;
}
bool gemm_i8_row_takes(int tuning, int rows, int N, int K) {
  if (tuning < 0 || tuning >= tables::kSkuCount || tables::kI8RowRules[tuning][0].rows < 0) return rows >= 512;
  for (const tables::I8RowRule& r : tables::kI8RowRules[tuning]) {
    if (r.rows < 0) break;
    if (rows >= r.rows && N >= r.n_min && K >= r.k_min) return true;
  }
  return false;
}
bool gemm_tuning_pdl(int tuning) { return tuning >= 0 && tuning < tables::kSkuCount && tables::kSkus[tuning].pdl; }
int gemm_tuning_guess_experts(int tuning) {
  return tuning >= 0 && tuning < tables::kSkuCount ? tables::kGuessExperts[tuning] : 0;
}
int gemm_tuning_prefetch_experts(int tuning) {
  return tuning >= 0 && tuning < tables::kSkuCount ? tables::kPrefetchExperts[tuning] : 0;
}

int gemm_tuning_ahead_blocks(int tuning) {
  return tuning >= 0 && tuning < tables::kSkuCount ? tables::kAheadBlocks[tuning] : 0;
}
int gemm_tuning_gdn_ahead_blocks(int tuning) {
  return tuning >= 0 && tuning < tables::kSkuCount ? tables::kGdnAheadBlocks[tuning] : 0;
}
int gemm_tuning_mixer_ahead_blocks(int tuning) {
  return tuning >= 0 && tuning < tables::kSkuCount ? tables::kMixerAheadBlocks[tuning] : 0;
}
int gemm_tuning_round_wide(int tuning) {
  const int rows = tuning >= 0 && tuning < tables::kSkuCount ? tables::kBlocksRoundWide[tuning] : 0;
  return rows > 16 ? rows : 16;
}
int gemm_tuning_rel_round_wide_least(int tuning) {
  return tuning >= 0 && tuning < tables::kSkuCount ? tables::kRelRoundWideLeast[tuning] : 0;
}
int gemm_tuning_round_sandwich_q8(int tuning) {
  return tuning >= 0 && tuning < tables::kSkuCount ? tables::kRoundSandwichQ8[tuning] : 0;
}
int gemm_tuning_hc_down_slices(int tuning) {
  return tuning >= 0 && tuning < tables::kSkuCount ? tables::kHcDownSlices[tuning] : 0;
}
int gemm_tuning_hc_up_rows4(int tuning) {
  return tuning >= 0 && tuning < tables::kSkuCount ? tables::kHcUpRows4[tuning] : 0;
}
bool gemm_tuning_context_beside(int tuning) {
  return tuning >= 0 && tuning < tables::kSkuCount && tables::kContextBeside[tuning] != 0;
}
bool gemm_tuning_side_ahead(int tuning) {
  return tuning >= 0 && tuning < tables::kSkuCount && tables::kSideAhead[tuning] != 0;
}
bool gemm_tuning_selector_pairs(int tuning) {
  return tuning >= 0 && tuning < tables::kSkuCount && tables::kSelectorPairs[tuning] != 0;
}
bool gemm_tuning_select_loads16(int tuning) {
  return tuning >= 0 && tuning < tables::kSkuCount && tables::kSelectLoads16[tuning] != 0;
}
bool gemm_tuning_head_screen(int tuning) {
  return tuning >= 0 && tuning < tables::kSkuCount && tables::kHeadScreen[tuning] != 0;
}
bool gemm_tuning_moe_gu_units2(int tuning) {
  return tuning >= 0 && tuning < tables::kSkuCount && tables::kMoeGuUnits2[tuning] != 0;
}
bool gemm_tuning_scatter_ahead(int tuning) {
  return tuning >= 0 && tuning < tables::kSkuCount && tables::kScatterAhead[tuning] != 0;
}

bool gemm_tuning_skinny_l1(int tuning) {
  return tuning >= 0 && tuning < tables::kSkuCount && tables::kSkus[tuning].skinny_l1;
}

bool gemm_tuning_moe_bf16_k64(int tuning) {
  return tuning >= 0 && tuning < tables::kSkuCount && tables::kSkus[tuning].moe_bf16_k64;
}

bool gemm_tuning_moe_q8_l1(int tuning) {
  return tuning >= 0 && tuning < tables::kSkuCount && tables::kSkus[tuning].moe_q8_l1;
}

bool gemm_skinny_l1(int tuning, int N, int K, int rows, bool listed) {
  return pick_skinny(tuning, N, K, rows, listed).l1;
}

size_t gemm_tuning_nvfp4_planes_at(int tuning) {
  return tuning >= 0 && tuning < tables::kSkuCount ? size_t(tables::kSkus[tuning].nvfp4_planes_kib) << 10 : 0;
}
size_t gemm_tuning_nvfp4_split_floats(int tuning) {
  return tuning >= 0 && tuning < tables::kSkuCount ? size_t(tables::kNvfp4SplitFloats[tuning]) : 0;
}

int gemm_tuning_bf16_pass_tasks(int tuning, int pairs, int n_experts, int rows) {
  const int s = tables::rules_sku(tuning, tables::kFamilyMxfp4Bf16Pass);
  for (int i = 0; i < tables::kMxfp4Bf16PassCount; ++i) {
    const tables::Mxfp4Bf16PassRule& r = tables::kMxfp4Bf16Pass[i];
    if (r.sku == s && rows >= r.lo && rows <= r.hi && int64_t(pairs) <= int64_t(r.e_max) * n_experts) return r.tasks;
  }
  return 128;  // not reached: every list ends with a rule for every pass (gen_gemm_tables.py)
}

bool gemm_tuning_bf16_pass_classes(int tuning, int rows) {
  const int s = tables::rules_sku(tuning, tables::kFamilyMxfp4Bf16Pass);
  for (int i = 0; i < tables::kMxfp4Bf16PassCount; ++i) {
    const tables::Mxfp4Bf16PassRule& r = tables::kMxfp4Bf16Pass[i];
    if (r.sku == s && r.tasks == 0 && r.lo <= rows) return true;
  }
  return false;
}

int gemm_tuning_q8_0_pass_rows(int tuning) {
  const int s = tables::rules_sku(tuning, tables::kFamilyQ80Pass);
  for (int i = 0; i < tables::kQ8_0PassCount; ++i)
    if (tables::kQ8_0Pass[i].sku == s) return tables::kQ8_0Pass[i].rows;
  return INT_MAX;  // not reached: the defaults have the rule (gen_gemm_tables.py)
}

void gemm_tuning_loop_gate(int tuning, int* two, int* four) {
  const bool own = tuning >= 0 && tuning < tables::kSkuCount;
  *two = own ? tables::kLoopGateTwo[tuning] : 0;
  *four = own ? tables::kLoopGateFour[tuning] : 0;
}

void gemm_tuning_attn_far(int tuning, int* round_far, int* far_pairs) {
  const bool own = tuning >= 0 && tuning < tables::kSkuCount;
  *round_far = own ? tables::kAttnRoundFar[tuning] : 0;
  *far_pairs = own ? tables::kAttnFarPairs[tuning] : 0;
}

int gemm_tuning_auto(const char* device_name, int device_cc, int code_cc, int* arch_cc,
                     bool (*compiled)(int tuning, int cc)) {
  if (!compiled) compiled = gemm_tuning_compiled_for;
  bool by_arch = false;
  int tuning = gemm_tuning_for(device_name, device_cc, &by_arch);
  int cc = by_arch ? device_cc : 0;
  // A table whose kernels the loaded code was not compiled for (a release build, an architecture list without the
  // device's) gives way to the loaded code's architecture's table, and that one to the defaults.
  if (tuning >= 0 && !compiled(tuning, code_cc)) {
    tuning = gemm_tuning_for("", code_cc, &by_arch);
    cc = code_cc;
    if (tuning >= 0 && !compiled(tuning, code_cc)) tuning = -1;
  }
  if (arch_cc) *arch_cc = tuning >= 0 ? cc : 0;
  return tuning;
}

std::string gemm_tuning_label(int tuning, int arch_cc, int device_cc) {
  const char* name = gemm_tuning_name(tuning);
  if (!name) return "none (defaults)";
  if (!arch_cc) return name;
  const char* whose = arch_cc == device_cc ? "this architecture's" : "the loaded code's architecture's";
  return std::string(name) + " (" + whose + ": sm_" + std::to_string(arch_cc) + ")";
}

int gemm_config(int tuning, int fmt, int N, int K, int rows, bool listed) {
  return pick_config(tuning, fmt, N, K, rows, listed);
}

namespace {
// A 1..16-row bf16 GEMM as the launch's table gives it, in the carveout the options say where they say (skinny_l1).
void skinny_dispatch(const float* x, int ldx, const bf16* W, int N, int K, float* y, int ldy, int rows,
                     bool accumulate, const Launch& L) {
  const KernelOptions& o = opts(L);
  const SkinnyPick pick = pick_skinny(o.tuning, N, K, rows);
  gemm_skinny_launch(pick.cfg, o.skinny_l1 >= 0 ? o.skinny_l1 == 1 : pick.l1, x, ldx, W, N, K, y, ldy, rows,
                     accumulate, L);
}
}  // namespace

void gemm_skinny(const float* x, int ldx, const bf16* W, int N, int K, float* y, int ldy, int rows, bool accumulate,
                 const Launch& L) {
  skinny_dispatch(x, ldx, W, N, K, y, ldy, rows, accumulate, L);
}

void gemm_presplit(const bf16* W, int N, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L) {
  if (rows > 16)
    gemm_tc_staged(W, nullptr, nullptr, nullptr, N, K, y, ldy, rows, accumulate, L);
  else
    skinny_dispatch(nullptr, K, W, N, K, y, ldy, rows, accumulate, L);
}

void lora_down(const float* x, int ldx, LoraDownMat a, int n, int K, float scale, float* u, int ldu, int rows,
               const Launch& L) {
  if (a.packed) {
    lora_down_rows(x, ldx, a, n, K, u, ldu, rows, nullptr, 0, L.st);
    scale_rows(u, ldu, n, scale, rows, L);  // none at scale 1
    return;
  }
  gemm(x, ldx, a.w, n, K, u, ldu, rows, false, L);
  scale_rows(u, ldu, n, scale, rows, L);  // none at scale 1
}

namespace {
// grid ceil(outputs * G / 128); block 128: G lanes an output column of one linear, lane l its b values 8 * (l + G * c)
// for k8 = l; k8 < rk / 8; k8 += G, up to kUpRows rows at once (b read once for them); each row's G partial sums
// added in a fixed butterfly tree.  Every segment in `up` shares G = lora_lanes(up.rank[seg], want), while each
// segment keeps its own rank[seg] and scale[seg] (heterogeneous rank_pattern / alpha_pattern in one launch).
constexpr int kUpRows = 8;
template <int G>
__global__ void __launch_bounds__(128) k_lora_up(const float* u, int ldu, LoraUp up, float* y, int ldy, int rows) {
  pdl_trigger();
  const int t = int(blockIdx.x) * blockDim.x + int(threadIdx.x), l = t % G;
  int n = t / G, i = 0;
  while (i < up.linears && n >= up.n[i]) n -= up.n[i++];
  pdl_wait();
  const bool live = i < up.linears;  // every lane of a group alike (the shuffles want the whole warp)
  const int seg = live ? i : 0;
  const int rk = up.rank[seg];
  const float sc = up.scale[seg];
  const int u_col = up.u_col[seg];
  const int y_col = up.y_col[seg];
  const uint4* b = reinterpret_cast<const uint4*>(up.b[seg] + size_t(live ? n : 0) * rk);
  const int k8_end = rk >> 3;
  for (int r0 = 0; r0 < rows; r0 += kUpRows) {
    const int nr = min(kUpRows, rows - r0);
    float acc[kUpRows];
#pragma unroll
    for (int r = 0; r < kUpRows; ++r) acc[r] = 0.f;
    if (live) {
      for (int k8 = l; k8 < k8_end; k8 += G) {
        const uint4 w = b[k8];
        const uint32_t p[4] = {w.x, w.y, w.z, w.w};
        float bv[8];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          bv[2 * e] = __uint_as_float(p[e] << 16);
          bv[2 * e + 1] = __uint_as_float(p[e] & 0xffff0000u);
        }
#pragma unroll
        for (int r = 0; r < kUpRows; ++r) {
          if (r >= nr) break;
          const float4* ur = reinterpret_cast<const float4*>(u + size_t(r0 + r) * ldu + u_col + 8 * k8);
          const float4 ua = ur[0], ub = ur[1];
          const float uv[8] = {ua.x, ua.y, ua.z, ua.w, ub.x, ub.y, ub.z, ub.w};
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[r] = __fmaf_rn(__fmul_rn(uv[e], sc), bv[e], acc[r]);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < kUpRows; ++r) {
#pragma unroll
      for (int o = G / 2; o > 0; o >>= 1) acc[r] = __fadd_rn(acc[r], __shfl_xor_sync(0xffffffffu, acc[r], o));
    }
    if (live && l == 0) {
#pragma unroll
      for (int r = 0; r < kUpRows; ++r) {
        if (r >= nr) break;
        float* yr = y + size_t(r0 + r) * ldy + y_col + n;
        *yr = __fadd_rn(*yr, acc[r]);
      }
    }
  }
}
}  // namespace

namespace {
// grid (n, ceil(rows / 64)); block 256: output j of 64 rows, up to 16 rows a pass over a's row (8 values a thread a step,
// k = 8 (t + 256 s)), then each row's 256 sums added warp by warp in a fixed order.  Vec4: float4 x loads when aligned
// (0-ULP identical to scalar loads).
constexpr int kLoraDownRows = 16, kLoraDownBlockRows = 64;
template <bool Vec4>
__global__ void __launch_bounds__(256) k_lora_down(const float* x, int ldx, const bf16* a, int K, float* u, int ldu,
                                                   int rows) {
  pdl_trigger();
  __shared__ float part[8][kLoraDownRows];
  const int j = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint4* ar = reinterpret_cast<const uint4*>(a + size_t(j) * K);
  const int r_end = min(rows, int(blockIdx.y + 1) * kLoraDownBlockRows);
  for (int r0 = int(blockIdx.y) * kLoraDownBlockRows; r0 < r_end; r0 += kLoraDownRows) {
    const int nr = min(kLoraDownRows, r_end - r0);
    float acc[kLoraDownRows];
#pragma unroll
    for (int r = 0; r < kLoraDownRows; ++r) acc[r] = 0.f;
    for (int k8 = threadIdx.x; k8 < K / 8; k8 += 256) {
      const uint4 w = ar[k8];
      const uint32_t p[4] = {w.x, w.y, w.z, w.w};
      float av[8];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        av[2 * e] = __uint_as_float(p[e] << 16);
        av[2 * e + 1] = __uint_as_float(p[e] & 0xffff0000u);
      }
#pragma unroll
      for (int r = 0; r < kLoraDownRows; ++r) {
        if (r >= nr) break;
        const float* xr = x + size_t(r0 + r) * ldx + 8 * k8;
        if constexpr (Vec4) {
          const float4* x4 = reinterpret_cast<const float4*>(xr);
          const float4 xa = x4[0], xb = x4[1];
          const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[r] = __fmaf_rn(xv[e], av[e], acc[r]);
        } else {
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[r] = __fmaf_rn(xr[e], av[e], acc[r]);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < kLoraDownRows; ++r) {
      if (r >= nr) break;
      const float v = warp_sum(acc[r]);
      if (!lane) part[warp][r] = v;
    }
    __syncthreads();
    if (threadIdx.x < nr) {
      float t = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) t += part[w][threadIdx.x];
      u[size_t(r0 + threadIdx.x) * ldu + j] = t;
    }
    __syncthreads();
  }
}
}  // namespace

void lora_down_round(const float* x, int ldx, LoraDownMat a, int n, int K, float* u, int ldu, int rows,
                     cudaStream_t st) {
  if (K % 8) throw std::logic_error("lora_down_round: K is no multiple of 8");
  if (rows <= 0 || n <= 0) return;
  if (a.packed) {
    lora_down_rows(x, ldx, a, n, K, u, ldu, rows, nullptr, 0, st);
    return;
  }
  const bool vec4 = (ldx % 4) == 0 && (reinterpret_cast<uintptr_t>(x) & 15) == 0;
  if (vec4)
    k_lora_down<true><<<dim3(n, ceil_div(rows, kLoraDownBlockRows)), 256, 0, st>>>(x, ldx, a.w, K, u, ldu, rows);
  else
    k_lora_down<false><<<dim3(n, ceil_div(rows, kLoraDownBlockRows)), 256, 0, st>>>(x, ldx, a.w, K, u, ldu, rows);
}

// Weight readers for k_lora_down_split (dense BF16 and packed 4-bit + 8-bit anchor split-plane).
// Kept in a named namespace (external linkage) so NVCC allows them as __global__ template arguments.
namespace lora_detail {
struct Bf16Row {
  const bf16* a;
  int K;
  __device__ __forceinline__ void load8(int j, int k0, int lane, float av[8]) const {
    const uint4 w = *reinterpret_cast<const uint4*>(a + size_t(j) * K + k0 + 8 * lane);
    const uint32_t p[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      av[2 * e] = __uint_as_float(p[e] << 16);
      av[2 * e + 1] = __uint_as_float(p[e] & 0xffff0000u);
    }
  }
};

// Packed 4-bit + optional 8-bit anchor down-projection reader: kLoraSliceK = 256 = 4 * 64 blocks, so lane `lane`
// reads 8 consecutive elements from 1 exact 64-element block (blk = (k0 >> 6) + (lane >> 3)); warp-uniform `j < n4`
// dispatches mixed 4-bit + 8-bit rows in a single launch with zero warp divergence and exact float32 dequant.
struct Q4Q8Row {
  const uint8_t* q4;   // [n4, K / 2]
  const uint16_t* s4;  // [n4, nb]
  const int8_t* q8;    // [n8, K]
  const uint16_t* s8;  // [n8, nb]
  int n4;
  int K;
  int nb;              // (K + 63) / 64
  __device__ __forceinline__ void load8(int j, int k0, int lane, float av[8]) const {
    const int blk = (k0 >> 6) + (lane >> 3);
    if (j < n4) {  // warp-uniform: all 32 lanes share j
      const float sc = __uint_as_float(uint32_t(s4[size_t(j) * nb + blk]) << 16);
      const uint32_t packed =
          *reinterpret_cast<const uint32_t*>(q4 + size_t(j) * size_t(K >> 1) + (k0 >> 1) + (lane << 2));
#pragma unroll
      for (int e = 0; e < 8; ++e)
        av[e] = __fmul_rn(__int2float_rn(bfe_s32(packed, uint32_t(e * 4), 4u)), sc);
    } else {
      const int j8 = j - n4;
      const float sc = __uint_as_float(uint32_t(s8[size_t(j8) * nb + blk]) << 16);
      const uint2 raw = *reinterpret_cast<const uint2*>(q8 + size_t(j8) * size_t(K) + k0 + (lane << 3));
      const uint32_t w[2] = {raw.x, raw.y};
#pragma unroll
      for (int p = 0; p < 2; ++p) {
#pragma unroll
        for (int e = 0; e < 4; ++e)
          av[4 * p + e] = __fmul_rn(__int2float_rn(bfe_s32(w[p], uint32_t(e * 8), 8u)), sc);
      }
    }
  }
};
}  // namespace lora_detail

namespace {
// Split over K (kLoraSliceK of it a slice, the slices K alone sets): grid (slices, ceil(rows / 16), ceil(n / 32));
// block 256 (8 warps): x's active rows (nr <= 16) of the slice in shared memory, a warp an output at a time (32 of
// them a block), a lane its 8 values of the slice (k = k0 + 8 lane + e, in order), each row's 32 lane sums added by
// warp_sum; the slice's sum to part[slice][row][j].  Then k_lora_down_sum adds a row's slices in order: a row's bits
// whatever the rows, the tiles or the outputs a block.
constexpr int kLoraSliceK = 256, kLoraTileRows = 16, kLoraBlockOut = 32;
// Split: a block a slice (grid.x), its sums to part.  Else a block every slice in order, each row's slice sums added
// up as k_lora_down_sum adds them (0 + the first, + each next via __fadd_rn: the same bits), to u.
template <typename W, bool Split, bool Vec4>
__global__ void __launch_bounds__(256) k_lora_down_split(const float* x, int ldx, W weight, int n, int K,
                                                         float* out, int ldu, int rows) {
  pdl_trigger();
  __shared__ __align__(16) float xs[kLoraTileRows][kLoraSliceK];
  const int r0 = int(blockIdx.y) * kLoraTileRows, j0 = int(blockIdx.z) * kLoraBlockOut;
  const int nr = min(kLoraTileRows, rows - r0), slices = (K + kLoraSliceK - 1) / kLoraSliceK;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float tot[Split ? 1 : kLoraBlockOut / 8][Split ? 1 : kLoraTileRows];
  if constexpr (!Split) {
#pragma unroll
    for (int q = 0; q < kLoraBlockOut / 8; ++q)
#pragma unroll
      for (int r = 0; r < kLoraTileRows; ++r) tot[q][r] = 0.f;
  } else {
    (void)tot;
  }
  pdl_wait();
  for (int sl = Split ? int(blockIdx.x) : 0; sl < (Split ? int(blockIdx.x) + 1 : slices); ++sl) {
    const int k0 = sl * kLoraSliceK, kc = min(kLoraSliceK, K - k0);
    if constexpr (!Split) {
      if (sl > 0) __syncthreads();  // the last slice's reads of xs
    }
    if constexpr (Vec4) {
      constexpr int kSliceVec4 = kLoraSliceK / 4;  // 64
      const int kc4 = kc >> 2;
      const int total4 = nr * kSliceVec4;
      for (int i = int(threadIdx.x); i < total4; i += 256) {
        const int r = i >> 6, k4 = i & 63;
        *reinterpret_cast<float4*>(&xs[r][k4 << 2]) =
            k4 < kc4 ? *reinterpret_cast<const float4*>(x + size_t(r0 + r) * ldx + k0 + (k4 << 2))
                     : make_float4(0.f, 0.f, 0.f, 0.f);
      }
    } else {
      const int total = nr * kLoraSliceK;
      for (int i = int(threadIdx.x); i < total; i += 256) {
        const int r = i >> 8, k = i & 255;
        xs[r][k] = k < kc ? x[size_t(r0 + r) * ldx + k0 + k] : 0.f;
      }
    }
    __syncthreads();
    const bool live = 8 * lane < kc;
#pragma unroll
    for (int q = 0; q < kLoraBlockOut / 8; ++q) {
      const int j = j0 + warp + 8 * q;
      if (j >= n) break;
      float av[8] = {};
      if (live) weight.load8(j, k0, lane, av);
#pragma unroll
      for (int r = 0; r < kLoraTileRows; ++r) {
        if (r >= nr) break;
        const float4 xa = *reinterpret_cast<const float4*>(&xs[r][8 * lane]);
        const float4 xb = *reinterpret_cast<const float4*>(&xs[r][8 * lane + 4]);
        const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        float acc = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) acc = __fmaf_rn(xv[e], av[e], acc);
        acc = warp_sum(acc);
        if constexpr (Split) {
          if (!lane) out[(size_t(sl) * rows + r0 + r) * n + j] = acc;
        } else {
          tot[q][r] = __fadd_rn(tot[q][r], acc);
        }
      }
    }
  }
  if constexpr (!Split) {
    if (!lane) {
#pragma unroll
      for (int q = 0; q < kLoraBlockOut / 8; ++q) {
        const int j = j0 + warp + 8 * q;
        if (j >= n) break;
#pragma unroll
        for (int r = 0; r < kLoraTileRows; ++r)
          if (r < nr) out[size_t(r0 + r) * ldu + j] = tot[q][r];
      }
    }
  }
}
// grid ceil(rows n / 256): u[r][j] = the slices' sums in order.
__global__ void k_lora_down_sum(const float* part, int slices, int n, float* u, int ldu, int rows) {
  pdl_trigger();
  const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
  pdl_wait();
  if (i >= rows * n) return;
  const int r = i / n, j = i % n;
  float t = 0.f;
  for (int sl = 0; sl < slices; ++sl) t = __fadd_rn(t, part[(size_t(sl) * rows + r) * n + j]);
  u[size_t(r) * ldu + j] = t;
}
}  // namespace

int lora_down_part_floats(int n, int K, int rows) { return ceil_div(K, kLoraSliceK) * n * rows; }

void lora_down_rows(const float* x, int ldx, LoraDownMat a, int n, int K, float* u, int ldu, int rows, float* part,
                    int part_rows, cudaStream_t st) {
  if (K % 8) throw std::logic_error("lora_down_rows: K is no multiple of 8");
  if (rows <= 0 || n <= 0) return;
  const int slices = ceil_div(K, kLoraSliceK), tiles = ceil_div(rows, kLoraTileRows), groups = ceil_div(n, kLoraBlockOut);
  const bool vec4 = (ldx % 4) == 0 && (reinterpret_cast<uintptr_t>(x) & 15) == 0;
  const bool split = part && rows <= part_rows && slices > 1 && tiles * groups < 128;
  auto launch = [&](auto weight) {
    using W = decltype(weight);
    // Split over K while the tiles are too few to fill the GPU (0-ULP bit-identical to single-pass).
    if (split) {
      if (vec4)
        k_lora_down_split<W, true, true>
            <<<dim3(slices, tiles, groups), 256, 0, st>>>(x, ldx, weight, n, K, part, 0, rows);
      else
        k_lora_down_split<W, true, false>
            <<<dim3(slices, tiles, groups), 256, 0, st>>>(x, ldx, weight, n, K, part, 0, rows);
      k_lora_down_sum<<<ceil_div(rows * n, 256), 256, 0, st>>>(part, slices, n, u, ldu, rows);
    } else {
      if (vec4)
        k_lora_down_split<W, false, true>
            <<<dim3(1, tiles, groups), 256, 0, st>>>(x, ldx, weight, n, K, u, ldu, rows);
      else
        k_lora_down_split<W, false, false>
            <<<dim3(1, tiles, groups), 256, 0, st>>>(x, ldx, weight, n, K, u, ldu, rows);
    }
  };
  if (a.packed) {
    if (a.n4 < 0 || a.n8 < 0 || a.n4 + a.n8 != n)
      throw std::logic_error("lora_down_rows: packed n4 + n8 != n");
    if ((a.n4 > 0 && (!a.q4 || !a.s4 || (reinterpret_cast<uintptr_t>(a.q4) & 3))) ||
        (a.n8 > 0 && (!a.q8 || !a.s8 || (reinterpret_cast<uintptr_t>(a.q8) & 7))))
      throw std::logic_error("lora_down_rows: invalid packed weight planes or alignment");
    launch(lora_detail::Q4Q8Row{a.q4, a.s4, a.q8, a.s8, a.n4, K, (K + 63) / 64});
  } else {
    if (!a.w) throw std::logic_error("lora_down_rows: null BF16 weight");
    launch(lora_detail::Bf16Row{a.w, K});
  }
}

namespace {
// Packed B^T [r, b_cols] round up-projection: 1 CTA = 32 outputs (1 half of a 64-output quantization block), 128
// threads = 4 warps = 8 half-warps (m = 0..7) of 16 lanes (l = 0..15, 2 outputs/lane).  Each half-warp m accumulates
// its congruence class k = m, m + 8, ... over rank4 then rank8, followed by one warp-shuffle + single-barrier
// canonical binary-tree reduction (((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7))).  Bit-identical (0 ULP) across
// RT = 1 vs RT = 8 (Gate 4), multi-segment vs per-linear, k_lora_up_tile_packed, and k_swiglu_lora_packed (Gate 2).
template <int RT>
__global__ void __launch_bounds__(128) k_lora_up_packed(const float* u, int ldu, LoraUp up, float* y, int ldy,
                                                        int rows) {
  pdl_trigger();
  __shared__ float sm[4][RT][2][16];
  int local_half = int(blockIdx.x), seg = 0;
  while (seg < up.linears) {
    const int seg_halves = (up.n[seg] + 31) >> 5;
    if (local_half < seg_halves) break;
    local_half -= seg_halves;
    ++seg;
  }
  const int r0 = int(blockIdx.y) * RT;
  pdl_wait();
  if (seg >= up.linears || r0 >= rows) return;  // CTA-uniform early exit
  [[maybe_unused]] const int nr = (RT == 1) ? 1 : min(RT, rows - r0);
  const int n_out = up.n[seg];
  const int cols = up.b_cols[seg] > 0 ? up.b_cols[seg] : n_out;
  const int blk = local_half >> 1;
  const int half = local_half & 1;
  const int warp = int(threadIdx.x >> 5);
  const int half_w = int((threadIdx.x >> 4) & 1);
  const int m = (warp << 1) | half_w;
  const int l = int(threadIdx.x & 15);
  const int c0 = (blk << 6) + (half << 5) + (l << 1);
  const int c1 = c0 + 1;
  const bool live0 = c0 < n_out;
  const bool live1 = c1 < n_out;
  const int nb = (cols + 63) >> 6;
  const int r4 = up.rank4[seg], r8 = up.rank8[seg];
  const int u_col4 = up.u_col4[seg], u_col8 = up.u_col8[seg];
  const int y_col = up.y_col[seg];
  const float sc = up.scale[seg];
  const int code_stride4 = (cols + 1) >> 1;

  float acc0[RT], acc1[RT];
#pragma unroll
  for (int r = 0; r < RT; ++r) acc0[r] = 0.f, acc1[r] = 0.f;

  // Never early-return on !live0 before __shfl_xor_sync and __syncthreads; gate global loads and stores instead.
  if (live0) {
    if (r4 > 0) {
      const float* u4 = u + size_t(r0) * ldu + u_col4;
      const uint8_t* q4 = up.q4[seg] + (c0 >> 1);
      const uint16_t* s4 = up.s4[seg] + blk;
#pragma unroll 2
      for (int k = m; k < r4; k += 8) {
        const float bs = __uint_as_float(uint32_t(s4[size_t(k) * nb]) << 16);
        const uint32_t byte = q4[size_t(k) * code_stride4];
        const float w0 = __fmul_rn(__int2float_rn(bfe_s32(byte, 0u, 4u)), bs);
        const float w1 = live1 ? __fmul_rn(__int2float_rn(bfe_s32(byte, 4u, 4u)), bs) : 0.f;
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          if constexpr (RT > 1) {
            if (r >= nr) break;
          }
          const float us = __fmul_rn(u4[size_t(r) * ldu + k], sc);
          acc0[r] = __fmaf_rn(us, w0, acc0[r]);
          acc1[r] = __fmaf_rn(us, w1, acc1[r]);
        }
      }
    }
    if (r8 > 0) {
      const float* u8 = u + size_t(r0) * ldu + u_col8;
      const int8_t* q8 = up.q8[seg] + c0;
      const uint16_t* s8 = up.s8[seg] + blk;
      for (int k = m; k < r8; k += 8) {
        const float bs = __uint_as_float(uint32_t(s8[size_t(k) * nb]) << 16);
        const int8_t* qr = q8 + size_t(k) * cols;
        const float w0 = __fmul_rn(__int2float_rn(int(qr[0])), bs);
        const float w1 = live1 ? __fmul_rn(__int2float_rn(int(qr[1])), bs) : 0.f;
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          if constexpr (RT > 1) {
            if (r >= nr) break;
          }
          const float us = __fmul_rn(u8[size_t(r) * ldu + k], sc);
          acc0[r] = __fmaf_rn(us, w0, acc0[r]);
          acc1[r] = __fmaf_rn(us, w1, acc1[r]);
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < RT; ++r) {
    if constexpr (RT > 1) {
      if (r >= nr) break;
    }
    const float p0 = __fadd_rn(acc0[r], __shfl_xor_sync(0xffffffffu, acc0[r], 16));
    const float p1 = __fadd_rn(acc1[r], __shfl_xor_sync(0xffffffffu, acc1[r], 16));
    if (half_w == 0) {
      sm[warp][r][0][l] = p0;
      sm[warp][r][1][l] = p1;
    }
  }
  __syncthreads();
  if (half_w == 0 && live0) {
    if constexpr (RT == 1) {
      if (warp == 0) {
        const float tot0 = __fadd_rn(__fadd_rn(sm[0][0][0][l], sm[1][0][0][l]),
                                     __fadd_rn(sm[2][0][0][l], sm[3][0][0][l]));
        float* yr = y + size_t(r0) * ldy + y_col;
        yr[c0] = __fadd_rn(yr[c0], tot0);
        if (live1) {
          const float tot1 = __fadd_rn(__fadd_rn(sm[0][0][1][l], sm[1][0][1][l]),
                                       __fadd_rn(sm[2][0][1][l], sm[3][0][1][l]));
          yr[c1] = __fadd_rn(yr[c1], tot1);
        }
      }
    } else {
      for (int r = warp; r < nr; r += 4) {
        const float tot0 = __fadd_rn(__fadd_rn(sm[0][r][0][l], sm[1][r][0][l]),
                                     __fadd_rn(sm[2][r][0][l], sm[3][r][0][l]));
        float* yr = y + size_t(r0 + r) * ldy + y_col;
        yr[c0] = __fadd_rn(yr[c0], tot0);
        if (live1) {
          const float tot1 = __fadd_rn(__fadd_rn(sm[0][r][1][l], sm[1][r][1][l]),
                                       __fadd_rn(sm[2][r][1][l], sm[3][r][1][l]));
          yr[c1] = __fadd_rn(yr[c1], tot1);
        }
      }
    }
  }
}

// A prefill pass's second product, one linear: grid (ceil(n / 64), ceil(rows / 64)); block 256 (16 x 16 threads, each 4
// rows by 4 outputs), u (scaled, as lora_up rounds it) and b through shared memory 32 of k at a time; each output's sum
// in k's order.
constexpr int kUpTile = 64, kUpChunk = 32;

// Packed B^T [r, b_cols] tiled prefill up-projection: 8 rows x 64 outputs (= 1 exact quantization block per CTA),
// 8 warps (m = 0..7, 32 lanes = 2 outputs/lane).  Runs the identical canonical 8-way congruence-class FMA over rank4
// then rank8 and fixed binary-tree reduction as k_lora_up_packed and k_swiglu_lora_packed (0-ULP Gate 2 & Gate 4).
__global__ void __launch_bounds__(256)
    k_lora_up_tile_packed(const float* u, int ldu, int u_col4, int r4, const uint8_t* q4, const uint16_t* s4,
                          int u_col8, int r8, const int8_t* q8, const uint16_t* s8, float scale, int n, int b_cols,
                          float* y, int ldy, int y_col, int rows) {
  pdl_trigger();
  // Row-first [8][8][64] keeps all 8 warps' partials for each row contiguous in a 2 KB slice and avoids a CUDA 13
  // cicc use-before-def codegen bug on warp-major [8][8][2][32] reassociation (warp * 2048 vs warp * 256).
  __shared__ float sm[8][8][64];
  const int r0 = int(blockIdx.y) * 8;
  const int blk = int(blockIdx.x);
  const int warp = int(threadIdx.x >> 5), lane = int(threadIdx.x & 31);
  const int c0 = (blk << 6) + (lane << 1);
  const int c1 = c0 + 1;
  const bool live0 = c0 < n;
  const bool live1 = c1 < n;
  const int cols = b_cols > 0 ? b_cols : n;
  const int nb = (cols + 63) >> 6;
  const int code_stride4 = (cols + 1) >> 1;
  pdl_wait();
  if (r0 >= rows) return;  // CTA-uniform early exit
  const int nr = min(8, rows - r0);
  float acc0[8], acc1[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) acc0[r] = 0.f, acc1[r] = 0.f;
  if (live0) {
    if (r4 > 0) {
      const float* u4 = u + size_t(r0) * ldu + u_col4;
      const uint8_t* q4p = q4 + (c0 >> 1);
      const uint16_t* s4p = s4 + blk;
#pragma unroll 2
      for (int k = warp; k < r4; k += 8) {
        const float bs = __uint_as_float(uint32_t(s4p[size_t(k) * nb]) << 16);
        const uint32_t byte = q4p[size_t(k) * code_stride4];
        const float w0 = __fmul_rn(__int2float_rn(bfe_s32(byte, 0u, 4u)), bs);
        const float w1 = live1 ? __fmul_rn(__int2float_rn(bfe_s32(byte, 4u, 4u)), bs) : 0.f;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          if (r >= nr) break;
          const float us = __fmul_rn(u4[size_t(r) * ldu + k], scale);
          acc0[r] = __fmaf_rn(us, w0, acc0[r]);
          acc1[r] = __fmaf_rn(us, w1, acc1[r]);
        }
      }
    }
    if (r8 > 0) {
      const float* u8 = u + size_t(r0) * ldu + u_col8;
      const int8_t* q8p = q8 + c0;
      const uint16_t* s8p = s8 + blk;
      for (int k = warp; k < r8; k += 8) {
        const float bs = __uint_as_float(uint32_t(s8p[size_t(k) * nb]) << 16);
        const int8_t* qr = q8p + size_t(k) * cols;
        const float w0 = __fmul_rn(__int2float_rn(int(qr[0])), bs);
        const float w1 = live1 ? __fmul_rn(__int2float_rn(int(qr[1])), bs) : 0.f;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          if (r >= nr) break;
          const float us = __fmul_rn(u8[size_t(r) * ldu + k], scale);
          acc0[r] = __fmaf_rn(us, w0, acc0[r]);
          acc1[r] = __fmaf_rn(us, w1, acc1[r]);
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    if (r >= nr) break;
    sm[r][warp][lane] = acc0[r];
    sm[r][warp][32 + lane] = acc1[r];
  }
  __syncthreads();
  if (warp < nr && live0) {
    const float q0_0 = __fadd_rn(sm[warp][0][lane], sm[warp][1][lane]);
    const float q1_0 = __fadd_rn(sm[warp][2][lane], sm[warp][3][lane]);
    const float q2_0 = __fadd_rn(sm[warp][4][lane], sm[warp][5][lane]);
    const float q3_0 = __fadd_rn(sm[warp][6][lane], sm[warp][7][lane]);
    const float tot0 = __fadd_rn(__fadd_rn(q0_0, q1_0), __fadd_rn(q2_0, q3_0));
    float* yr = y + size_t(r0 + warp) * ldy + y_col;
    yr[c0] = __fadd_rn(yr[c0], tot0);
    if (live1) {
      const float q0_1 = __fadd_rn(sm[warp][0][32 + lane], sm[warp][1][32 + lane]);
      const float q1_1 = __fadd_rn(sm[warp][2][32 + lane], sm[warp][3][32 + lane]);
      const float q2_1 = __fadd_rn(sm[warp][4][32 + lane], sm[warp][5][32 + lane]);
      const float q3_1 = __fadd_rn(sm[warp][6][32 + lane], sm[warp][7][32 + lane]);
      const float tot1 = __fadd_rn(__fadd_rn(q0_1, q1_1), __fadd_rn(q2_1, q3_1));
      yr[c1] = __fadd_rn(yr[c1], tot1);
    }
  }
}

__global__ void __launch_bounds__(256) k_lora_up_tile(const float* u, int ldu, int u_col, int rank, float scale,
                                                      const bf16* b, int n, float* y, int ldy, int y_col, int rows) {
  pdl_trigger();
  __shared__ float us[kUpChunk][kUpTile + 1];
  __shared__ float bs[kUpChunk][kUpTile + 1];
  const int r0 = int(blockIdx.y) * kUpTile, n0 = int(blockIdx.x) * kUpTile;
  const int tr = threadIdx.x / 16, tn = threadIdx.x % 16;
  float acc[4][4] = {};
  pdl_wait();
  for (int k0 = 0; k0 < rank; k0 += kUpChunk) {
    const int kc = min(kUpChunk, rank - k0);
    for (int i = threadIdx.x; i < kUpTile * kUpChunk; i += 256) {
      const int rr = i / kUpChunk, kk = i % kUpChunk;
      us[kk][rr] = r0 + rr < rows && kk < kc ? __fmul_rn(u[size_t(r0 + rr) * ldu + u_col + k0 + kk], scale) : 0.f;
      bs[kk][rr] = n0 + rr < n && kk < kc ? __bfloat162float(b[size_t(n0 + rr) * rank + k0 + kk]) : 0.f;
    }
    __syncthreads();
    for (int kk = 0; kk < kc; ++kk) {
      float a[4], w[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) a[i] = us[kk][tr * 4 + i], w[i] = bs[kk][tn + 16 * i];
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = __fmaf_rn(a[i], w[j], acc[i][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = r0 + tr * 4 + i;
    if (r >= rows) break;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = n0 + tn + 16 * j;
      if (c < n) {
        float* yr = y + size_t(r) * ldy + y_col + c;
        *yr = __fadd_rn(*yr, acc[i][j]);
      }
    }
  }
}
}  // namespace

void lora_up_rows(const float* u, int ldu, const LoraUp& up, float* y, int ldy, int rows, const Launch& L) {
  if (up.linears < 1 || up.linears > 5 || !u)
    throw std::logic_error("lora_up_rows: expects 1 to 5 linears and non-null u");
  if (rows <= 0) return;
  if (up.packed) {
    for (int i = 0; i < up.linears; ++i) {
      if (up.n[i] < 0 || (up.b_cols[i] != 0 && up.b_cols[i] < up.n[i]) || up.rank4[i] < 0 || up.rank8[i] < 0 ||
          up.rank4[i] + up.rank8[i] <= 0 ||
          (up.rank4[i] > 0 && (!up.q4[i] || !up.s4[i])) || (up.rank8[i] > 0 && (!up.q8[i] || !up.s8[i])))
        throw std::logic_error("lora_up_rows: invalid packed LoraUp segment");
      if (up.n[i] <= 0) continue;
      const int cols = up.b_cols[i] > 0 ? up.b_cols[i] : up.n[i];
      launch_dependent(k_lora_up_tile_packed, dim3(ceil_div(up.n[i], 64), ceil_div(rows, 8)), dim3(256), L, u, ldu,
                       up.u_col4[i], up.rank4[i], up.q4[i], up.s4[i], up.u_col8[i], up.rank8[i], up.q8[i], up.s8[i],
                       up.scale[i], up.n[i], cols, y, ldy, up.y_col[i], rows);
    }
    return;
  }
  for (int i = 0; i < up.linears; ++i) {
    if (up.rank[i] <= 0 || up.rank[i] % 8 || !up.b[i])
      throw std::logic_error("lora_up_rows: each linear needs positive rank % 8 == 0 and non-null b");
    if (up.n[i] <= 0) continue;
    launch_dependent(k_lora_up_tile, dim3(ceil_div(up.n[i], kUpTile), ceil_div(rows, kUpTile)), dim3(256), L, u, ldu,
                     up.u_col[i], up.rank[i], up.scale[i], up.b[i], up.n[i], y, ldy, up.y_col[i], rows);
  }
}

void lora_up(const float* u, int ldu, const LoraUp& up, float* y, int ldy, int rows, const Launch& L) {
  if (up.packed) {
    if (up.linears < 1 || up.linears > 5 || !u)
      throw std::logic_error("lora_up: packed requires 1 to 5 linears and non-null u");
    if (rows <= 0) return;
    int total_halves = 0;
    for (int i = 0; i < up.linears; ++i) {
      if (up.n[i] < 0 || (up.b_cols[i] != 0 && up.b_cols[i] < up.n[i]) || up.rank4[i] < 0 || up.rank8[i] < 0 ||
          up.rank4[i] + up.rank8[i] <= 0 ||
          (up.rank4[i] > 0 && (!up.q4[i] || !up.s4[i])) || (up.rank8[i] > 0 && (!up.q8[i] || !up.s8[i])))
        throw std::logic_error("lora_up: invalid packed LoraUp segment");
      total_halves += (up.n[i] + 31) >> 5;
    }
    if (total_halves <= 0) return;
    if (rows == 1) {
      launch_dependent(k_lora_up_packed<1>, dim3(total_halves, 1), dim3(128), L, u, ldu, up, y, ldy, rows);
    } else {
      launch_dependent(k_lora_up_packed<8>, dim3(total_halves, ceil_div(rows, 8)), dim3(128), L, u, ldu, up, y, ldy,
                       rows);
    }
    return;
  }
  if (up.linears < 1 || up.linears > 5 || ldu % 4 || reinterpret_cast<uintptr_t>(u) % 16)
    throw std::logic_error("lora_up: 1 to 5 linears, or u rows not on 16 bytes");
  if (rows <= 0) return;
  const int want = opts(L).lora_lanes;
  int G = 0;
  int total = 0;
  for (int i = 0; i < up.linears; ++i) {
    if (up.rank[i] <= 0 || up.rank[i] % 8 || up.u_col[i] % 4 || !up.b[i])
      throw std::logic_error("lora_up: each linear needs positive rank % 8 == 0, u_col % 4 == 0, and non-null b");
    const int gi = lora_lanes(up.rank[i], want);
    if (i == 0) G = gi;
    else if (gi != G)
      throw std::logic_error("lora_up: all linears in one launch must share lora_lanes(rank)");
    total += up.n[i];
  }
  if (total <= 0) return;
  // G lanes an output, threshold-based by rank (lora_lanes); every linear in `up` shares G while keeping its own
  // (rank, scale), so a row's bits depend only on its own linear's rank (Gate 2 & Gate 4).
  auto go = [&](auto g) {
    constexpr int kG = decltype(g)::value;
    launch_dependent(k_lora_up<kG>, dim3(ceil_div(total * kG, 128)), dim3(128), L, u, ldu, up, y, ldy, rows);
  };
  switch (G) {
    case 8: go(std::integral_constant<int, 8>{}); break;
    case 4: go(std::integral_constant<int, 4>{}); break;
    case 2: go(std::integral_constant<int, 2>{}); break;
    default: go(std::integral_constant<int, 1>{});
  }
}

void gemm_fp4_presplit(const uint8_t* Q, const uint8_t* S, const float* RS, int N, int K, float* y, int ldy, int rows,
                       bool accumulate, const Launch& L) {
  if (rows > 16)
    gemm_tc_staged(nullptr, Q, S, RS, N, K, y, ldy, rows, accumulate, L);
  else
    gemm_fp4_skinny_cfg(pick_config(opts(L).tuning, 1, N, K, rows), nullptr, K, Q, S, RS, N, K, y, ldy, rows,
                        accumulate, L);
}

// gemm_fp4's and gemm_fp4_presplit's configuration for the 2 I gate|up columns: theirs for those rows, so the GLU's g
// and u have their bits (the same K partition and kernel).
void gemm_fp4_glu(const float* x, int ldx, const uint8_t* Q, const uint8_t* S, const float* RS, int I, int K, bf16* out,
                  int rows, int act, bool exact, const Launch& L) {
  gemm_fp4_glu_cfg(pick_config(opts(L).tuning, 1, 2 * I, K, rows), x, ldx, Q, S, RS, I, K, out, rows, act, exact, L);
}

void gemm_fp4(const float* x, int ldx, const uint8_t* Q, const uint8_t* S, const float* RS, int N, int K, float* y,
              int ldy, int rows, bool accumulate, const Launch& L) {
  if (rows <= 16 && (K % 64) == 0 && (ldx % 2) == 0 && (reinterpret_cast<uintptr_t>(x) % 8) == 0)
    gemm_fp4_skinny_cfg(pick_config(opts(L).tuning, 1, N, K, rows), x, ldx, Q, S, RS, N, K, y, ldy, rows, accumulate,
                        L);
  else if (rows > 16 && tc_fits(x, ldx, K))
    gemm_fp4_tc(x, ldx, Q, S, RS, N, K, y, ldy, rows, accumulate, L);
  else
    gemm_fp4_mma(x, ldx, Q, S, RS, N, K, y, ldy, rows, accumulate, L.st);
}

bool gemm_skinny_takes(const float* x, int ldx, const bf16* W, int K, const Launch& L) {
  return !opts(L).row_gemms && skinny_fits(x, ldx, W, K);
}

void gemm(const float* x, int ldx, const bf16* W, int N, int K, float* y, int ldy, int rows, bool accumulate,
          const Launch& L) {
  if (K <= 0 || (K % 8) != 0)
    throw std::logic_error("CUDA bf16 GEMM requires K to be a positive multiple of 8, got " + std::to_string(K));
  const bool row_path = opts(L).row_gemms, skinny = gemm_skinny_takes(x, ldx, W, K, L);
  if (rows > 16 && L.round_rows) {
    // Every tile of 16 rows the 1..16-row kernel's arithmetic, the weights read once (a round's: a linear's bf16
    // weights, regions/linear.cpp, and a head's bf16 rows, head_gemm; numerics.md R, C).
    // A round's of more than 64 rows (DSpine's walk) in one launch, each 64 on the configuration of 64.
    if (rows <= kMtMostRows && skinny) {
      gemm_skinny_mt_cfg(pick_config(opts(L).tuning, kFmtBf16Rows, N, K, std::min(rows, 64)), x, ldx, W, N, K, y, ldy,
                         rows, accumulate, L);
      return;
    }
    // The 1..16-row choice a tile of 16 rows at a time (numerics.md: R, C).
    for (int r0 = 0; r0 < rows; r0 += 16)
      gemm(x + size_t(r0) * ldx, ldx, W, N, K, y + size_t(r0) * ldy, ldy, std::min(16, rows - r0), accumulate, L);
    return;
  }
  if (rows <= 16 && skinny) gemm_skinny(x, ldx, W, N, K, y, ldy, rows, accumulate, L);
  else if (rows <= 16 || row_path || (ldx % 4) != 0 || (reinterpret_cast<uintptr_t>(x) % 16) != 0)
    gemm_rows(x, ldx, W, N, K, y, ldy, rows, accumulate, L.st);
  else if (tc_fits(x, ldx, K)) gemm_tc(x, ldx, W, N, K, y, ldy, rows, accumulate, L);
  else gemm_mma(x, ldx, W, N, K, y, ldy, rows, accumulate, L.st);
}

}  // namespace flyx::cuda
