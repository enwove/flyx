// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// NVFP4 experts in prompt passes of more than 16 rows with NVFP4 inputs (option moe_nvfp4=2) on the block-scaled FP4
// tensor cores of sm_120a: mma.sync m16n8k64 kind::mxf4nvf4, a ue4m3 scale per 16 values of A and of B, float32
// accumulation.  Built for sm_120a only (flyx_cuda_sm120a); other devices keep bf16 inputs (moe.cu, moe_nvfp4=1).
//
// The tiles follow gemm_w4a4.cu's (swizzled 64-byte rows through cp.async, ldmatrix operands, scale registers per
// 64-value step), over a task's routed rows of one expert (moe.cu's group_tasks).  The inputs' two FP4 terms, and a
// weight fragment taking both into one float32 chain, are Basalt's (src/prefill/moe_fp4.cu, MIT, Copyright (c) 2026
// Jesús Gulfo): a row rounded to NVFP4, then what that leaves rounded again under the same row scale.
#include <cstdlib>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/kernels.cuh"

namespace flyx::cuda {
namespace {

constexpr int kRows = kMoeA4Rows;         // a task's rows (routed pairs of one expert)
constexpr int kBN = 256;                  // weight rows a block: 8 warps of 32 (paired: 128 gate rows, their up rows)
constexpr int kWarps = 8, kThreads = 32 * kWarps;
constexpr int kKB = 64;                   // bytes of K a row and stage: 128 values, two 64-value MMA steps
constexpr int kStages = 3;

template <int TERMS>
struct Smem {
  uint8_t a[kStages][TERMS][kRows][kKB];
  uint8_t b[kStages][kBN][kKB];
  uint8_t sa[kStages][TERMS][kRows][kKB / 8];
  uint8_t sb[kStages][kBN][kKB / 8];
  int pid[kRows];
  int row[kRows];  // the planes' row of each (-1: none)
};

// The 16-byte chunk c of tile row r at chunk c ^ ((r >> 1) & 3): the 8 rows an ldmatrix phase reads hit 8 bank groups.
__device__ __forceinline__ int swz(int r, int c) { return (c ^ ((r >> 1) & 3)) << 4; }

__device__ __forceinline__ void mma_fp4(float* c, const uint32_t* a, const uint32_t* b, uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "h"(uint16_t(0)),
        "h"(uint16_t(0)), "r"(sfb), "h"(uint16_t(0)), "h"(uint16_t(0)));
}

// moe.cu's SiTU, the same expression (the same bits).
__device__ __forceinline__ float situ_of(float g, float u, float beta, float linear_beta) {
  if (beta > 0.f) {
    const float act = beta * tanhf(g / beta) * sigm(g);
    const float lin = linear_beta > 0.f ? (linear_beta * tanhf(u / linear_beta)) : u;
    return act * lin;
  }
  return silu(g) * u;
}

__device__ __forceinline__ float e2m1_value(uint8_t c) {
  constexpr float kMag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  const float m = kMag[c & 7];
  return (c & 8) ? -m : m;
}

// One row a warp: the row scale gs = 6 * 448 / max|x|, then per 16 values the e4m3 scale and the
// nearest e2m1 codes of x gs / scale (quantize_rows_nvfp4's first term, bit for bit); TERMS 2: the rest x gs - c scale
// in float32, its own e4m3 scale (largest |rest| / 6) and nearest codes.  Planes: codes [TERMS][rows][K/2], scales
// [TERMS][rows][K/16], inv [rows] = 1 / gs.
template <int TERMS>
__global__ void __launch_bounds__(128) k_moe_quant_a4(const float* x, int ldx, int rows, int K, uint8_t* __restrict__ q,
                                                     uint8_t* __restrict__ s, float* __restrict__ inv) {
  pdl_trigger();
  pdl_wait();  // x: the kernel before
  const int lane = threadIdx.x & 31, r = int(blockIdx.x) * 4 + int(threadIdx.x >> 5);  // a warp a row
  if (r >= rows) return;
  const float* xr = x + size_t(r) * ldx;
  const bool vec = (reinterpret_cast<uintptr_t>(xr) & 15) == 0;
  float amax = 0.f;
  if (vec) {
    for (int i = lane; i < K / 4; i += 32) {
      const float4 f = reinterpret_cast<const float4*>(xr)[i];
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
    }
  } else {
    for (int i = lane; i < K; i += 32) amax = fmaxf(amax, fabsf(xr[i]));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  const float gs = amax > 0.f ? __fdiv_rn(kNvfp4RowRange, amax) : 1.f;
  if (lane == 0) inv[r] = __fdiv_rn(1.f, gs);
  for (int b = lane; b < K / 16; b += 32) {
    float v[16], bmax = 0.f;
    if (vec) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float4 f = *reinterpret_cast<const float4*>(xr + 16 * b + 4 * c);
        v[4 * c] = f.x, v[4 * c + 1] = f.y, v[4 * c + 2] = f.z, v[4 * c + 3] = f.w;
      }
    } else {
#pragma unroll
      for (int e = 0; e < 16; ++e) v[e] = xr[16 * b + e];
    }
#pragma unroll
    for (int e = 0; e < 16; ++e) bmax = fmaxf(bmax, fabsf(v[e]));
    const uint8_t sc = nvfp4_block_scale(bmax, gs);
    const float sv = e4m3_to_float(sc), f = sv > 0.f ? __fdiv_rn(gs, sv) : 0.f;
    uint8_t c1[16];
#pragma unroll
    for (int e = 0; e < 16; ++e) c1[e] = e2m1_nearest(__fmul_rn(v[e], f));
    uint32_t lo = 0, hi = 0;
#pragma unroll
    for (int e = 0; e < 8; ++e) lo |= uint32_t(c1[e]) << (4 * e), hi |= uint32_t(c1[8 + e]) << (4 * e);
    *reinterpret_cast<uint2*>(q + size_t(r) * (K / 2) + 8 * b) = make_uint2(lo, hi);
    s[size_t(r) * (K / 16) + b] = sc;
    if constexpr (TERMS == 2) {
      float rest[16], rmax = 0.f;
#pragma unroll
      for (int e = 0; e < 16; ++e) {
        rest[e] = __fsub_rn(__fmul_rn(v[e], gs), __fmul_rn(e2m1_value(c1[e]), sv));
        rmax = fmaxf(rmax, fabsf(rest[e]));
      }
      const uint8_t sc2 = nvfp4_block_scale(rmax, 1.f);
      const float sv2 = e4m3_to_float(sc2), f2 = sv2 > 0.f ? __fdiv_rn(1.f, sv2) : 0.f;
      uint32_t lo2 = 0, hi2 = 0;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        lo2 |= uint32_t(e2m1_nearest(__fmul_rn(rest[e], f2))) << (4 * e);
        hi2 |= uint32_t(e2m1_nearest(__fmul_rn(rest[8 + e], f2))) << (4 * e);
      }
      *reinterpret_cast<uint2*>(q + (size_t(rows) + r) * (K / 2) + 8 * b) = make_uint2(lo2, hi2);
      s[(size_t(rows) + r) * (K / 16) + b] = sc2;
    }
  }
}

// A task's up to 64 routed rows of one expert against 256 weight rows (8 warps of 32; PAIRED: the block's 128 gate
// rows and the same 128 up rows, 16 of each a warp, so 128 outputs), K in stages of 128 values.  Every output adds
// its 64-value steps in ascending K, each step the first term's product then the second's, into one float32 sum;
// then the expert's and the row's scales.  A row's bits depend on its inputs, the weights and K only (numerics
// classes R and K).  Rows: the planes' row of a pair (gate|up: its token row, down: the
// pair).  K % 128 == 0.
template <int TERMS, bool PAIRED>
__global__ void __launch_bounds__(kThreads, 1)
    k_moe_w4a4_tiles(const uint8_t* Aq, const uint8_t* As, const float* Ar, int a_rows,
                     const uint8_t* __restrict__ Q, const uint8_t* __restrict__ S, const float* __restrict__ RS,
                     int N_exp, int I_or_H, int K, const MoeTask* tasks, const int* n_tasks, const int* pairs,
                     int pairs_a_row, float situ_beta, float situ_linear_beta, float* __restrict__ out, int ld_out,
                     int fuse, const uint8_t* __restrict__ Q_up, const uint8_t* __restrict__ S_up,
                     const float* __restrict__ RS_up) {
  pdl_trigger();
  pdl_wait();  // the planes, the experts and the tasks: the kernels before
  const int task = int(blockIdx.y);
  if (task >= *n_tasks) return;
  const MoeTask tk = tasks[task];
  const int e = tk.expert, nb = tk.nb;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<Smem<TERMS>*>(smem_raw);
  const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5, g = lane >> 2, t4 = lane & 3;
  if (tid < kRows) {
    const int pid = tid < nb ? pairs[tk.p0 + tid] : -1;
    sm.pid[tid] = pid;
    sm.row[tid] = pid < 0 ? -1 : pid / pairs_a_row;
  }
  __syncthreads();

  const int N_work = PAIRED ? I_or_H : N_exp;
  const int n0 = int(blockIdx.x) * (PAIRED ? kBN / 2 : kBN);      // the block's first output column
  const int w0 = PAIRED ? 16 * warp : 32 * warp;                  // the warp's first output column in the block
  const bool live = n0 + w0 < N_work;
  const int RB = K / 2, KS = K / 16, ktiles = K / (2 * kKB);
  const int slices = (nb + 15) >> 4;
  const size_t plane_q = size_t(a_rows) * RB, plane_s = size_t(a_rows) * KS;

  auto a_row = [&](int r) { return sm.row[r]; };
  // Weight row of the block's B row br, and whether its output column is real.
  auto b_row = [&](int br, bool* ok) {
    const int oc = n0 + (PAIRED ? (br & (kBN / 2 - 1)) : br);
    const int col = (PAIRED && !Q_up && br >= kBN / 2) ? I_or_H + oc : oc;
    *ok = oc < N_work && col < N_exp;
    return size_t(e) * N_exp + min(col, N_exp - 1);
  };
  auto load_stage = [&](int st, int kt) {
    for (int idx = tid; idx < TERMS * kRows * 4; idx += kThreads) {  // A codes: rows x 4 chunks a term
      const int t = idx / (kRows * 4), r = (idx >> 2) & (kRows - 1), c = idx & 3, ar = a_row(r);
      const uint8_t* src = ar >= 0 ? Aq + t * plane_q + size_t(ar) * RB + kt * kKB + 16 * c : Aq;
      cp_async16(&sm.a[st][t][r][swz(r, c)], src, ar >= 0);
    }
    for (int idx = tid; idx < kBN * 4; idx += kThreads) {  // B codes
      const int br = idx >> 2, c = idx & 3;
      const bool is_up = PAIRED && Q_up && br >= kBN / 2;
      bool ok;
      const size_t wr = b_row(br, &ok);
      const uint8_t* base_q = is_up ? Q_up : Q;
      cp_async16(&sm.b[st][br][swz(br, c)], ok ? base_q + wr * RB + kt * kKB + 16 * c : base_q, ok);
    }
    for (int idx = tid; idx < TERMS * kRows + kBN; idx += kThreads) {  // the scales: 8 bytes a row
      if (idx < TERMS * kRows) {
        const int t = idx / kRows, r = idx & (kRows - 1), ar = a_row(r);
        cp_async8(&sm.sa[st][t][r][0], ar >= 0 ? As + t * plane_s + size_t(ar) * KS + kt * (kKB / 8) : As, ar >= 0);
      } else {
        const int br = idx - TERMS * kRows;
        const bool is_up = PAIRED && Q_up && br >= kBN / 2;
        bool ok;
        const size_t wr = b_row(br, &ok);
        const uint8_t* base_s = is_up ? S_up : S;
        cp_async8(&sm.sb[st][br][0], ok ? base_s + wr * KS + kt * (kKB / 8) : base_s, ok);
      }
    }
  };

  float acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[mi][i][0] = acc[mi][i][1] = acc[mi][i][2] = acc[mi][i][3] = 0.f;
  // The warp's two pairs of 8-row B tiles (an ldmatrix x4 each): paired, its 16 gate rows and their 16 up rows.
  const int bt[2] = {PAIRED ? w0 : w0, PAIRED ? kBN / 2 + w0 : w0 + 16};

#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (s < ktiles) load_stage(s, s);
    cp_async_commit();
  }
  for (int kt = 0; kt < ktiles; ++kt) {
    const int st = kt % kStages;
    cp_async_wait<kStages - 2>();
    __syncthreads();
    {
      const int nk = kt + kStages - 1;
      if (nk < ktiles) load_stage(nk % kStages, nk);
      cp_async_commit();
    }
    if (!live) continue;
#pragma unroll
    for (int ks = 0; ks < kKB / 32; ++ks) {  // the stage's 64-value steps, in order
      uint32_t bf[4][2], sfb[4];
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int r = bt[p] + (lane & 7) + 8 * (lane >> 4), c = 2 * ks + ((lane >> 3) & 1);
        uint32_t b4[4];
        ldmatrix_x4(b4, &sm.b[st][r][swz(r, c)]);
        bf[2 * p][0] = b4[0], bf[2 * p][1] = b4[1], bf[2 * p + 1][0] = b4[2], bf[2 * p + 1][1] = b4[3];
      }
#pragma unroll
      for (int i = 0; i < 4; ++i)
        sfb[i] = *reinterpret_cast<const uint32_t*>(&sm.sb[st][bt[i >> 1] + 8 * (i & 1) + g][4 * ks]);
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi >= slices) break;
        uint32_t af[TERMS][4], sfa[TERMS];
#pragma unroll
        for (int t = 0; t < TERMS; ++t) {
          const int r = mi * 16 + (lane & 15), c = 2 * ks + (lane >> 4);
          ldmatrix_x4(af[t], &sm.a[st][t][r][swz(r, c)]);
          sfa[t] = *reinterpret_cast<const uint32_t*>(&sm.sa[st][t][mi * 16 + g + 8 * (lane & 1)][4 * ks]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
          for (int t = 0; t < TERMS; ++t) mma_fp4(acc[mi][i], af[t], bf[i], sfa[t], sfb[i]);
      }
    }
  }
  cp_async_wait<0>();
  if (!live) return;
  const float rs_g = RS ? RS[e] : 1.f;
  const float rs_u = Q_up ? (RS_up ? RS_up[e] : 1.f) : rs_g;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    if (mi >= slices) break;
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int r = mi * 16 + g + 8 * hr;
      if (r >= nb) continue;
      const float ar = Ar[a_row(r)];
      float* o = out + size_t(sm.pid[r]) * ld_out;
#pragma unroll
      for (int i = 0; i < (PAIRED ? 2 : 4); ++i)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int col = n0 + w0 + 8 * i + 2 * t4 + c;
          if (col >= N_work) continue;
          const float v = acc[mi][i][2 * hr + c] * rs_g * ar;
          if constexpr (PAIRED) {
            const float u = acc[mi][i + 2][2 * hr + c] * rs_u * ar;
            if (fuse) {
              o[col] = situ_of(v, u, situ_beta, situ_linear_beta);
            } else {
              o[col] = v;
              o[col + I_or_H] = u;
            }
          } else {
            o[col] = v;
          }
        }
    }
  }
}

template <int TERMS, bool PAIRED>
bool prepare_one() {
  cudaFuncAttributes a{};
  const bool image = cudaFuncGetAttributes(&a, k_moe_w4a4_tiles<TERMS, PAIRED>) == cudaSuccess;
  cudaGetLastError();
  return image && cudaFuncSetAttribute(k_moe_w4a4_tiles<TERMS, PAIRED>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       int(sizeof(Smem<TERMS>))) == cudaSuccess;
}

template <int TERMS>
void launch_terms(bool paired, bool is_down, const uint8_t* q, const uint8_t* s, const float* inv, int a_rows,
                  const ExpertMat& W, int I_or_H, int K, int top_k, float beta, float lbeta, bool fuse, float* out,
                  int ld_out, const MoeScratch* sc, int max_tiles, const Launch& L, const ExpertMat* W_up) {
  const int N_work = paired ? I_or_H : W.N;
  const dim3 grid(ceil_div(N_work, paired ? kBN / 2 : kBN), max_tiles);
  const size_t smem = sizeof(Smem<TERMS>);
  const uint8_t* q_up = W_up ? W_up->q : nullptr;
  const uint8_t* s_up = W_up ? W_up->s : nullptr;
  const float* rs_up = W_up ? W_up->rs : nullptr;
  auto go = [&](auto kernel) {
    launch_dependent_smem(kernel, grid, dim3(kThreads), smem, L, q, s, inv, a_rows, W.q, W.s, W.rs, W.N, I_or_H, K,
                          sc->tasks, sc->n_tasks, sc->pairs, is_down ? 1 : top_k, beta, lbeta, out, ld_out,
                          int(fuse), q_up, s_up, rs_up);
  };
  if (paired) go(k_moe_w4a4_tiles<TERMS, true>);
  else go(k_moe_w4a4_tiles<TERMS, false>);
}

}  // namespace

bool moe_w4a4_supported() {
  static const bool ok = [] {
    int dev = 0, major = 0, minor = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    return major == 12 && minor == 0 && prepare_one<kMoeA4Terms, true>() && prepare_one<kMoeA4Terms, false>();
  }();
  return ok;
}

size_t moe_a4_bytes(int rows, int K) {
  const size_t codes = size_t(kMoeA4Terms) * rows * (K / 2), scales = size_t(kMoeA4Terms) * rows * (K / 16);
  return (codes + 255) / 256 * 256 + (scales + 255) / 256 * 256 + size_t(rows) * sizeof(float);
}

void moe_quant_a4(const float* x, int ldx, int rows, int K, uint8_t* planes, const Launch& L) {
  const size_t codes = size_t(kMoeA4Terms) * rows * (K / 2), scales = size_t(kMoeA4Terms) * rows * (K / 16);
  uint8_t* s = planes + (codes + 255) / 256 * 256;
  float* inv = reinterpret_cast<float*>(s + (scales + 255) / 256 * 256);
  launch_dependent(k_moe_quant_a4<kMoeA4Terms>, dim3(ceil_div(rows, 4)), dim3(128), L, x, ldx, rows, K, planes, s,
                   inv);
}

void moe_w4a4(bool paired, bool is_down, const uint8_t* planes, int a_rows, const ExpertMat& W, int I_or_H, int K,
              int top_k, float situ_beta, float situ_linear_beta, bool fuse, float* out, int ld_out,
              const MoeScratch* sc, int max_tiles, const Launch& L, const ExpertMat* W_up) {
  const size_t codes = size_t(kMoeA4Terms) * a_rows * (K / 2), scales = size_t(kMoeA4Terms) * a_rows * (K / 16);
  const uint8_t* s = planes + (codes + 255) / 256 * 256;
  const float* inv = reinterpret_cast<const float*>(s + (scales + 255) / 256 * 256);
  launch_terms<kMoeA4Terms>(paired, is_down, planes, s, inv, a_rows, W, I_or_H, K, top_k, situ_beta, situ_linear_beta,
                            fuse, out, ld_out, sc, max_tiles, L, W_up);
}

}  // namespace flyx::cuda
