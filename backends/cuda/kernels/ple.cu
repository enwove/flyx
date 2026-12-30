// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/hc_prefill_fast.cuh"
#include "backends/cuda/kernels/launchers/hyper_connection.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {
namespace ggml {
#define GGML_COMMON_IMPL_CUDA
#include "ggml/ggml-common.h"
}  // namespace ggml

namespace {

// The rows' ids.  ask.to: in one block, which rings once every id is in host memory.
__global__ void hash_rows(flyx_ple_block b, PleWindow w, const int* tokens, int* ids, int rows, const DevParams* p,
                          const TreeRows* tree, PleAsk ask) {
  pdl_wait();
  pdl_trigger();
  const int heads = (b.ngram - 1) * b.heads_per_order;
  const int width = b.streams * b.hidden, hist = (b.taps - 1) * b.dilation;
  const float* old = w.win + size_t(slot_of(p, kSlotCur)) * w.w_stride;
  for (size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x; k < size_t(rows) * heads;
       k += size_t(gridDim.x) * blockDim.x) {
    const int r = int(k / heads), head = int(k % heads), depth = tree_depth(tree, r);
    const int tok0 = tokens ? tokens[r] : p->anchor;
    uint64_t hash = uint64_t(tok0) * b.multipliers[0];
    bool ended = false;
    for (int i = 1; i <= head / b.heads_per_order + 1; ++i) {
      const int at = depth - i;
      int id = b.eos;
      if (!ended && p->position + at >= 0)
        id = at < 0 ? __float_as_int(old[size_t(hist + at) * (width + 1) + width]) : tokens[tree_row(tree, r, at)];
      ended = ended || id == b.eos;
      hash ^= uint64_t(id) * b.multipliers[i];
    }
    ids[k] = int(b.offsets[head] + hash % b.moduli[head]);
  }
  if (!ask.to) return;
  __threadfence_system();  // each thread's ids reach the host before the word that says they are there
  __syncthreads();
  if (threadIdx.x) return;
  ask.to->answered = 0;
  __threadfence_system();
  ask.to->asked = uint32_t(rows) | (ask.last ? kPleLastAsk : 0u);
}

// Holds the stream until the host has answered, for `ns` at most; the last such kernel says that it has not.
__global__ void await_rows(PleHandover* h, unsigned long long ns, bool last) {
  const unsigned long long since = global_ns();
  while (!h->answered) {
    if (global_ns() - since >= ns) {
      if (last) h->late = 1;
      return;
    }
    __nanosleep(256);
  }
}

__device__ __forceinline__ uint16_t load_u16_unaligned(const uint8_t* p) {
  return static_cast<uint16_t>(uint32_t(p[0]) | (uint32_t(p[1]) << 8));
}

__device__ __forceinline__ uint32_t load_u32_unaligned(const uint8_t* p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

// Byte-safe scalar unpack for decode_rows_scalar fallback (arbitrary width or byte alignment, 0-ULP identical to
// decode_rows_warp).
__device__ float unpack(const uint8_t* src, int dtype, int d, float scale) {
  if (dtype == FLYX_DT_F32) return __uint_as_float(load_u32_unaligned(src + size_t(d) * 4));
  if (dtype == FLYX_DT_F16) return __half2float(__ushort_as_half(load_u16_unaligned(src + size_t(d) * 2)));
  if (dtype == FLYX_DT_BF16) {
    const uint16_t raw = load_u16_unaligned(src + size_t(d) * 2);
    return __bfloat162float(*reinterpret_cast<const bf16*>(&raw));
  }
  if (dtype == FLYX_DT_F8E4M3) return e4m3_to_float(src[d]) * scale;
  const int lane = d % 32;
  const bool q8 = dtype == FLYX_DT_GGML_Q8_0, q5 = dtype == FLYX_DT_GGML_Q5_0;
  const bool q5_1 = dtype == FLYX_DT_GGML_Q5_1, q4_1 = dtype == FLYX_DT_GGML_Q4_1;
  src += size_t(d / 32) * (q8 ? 34 : q5 ? 22 : q5_1 ? 24 : q4_1 ? 20 : 18);
  const float delta = __half2float(__ushort_as_half(load_u16_unaligned(src)));
  if (q8) return delta * static_cast<int8_t>(src[2 + lane]);
  if (q5_1 || q4_1) {  // a step and a minimum (unsloth's Qwen4 UD-Q5_K_* tables are Q5_1): delta * q + min
    const float min_v = __half2float(__ushort_as_half(load_u16_unaligned(src + 2)));
    const uint8_t packed = src[(q5_1 ? 8 : 4) + lane % 16];
    const int low = lane < 16 ? packed & 15 : packed >> 4;
    const int high = q5_1 ? ((src[4 + lane / 8] >> (lane % 8)) & 1) << 4 : 0;
    return delta * float(low + high) + min_v;
  }
  const uint8_t packed = src[(q5 ? 6 : 2) + lane % 16];
  const int low = lane < 16 ? packed & 15 : packed >> 4;
  if (dtype == FLYX_DT_GGML_IQ4_NL) return delta * ggml::kvalues_iq4nl[low];
  const int high = q5 ? ((src[2 + lane / 8] >> (lane % 8)) & 1) << 4 : 0;
  return delta * (low + high - (q5 ? 16 : 8));
}

// Warp-per-32-value-block coalesced decode (width % 32 == 0): lane 0 reads ids[slot] once, and for GGML block dtypes
// lanes 0..(blk_bytes/2 - 1) issue a single coalesced uint16_t warp load covering the entire 18..34 byte block from
// mapped host RAM or VRAM, broadcasting delta/min/qh/qs via __shfl_sync with 0 redundant PCIe metadata reads and
// 0-ULP bit-identical float32 output to scalar unpack().
__global__ void decode_rows_warp(const uint8_t* table, size_t stride, int dtype, int width, const int* ids, int count,
                                 float* out, float scale) {
  pdl_wait();
  pdl_trigger();
  const int lane = threadIdx.x & 31;
  const int nblks = width >> 5;
  const size_t total_blks = size_t(count) * size_t(nblks);
  const size_t warp_id = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const size_t warp_stride = (size_t(gridDim.x) * blockDim.x) >> 5;

  for (size_t blk_idx = warp_id; blk_idx < total_blks; blk_idx += warp_stride) {
    const int slot = int(blk_idx / size_t(nblks));
    const int b = int(blk_idx - size_t(slot) * size_t(nblks));
    const int row = ids ? __shfl_sync(0xffffffffu, lane == 0 ? ids[slot] : 0, 0) : slot;
    const uint8_t* row_ptr = table + size_t(row) * stride;
    float val;
    if (dtype == FLYX_DT_F32) {
      val = reinterpret_cast<const float*>(row_ptr)[b * 32 + lane];
    } else if (dtype == FLYX_DT_F16) {
      val = __half2float(reinterpret_cast<const __half*>(row_ptr)[b * 32 + lane]);
    } else if (dtype == FLYX_DT_BF16) {
      val = __bfloat162float(reinterpret_cast<const bf16*>(row_ptr)[b * 32 + lane]);
    } else if (dtype == FLYX_DT_F8E4M3) {
      val = e4m3_to_float(row_ptr[b * 32 + lane]) * scale;
    } else {
      const bool q8 = dtype == FLYX_DT_GGML_Q8_0, q5 = dtype == FLYX_DT_GGML_Q5_0;
      const bool q5_1 = dtype == FLYX_DT_GGML_Q5_1, q4_1 = dtype == FLYX_DT_GGML_Q4_1;
      const int blk_bytes = q8 ? 34 : q5 ? 22 : q5_1 ? 24 : q4_1 ? 20 : 18;
      const int n_u16 = blk_bytes >> 1;
      const uint16_t* blk16 = reinterpret_cast<const uint16_t*>(row_ptr + size_t(b) * size_t(blk_bytes));
      const uint32_t word = lane < n_u16 ? uint32_t(blk16[lane]) : 0u;
      const float delta = __half2float(__ushort_as_half(uint16_t(__shfl_sync(0xffffffffu, word, 0))));
      if (q8) {
        const uint32_t pair = __shfl_sync(0xffffffffu, word, 1 + (lane >> 1));
        const int8_t q = static_cast<int8_t>(static_cast<uint8_t>((pair >> ((lane & 1) << 3)) & 0xffu));
        val = delta * q;
      } else if (q5_1 || q4_1) {
        const float min_v = __half2float(__ushort_as_half(uint16_t(__shfl_sync(0xffffffffu, word, 1))));
        const int qs_off = q5_1 ? 4 : 2;
        const int qi = lane & 15;
        const uint32_t pair = __shfl_sync(0xffffffffu, word, qs_off + (qi >> 1));
        const uint32_t packed = (pair >> ((qi & 1) << 3)) & 0xffu;
        const int low = lane < 16 ? int(packed & 15u) : int(packed >> 4);
        int high = 0;
        if (q5_1) {
          const uint32_t qh = __shfl_sync(0xffffffffu, word, 2 + (lane >> 4));
          high = int((qh >> (lane & 15)) & 1u) << 4;
        }
        val = delta * float(low + high) + min_v;
      } else {
        const int qs_off = q5 ? 3 : 1;
        const int qi = lane & 15;
        const uint32_t pair = __shfl_sync(0xffffffffu, word, qs_off + (qi >> 1));
        const uint32_t packed = (pair >> ((qi & 1) << 3)) & 0xffu;
        const int low = lane < 16 ? int(packed & 15u) : int(packed >> 4);
        if (dtype == FLYX_DT_GGML_IQ4_NL) {
          val = delta * ggml::kvalues_iq4nl[low];
        } else {
          int high = 0;
          if (q5) {
            const uint32_t qh = __shfl_sync(0xffffffffu, word, 1 + (lane >> 4));
            high = int((qh >> (lane & 15)) & 1u) << 4;
          }
          val = delta * (low + high - (q5 ? 16 : 8));
        }
      }
    }
    out[blk_idx * 32 + lane] = val;
  }
}

__global__ void decode_rows_scalar(const uint8_t* table, size_t stride, int dtype, int width, const int* ids, int count,
                                   float* out, float scale) {
  pdl_wait();
  pdl_trigger();
  for (size_t at = size_t(blockIdx.x) * blockDim.x + threadIdx.x; at < size_t(count) * width;
       at += size_t(gridDim.x) * blockDim.x) {
    const int slot = int(at / width);
    out[at] = unpack(table + size_t(ids ? ids[slot] : slot) * stride, dtype, int(at % width), scale);
  }
}

__global__ void gates(const float* k, const float* q, const float* v, int h, int streams, float* y) {
  pdl_wait();
  pdl_trigger();
  const int r = blockIdx.y, c = blockIdx.x;
  const size_t off = (size_t(r) * streams + c) * h;
  float total = 0;
  for (int i = threadIdx.x; i < h; i += blockDim.x) total += k[off + i] * q[off + i];
  float a = block_sum(total) * rsqrtf(float(h));
  if (a != 0.f) a = copysignf(sqrtf(fmaxf(fabsf(a), 1e-6f)), a);
  const float scale = 1.f / (1.f + expf(-a));
  for (int i = threadIdx.x; i < h; i += blockDim.x) y[off + i] = scale * v[size_t(r) * h + i];
}

__device__ __forceinline__ float wide_value(const float* p) { return *p; }
__device__ __forceinline__ float wide_value(const bf16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ void wide_store(float* p, float v) { *p = v; }
__device__ __forceinline__ void wide_store(bf16* p, float v) { *p = __float2bfloat16_rn(v); }

// WideT: float32 streams, or a fused prefill pass's bf16 ones (ple_convolve_bf16): wide + (y + silu(sum)) in float32,
// stored once (bf16: rounded to nearest).
template <class WideT>
__global__ void convolve(flyx_ple_block b, PleWindow w, const float* weights, const float* y, float* u, WideT* wide,
                         const int* tokens, const DevParams* p, const TreeRows* tree, bool round) {
  pdl_wait();
  pdl_trigger();
  const int d = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y, W = b.hidden * b.streams, S = W + 1;
  if (d > W) return;
  const int depth = tree_depth(tree, r), hist = (b.taps - 1) * b.dilation;
  const float* old = w.win + size_t(slot_of(p, kSlotCur)) * w.w_stride;
  const float val = d == W ? __int_as_float(tokens[r]) : u[size_t(r) * S + d];
  if (d == W)
    u[size_t(r) * S + d] = val;
  else {
    float sum = 0;
    for (int tap = 0; tap < b.taps; ++tap) {
      const int at = depth - hist + tap * b.dilation;
      const float v = at < 0 ? old[size_t(hist + at) * S + d] : u[size_t(tree_row(tree, r, at)) * S + d];
      sum += weights[size_t(d) * b.taps + tap] * v;
    }
    WideT* dst = wide + size_t(r) * W + d;
    wide_store(dst, wide_value(dst) + (y[size_t(r) * W + d] + silu(sum)));
  }
  if (round && !p->stopped) w.replay[size_t(replay_slot_of(p, kSlotCur)) * w.r_stride + size_t(r) * S + d] = val;
}

// Each lane owns one channel. Ascending destinations preserve the input when prefill updates its slot in place.
__global__ void save_window(PleWindow w, const float* u, int stride, int hist, int n, int sel, const DevParams* p,
                            bool round) {
  pdl_wait();
  pdl_trigger();
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= stride || (round && p->stopped)) return;
  float* dst = w.win + size_t(slot_of(p, sel)) * w.w_stride;
  const float* old = w.win + size_t(slot_of(p, kSlotCur)) * w.w_stride;
  for (int k = 0; k < hist; ++k) {
    const int row = n - hist + k;
    dst[size_t(k) * stride + d] = row < 0 ? old[size_t(hist + row) * stride + d] : u[size_t(row) * stride + d];
  }
}

__global__ void compact_replay(PleWindow w, int channels, const DevParams* p, const TreeRows* tree) {
  pdl_wait();
  pdl_trigger();
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= channels || !tree_on(tree) || p->noop) return;
  float* row = w.replay + size_t(replay_slot_of(p, kSlotLast)) * w.r_stride + d;
  for (int j = 0; j <= tree->n_taken; ++j) row[size_t(j) * channels] = row[size_t(tree->taken[j]) * channels];
}
}  // namespace

void ple_hash(flyx_ple_block b, PleWindow w, const int* tokens, int* ids, int rows, const DevParams* p,
              const TreeRows* tree, cudaStream_t st, const Launch* L, PleAsk ask) {
  if (!tokens && rows != 1) throw std::logic_error("ple_hash: null tokens requires rows == 1");
  const int heads = (b.ngram - 1) * b.heads_per_order;
  if (rows <= 0 || heads <= 0) return;
  const size_t blocks = ask.to ? 1 : std::min<size_t>(65535, (size_t(rows) * heads + 255) / 256);
  launch_dependent_if(L && pdl_on(*L), hash_rows, dim3(unsigned(blocks)), dim3(256), 0, -1, st, b, w, tokens, ids,
                      rows, p, tree, ask);
}

void ple_await(PleHandover* h, cudaStream_t st, unsigned long long ns) {
  for (int k = 1; k <= kPleWaits; ++k) await_rows<<<1, 1, 0, st>>>(h, ns / kPleWaits, k == kPleWaits);
}

void ple_decode(const uint8_t* table, size_t stride, int dtype, int width, const int* ids, int count, float* out,
                cudaStream_t st, float scale, const Launch* L) {
  if (count <= 0 || width <= 0) return;
  const bool dep = L && pdl_on(*L);
  const uintptr_t addr = reinterpret_cast<uintptr_t>(table);
  const bool aligned = dtype == FLYX_DT_F8E4M3 ? true
                       : dtype == FLYX_DT_F32  ? ((addr & 3u) == 0 && (stride & 3u) == 0)
                                               : ((addr & 1u) == 0 && (stride & 1u) == 0);
  if ((width & 31) == 0 && aligned) {
    const size_t total_blks = size_t(count) * size_t(width >> 5);
    const int grid = int(std::min<size_t>(65535, (total_blks + 3) / 4));
    launch_dependent_if(dep, decode_rows_warp, dim3(grid), dim3(128), 0, -1, st, table, stride, dtype, width, ids,
                        count, out, scale);
    return;
  }
  const int grid = int(std::min<size_t>(65535, (size_t(count) * size_t(width) + 255) / 256));
  launch_dependent_if(dep, decode_rows_scalar, dim3(grid), dim3(256), 0, -1, st, table, stride, dtype, width, ids,
                      count, out, scale);
}
void ple_gates(const float* k, const float* q, const float* v, int h, int streams, int rows, float* y, cudaStream_t st,
               const Launch* L) {
  if (rows <= 0 || streams <= 0) return;
  launch_dependent_if(L && pdl_on(*L), gates, dim3(streams, rows), dim3(256), 0, -1, st, k, q, v, h, streams, y);
}
void ple_convolve(flyx_ple_block b, PleWindow w, const float* weights, const float* y, float* u, float* wide,
                  const int* tokens, int rows, const DevParams* p, const TreeRows* tree, bool round, int next, int snap,
                  int snap_rows, cudaStream_t st, const Launch* L) {
  if (rows <= 0) return;
  const int stride = b.hidden * b.streams + 1, blocks = (stride + 255) / 256, hist = (b.taps - 1) * b.dilation;
  const bool dep = L && pdl_on(*L);
  launch_dependent_if(dep, convolve<float>, dim3(blocks, rows), dim3(256), 0, -1, st, b, w, weights, y, u, wide,
                      tokens, p, tree, round);
  if (snap >= 0)
    launch_dependent_if(dep, save_window, dim3(blocks), dim3(256), 0, -1, st, w, u, stride, hist, snap_rows, snap, p,
                        false);
  if (next >= 0)
    launch_dependent_if(dep, save_window, dim3(blocks), dim3(256), 0, -1, st, w, u, stride, hist, rows, next, p, round);
}
void ple_convolve_bf16(flyx_ple_block b, PleWindow w, const float* weights, const float* y, float* u, bf16* wide16,
                       const int* tokens, int rows, const DevParams* p, const TreeRows* tree, bool round, int next,
                       int snap, int snap_rows, cudaStream_t st, const Launch* L) {
  if (rows <= 0) return;
  const int stride = b.hidden * b.streams + 1, blocks = (stride + 255) / 256, hist = (b.taps - 1) * b.dilation;
  const bool dep = L && pdl_on(*L);
  launch_dependent_if(dep, convolve<bf16>, dim3(blocks, rows), dim3(256), 0, -1, st, b, w, weights, y, u, wide16,
                      tokens, p, tree, round);
  if (snap >= 0)
    launch_dependent_if(dep, save_window, dim3(blocks), dim3(256), 0, -1, st, w, u, stride, hist, snap_rows, snap, p,
                        false);
  if (next >= 0)
    launch_dependent_if(dep, save_window, dim3(blocks), dim3(256), 0, -1, st, w, u, stride, hist, rows, next, p, round);
}
void ple_compact(PleWindow w, int channels, const DevParams* p, const TreeRows* tree, cudaStream_t st,
                 const Launch* L) {
  if (channels <= 0) return;
  launch_dependent_if(L && pdl_on(*L), compact_replay, dim3((channels + 255) / 256), dim3(256), 0, -1, st, w, channels,
                      p, tree);
}
}  // namespace flyx::cuda
