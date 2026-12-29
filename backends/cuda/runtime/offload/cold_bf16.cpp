// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The hybrid workers' kernel for expert rows held as bfloat16 (kColdBf16Rows) against float32 inputs, in the arithmetic
// of the GPU's round kernels (moe.cu bf16_rows_step, warp_tree_sum): 32 sums, value k in sum (k / 8) % 32 by one fused
// multiply-add after another in ascending k, then the warp's tree over them, then the gain.  Every instruction set and
// every tile of input rows gives the scalar form's bits, which are the GPU's.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <new>
#include <vector>

#include "backends/cuda/runtime/offload/cold_pool.h"
#include "backends/cuda/runtime/offload/cold_rates.h"
#include "backends/cuda/runtime/offload/cold_simd.h"

#ifdef FLYX_COLD_X86
#include <xmmintrin.h>
#endif

namespace flyx::cuda {
namespace {
using cold_simd::Bf16Tiles;
using cold_simd::kMaxTile;

constexpr int kBlock = 256;  // the values the 32 sums take in turn, 8 each

float bf16_value(const uint8_t* row, int k) {
  uint16_t half;
  std::memcpy(&half, row + 2 * size_t(k), 2);
  const uint32_t bits = uint32_t(half) << 16;
  float v;
  std::memcpy(&v, &bits, 4);
  return v;
}

float bf16_dot_scalar(const uint8_t* row, const float* x, int cols) {
  float lane[32]{};
  for (int k = 0; k < cols; ++k) {
    float& sum = lane[(k / 8) % 32];
    sum = std::fma(x[k], bf16_value(row, k), sum);
  }
  for (int step = 1; step < 32; step *= 2)
    for (int l = 0; l < 32; l += 2 * step) lane[l] += lane[l + step];
  return lane[0];
}

template <int M>
void rows_scalar(const uint8_t* row, const uint8_t*, const float* const* in, int cols, float* sums) {
  for (int r = 0; r < M; ++r) sums[r] = bf16_dot_scalar(row, in[r], cols);
}
constexpr Bf16Tiles kScalar = {rows_scalar<1>, rows_scalar<2>, rows_scalar<3>, rows_scalar<4>,
                               rows_scalar<5>, rows_scalar<6>, rows_scalar<7>, rows_scalar<8>};

// The kernels, and the lanes of their registers (0: the scalar form, whose inputs stay in the row's order).
struct Set {
  const Bf16Tiles* tiles = &kScalar;
  int lanes = 0;
};
Set bf16_set(CpuIsa limit) {
#ifdef FLYX_COLD_X86
  const ColdCpu& cpu = cold_cpu();
  if (limit >= CpuIsa::avx512 && cpu.avx512) return {cold_simd::bf16_avx512(), 16};
  if (limit >= CpuIsa::avx2 && cpu.avx2) return {cold_simd::bf16_avx2(), 8};
#endif
  (void)limit;
  return {};
}

#ifdef FLYX_COLD_X86
// One block's inputs in the order a set's registers take them (cold_bf16_x86.h): a register for each of a group's 8
// steps, whose quarter c holds the lanes c, C + c, 2 C + c and 3 C + c of the group's 4 C.
void pack_block(const float* x, int lanes, float* out) {
  const int quarters = lanes / 4;
  for (int g = 0; g < 32 / lanes; ++g, x += 8 * lanes, out += 8 * lanes)
    for (int c = 0; c < quarters; ++c)
      for (int half = 0; half < 2; ++half) {
        const float* from = x + 8 * c + 4 * half;
        __m128 a = _mm_loadu_ps(from), b = _mm_loadu_ps(from + 8 * quarters), d = _mm_loadu_ps(from + 16 * quarters),
               e = _mm_loadu_ps(from + 24 * quarters);
        _MM_TRANSPOSE4_PS(a, b, d, e);
        float* to = out + size_t(4 * half) * size_t(lanes) + 4 * c;
        _mm_storeu_ps(to, a), _mm_storeu_ps(to + lanes, b);
        _mm_storeu_ps(to + 2 * lanes, d), _mm_storeu_ps(to + 3 * lanes, e);
      }
}
#endif
}  // namespace

void cold_bf16_pack(const float* x, int cols, float* out, CpuIsa limit) {
  const Set set = bf16_set(limit);
  if (set.lanes == 0) {
    std::copy_n(x, cols, out);
    return;
  }
#ifdef FLYX_COLD_X86
  const int whole = cols / kBlock * kBlock;
  for (int k = 0; k < whole; k += kBlock) pack_block(x + k, set.lanes, out + k);
  if (whole < cols) {
    float tail[kBlock];
    std::fill(std::copy_n(x + whole, cols - whole, tail), tail + kBlock, -0.f);
    pack_block(tail, set.lanes, out + whole);
  }
#endif
}

void cold_bf16_project(const uint8_t* rows, size_t stride, int c0, int c1, int cols, const float* const* packed,
                       const int* out_rows, int n_rows, float gain, float* out, size_t ld_out, CpuIsa limit) {
  if (n_rows <= 0 || cols <= 0) return;
  const Set set = bf16_set(limit);
  // A tile's inputs stay in the smallest L1 of current x86 parts (32 KiB) from one weight row to the next.
  constexpr size_t kInputValues = (size_t(32) << 10) / sizeof(float);
  const int most = int(std::clamp<size_t>(kInputValues / cold_bf16_packed_values(cols), 1, kMaxTile));
  const int strip = n_rows > most ? cold_simd::l2_strip_rows(stride) : c1 - c0;
  for (int j0 = c0; j0 < c1; j0 += strip) {
    const int j1 = std::min(c1, j0 + strip);
    for (int r = 0; r < n_rows; r += most) {
      const int n = std::min(most, n_rows - r);
      const cold_simd::Bf16Tile tile = (*set.tiles)[size_t(n - 1)];
      for (int c = j0; c < j1; ++c) {
        float sums[kMaxTile];
        const uint8_t* row = rows + size_t(c) * stride;
        tile(row, row + (c + 1 < j1 ? stride : 0), packed + r, cols, sums);
        for (int i = 0; i < n; ++i) out[size_t(out_rows[r + i]) * ld_out + size_t(c)] = sums[i] * gain;
      }
    }
  }
}

Q4KPanelRates measure_cold_bf16_rates(int threads, CpuIsa limit, size_t stream_bytes) {
  constexpr int kHidden = 2048, kBatch = kMaxTile, kPiece = 32;  // kPiece: the rows a thread takes at a time
  constexpr size_t kRowBytes = size_t(kHidden) * 2;
  const int pieces = std::max(16, int((stream_bytes + kPiece * kRowBytes - 1) / (kPiece * kRowBytes)));
  const int rows = pieces * kPiece;
  std::vector<uint16_t> w;
  std::vector<float> x(size_t(kBatch) * cold_bf16_packed_values(kHidden));
  try {
    w.resize(size_t(rows) * kHidden);
  } catch (const std::bad_alloc&) {
    return {};
  }
  const float* in[kBatch];
  int out_rows[kBatch];
  for (int r = 0; r < kBatch; ++r) {
    float row[kHidden];
    for (int k = 0; k < kHidden; ++k) row[k] = 0.0625f * float(((r * 7 + k) & 15) - 8);
    float* packed = x.data() + size_t(r) * cold_bf16_packed_values(kHidden);
    cold_bf16_pack(row, kHidden, packed, limit);
    in[r] = packed;
    out_rows[r] = r;
  }
  ColdPool pool(std::max(1, threads), 200);
  const auto run = [&](const std::function<void(int)>& fn) {
    if (threads > 1) pool.run(pieces, fn);
    else
      for (int p = 0; p < pieces; ++p) fn(p);
  };
  // Written in parallel, in values that are not zero: every page is the matrix's own.
  run([&](int p) {
    uint16_t* at = w.data() + size_t(p) * kPiece * kHidden;
    for (int k = 0; k < kPiece * kHidden; ++k) at[k] = uint16_t(0x3c00 + ((k + p) & 0x7f));
  });
  return cold_dram_rates(rows, w.size() * 2, kHidden, kBatch, [&](int M, float* y) {
    const auto* bytes = reinterpret_cast<const uint8_t*>(w.data());
    run([&](int p) {
      cold_bf16_project(bytes, kRowBytes, p * kPiece, (p + 1) * kPiece, kHidden, in, out_rows, M, 1.f, y, size_t(rows),
                        limit);
    });
  });
}

}  // namespace flyx::cuda
