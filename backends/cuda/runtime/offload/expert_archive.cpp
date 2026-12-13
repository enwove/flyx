// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/backend.h"

#include "ops/dtype/ref.h"

#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#if defined(_MSC_VER) && !defined(__clang__)
#define FLYX_PACK_AVX2 __declspec(noinline)
#else
#define FLYX_PACK_AVX2 __attribute__((target("avx2")))
#endif
#endif

namespace flyx::cuda {
namespace {

inline void pack_nvfp4_scales4(const uint8_t* d, uint8_t* so) {
  uint32_t dv = 0;
  std::memcpy(&dv, d, 4);
  const uint32_t m = dv & 0x7F7F7F7Fu;
  // Each byte of `m` is in [0x00, 0x7F], so m + 0x01010101u sets bit 7 iff that byte was 0x7F (no cross-byte carry).
  if (((m + 0x01010101u) & 0x80808080u) == 0u) {
    std::memcpy(so, &m, 4);
    return;
  }
  for (int g = 0; g < 4; ++g) {
    if (d[g] == 0xFF) throw std::runtime_error("an NVFP4 scale of 0xFF (no e4m3 holds it)");
    so[g] = d[g] == 0x7F ? 0 : uint8_t(d[g] & 0x7F);
  }
}

void pack_expert_nvfp4_scalar(const uint8_t* in, size_t blocks, uint8_t* qo, uint8_t* so) {
  for (size_t k = 0; k < blocks; ++k, in += 36, qo += 32, so += 4) {
    pack_nvfp4_scales4(in, so);
    const uint8_t* qs = in + 4;
    for (int g = 0; g < 4; ++g) {
      const uint8_t* q = qs + 8 * g;
      uint8_t* dst = qo + 8 * g;
      dst[0] = uint8_t((q[0] & 15) | ((q[1] & 15) << 4));
      dst[1] = uint8_t((q[2] & 15) | ((q[3] & 15) << 4));
      dst[2] = uint8_t((q[4] & 15) | ((q[5] & 15) << 4));
      dst[3] = uint8_t((q[6] & 15) | ((q[7] & 15) << 4));
      dst[4] = uint8_t((q[0] >> 4) | (q[1] & 0xF0));
      dst[5] = uint8_t((q[2] >> 4) | (q[3] & 0xF0));
      dst[6] = uint8_t((q[4] >> 4) | (q[5] & 0xF0));
      dst[7] = uint8_t((q[6] >> 4) | (q[7] & 0xF0));
    }
  }
}

#ifdef FLYX_PACK_AVX2
#ifdef _MSC_VER
#if defined(__clang__)
__attribute__((target("xsave")))
#endif
uint64_t pack_enabled_xstate() {
  return _xgetbv(0);
}
#endif

bool pack_has_avx2() {
#if defined(_MSC_VER)
  int r[4];
  __cpuid(r, 0);
  if (r[0] < 7) return false;
  __cpuidex(r, 1, 0);
  constexpr int flags = (1 << 27) | (1 << 28);
  if ((r[2] & flags) != flags || (pack_enabled_xstate() & 6) != 6) return false;
  __cpuidex(r, 7, 0);
  return (r[1] & (1 << 5)) != 0;
#else
  return __builtin_cpu_supports("avx2");
#endif
}

FLYX_PACK_AVX2 void pack_expert_nvfp4_avx2(const uint8_t* in, size_t blocks, uint8_t* qo, uint8_t* so) {
  const __m256i shuf_even = _mm256_setr_epi8(0, 2, 4, 6, 0, 2, 4, 6, 8, 10, 12, 14, 8, 10, 12, 14,
                                             0, 2, 4, 6, 0, 2, 4, 6, 8, 10, 12, 14, 8, 10, 12, 14);
  const __m256i shuf_odd = _mm256_setr_epi8(1, 3, 5, 7, 1, 3, 5, 7, 9, 11, 13, 15, 9, 11, 13, 15,
                                            1, 3, 5, 7, 1, 3, 5, 7, 9, 11, 13, 15, 9, 11, 13, 15);
  const __m256i mask_0f = _mm256_set1_epi8(0x0F);
  const __m256i mask_f0 = _mm256_set1_epi8(static_cast<char>(0xF0));
  for (size_t k = 0; k < blocks; ++k, in += 36, qo += 32, so += 4) {
    pack_nvfp4_scales4(in, so);
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + 4));
    const __m256i even_v = _mm256_shuffle_epi8(v, shuf_even);
    const __m256i odd_v = _mm256_shuffle_epi8(v, shuf_odd);
    const __m256i lo_res = _mm256_or_si256(_mm256_and_si256(even_v, mask_0f),
                                           _mm256_and_si256(_mm256_slli_epi16(odd_v, 4), mask_f0));
    const __m256i hi_res = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(even_v, 4), mask_0f),
                                           _mm256_and_si256(odd_v, mask_f0));
    const __m256i res = _mm256_blend_epi32(lo_res, hi_res, 0xAA);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(qo), res);
  }
}
#endif

}  // namespace

void pack_expert_nvfp4(const uint8_t* in, size_t blocks, uint8_t* qo, uint8_t* so) {
#ifdef FLYX_PACK_AVX2
  static const bool use_avx2 = pack_has_avx2();
  if (use_avx2) {
    pack_expert_nvfp4_avx2(in, blocks, qo, so);
    return;
  }
#endif
  pack_expert_nvfp4_scalar(in, blocks, qo, so);
}

void ColdMatrix::pack_banks(const flyx_weight& w, const ExpertLayout& layout, size_t all, uint8_t* pinned, size_t most) {
  const size_t cold = all - first;
  bank = ExpertBankLayout::from(layout, all, cold, most);
  const size_t total_bytes = bank.archive_bytes(cold);
  archive_pinned = pinned;
  archive_size_ = total_bytes;
  if (!pinned) archive.resize(total_bytes);
  uint8_t* base = archive_data();
  const uint8_t* raw_base =
      data.empty() ? static_cast<const uint8_t*>(w.t->data) + size_t(first) * size_t(rows) * stride : data.data();
  size_t s2_count = 0;
  if (scales.empty() && w.scale2) {
    s2_count = 1;
    for (int i = 0; i < w.scale2->ndim; ++i) s2_count = size_mul(s2_count, size_t(w.scale2->shape[i]));
  }
  size_t offset = 0;
  for (size_t e = 0; e < cold; e += bank.count) {
    const size_t n = std::min(bank.count, cold - e);
    uint8_t* dst = base + offset;
    const uint8_t* src = raw_base + e * size_t(rows) * stride;
    auto* scale = dst + bank.scale_offset(n);
    if (nvfp4)
      pack_expert_nvfp4(src, n * size_t(rows) * (cols / 64), dst, scale);
    else if (layout.format == ExpertLayout::ggml_blocks)
      blocks_pack(dtype, src, n * size_t(rows) * (cols / blocks_layout(dtype).values), dst,
                  reinterpret_cast<uint16_t*>(scale));
    else
      std::memcpy(dst, src, n * bank.payload);
    if (bank.gains) {
      auto* g = reinterpret_cast<float*>(dst + bank.gain_offset(n));
      if (!scales.empty()) {
        std::copy_n(scales.data() + e, n, g);
      } else if (w.scale2) {
        for (size_t i = 0; i < n; ++i) g[i] = float(ops::load(w.scale2, s2_count == 1 ? 0 : size_t(first) + e + i));
      } else {
        std::fill_n(g, n, 1.f);
      }
    }
    offset += bank.bytes(n);
  }
}

void ColdMatrix::exchange(int hot_slot, int cold_slot, int total, uint8_t* bounce) {
  if (!bank.count || hot_slot < 0 || hot_slot >= first || cold_slot < first || cold_slot >= total)
    throw std::logic_error("invalid expert exchange");
  std::vector<uint8_t> scratch;
  if (!bounce) {
    scratch.resize(bank.bytes(1));
    bounce = scratch.data();
  }
  const int cold = cold_slot - first;
  const size_t group = size_t(cold) / bank.count;
  const size_t lane = size_t(cold) % bank.count;
  const size_t n = std::min(bank.count, size_t(total - first) - group * bank.count);
  uint8_t* image = archive_data() + group * bank.bytes(bank.count);
  auto plane = [&](void* gpu, size_t bytes, size_t image_offset, size_t bounce_offset) {
    if (!bytes) return;
    auto* device = static_cast<uint8_t*>(gpu) + size_t(hot_slot) * bytes;
    auto* host = image + image_offset + lane * bytes;
    CK(cudaMemcpy(bounce + bounce_offset, device, bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice));
    std::memcpy(host, bounce + bounce_offset, bytes);
  };
  plane(resident.payload, bank.payload, 0, 0);
  plane(resident.scale, bank.scale, bank.scale_offset(n), bank.scale_offset(1));
  plane(resident.gains, bank.gains, bank.gain_offset(n), bank.gain_offset(1));
  if (data.empty()) return;
  auto* raw = data.data() + size_t(cold) * rows * stride;
  auto* scale = bounce + bank.scale_offset(1);
  if (q8 || a16h) {
    blocks_unpack(dtype, bounce, reinterpret_cast<uint16_t*>(scale),
                  size_t(rows) * (cols / blocks_layout(dtype).values), raw);
  } else if (nvfp4) {
    for (size_t i = 0; i < size_t(rows) * (cols / 64); ++i) {
      std::memcpy(raw, scale + i * 4, 4);
      for (int g = 0; g < 4; ++g) {
        const auto* q = bounce + 32 * i + 8 * g;
        for (int j = 0; j < 8; ++j) {
          const int shift = (j & 1) * 4;
          raw[4 + 8 * g + j] = uint8_t(((q[j / 2] >> shift) & 15) | ((q[4 + j / 2] >> shift) << 4));
        }
      }
      raw += 36;
    }
  } else
    std::memcpy(raw, bounce, bank.payload);
  if (!scales.empty()) std::memcpy(&scales[cold], bounce + bank.gain_offset(1), sizeof(float));
}

}  // namespace flyx::cuda
