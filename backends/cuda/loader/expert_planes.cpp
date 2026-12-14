// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/loader/expert_planes.h"

#include <cstring>
#include <stdexcept>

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

void PagedGroupLayout::bind(PagedExpertGroup& pg, uint8_t* base, int count) const {
  if (described && (count <= 0 || !base))
    throw std::invalid_argument("PagedGroupLayout::bind: a described group needs its object and its experts");
  auto place = [&](ExpertMat& mat, const ExpertMat& tmpl, const ExpertMatPlanes& planes, size_t data_off,
                   size_t scales_off, size_t rs_off) {
    // The opened layer's templates: every plane they point at moves to the object (rs where the group has one).
    const ExpertMatPlanes p = described ? planes : ExpertMatPlanes::of(tmpl);
    mat = tmpl;
    mat.n_experts = count;
    if (p.blk_data) mat.blk.rows = count * mat.N;
    if (described) {
      // groups carry payload, scales and per-expert scales; E8M0 exponents never (paged_group_layout refuses them)
      if (p.blk_e8) throw std::logic_error("PagedGroupLayout::bind: a group carries no E8M0 exponent plane");
      if (p.rs && !has_rs) throw std::logic_error("PagedGroupLayout::bind: per-expert scales the group does not hold");
      mat.w = nullptr, mat.q = nullptr, mat.s = nullptr, mat.rs = nullptr;
      mat.blk.data = nullptr, mat.blk.scales = nullptr, mat.blk.e8 = nullptr;
    }
    if (p.w) mat.w = reinterpret_cast<bf16*>(base + data_off);
    if (p.q) mat.q = base + data_off;
    if (p.blk_data) mat.blk.data = base + data_off;
    if (p.s) mat.s = base + scales_off;
    if (p.blk_scales) mat.blk.scales = reinterpret_cast<const uint16_t*>(base + scales_off);
    if (has_rs && p.rs) mat.rs = reinterpret_cast<float*>(base + rs_off);
  };
  place(pg.gate_up, gu_template, gu_planes, gu_data_off, gu_scales_off, gu_rs_off);
  place(pg.down, dn_template, dn_planes, dn_data_off, dn_scales_off, dn_rs_off);
  if (separate) place(pg.up, up_template, up_planes, up_data_off, up_scales_off, up_rs_off);
  else pg.up = ExpertMat{};
}

}  // namespace flyx::cuda
