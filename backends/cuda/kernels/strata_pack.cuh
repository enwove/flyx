// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Shared Strata encoding for attention prefill and deferred materialization.
#pragma once

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/kernels.cuh"

namespace flyx::cuda {

// The CTA and single-warp paths assign V to different lanes and use the same bit layout.
template <bool Compact>
__device__ __forceinline__ void pack_strata_words(const StrataLayout& L, int words, int p16, int d, int vbase,
                                                  const uint8_t* codes_k, const uint8_t* codes_v,
                                                  uint32_t* kq, uint32_t* vq) {
  const int kw = Compact ? 24 : L.kwords();
  const int vw = Compact ? 24 : L.vwords();
  if (d < kw) {
    uint32_t w = 0;
    if (d < 4 * L.kown) {
      const int t = d / L.kown, j0 = (d % L.kown) * L.cph;
      for (int s = 0; s < L.cph; ++s) {
        const int first = 8 * (j0 + s) + 2 * t;
        w |= uint32_t(codes_k[first]) << (s * L.bits);
        w |= uint32_t(codes_k[first + 1]) << (16 + s * L.bits);
      }
    } else {
      const int t0 = (d - 4 * L.kown) * L.kgpw, t_end = min(4, t0 + L.kgpw);
      for (int t = t0; t < t_end; ++t) {
        for (int rr = 0; rr < L.kleft; ++rr) {
          const int s = (t - t0) * L.kleft + rr;
          const int first = 8 * (L.kown * L.cph + rr) + 2 * t;
          w |= uint32_t(codes_k[first]) << (s * L.bits);
          w |= uint32_t(codes_k[first + 1]) << (16 + s * L.bits);
        }
      }
    }
    if constexpr (Compact) {  // spare high bits hold the last pair of codes
      const int i = d % 6, bit = i % 3;
      const int first = 2 * (4 * (30 + i / 3) + d / 6);
      w |= uint32_t((codes_k[first] >> bit) & 1) << 15;
      w |= uint32_t((codes_k[first + 1] >> bit) & 1) << 31;
    }
    kq[L.k_index(p16, d)] = w;
  } else if (d < words) {
    kq[d * 16 + p16] = 0u;
  } else if (d >= vbase && d < vbase + vw) {
    const int vd = d - vbase;
    uint32_t w = 0;
    if (vd < 8 * L.vown) {
      const int g = vd / L.vown, m0 = (vd % L.vown) * L.cph;
      for (int s = 0; s < L.cph; ++s) {
        const int first = 16 * (m0 + s) + g;
        w |= uint32_t(codes_v[first]) << (s * L.bits);
        w |= uint32_t(codes_v[first + 8]) << (16 + s * L.bits);
      }
    } else {
      const int g0 = (vd - 8 * L.vown) * L.vgpw, g_end = min(8, g0 + L.vgpw);
      for (int g = g0; g < g_end; ++g) {
        for (int rr = 0; rr < L.vleft; ++rr) {
          const int s = (g - g0) * L.vleft + rr;
          const int first = 16 * (L.vown * L.cph + rr) + g;
          w |= uint32_t(codes_v[first]) << (s * L.bits);
          w |= uint32_t(codes_v[first + 8]) << (16 + s * L.bits);
        }
      }
    }
    if constexpr (Compact) {
      const int i = vd % 3, bit = i;
      const int first = 240 + vd / 3;
      w |= uint32_t((codes_v[first] >> bit) & 1) << 15;
      w |= uint32_t((codes_v[first + 8] >> bit) & 1) << 31;
    }
    vq[L.v_index(p16, vd)] = w;
  } else if (d >= vbase + vw && d < vbase + words) {
    vq[(d - vbase) * 16 + p16] = 0u;
  }
}

// A padded CTA keeps all lanes in the reductions and barriers, with neutral values outside the head.
// With Rn (the relative attention's block prep and the materializer), every sum, difference, product and quotient
// rounds on its own (none fuses into a multiply-add, a caller's dequantizing product included):
// write_strata_codes_warp128 gives the same bits from the same values whatever its callers' code fuses.  The
// transform's scale is then 1 / sqrt(hd) by two correctly rounded operations, not rsqrtf: the GPU's rsqrtf of a
// run-time 128 is an ulp below the value a compiler folds rsqrtf(128.f) to (nvcc 13.5, sm_120), which would move a
// few codes of one path against the other.  Without Rn (attn_prep) the operators are plain, the scale rsqrtf(hd).
template <bool Compact, bool Padded = true, bool Rn = false>
__device__ __forceinline__ void write_strata_codes(KvRef kv, int nkv, int hd, int pos, int kh, int d, int strata_base,
                                                   float ko, float vo, float* sh) {
  const bool live = !Padded || d < hd;
  float* xk = sh;
  float* xv = xk + hd;
  float fk = live ? ko : 0.f, fv = live ? vo : 0.f;
#pragma unroll
  for (int len = 1; len < 32; len <<= 1) {
    const float ok = __shfl_xor_sync(0xffffffffu, fk, len);
    const float ov = __shfl_xor_sync(0xffffffffu, fv, len);
    fk = Rn ? ((d & len) ? __fsub_rn(ok, fk) : __fadd_rn(fk, ok)) : ((d & len) ? (ok - fk) : (fk + ok));
    fv = Rn ? ((d & len) ? __fsub_rn(ov, fv) : __fadd_rn(fv, ov)) : ((d & len) ? (ov - fv) : (fv + ov));
  }
  if (hd > 32) {
    if (live) {
      xk[d] = fk;
      xv[d] = fv;
    }
    __syncthreads();
    const int half_hd = hd >> 1;
    for (int len = 32; len < half_hd; len <<= 1) {
      if (d < half_hd) {
        const int lo = ((d & ~(len - 1)) << 1) | (d & (len - 1));
        const float ak = xk[lo], bk = xk[lo + len];
        xk[lo] = Rn ? __fadd_rn(ak, bk) : ak + bk;
        xk[lo + len] = Rn ? __fsub_rn(ak, bk) : ak - bk;
        const float av = xv[lo], bv = xv[lo + len];
        xv[lo] = Rn ? __fadd_rn(av, bv) : av + bv;
        xv[lo + len] = Rn ? __fsub_rn(av, bv) : av - bv;
      }
      __syncthreads();
    }
    if (live) {  // The last butterfly stays in registers.
      const float sk = xk[d], pk = xk[d ^ half_hd];
      fk = Rn ? ((d & half_hd) ? __fsub_rn(pk, sk) : __fadd_rn(sk, pk)) : ((d & half_hd) ? (pk - sk) : (sk + pk));
      const float sv = xv[d], pv = xv[d ^ half_hd];
      fv = Rn ? ((d & half_hd) ? __fsub_rn(pv, sv) : __fadd_rn(sv, pv)) : ((d & half_hd) ? (pv - sv) : (sv + pv));
    }
  }
  const float inv_s = Rn ? __fdiv_rn(1.f, __fsqrt_rn(float(hd))) : rsqrtf(float(hd));
  const float xrk = live ? (Rn ? __fmul_rn(fk, inv_s) : fk * inv_s) : 0.f;
  const float xrv = live ? (Rn ? __fmul_rn(fv, inv_s) : fv * inv_s) : 0.f;
  const int top = (1 << kv.bits) - 1;
  float lok, stepk, lov, stepv;
  if (kv.grid) {
    float ms[2] = {xrk, xrv};
    block_sum_n(ms);
    const float mk = Rn ? __fdiv_rn(ms[0], float(hd)) : ms[0] / float(hd);
    const float mv = Rn ? __fdiv_rn(ms[1], float(hd)) : ms[1] / float(hd);
    float vs[2] = {live ? (Rn ? __fmul_rn(__fsub_rn(xrk, mk), __fsub_rn(xrk, mk)) : (xrk - mk) * (xrk - mk)) : 0.f,
                   live ? (Rn ? __fmul_rn(__fsub_rn(xrv, mv), __fsub_rn(xrv, mv)) : (xrv - mv) * (xrv - mv)) : 0.f};
    block_sum_n(vs);
    const float c = kv.bits == 2 ? 0.9957f : kv.bits == 3 ? 0.5860f : 0.3352f;
    stepk = Rn ? __fmul_rn(c, sqrtf(__fdiv_rn(vs[0], float(hd)))) : c * sqrtf(vs[0] / float(hd));
    stepv = Rn ? __fmul_rn(c, sqrtf(__fdiv_rn(vs[1], float(hd)))) : c * sqrtf(vs[1] / float(hd));
    lok = Rn ? __fsub_rn(mk, __fmul_rn(float((top + 1) / 2), stepk)) : mk - float((top + 1) / 2) * stepk;
    lov = Rn ? __fsub_rn(mv, __fmul_rn(float((top + 1) / 2), stepv)) : mv - float((top + 1) / 2) * stepv;
  } else {
    float mm[4] = {live ? xrk : -INFINITY, live ? -xrk : -INFINITY, live ? xrv : -INFINITY,
                   live ? -xrv : -INFINITY};
    block_max_n(mm);
    lok = -mm[1];
    stepk = Rn ? __fdiv_rn(__fsub_rn(mm[0], lok), float(top + 1)) : (mm[0] - lok) / float(top + 1);
    lov = -mm[3];
    stepv = Rn ? __fdiv_rn(__fsub_rn(mm[2], lov), float(top + 1)) : (mm[2] - lov) / float(top + 1);
  }
  const __half2 gridk = __floats2half2_rn(lok, stepk);
  const __half2 gridv = __floats2half2_rn(lov, stepv);
  lok = __low2float(gridk);
  stepk = __high2float(gridk);
  lov = __low2float(gridv);
  stepv = __high2float(gridv);
  // Reuse the transform scratch once the grid has been rounded to binary16.
  uint8_t* codes_k = reinterpret_cast<uint8_t*>(xk);
  uint8_t* codes_v = codes_k + hd;
  if (live) {
    if constexpr (Rn) {
      codes_k[d] = uint8_t(stepk > 0.f ? min(top, max(0, int(floorf(__fdiv_rn(__fsub_rn(xrk, lok), stepk))))) : 0);
      codes_v[d] = uint8_t(stepv > 0.f ? min(top, max(0, int(floorf(__fdiv_rn(__fsub_rn(xrv, lov), stepv))))) : 0);
    } else {
      codes_k[d] = uint8_t(stepk > 0.f ? min(top, max(0, int(floorf((xrk - lok) / stepk)))) : 0);
      codes_v[d] = uint8_t(stepv > 0.f ? min(top, max(0, int(floorf((xrv - lov) / stepv)))) : 0);
    }
  }
  __syncthreads();
  if (!live) return;
  const StrataLayout L(hd, kv.bits);
  const int sslot = pos - strata_base;
  const size_t woff = strata_words_at(sslot, kh, nkv, kv.words);
  const int vbase = hd >= 64 ? ((kv.words + 31) & ~31) : kv.words;
  pack_strata_words<Compact>(L, kv.words, sslot & 15, d, vbase, codes_k, codes_v, kv.kq + woff, kv.vq + woff);
  if (d == 0) {
    kv.kqs[size_t(sslot) * nkv + kh] = gridk;
    kv.vqs[size_t(sslot) * nkv + kh] = gridv;
  }
}

}  // namespace flyx::cuda
