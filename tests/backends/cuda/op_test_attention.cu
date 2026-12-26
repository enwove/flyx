// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Kernel tests: attention: attn_prep, the split kernel, the tensor-core kernel, the FP8 cache, strata attention.
#include <cuda.h>
#include <stdexcept>
#include "tests/backends/cuda/op_test.cuh"
#include "backends/cuda/blocks.h"
#include "backends/cuda/kernels/attention_prefill.h"
#include "backends/cuda/runtime/strata_snapshot.h"

namespace flyx::optest {

namespace {

// A release build (FLYX_TUNE_CANDIDATES off) compiles a grouped flash configuration that only a GPU table names
// (attention_flash.cu: flash_gqa_compiled) only into the code of that table's GPUs: elsewhere attention_flash_gqa_cfg
// and attention_flash_gqa_split refuse it, and the tests skip it.  Any other build holds them all.
#if defined(FLYX_TUNE_CANDIDATES) && !FLYX_TUNE_CANDIDATES
constexpr bool kEveryFlashConfig = false;
#else
constexpr bool kEveryFlashConfig = true;
#endif
// Decode and verification attention against the reference: the float32 sums over the keys; with q and p as one
// binary16 (the tensor-core kernel's default at every head dim) prefill attention's.
double rows_tolerance(bool mma, int parts, int hd, int ctx) {
  // one binary16 part of q and p: default (parts == 0), explicit parts == 1, and always at head dim 512
  const bool one = mma && (parts <= 1 || hd > 256);
  return one ? 3e-3 : ctx > 1000 ? 1e-4 : 2e-5;
}

__global__ void k_check_e4m3_sw(uint16_t* sw_bits, uint16_t* ref_bits, float* sw_f, float* ref_f) {
  const int base = threadIdx.x * 4;
  uint32_t w = 0;
  for (int i = 0; i < 4; ++i) w |= uint32_t(base + i) << (8 * i);
  uint32_t out[2];
  e4m3x4_to_f16bits_sw(w, out);
  for (int i = 0; i < 4; ++i) {
    const uint8_t b = uint8_t(base + i);
    sw_bits[base + i] = uint16_t((out[i >> 1] >> (16 * (i & 1))) & 0xFFFFu);
    ref_bits[base + i] = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3).x;
    sw_f[base + i] = e4m3_to_float_sw(b);
    ref_f[base + i] = __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3)));
  }
}

// Exhaustive check of all 16 E2M1 codes x 127 nonnegative finite E4M3 scales (0x00..0x7E):
// both the binary16 HMUL2 path (e2m1x8_to_f16x8 * e4m3_to_f16x2) and the float32 path (e2m1_to_float * e4m3_to_float)
// must produce exact products matching ops::e2m1_to_double * ops::e4m3_to_double.
__global__ void k_check_nvfp4_decode(float* out_f16, float* out_f32) {
  const int s = int(blockIdx.x);
  if (s > 0x7E || threadIdx.x != 0) return;
  const uint32_t lo8 = 0x76543210u, hi8 = 0xFEDCBA98u;
  const __half2 sv2 = e4m3_to_f16x2(uint8_t(s));
  const float svf = e4m3_to_float(uint8_t(s));
  uint32_t h0[4], h1[4];
  e2m1x8_to_f16x8(lo8, h0);
  e2m1x8_to_f16x8(hi8, h1);
  for (int e = 0; e < 4; ++e) {
    const __half2 m0 = __hmul2(*reinterpret_cast<const __half2*>(&h0[e]), sv2);
    const __half2 m1 = __hmul2(*reinterpret_cast<const __half2*>(&h1[e]), sv2);
    const float2 f0 = __half22float2(m0);
    const float2 f1 = __half22float2(m1);
    out_f16[s * 16 + 2 * e] = f0.x;
    out_f16[s * 16 + 2 * e + 1] = f0.y;
    out_f16[s * 16 + 8 + 2 * e] = f1.x;
    out_f16[s * 16 + 8 + 2 * e + 1] = f1.y;
  }
  for (int c = 0; c < 16; ++c) {
    out_f32[s * 16 + c] = __fmul_rn(e2m1_to_float(uint8_t(c)), svf);
  }
}

// numerics.md K for attention_flash: the rows as two passes, split at each of the rows 1..16, give one pass's bits.
// The splits put each row in each of the 16 rows of a warp's tile (either half of its fragments: two copies of the
// kernel's code), and before and past every key tile's barrier.
void expect_flash_splits(const std::string& what, const float* dq, const KvRef& kv, int nh, int nkv, int hd, int rows,
                         const DevParams* P, const float* gate, int ld, const Vec& whole) {
  const float sc = float(1.0 / std::sqrt(hd));
  float* d = dev<float>(whole.size());
  const int last = std::min(rows - 1, 16);
  double worst = 0;
  int worst_at = 0;
  for (int s = 1; s <= last; ++s) {
    attention_flash(dq, kv, nh, nkv, hd, s, sc, P, gate, ld, d, nh * hd, TL);
    attention_flash(dq + size_t(s) * nh * hd, kv, nh, nkv, hd, rows - s, sc, P, gate + size_t(s) * ld, ld,
                    d + size_t(s) * nh * hd, nh * hd, TL, s);
    const double err = relative_error(down(d, whole.size()), whole);
    if (err > worst) worst = err, worst_at = s;
  }
  CK(cudaFree(d));
  const std::string name = what + ", passes split at rows 1.." + std::to_string(last) + ": same bits";
  std::printf("  %-4s %-48s rel err %.2e (tol 0e+00)", worst == 0 ? "ok" : "FAIL", name.c_str(), worst);
  if (worst != 0) std::printf(", the worst split at row %d", worst_at);
  std::printf("\n");
  if (worst != 0) ++g_fail;
}
}  // namespace

// attn_prep + attention against the reference, causal (target) and block (drafter) masks; window > 0: each row
// only the keys less than `window` from its position, both ways (a drafter's sliding window).  qk_norm false: no
// q/k norms (Llama's attention: the heads go to the rotary as projected).
// The tensor-core prefill a window of keys at a time: the first window read where the cache is, each
// later one copied alone to a staging the kernel reads at its keys' own positions, the softmax state carried between
// them: the bits of one pass.
template <class T>
void expect_windows(const std::string& what, const float* dq, const T* dK, const T* dV, const float* dKs,
                    const float* dVs, int nh, int nkv, int hd, int rows, int total, const DevParams* P,
                    const float* gate, int ld, const Vec& whole, int hb = 0) {
  const size_t row = size_t(nkv) * hd;  // values a position
  const int W = kFlashWindowAlign, first = 2 * W;
  float* state = dev<float>(size_t(rows) * nh * kFlashStateFloats(hd));
  float* dw = dev<float>(whole.size());
  T *sk = dev<T>(W * row), *sv = dev<T>(W * row);
  const size_t scales = size_t(total) * nkv;
  const int split = std::min(total, first + W + W / 2);
  float* scale_buf = dKs ? dev<float>(4 * scales) : nullptr;
  if (scale_buf) {
    // Keep only the correct side of each scale array populated. The cut falls inside a window.
    const size_t left = size_t(split) * nkv;
    for (int v = 0; v < 2; ++v) {
      const float* src = v ? dVs : dKs;
      CK(cuda_copy(scale_buf + v * scales, src, left * sizeof(float), cudaMemcpyDeviceToDevice));
      CK(cuda_copy(scale_buf + (2 + v) * scales + left, src + left, (scales - left) * sizeof(float),
                   cudaMemcpyDeviceToDevice));
    }
  }
  const float sc = float(1.0 / std::sqrt(hd));
  int windows = 0;
  bool refused = false;  // a configuration this build does not hold here (kEveryFlashConfig)
  for (int w0 = 0; w0 < total; w0 = w0 == 0 ? first : w0 + W) {
    const int w1 = std::min(total, w0 == 0 ? first : w0 + W);
    KvRef kv{const_cast<T*>(dK), const_cast<T*>(dV), const_cast<float*>(dKs), const_cast<float*>(dVs)};
    if (w0 > 0) {  // staged
      CK(cuda_copy(sk, dK + w0 * row, (w1 - w0) * row * sizeof(T), cudaMemcpyDeviceToDevice));
      CK(cuda_copy(sv, dV + w0 * row, (w1 - w0) * row * sizeof(T), cudaMemcpyDeviceToDevice));
      kv.k = sk - w0 * row;
      kv.v = sv - w0 * row;
    }
    FlashWindow fw;
    fw.k_lo = w0;
    fw.k_hi = w1;
    fw.state = state;
    fw.first = w0 == 0;
    fw.last = w1 == total;
    fw.history = w1 <= total - rows;
    if (scale_buf) {
      kv.scale_split = split;
      kv.ks = scale_buf;
      kv.vs = scale_buf + scales;
      kv.ks_far = scale_buf + 2 * scales;
      kv.vs_far = scale_buf + 3 * scales;
    }
    // The first and last windows keep the usual grouping. The candidate reads and writes the same softmax state.
    if (hb && !fw.first && !fw.last) {
      if (!attention_flash_gqa_cfg(hb, dq, kv, nh, nkv, hd, rows, sc, P, gate, ld, dw, nh * hd, TL, 0, fw)) {
        if (!kEveryFlashConfig) {
          std::printf("  skip %s: configuration %d not compiled for this GPU\n", what.c_str(), hb);
          refused = true;
          break;
        }
        std::printf("  FAIL %s: configuration %d unavailable\n", what.c_str(), hb);
        ++g_fail;
        break;
      }
    } else {
      attention_flash(dq, kv, nh, nkv, hd, rows, sc, P, gate, ld, dw, nh * hd, TL, 0, fw);
    }
    ++windows;
  }
  if (refused) {
    for (void* x : std::initializer_list<void*>{state, dw, sk, sv, scale_buf}) CK(cudaFree(x));
    return;
  }
  std::vector<float> actual(whole.size());
  const auto expected = as_f32(whole);
  CK(cuda_copy(actual.data(), dw, actual.size() * sizeof(float), cudaMemcpyDeviceToHost));
  const bool same = std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)) == 0;
  std::printf("  %-4s %s in %d windows of keys: same bits\n", same ? "ok" : "FAIL", what.c_str(), windows);
  if (!same) ++g_fail;
  for (void* x : std::initializer_list<void*>{state, dw, sk, sv, scale_buf}) CK(cudaFree(x));
}

// A block drafter's binary16 K/V cache holds 65504 for what is past it, an infinity included (kv16_of,
// ops/dtype/ref.h round_kv16): attn_prep's k and v (no q/k norms: k rotated as projected) and draft_ctx_kv's v, each
// entry the reference's, and attention over such a cache stays finite (with an infinity in it, every row attending to
// it was NaN).  The target's cache (attn_prep of a KvRef) keeps binary16's rounding.
void test_kv16_saturation() {
  std::printf("a block drafter's binary16 K/V caches saturate\n");
  seed("kv16 saturation");
  const int hd = 64, rot = 64, nh = 2, nkv = 1, rows = 4, ctx = 3, cap = ctx + rows + 16;
  const double theta = 1e4;
  const int ld = 2 * nh * hd + 2 * nkv * hd, k_off = 2 * nh * hd, v_off = k_off + nkv * hd;
  Vec qkv = randv(size_t(rows) * ld);
  qkv[size_t(1) * ld + v_off + 3] = 1e5;
  qkv[size_t(1) * ld + v_off + 7] = -3e6;
  qkv[size_t(2) * ld + k_off + 5] = 2e5;
  qkv[size_t(3) * ld + v_off + 1] = INFINITY;
  qkv[size_t(3) * ld + v_off + 2] = -INFINITY;
  const Vec zeros(size_t(cap) * nkv * hd, 0.0);
  float *dqkv = up(qkv), *dq = dev<float>(size_t(rows) * nh * hd), *dout = dev<float>(size_t(rows) * nh * hd);
  kv16 *dK = up_f16(zeros), *dV = up_f16(zeros);
  DevParams* P = params(ctx);
  attn_prep(dqkv, ld, 0, k_off, v_off, nullptr, nullptr, 1.0f, 1e-6f, theta, rot, nh, nkv, hd, rows, P, kPosPosition,
            false, dq, dK, dV, 0);
  Vec Kr = zeros, Vr = zeros;
  for (int r = 0; r < rows; ++r) {
    Vec k(hd);
    ops::prep_head(&qkv[size_t(r) * ld + k_off], nullptr, hd, 1e-6, 1.0, ctx + r, theta, rot, k.data());
    for (int d = 0; d < hd; ++d) {
      Kr[size_t(ctx + r) * hd + d] = ops::round_kv16(k[d]);
      Vr[size_t(ctx + r) * hd + d] = ops::round_kv16(qkv[size_t(r) * ld + v_off + d]);
    }
  }
  const Vec Kg = down_f16(dK, zeros.size()), Vg = down_f16(dV, zeros.size());
  bool finite = true, saturated = true;
  for (size_t i = 0; i < Kg.size(); ++i) {
    finite &= std::isfinite(Kg[i]) && std::isfinite(Vg[i]);
    if (std::fabs(Kr[i]) == 65504.0) saturated &= Kg[i] == Kr[i];
    if (std::fabs(Vr[i]) == 65504.0) saturated &= Vg[i] == Vr[i];
  }
  saturated &= Vg[size_t(ctx + 1) * hd + 3] == 65504.0 && Vg[size_t(ctx + 1) * hd + 7] == -65504.0;
  saturated &= Vg[size_t(ctx + 3) * hd + 1] == 65504.0 && Vg[size_t(ctx + 3) * hd + 2] == -65504.0;
  std::printf("  %-4s attn_prep: every cache entry finite, the ones past 65504 (infinities too) at +-65504\n",
              finite && saturated ? "ok" : "FAIL");
  g_fail += !(finite && saturated);
  expect("attn_prep V cache, saturating", Vg, Vr, 2e-3);
  expect("attn_prep K cache, saturating", Kg, Kr, 2e-3);
  const int splits = 2;
  float* part = dev<float>(attention_partial_floats(rows, nh, hd, splits));
  attention_split(dq, dK, dV, nh, nkv, hd, rows, false, rows, float(1.0 / std::sqrt(hd)), P, nullptr, 0, dout, nh * hd,
                  part, splits, TL, 0, 0);
  bool out_finite = true;
  for (double x : down(dout, size_t(rows) * nh * hd)) out_finite &= std::isfinite(x);
  std::printf("  %-4s attention over the saturated cache: finite\n", out_finite ? "ok" : "FAIL");
  g_fail += !out_finite;
  kv16 *tK = up_f16(zeros), *tV = up_f16(zeros);
  attn_prep(dqkv, ld, 0, k_off, v_off, nullptr, nullptr, 1.0f, 1e-6f, theta, rot, nh, nkv, hd, rows, P, kPosPosition,
            false, dq, KvRef{tK, tV, nullptr, nullptr}, 0);
  const Vec tKg = down_f16(tK, zeros.size()), tVg = down_f16(tV, zeros.size());
  bool target_ok = tVg[size_t(ctx + 1) * hd + 3] == INFINITY && tVg[size_t(ctx + 3) * hd + 2] == -INFINITY;
  for (size_t i = 0; i < Kr.size(); ++i)
    if (std::fabs(Kr[i]) == 65504.0) target_ok &= tKg[i] == std::copysign(double(INFINITY), Kr[i]);
  std::printf("  %-4s attn_prep of the target's cache: binary16's infinities\n", target_ok ? "ok" : "FAIL");
  g_fail += !target_ok;
  // A drafter layer view, as used in solo and batched rounds. Positions wrap at four slots.
  KvBuf ring;
  ring.k = dK;
  ring.v = dV;
  ring.ring = rows;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  CK(cuda_copy(dqkv + v_off, &nan, sizeof(nan), cudaMemcpyHostToDevice));
  attn_prep(dqkv, ld, 0, k_off, v_off, nullptr, nullptr, 1.0f, 1e-6f, theta, rot, nh, nkv, hd, rows, P, kPosPosition,
            false, dq, ring.draft_ref(0), 0);
  const Vec ring_v = down_f16(dV, zeros.size());
  const bool ring_ok = std::isnan(ring_v[size_t(ctx % rows) * hd]) &&
                       ring_v[size_t((ctx + 1) % rows) * hd + 3] == 65504.0 &&
                       ring_v[size_t((ctx + 3) % rows) * hd + 2] == -65504.0;
  std::printf("  %-4s drafter ring: finite overflow and infinity saturate, NaN stays NaN\n", ring_ok ? "ok" : "FAIL");
  g_fail += !ring_ok;
  // draft_ctx_kv: a drafter's context row [layer][k | v], its v past the range
  Vec ckv = randv(size_t(2) * nkv * hd), kn = randv(hd, 0.2);
  ckv[size_t(nkv) * hd + 11] = -7e4;
  ckv[size_t(nkv) * hd + 12] = NAN;
  float *dckv = up(ckv), *dkn = up(kn);
  kv16 *cK = up_f16(zeros), *cV = up_f16(zeros);
  draft_ctx_kv(dckv, 2 * nkv * hd, dkn, 1e-6f, theta, 1, nkv, hd, 1, P, kPosPosition, false, cK, cV,
               size_t(cap) * nkv * hd, 0);
  const Vec cVg = down_f16(cV, zeros.size());
  bool ctx_ok = std::isnan(cVg[size_t(ctx) * hd + 12]);
  ctx_ok &= cVg[size_t(ctx) * hd + 11] == -65504.0;
  std::printf("  %-4s draft_ctx_kv: finite overflow saturates and NaN stays NaN\n", ctx_ok ? "ok" : "FAIL");
  g_fail += !ctx_ok;
  for (void* p : std::initializer_list<void*>{dqkv, dq, dout, dK, dV, tK, tV, part, dckv, dkn, cK, cV}) CK(cudaFree(p));
}

void test_attention(int hd, int rot, int nh, int nkv, int rows, int ctx, bool causal, double theta, int window,
                    bool qk_norm) {
  // the inputs of the cases with norms as before the switch
  seed(qk_norm ? "attention" : "attention, no q/k norms", hd, rot, nh, nkv, rows, ctx, causal ? 1 : 0, theta, window);
  const int ld = 2 * nh * hd + 2 * nkv * hd;  // [q | gate | k | v] as in the target layout
  const int total = ctx + rows, cap = total + 16;
  Vec qkv = randv(size_t(rows) * ld), qn = randv(hd, 0.2), kn = randv(hd, 0.2);
  Vec Kc = randv(size_t(cap) * nkv * hd), Vc = randv(size_t(cap) * nkv * hd);
  round_f16(Kc);
  round_f16(Vc);
  const float offset = 1.0f;
  const double *qw = qk_norm ? qn.data() : nullptr, *kw = qk_norm ? kn.data() : nullptr;
  // reference
  Vec Kr = Kc, Vr = Vc, q(size_t(rows) * nh * hd), out(size_t(rows) * nh * hd);
  for (int r = 0; r < rows; ++r) {
    const int pos = ctx + r;
    for (int j = 0; j < nkv; ++j) {
      Vec k(hd), v(hd);
      ops::prep_head(&qkv[size_t(r) * ld + 2 * nh * hd + j * hd], kw, hd, 1e-6, offset, pos, theta, rot, k.data());
      for (int d = 0; d < hd; ++d) {
        Kr[(size_t(pos) * nkv + j) * hd + d] = from_f16(to_f16(k[d]));
        Vr[(size_t(pos) * nkv + j) * hd + d] = from_f16(to_f16(qkv[size_t(r) * ld + 2 * nh * hd + nkv * hd + j * hd + d]));
      }
    }
  }
  for (int r = 0; r < rows; ++r)
    for (int h = 0; h < nh; ++h)
      ops::prep_head(&qkv[size_t(r) * ld + h * hd], qw, hd, 1e-6, offset, ctx + r, theta, rot,
                     &q[(size_t(r) * nh + h) * hd]);
  // device
  float *dqkv = up(qkv), *dq = dev<float>(q.size()), *dout = dev<float>(out.size());
  float *dqn = qk_norm ? up(qn) : nullptr, *dkn = qk_norm ? up(kn) : nullptr;
  kv16 *dK = up_f16(Kc), *dV = up_f16(Vc);
  DevParams* P = params(ctx);
  attn_prep(dqkv, ld, 0, 2 * nh * hd, 2 * nh * hd + nkv * hd, dqn, dkn, offset, 1e-6f, theta, rot, nh, nkv, hd, rows, P,
            kPosPosition, false, dq, dK, dV, 0);
  const int splits = 5;
  float* part = dev<float>(attention_partial_floats(rows, nh, hd, splits));
  attention_split(dq, dK, dV, nh, nkv, hd, rows, causal, rows, float(1.0 / std::sqrt(hd)), P, dqkv + nh * hd, ld,
                  dout, nh * hd, part, splits, TL, 0, window);
  std::string tag = "hd " + std::to_string(hd) + " rows " + std::to_string(rows) + " ctx " + std::to_string(ctx) +
                    (causal ? " causal" : " block") + (window > 0 ? " window " + std::to_string(window) : "") +
                    (qk_norm ? "" : " no q/k norms");
  expect("q prep " + tag, down(dq, q.size()), q, 1e-5);
  if (rows > 1) {  // heads per block follow the row count: one row at a time gives the same bits
    float* dq1 = dev<float>(q.size());
    kv16 *dK1 = up_f16(Kc), *dV1 = up_f16(Vc);
    for (int r = 0; r < rows; ++r)
      attn_prep(dqkv + size_t(r) * ld, ld, 0, 2 * nh * hd, 2 * nh * hd + nkv * hd, dqn, dkn, offset, 1e-6f, theta, rot,
                nh, nkv, hd, 1, P, kPosPosition, false, dq1 + size_t(r) * nh * hd, dK1, dV1, 0, r);
    expect("q prep row by row: same bits " + tag, down(dq1, q.size()), down(dq, q.size()), 0);
    const size_t kv_n = size_t(cap) * nkv * hd;
    expect("K cache row by row: same bits " + tag, down_f16(dK1, kv_n), down_f16(dK, kv_n), 0);
    expect("V cache row by row: same bits " + tag, down_f16(dV1, kv_n), down_f16(dV, kv_n), 0);
  }
  expect("K cache " + tag, down_f16(dK, Kr.size()), Kr, 2e-3);
  if (rot > 0 && !rope_table(theta, rot)) {  // the rotary factors from rope_table (made once at load) give the pow's bits
    float* dq2 = dev<float>(q.size());
    kv16 *dK2 = up_f16(Kc), *dV2 = up_f16(Vc);
    rope_register(theta, rot);
    attn_prep(dqkv, ld, 0, 2 * nh * hd, 2 * nh * hd + nkv * hd, dqn, dkn, offset, 1e-6f, theta, rot, nh, nkv, hd, rows,
              P, kPosPosition, false, dq2, dK2, dV2, 0);
    std::printf("  %-4s %-48s\n", rope_table(theta, rot) ? "ok" : "FAIL", ("rotary table registered " + tag).c_str());
    g_fail += !rope_table(theta, rot);
    expect("q prep, rotary factors from the table: same bits " + tag, down(dq2, q.size()), down(dq, q.size()), 0);
    expect("K cache, rotary factors from the table: same bits " + tag, down_f16(dK2, size_t(cap) * nkv * hd),
           down_f16(dK, size_t(cap) * nkv * hd), 0);
    for (void* p : std::initializer_list<void*>{dq2, dK2, dV2}) CK(cudaFree(p));
  }
  // The attention itself: the reference on the q and caches the kernel read (the prep's are checked above, and its
  // float32 q would otherwise reach the output through the scores), so the tolerance is the float32 sums over the
  // keys alone.
  {
    const Vec qk = down(dq, q.size()), Kk = down_f16(dK, Kr.size()), Vk = down_f16(dV, Vr.size());
    for (int r = 0; r < rows; ++r)
      for (int h = 0; h < nh; ++h) {
        const int p = ctx + r, all = causal ? p + 1 : total;  // the row's keys: [lo, hi)
        const int lo = window > 0 ? std::max(0, p - window + 1) : 0, hi = window > 0 ? std::min(all, p + window) : all;
        const size_t from = size_t(lo) * nkv * hd;
        double* o = &out[(size_t(r) * nh + h) * hd];
        ops::attend(&qk[(size_t(r) * nh + h) * hd], Kk.data() + from, Vk.data() + from, hi - lo, nkv, hd,
                    h / (nh / nkv), 1.0 / std::sqrt(hd), o);
        for (int d = 0; d < hd; ++d) o[d] *= ops::sigmoid(qkv[size_t(r) * ld + nh * hd + h * hd + d]);
      }
  }
  // The rows of attention_rows_mma_from's keys or more on the tensor-core rows kernel (one binary16 part of q and p
  // by default at every head dim; at head dim 512 from min(rows_mma_from, 16384 / nh) keys; sliding-window layers at
  // head dim <= 256 from min(rows_mma_from, 512) active keys per row), the others float32 sums over the keys
  const int swa_from = std::min(opts(TL).rows_mma_from, 512);
  const int max_active = window > 0 ? std::min(ctx + rows, causal ? window : 2 * window - 1) : ctx + rows;
  const bool tc_rows =
      window > 0 ? (hd <= 256 ? max_active >= swa_from : max_active >= attention_rows_mma_from(opts(TL), nh, nkv, hd))
                 : ctx + rows >= attention_rows_mma_from(opts(TL), nh, nkv, hd);
  expect("attention " + tag, down(dout, out.size()), out, rows_tolerance(tc_rows, 0, hd, ctx));
  if (window > 0) {  // sliding-window ring buffer (KvRef::ring > 0): bit-identical to flat cache across ring wraps
    const int ring = window + rows + 7;
    const size_t stride = size_t(nkv) * hd;
    Vec Kring(size_t(ring) * stride, 0.0), Vring(size_t(ring) * stride, 0.0);
    const int keep_from = std::max(0, ctx - ring);
    for (int p = keep_from; p < ctx; ++p) {
      const int cell = p % ring;
      std::copy_n(&Kc[size_t(p) * stride], stride, &Kring[size_t(cell) * stride]);
      std::copy_n(&Vc[size_t(p) * stride], stride, &Vring[size_t(cell) * stride]);
    }
    kv16 *dKr = up_f16(Kring), *dVr = up_f16(Vring);
    float *dqr = dev<float>(q.size()), *doutr = dev<float>(out.size());
    KvRef kvr;
    kvr.k = dKr;
    kvr.v = dVr;
    kvr.ring = ring;
    attn_prep(dqkv, ld, 0, 2 * nh * hd, 2 * nh * hd + nkv * hd, dqn, dkn, offset, 1e-6f, theta, rot, nh, nkv, hd, rows,
              P, kPosPosition, false, dqr, kvr, 0);
    attention_split(dqr, kvr, nh, nkv, hd, rows, causal, rows, float(1.0 / std::sqrt(hd)), P, dqkv + nh * hd, ld, doutr,
                    nh * hd, part, splits, TL, 0, window);
    expect("attention, sliding-window ring: same bits " + tag, down(doutr, out.size()), down(dout, out.size()), 0);
    for (void* p : std::initializer_list<void*>{dKr, dVr, dqr, doutr}) CK(cudaFree(p));
  }
  Vec alone;  // causal: each row's bits decoded alone
  if (causal) {  // each row alone (decoding) gives the bits of all rows together (verification)
    const Vec all = down(dout, out.size());
    float* dout1 = dev<float>(out.size());
    for (int r = 0; r < rows; ++r)
      attention_split(dq + size_t(r) * nh * hd, dK, dV, nh, nkv, hd, 1, true, 1, float(1.0 / std::sqrt(hd)), P,
                      dqkv + size_t(r) * ld + nh * hd, ld, dout1 + size_t(r) * nh * hd, nh * hd, part, splits, TL, r,
                      window);
    alone = down(dout1, out.size());
    expect("attention row by row: same bits " + tag, alone, all, 0);
  }
  if (window == 0) {  // the float32 kernels alone, the tensor-core one for every row, and each for half the rows
    struct Choice {
      const char* name;
      bool mma;
      int from, parts;
    };
    const Choice choices[] = {{"float32 kernels", false, 0, 0},
                              {"tensor cores", true, 0, 0},
                              {"tensor cores from the middle row", true, ctx + rows / 2 + 1, 0},
                              {"tensor cores, q and p in one part", true, 0, 1},
                              {"tensor cores, q and p in two parts", true, 0, 2},
                              {"tensor cores, q and p in three parts", true, 0, 3}};
    for (const Choice& c : choices) {
      KernelOptions o;
      o.rows_mma = c.mma;
      o.rows_mma_from = c.from;
      o.rows_mma_parts = c.parts;
      Launch LC = TL;
      LC.opt = &o;
      float* doutc = dev<float>(out.size());
      attention_split(dq, dK, dV, nh, nkv, hd, rows, causal, rows, float(1.0 / std::sqrt(hd)), P, dqkv + nh * hd, ld,
                      doutc, nh * hd, part, splits, LC, 0, window);
      expect(std::string("attention, ") + c.name + " " + tag, down(doutc, out.size()), out,
             rows_tolerance(c.mma, c.parts, hd, ctx));
      if (causal) {
        const Vec all = down(doutc, out.size());
        for (int r = 0; r < rows; ++r)
          attention_split(dq + size_t(r) * nh * hd, dK, dV, nh, nkv, hd, 1, true, 1, float(1.0 / std::sqrt(hd)), P,
                          dqkv + size_t(r) * ld + nh * hd, ld, doutc + size_t(r) * nh * hd, nh * hd, part, splits,
                          LC, r, window);
        expect(std::string("attention, ") + c.name + ", row by row: same bits " + tag, down(doutc, out.size()), all,
               0);
      }
    }
  }
  if (causal && window == 0 && attention_flash(dq, dK, dV, nh, nkv, hd, rows, float(1.0 / std::sqrt(hd)), P, dqkv + nh * hd, ld, dout,
                                nh * hd, TL)) {
    expect("attention, tensor cores (binary16 q and p) " + tag, down(dout, out.size()), out, 3e-3);
    // key tiles sit on absolute positions: a row's bits do not depend on where its pass starts
    if (rows > 1)
      expect_flash_splits("attention, tensor cores " + tag, dq, KvRef{dK, dV, nullptr, nullptr}, nh, nkv, hd, rows, P,
                          dqkv + nh * hd, ld, down(dout, out.size()));
    expect_windows<kv16>("attention, tensor cores " + tag, dq, dK, dV, nullptr, nullptr, nh, nkv, hd, rows, ctx + rows,
                         P, dqkv + nh * hd, ld, down(dout, out.size()));
  }
  if (causal && window == 0 && rows > FLYX_MAX_ROWS) {
    // attention() of more causal rows than a round has: a prefill pass on the tensor-core kernel where it takes the
    // pass (its bits); under attention=split on the split kernel (at head dim 512 16 rows at a time), each row the
    // bits it has alone; a wide round's rows (Launch::round_rows) on the split kernel together, each the same.
    const float sc = float(1.0 / std::sqrt(hd));
    const KvRef kv{dK, dV, nullptr, nullptr};
    float *dflash = dev<float>(out.size()), *dpass = dev<float>(out.size());
    const bool flashed =
        attention_flash(dq, dK, dV, nh, nkv, hd, rows, sc, P, dqkv + nh * hd, ld, dflash, nh * hd, TL);
    attention(dq, kv, nh, nkv, hd, rows, true, 0, sc, P, dqkv + nh * hd, ld, dpass, nh * hd, part, splits, TL);
    expect("attention(), a prefill pass: " + std::string(flashed ? "the tensor-core kernel's" : "each row's alone") +
               " bits " + tag,
           down(dpass, out.size()), flashed ? down(dflash, out.size()) : alone, 0);
    KernelOptions split_only;
    split_only.attention = kAttnSplit;
    Launch LS = TL;
    LS.opt = &split_only;
    attention(dq, kv, nh, nkv, hd, rows, true, 0, sc, P, dqkv + nh * hd, ld, dpass, nh * hd, part, splits, LS);
    const Vec split_pass = down(dpass, out.size());
    expect("attention(), a prefill pass under attention=split " + tag, split_pass, out,
           rows_tolerance(tc_rows, 0, hd, ctx));
    expect("attention(), a prefill pass under attention=split: each row's bits alone " + tag, split_pass, alone, 0);
    Launch LR = TL;
    LR.round_rows = true;
    attention(dq, kv, nh, nkv, hd, rows, true, 0, sc, P, dqkv + nh * hd, ld, dpass, nh * hd, part, splits, LR);
    expect("attention(), a wide round's rows: each row's bits alone " + tag, down(dpass, out.size()), alone, 0);
    CK(cudaFree(dflash));
    CK(cudaFree(dpass));
  }
}

// The out projection's input at head dim 512 (Gemma 4's global layers), which an attention layer has attention()
// write itself in a pass that attention_flash_takes says the tensor-core prefill takes (regions/layers.cpp): with no
// output attention() leaves the rows where split_out puts them, in bf16 the bits the prefill GEMM stages from its
// float32 rows, in float32 (a scratch that keeps them for NVFP4 inputs) those rows' bits, and gemm_presplit on them
// gives gemm's bits on those rows; passes of 17 to 100 rows (part of a tile of 64, a tile, a tile and part of the
// next), over every key and in a sliding window.  attention_flash_takes says no to the others (option attention=split,
// a sliding window over a ring that keeps first positions for good, FP8 caches, a round's rows, 16 rows or fewer); a
// prefill pass of more than 16 rows among them attention() runs 16 rows at a time on the split kernel into float32 rows
// alone (no output refused), which the layer gives it there.
void test_attention_staged(int nh, int nkv, int ctx) {
  constexpr int hd = 512, N = 128, most = 100, splits = 8;  // N: the out projection's columns (the test's)
  seed("attention staged", nh, nkv, ctx);
  const int qw = nh * hd, cap = ctx + most;
  const Vec Kc = randv(size_t(cap) * nkv * hd), Vc = randv(size_t(cap) * nkv * hd);
  const Vec q = randv(size_t(most) * qw), w = randv(size_t(N) * qw, 0.05);
  kv16 *dK = up_f16(Kc), *dV = up_f16(Vc);
  float *dq = up(q), *d_rows = dev<float>(size_t(most) * qw);
  float *y_rows = dev<float>(size_t(most) * N), *y_staged = dev<float>(size_t(most) * N);
  float* part = dev<float>(attention_partial_floats(FLYX_MAX_ROWS, nh, hd, splits));
  bf16* dw = up_bf16(w);
  DevParams* P = params(ctx);
  const KvRef kv{dK, dV, nullptr, nullptr};
  const float scale = float(1.0 / std::sqrt(hd));
  const std::string shape =
      "hd 512, " + std::to_string(nh) + " heads over " + std::to_string(nkv) + ", ctx " + std::to_string(ctx);
  auto verdict = [](bool ok, const std::string& what) {
    std::printf("  %-4s %-48s\n", ok ? "ok" : "FAIL", what.c_str());
    g_fail += !ok;
  };
  for (const int window : {0, 32}) {
    for (const int rows : {17, 40, 64, 100}) {
      const std::string tag = shape + ", " + std::to_string(rows) + " rows" +
                              (window ? ", window " + std::to_string(window) : std::string());
      const size_t n = size_t(rows) * qw, ny = size_t(rows) * N;
      verdict(attention_flash_takes(kv, hd, rows, window, TL),
              "attention_flash_takes: a pass on the tensor cores, " + tag);
      for (const bool f32_rows : {false, true}) {
        const std::string form = f32_rows ? "float32" : "bf16";
        const size_t bytes = scratch_bytes(rows, qw, false, f32_rows);
        unsigned char* mem = dev<unsigned char>(bytes);
        Scratch sc = scratch_in(mem, bytes, rows, qw, false, f32_rows);
        Launch L = TL;
        L.scratch = &sc;
        attention(dq, kv, nh, nkv, hd, rows, true, 0, scale, P, nullptr, 0, d_rows, qw, part, splits, L, 0, window);
        const Vec rows32 = down(d_rows, n);
        attention(dq, kv, nh, nkv, hd, rows, true, 0, scale, P, nullptr, 0, nullptr, qw, part, splits, L, 0, window);
        std::vector<uint16_t> staged16(n), gemm16(n);
        if (f32_rows) {
          expect("attention()'s float32 staged rows: its float32 rows' bits, " + tag, down(sc.af32, n), rows32, 0);
        } else {
          CK(cudaDeviceSynchronize());
          CK(cuda_copy(staged16.data(), sc.abuf, n * 2, cudaMemcpyDeviceToHost));
        }
        gemm_presplit(dw, N, qw, y_staged, N, rows, false, L);
        if (!f32_rows) CK(cudaMemsetAsync(sc.abuf, 0xff, n * 2, L.st));  // NaNs: the rows read back are gemm's staging
        gemm(d_rows, qw, dw, N, qw, y_rows, N, rows, false, L);  // the float32 rows staged in bf16 (abuf), the GEMM
        if (!f32_rows) {
          CK(cudaDeviceSynchronize());
          CK(cuda_copy(gemm16.data(), sc.abuf, n * 2, cudaMemcpyDeviceToHost));
          verdict(staged16 == gemm16, "attention()'s bf16 staged rows: the GEMM's staging of its float32 rows, " + tag);
        }
        expect("gemm_presplit on attention()'s " + form + " staged rows: gemm's bits on its float32 rows, " + tag,
               down(y_staged, ny), down(y_rows, ny), 0);
        CK(cudaFree(mem));
      }
    }
  }
  // The passes the tensor-core kernel does not take; of more than 16 rows, float32 rows alone.
  const int rows = 40, window = 32;
  KernelOptions split_only;
  split_only.attention = kAttnSplit;
  Launch LS = TL, LR = TL;
  LS.opt = &split_only;
  LR.round_rows = true;
  KvRef fp8 = kv;
  fp8.ks = fp8.vs = part;  // scales: an FP8 cache, all the predicate reads of one
  KvRef kept = kv;  // a ring whose first 4 slots keep positions 0..3 for good (the MTP layer's), which no kernel reads
  kept.ring = 64;
  kept.sink = 4;
  const std::string tag = shape + ", " + std::to_string(rows) + " rows";
  verdict(!attention_flash_takes(kv, hd, rows, 0, LS), "attention_flash_takes: not under attention=split, " + tag);
  verdict(!attention_flash_takes(kept, hd, rows, window, TL),
          "attention_flash_takes: not a sliding window over positions kept for good, " + tag);
  verdict(!attention_flash_takes(fp8, hd, rows, 0, TL), "attention_flash_takes: not on FP8 caches, " + tag);
  verdict(!attention_flash_takes(fp8, hd, rows, window, TL),
          "attention_flash_takes: not a window on FP8 caches, " + tag);
  verdict(!attention_flash_takes(kv, hd, rows, 0, LR), "attention_flash_takes: not a round's rows, " + tag);
  verdict(!attention_flash_takes(kv, hd, FLYX_MAX_ROWS, 0, TL), "attention_flash_takes: not 16 rows, " + shape);
  auto refused = [&](const KvRef& cache, const Launch& L, int win) {
    try {
      attention(dq, cache, nh, nkv, hd, rows, true, 0, scale, P, nullptr, 0, nullptr, qw, part, splits, L, 0, win);
    } catch (const std::logic_error&) {
      return true;
    }
    return false;
  };
  verdict(refused(kv, LS, 0), "attention() under attention=split: no output refused, " + tag);
  verdict(refused(kept, TL, window),
          "attention() of a sliding window over positions kept for good: no output refused, " + tag);
  for (void* p : std::initializer_list<void*>{dK, dV, dq, d_rows, y_rows, y_staged, part, dw, P}) CK(cudaFree(p));
}

// FP8 K/V cache (e4m3, scale = row amax / 448): attn_prep writes it, every
// attention path reads it.  The reference attends over the cache exactly as
// stored (codes times scales, decoded in float64), so the attention
// tolerances are those of the binary16 cache; the writer is checked on its own:
// every value within half an e4m3 step of the exact K / V.  qk_norm false: no q/k norms (Llama).
double e4m3_value(uint8_t b) { return ops::e4m3_to_double(b); }

void test_attention_fp8(int hd, int rot, int nh, int nkv, int rows, int ctx, double theta, bool qk_norm) {
  static bool checked_e4m3_sw = false;
  if (!checked_e4m3_sw) {
    checked_e4m3_sw = true;
    uint16_t *d_swb = dev<uint16_t>(256), *d_refb = dev<uint16_t>(256);
    float *d_swf = dev<float>(256), *d_reff = dev<float>(256);
    k_check_e4m3_sw<<<1, 64>>>(d_swb, d_refb, d_swf, d_reff);
    CK(cudaDeviceSynchronize());
    std::vector<uint16_t> swb(256), refb(256);
    std::vector<float> swf(256), reff(256);
    CK(cuda_copy(swb.data(), d_swb, 256 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CK(cuda_copy(refb.data(), d_refb, 256 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CK(cuda_copy(swf.data(), d_swf, 256 * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cuda_copy(reff.data(), d_reff, 256 * sizeof(float), cudaMemcpyDeviceToHost));
    bool ok = true;
    for (int b = 0; b < 256; ++b) {
      if ((b & 0x7f) == 0x7f) continue;  // NaN codes are never emitted by __NV_SATFINITE
      uint32_t sw_fbits = 0, ref_fbits = 0;
      std::memcpy(&sw_fbits, &swf[b], 4);
      std::memcpy(&ref_fbits, &reff[b], 4);
      ok &= swb[b] == refb[b] && sw_fbits == ref_fbits && double(swf[b]) == e4m3_value(uint8_t(b));
    }
    std::printf("  %-4s %-48s\n", ok ? "ok" : "FAIL", "e4m3 Ampere branchless unpack (all 254 finite codes)");
    if (!ok) ++g_fail;
    cudaFree(d_swb);
    cudaFree(d_refb);
    cudaFree(d_swf);
    cudaFree(d_reff);
  }
  seed(qk_norm ? "attention fp8" : "attention fp8, no q/k norms", hd, rot, nh, nkv, rows, ctx, theta);
  const int ld = 2 * nh * hd + 2 * nkv * hd;
  const int total = ctx + rows, cap = total + 16;
  Vec qkv = randv(size_t(rows) * ld), qn = randv(hd, 0.2), kn = randv(hd, 0.2);
  const float offset = 1.0f;
  const double *qw = qk_norm ? qn.data() : nullptr, *kw = qk_norm ? kn.data() : nullptr;
  // the cache before this pass: random rows, quantized here the way attn_prep does
  std::vector<uint8_t> K8(size_t(cap) * nkv * hd, 0), V8(K8.size(), 0);
  std::vector<float> Ks(size_t(cap) * nkv, 0.f), Vs(Ks.size(), 0.f);
  for (int pos = 0; pos < ctx; ++pos)
    for (int j = 0; j < nkv; ++j)
      for (int kv = 0; kv < 2; ++kv) {
        Vec x = randv(hd);
        double amax = 0;
        for (double v : x) amax = std::max(amax, std::fabs(v));
        const float sc = float(amax) / 448.f;
        (kv ? Vs : Ks)[size_t(pos) * nkv + j] = sc;
        for (int d = 0; d < hd; ++d)
          (kv ? V8 : K8)[(size_t(pos) * nkv + j) * hd + d] = __nv_cvt_float_to_fp8(float(x[d]) / sc, __NV_SATFINITE, __NV_E4M3);
      }
  uint8_t *dK = dev<uint8_t>(K8.size()), *dV = dev<uint8_t>(V8.size());
  float *dKs = dev<float>(Ks.size()), *dVs = dev<float>(Vs.size());
  CK(cuda_copy(dK, K8.data(), K8.size(), cudaMemcpyHostToDevice));
  CK(cuda_copy(dV, V8.data(), V8.size(), cudaMemcpyHostToDevice));
  CK(cuda_copy(dKs, Ks.data(), Ks.size() * 4, cudaMemcpyHostToDevice));
  CK(cuda_copy(dVs, Vs.data(), Vs.size() * 4, cudaMemcpyHostToDevice));
  const KvRef kv{dK, dV, dKs, dVs};
  float *dqkv = up(qkv), *dq = dev<float>(size_t(rows) * nh * hd), *dout = dev<float>(size_t(rows) * nh * hd);
  float *dqn = qk_norm ? up(qn) : nullptr, *dkn = qk_norm ? up(kn) : nullptr;
  DevParams* P = params(ctx);
  attn_prep(dqkv, ld, 0, 2 * nh * hd, 2 * nh * hd + nkv * hd, dqn, dkn, offset, 1e-6f, theta, rot, nh, nkv, hd, rows, P,
            kPosPosition, false, dq, kv, 0);
  // the cache as stored, decoded
  CK(cuda_copy(K8.data(), dK, K8.size(), cudaMemcpyDeviceToHost));
  CK(cuda_copy(V8.data(), dV, V8.size(), cudaMemcpyDeviceToHost));
  CK(cuda_copy(Ks.data(), dKs, Ks.size() * 4, cudaMemcpyDeviceToHost));
  CK(cuda_copy(Vs.data(), dVs, Vs.size() * 4, cudaMemcpyDeviceToHost));
  Vec Kr(K8.size()), Vr(V8.size());
  for (size_t i = 0; i < K8.size(); ++i) {
    Kr[i] = e4m3_value(K8[i]) * Ks[i / hd];
    Vr[i] = e4m3_value(V8[i]) * Vs[i / hd];
  }
  // the writer: the new rows within half an e4m3 step (2^-4 relative, plus the row scale's floor) of exact K / V
  double worst = 0;
  Vec q(size_t(rows) * nh * hd), out(size_t(rows) * nh * hd);
  for (int r = 0; r < rows; ++r) {
    const int pos = ctx + r;
    for (int j = 0; j < nkv; ++j) {
      Vec k(hd);
      ops::prep_head(&qkv[size_t(r) * ld + 2 * nh * hd + j * hd], kw, hd, 1e-6, offset, pos, theta, rot, k.data());
      const double* v = &qkv[size_t(r) * ld + 2 * nh * hd + nkv * hd + j * hd];
      double ka = 0, va = 0;
      for (int d = 0; d < hd; ++d) ka = std::max(ka, std::fabs(k[d])), va = std::max(va, std::fabs(v[d]));
      for (int d = 0; d < hd; ++d) {
        const size_t at = (size_t(pos) * nkv + j) * hd + d;
        worst = std::max(worst, std::fabs(Kr[at] - k[d]) / (std::fabs(k[d]) / 16 + ka / 448 / 8 + 1e-30));
        worst = std::max(worst, std::fabs(Vr[at] - v[d]) / (std::fabs(v[d]) / 16 + va / 448 / 8 + 1e-30));
      }
    }
  }
  for (int r = 0; r < rows; ++r)
    for (int h = 0; h < nh; ++h) {
      double* qr = &q[(size_t(r) * nh + h) * hd];
      ops::prep_head(&qkv[size_t(r) * ld + h * hd], qw, hd, 1e-6, offset, ctx + r, theta, rot, qr);
      ops::attend(qr, Kr.data(), Vr.data(), ctx + r + 1, nkv, hd, h / (nh / nkv), 1.0 / std::sqrt(hd),
                  &out[(size_t(r) * nh + h) * hd]);
      for (int d = 0; d < hd; ++d) out[(size_t(r) * nh + h) * hd + d] *= ops::sigmoid(qkv[size_t(r) * ld + nh * hd + h * hd + d]);
    }
  const std::string tag = "hd " + std::to_string(hd) + " rows " + std::to_string(rows) + " ctx " + std::to_string(ctx) +
                          (qk_norm ? "" : " no q/k norms");
  const bool ok = worst <= 1.0;
  std::printf("  %-4s %-48s %.2f (limit 1)\n", ok ? "ok" : "FAIL", ("fp8 K/V written, error / half step " + tag).c_str(), worst);
  if (!ok) ++g_fail;
  const int splits = 5;
  float* part = dev<float>(attention_partial_floats(rows, nh, hd, splits));
  attention_split(dq, kv, nh, nkv, hd, rows, true, rows, float(1.0 / std::sqrt(hd)), P, dqkv + nh * hd, ld, dout, nh * hd,
                  part, splits, TL);
  const bool tc_rows = ctx + rows >= attention_rows_mma_from(opts(TL), nh, nkv, hd);
  expect("attention, fp8 cache " + tag, down(dout, out.size()), out, rows_tolerance(tc_rows, 0, hd, ctx));
  const Vec all = down(dout, out.size());
  float* dout1 = dev<float>(out.size());
  for (int r = 0; r < rows; ++r)
    attention_split(dq + size_t(r) * nh * hd, kv, nh, nkv, hd, 1, true, 1, float(1.0 / std::sqrt(hd)), P,
                    dqkv + size_t(r) * ld + nh * hd, ld, dout1 + size_t(r) * nh * hd, nh * hd, part, splits, TL, r);
  expect("attention, fp8 cache, row by row: same bits " + tag, down(dout1, out.size()), all, 0);
  {  // the tensor-core round kernel for every row, and for the rows from the middle one
    struct Choice {
      const char* name;
      int from, parts;
    };
    const Choice choices[] = {{"tensor cores", 0, 0},
                              {"tensor cores from the middle row", ctx + rows / 2 + 1, 0},
                              {"tensor cores, q and p in one part", 0, 1},
                              {"tensor cores, q and p in two parts", 0, 2},
                              {"tensor cores, q and p in three parts", 0, 3}};
    for (const Choice& c : choices) {
      KernelOptions o;
      o.rows_mma = true;
      o.rows_mma_from = c.from;
      o.rows_mma_parts = c.parts;
      Launch LC = TL;
      LC.opt = &o;
      float* doutc = dev<float>(out.size());
      attention_split(dq, kv, nh, nkv, hd, rows, true, rows, float(1.0 / std::sqrt(hd)), P, dqkv + nh * hd, ld, doutc,
                      nh * hd, part, splits, LC);
      expect(std::string("attention, fp8 cache, ") + c.name + " " + tag, down(doutc, out.size()), out,
             rows_tolerance(true, c.parts, hd, ctx));
      const Vec rows_all = down(doutc, out.size());
      for (int r = 0; r < rows; ++r)
        attention_split(dq + size_t(r) * nh * hd, kv, nh, nkv, hd, 1, true, 1, float(1.0 / std::sqrt(hd)), P,
                        dqkv + size_t(r) * ld + nh * hd, ld, doutc + size_t(r) * nh * hd, nh * hd, part, splits, LC, r);
      expect(std::string("attention, fp8 cache, ") + c.name + ", row by row: same bits " + tag,
             down(doutc, out.size()), rows_all, 0);
    }
  }
  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, 0));
  {  // q as e4m3: on the binary16 tensor cores everywhere, on the FP8 ones where they sum in float32
    // The reference with q rounded as the kernel rounds it: each query vector times 2^(8 - e), its largest |value|
    // below 2^e, to the nearest e4m3, and back.
    const Vec qk = down(dq, size_t(rows) * nh * hd);
    Vec out8(out.size()), q8(hd);
    for (int r = 0; r < rows; ++r)
      for (int h = 0; h < nh; ++h) {
        const double* x = &qk[(size_t(r) * nh + h) * hd];
        double mx = 0;
        for (int d = 0; d < hd; ++d) mx = std::max(mx, std::fabs(x[d]));
        int ex = 0;
        std::frexp(mx, &ex);
        for (int d = 0; d < hd; ++d)
          q8[d] = std::ldexp(e4m3_value(__nv_cvt_float_to_fp8(float(std::ldexp(x[d], 8 - ex)), __NV_SATFINITE,
                                                              __NV_E4M3)),
                             ex - 8);
        double* o = &out8[(size_t(r) * nh + h) * hd];
        ops::attend(q8.data(), Kr.data(), Vr.data(), ctx + r + 1, nkv, hd, h / (nh / nkv), 1.0 / std::sqrt(hd), o);
        for (int d = 0; d < hd; ++d) o[d] *= ops::sigmoid(qkv[size_t(r) * ld + nh * hd + h * hd + d]);
      }
    for (const bool fp8_mma : {false, true}) {
      if (fp8_mma && prop.major * 10 + prop.minor < 90) continue;  // as the backend sets KernelOptions::fp8_mma
      const std::string how = fp8_mma ? "q in e4m3 " : "q in e4m3 on binary16 ";
      KernelOptions o;
      o.rows_mma = true;
      o.rows_mma_from = 0;
      o.rows_mma_q8 = true;
      o.fp8_mma = fp8_mma;
      Launch LC = TL;
      LC.opt = &o;
      float* doutc = dev<float>(out.size());
      attention_split(dq, kv, nh, nkv, hd, rows, true, rows, float(1.0 / std::sqrt(hd)), P, dqkv + nh * hd, ld, doutc,
                      nh * hd, part, splits, LC);
      expect("attention, fp8 cache, tensor cores, " + how + tag, down(doutc, out.size()), out8,
             rows_tolerance(true, 0, hd, ctx));
      const Vec rows_all = down(doutc, out.size());
      for (int r = 0; r < rows; ++r)
        attention_split(dq + size_t(r) * nh * hd, kv, nh, nkv, hd, 1, true, 1, float(1.0 / std::sqrt(hd)), P,
                        dqkv + size_t(r) * ld + nh * hd, ld, doutc + size_t(r) * nh * hd, nh * hd, part, splits, LC, r);
      expect("attention, fp8 cache, tensor cores, " + how + "row by row: same bits " + tag, down(doutc, out.size()),
             rows_all, 0);
    }
  }
  if (attention_flash(dq, kv, nh, nkv, hd, rows, float(1.0 / std::sqrt(hd)), P, dqkv + nh * hd, ld, dout, nh * hd, TL)) {
    expect("attention, fp8 cache, tensor cores " + tag, down(dout, out.size()), out, 3e-3);
    const Vec whole = down(dout, out.size());
    if (rows > 1)
      expect_flash_splits("attention, fp8 cache, tensor cores " + tag, dq, kv, nh, nkv, hd, rows, P, dqkv + nh * hd,
                          ld, whole);
    expect_windows<uint8_t>("attention, fp8 cache, tensor cores " + tag, dq, dK, dV, dKs, dVs, nh, nkv, hd, rows,
                            ctx + rows, P, dqkv + nh * hd, ld, whole);
    if (hd == 256 && nh == 24 && nkv == 4 && rows >= 16) {
      for (int hb : {2, 6})
        expect_windows<uint8_t>("attention, fp8 grouped, " + std::to_string(hb) + " heads/block " + tag, dq, dK, dV,
                                dKs, dVs, nh, nkv, hd, rows, ctx + rows, P, dqkv + nh * hd, ld, whole, hb);
      // A history-only window [0, 16) of a pass whose rows end in a short query tile (a GPU whose table has no
      // partial_history rule takes the plain grouped kernel there: its last tile keeps the whole-row-block guard).
      // Every query sees all 16 keys; the output is the reference over those keys, whichever kernel takes the window.
      if (rows % 16 != 0 && ctx >= 16) {
        Vec window_out(out.size());
        for (int r = 0; r < rows; ++r)
          for (int h = 0; h < nh; ++h) {
            double* o = &window_out[(size_t(r) * nh + h) * hd];
            ops::attend(&q[(size_t(r) * nh + h) * hd], Kr.data(), Vr.data(), 16, nkv, hd, h / (nh / nkv),
                        1.0 / std::sqrt(hd), o);
            for (int d = 0; d < hd; ++d) o[d] *= ops::sigmoid(qkv[size_t(r) * ld + nh * hd + h * hd + d]);
          }
        FlashWindow fw;
        fw.k_lo = 0;
        fw.k_hi = 16;
        fw.history = true;
        for (int hb : {2, 3, 6})
          for (const bool partial_history : {false, true}) {
            CK(cudaMemset(dout, 0, out.size() * sizeof(float)));
            const bool ran = attention_flash_gqa_cfg(hb, dq, kv, nh, nkv, hd, rows, float(1.0 / std::sqrt(hd)), P,
                                                     dqkv + nh * hd, ld, dout, nh * hd, TL, 0, fw, partial_history);
            const std::string what = std::string("attention, fp8 grouped, ") + std::to_string(hb) +
                                     " heads/block, history window [0,16) of a short tail tile, " +
                                     (partial_history ? "partial_history rule" : "no rule (the plain kernel)") + " " + tag;
            if (!ran && !kEveryFlashConfig) {
              std::printf("  skip %s: configuration not compiled for this GPU\n", what.c_str());
              continue;
            }
            if (!ran) {
              std::printf("  FAIL %s: configuration unavailable\n", what.c_str());
              ++g_fail;
              continue;
            }
            expect(what, down(dout, out.size()), window_out, 3e-3);
          }
      }
      // Edge cases for deferred FP8 V scaling across FlashWindow boundaries:
      // zero-V window (kGqaVeUnset), tiny-scale window (1e-20), growing-scale window (1e+10),
      // and a masked future key with huge V scale (1e+35) that must never yield 0 * +INF = NaN.
      const int total_k = ctx + rows;
      std::vector<float> vs_edge(size_t(total_k) * nkv, 1e-20f);
      for (int pos = 0; pos < total_k; ++pos) {
        const float sv = pos < 64 ? 0.f : (pos < ctx + 8 ? 1e-20f : (pos < ctx + 12 ? 1e25f : 1e10f));
        for (int h = 0; h < nkv; ++h) vs_edge[size_t(pos) * nkv + h] = sv;
      }
      float* dVs_edge = dev<float>(vs_edge.size());
      CK(cuda_copy(dVs_edge, vs_edge.data(), vs_edge.size() * sizeof(float), cudaMemcpyHostToDevice));
      std::vector<uint8_t> v_bytes(size_t(total_k) * nkv * hd);
      CK(cuda_copy(v_bytes.data(), dV, v_bytes.size(), cudaMemcpyDeviceToHost));
      Vec Vr_edge(v_bytes.size());
      for (int pos = 0; pos < total_k; ++pos)
        for (int h = 0; h < nkv; ++h) {
          const double sv = vs_edge[size_t(pos) * nkv + h];
          for (int d = 0; d < hd; ++d) {
            const size_t idx = (size_t(pos) * nkv + h) * hd + d;
            Vr_edge[idx] = e4m3_value(v_bytes[idx]) * sv;
          }
        }
      const Vec q_edge = down(dq, size_t(rows) * nh * hd);
      Vec out_edge(out.size());
      for (int r = 0; r < rows; ++r)
        for (int h = 0; h < nh; ++h) {
          double* o = &out_edge[(size_t(r) * nh + h) * hd];
          ops::attend(&q_edge[(size_t(r) * nh + h) * hd], Kr.data(), Vr_edge.data(), ctx + r + 1, nkv, hd,
                      h / (nh / nkv), 1.0 / std::sqrt(hd), o);
          for (int d = 0; d < hd; ++d) o[d] *= ops::sigmoid(qkv[size_t(r) * ld + nh * hd + h * hd + d]);
        }
      const KvRef kv_edge{dK, dV, dKs, dVs_edge};
      attention_flash(dq, kv_edge, nh, nkv, hd, rows, float(1.0 / std::sqrt(hd)), P, dqkv + nh * hd, ld, dout,
                      nh * hd, TL);
      const Vec got_edge = down(dout, out_edge.size());
      expect("attention, fp8 deferred V-scale multi-binade & huge masked scale " + tag, got_edge, out_edge, 3e-3);
      for (int hb : {2, 3, 6})
        expect_windows<uint8_t>("attention, fp8 multi-binade, " + std::to_string(hb) + " heads/block " + tag, dq, dK,
                                dV, dKs, dVs_edge, nh, nkv, hd, rows, total_k, P, dqkv + nh * hd, ld, got_edge, hb);
      if (ctx >= 7 * kAttnMinSplitKeys && rows > FLYX_MAX_ROWS) {
        const float scale = float(1.0 / std::sqrt(hd));
        float* scratch = dev<float>(attention_partial_floats(rows, nh, hd, 7));
        auto expect_bits = [&](const char* name, const Vec& actual, const Vec& expected) {
          const bool same = std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(double)) == 0;
          std::printf("  %-4s %s %s\n", same ? "ok" : "FAIL", name, tag.c_str());
          if (!same) ++g_fail;
        };
        for (int nsplit : {7, 2}) {
          auto run = [&](int hb, int first, int count, const KvRef& cache) {
            const size_t offset = size_t(first) * nh * hd;
            return attention_flash_gqa_split(hb, dq + offset, cache, nh, nkv, hd, count, ctx, nsplit, scale, P,
                                             dqkv + size_t(first) * ld + nh * hd, ld, dout + offset, nh * hd,
                                             scratch, TL, first);
          };
          Vec first_config;
          for (int hb : {2, 3, 6}) {
            if (!run(hb, 0, rows, kv)) {
              std::printf("  %-4s attention, FP8 split-KV s%d, %d heads/block: %s %s\n",
                          kEveryFlashConfig ? "FAIL" : "skip", nsplit, hb,
                          kEveryFlashConfig ? "refused" : "not compiled for this GPU", tag.c_str());
              if (kEveryFlashConfig) ++g_fail;
              continue;
            }
            const Vec split_all = down(dout, out.size());
            expect("attention, FP8 grouped split-KV s" + std::to_string(nsplit) + " " + tag, split_all, out, 3e-3);
            if (first_config.empty()) first_config = split_all;
            else expect_bits("attention, FP8 split-KV head packing: same bits", split_all, first_config);
            for (int cut : {16, 17, 32, 33}) {
              if (!run(hb, 0, cut, kv) || !run(hb, cut, rows - cut, kv)) ++g_fail;
              expect_bits("attention, FP8 split-KV across row tiles: same bits", down(dout, out.size()), split_all);
            }
            if (!run(hb, 0, rows, kv_edge)) ++g_fail;
            expect("attention, FP8 split-KV s" + std::to_string(nsplit) + " masked large V scale " + tag,
                   down(dout, out.size()), out_edge, 3e-3);
          }
        }
        CK(cudaFree(scratch));
      }
      CK(cudaFree(dVs_edge));
    }
  }
}

// NVFP4 K/V cache (E2M1 codes + E4M3 scale per 16 values + FP32 row factor inv = 1 / (2688 / amax)):
// verifies exhaustive decode exactness, bit-exact k_attn_prep vs ops::kv_nvfp4_pack across R=1 / batch / chunked,
// attention_split (GQA), attention_rows_mma (chain & tree), attention_flash (splits, windows, packing),
// deferred V-scale extreme binades + zero V rows, and kv_window / compact_kv byte-exactness.
void test_attention_nvfp4(int hd, int rot, int nh, int nkv, int rows, int ctx, double theta, bool qk_norm) {
  static bool checked_decode = false;
  if (!checked_decode) {
    checked_decode = true;
    const size_t n = 127u * 16u;
    float *df16 = dev<float>(n), *df32 = dev<float>(n);
    k_check_nvfp4_decode<<<127, 1>>>(df16, df32);
    CK(cudaDeviceSynchronize());
    std::vector<float> hf16(n), hf32(n);
    CK(cuda_copy(hf16.data(), df16, n * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cuda_copy(hf32.data(), df32, n * sizeof(float), cudaMemcpyDeviceToHost));
    bool ok = true;
    for (int s = 0; s <= 0x7E; ++s) {
      const double sv = ops::e4m3_to_double(uint8_t(s));
      for (int c = 0; c < 16; ++c) {
        const double want = ops::e2m1_to_double(uint8_t(c)) * sv;
        ok &= (double(hf16[size_t(s) * 16u + size_t(c)]) == want &&
               double(hf32[size_t(s) * 16u + size_t(c)]) == want);
      }
    }
    std::printf("  %-4s %-48s\n", ok ? "ok" : "FAIL", "nvfp4 e2m1 * e4m3 decode exactness (16 x 127)");
    if (!ok) ++g_fail;
    CK(cudaFree(df16));
    CK(cudaFree(df32));
  }
  seed(qk_norm ? "attention nvfp4" : "attention nvfp4, no q/k norms", hd, rot, nh, nkv, rows, ctx, theta);
  const int ld = 2 * nh * hd + 2 * nkv * hd;
  const int total = ctx + rows, cap = total + 32;
  const size_t pr = ops::kv_nvfp4_row_bytes(nkv, hd);
  if (KvRef::nvfp4_row(nkv, hd) != int(pr)) {
    std::printf("  FAIL KvRef::nvfp4_row(%d, %d) mismatch\n", nkv, hd);
    ++g_fail;
  }
  Vec qkv = randv(size_t(rows) * ld), qn = randv(hd, 0.2), kn = randv(hd, 0.2);
  // Inject writer edge cases into the first row when present: zero/tiny/-0/outlier values.
  if (rows >= 2) {
    for (int d = 0; d < hd; ++d) {
      qkv[size_t(0) * ld + 2 * nh * hd + d] = (d & 1) ? -0.0 : 0.0;                 // all-zero K head 0
      qkv[size_t(0) * ld + 2 * nh * hd + nkv * hd + d] = (d == 0) ? 500.0 : 1e-5;   // outlier V head 0
    }
    if (nkv >= 2) {
      for (int d = 0; d < hd; ++d) {
        qkv[size_t(1) * ld + 2 * nh * hd + hd + d] *= 1e-6;  // tiny K head 1
      }
    }
  }
  const float offset = 1.0f;
  const double *qw = qk_norm ? qn.data() : nullptr, *kw = qk_norm ? kn.data() : nullptr;

  // Prefix cache [0, ctx) packed on host via ops::kv_nvfp4_pack.
  std::vector<uint8_t> K4(size_t(cap) * pr, 0xA5u), V4(size_t(cap) * pr, 0x5Au);
  std::vector<float> Ks(size_t(cap) * nkv, 0.f), Vs(size_t(cap) * nkv, 0.f);
  for (int pos = 0; pos < ctx; ++pos) {
    std::vector<float> kf(size_t(nkv) * hd), vf(size_t(nkv) * hd);
    for (int j = 0; j < nkv; ++j) {
      Vec xk = randv(hd), xv = randv(hd);
      for (int d = 0; d < hd; ++d) {
        kf[size_t(j) * hd + d] = float(xk[d]);
        vf[size_t(j) * hd + d] = float(xv[d]);
      }
    }
    ops::kv_nvfp4_pack(kf.data(), nkv, hd, K4.data() + size_t(pos) * pr, Ks.data() + size_t(pos) * nkv);
    ops::kv_nvfp4_pack(vf.data(), nkv, hd, V4.data() + size_t(pos) * pr, Vs.data() + size_t(pos) * nkv);
  }
  uint8_t *dK = dev<uint8_t>(K4.size()), *dV = dev<uint8_t>(V4.size());
  float *dKs = dev<float>(Ks.size()), *dVs = dev<float>(Vs.size());
  CK(cuda_copy(dK, K4.data(), K4.size(), cudaMemcpyHostToDevice));
  CK(cuda_copy(dV, V4.data(), V4.size(), cudaMemcpyHostToDevice));
  CK(cuda_copy(dKs, Ks.data(), Ks.size() * sizeof(float), cudaMemcpyHostToDevice));
  CK(cuda_copy(dVs, Vs.data(), Vs.size() * sizeof(float), cudaMemcpyHostToDevice));
  KvRef kv{dK, dV, dKs, dVs};
  kv.fmt = kv_storage::KvFormat::nvfp4;

  float *dqkv = up(qkv), *dq = dev<float>(size_t(rows) * nh * hd), *dout = dev<float>(size_t(rows) * nh * hd);
  float *dqn = qk_norm ? up(qn) : nullptr, *dkn = qk_norm ? up(kn) : nullptr;
  DevParams* P = params(ctx);
  attn_prep(dqkv, ld, 0, 2 * nh * hd, 2 * nh * hd + nkv * hd, dqn, dkn, offset, 1e-6f, theta, rot, nh, nkv, hd, rows, P,
            kPosPosition, false, dq, kv, 0);
  CK(cudaDeviceSynchronize());

  // Download written NVFP4 cache and verify bit-exact match vs ops::kv_nvfp4_pack (including zeroed pad bytes).
  CK(cuda_copy(K4.data(), dK, K4.size(), cudaMemcpyDeviceToHost));
  CK(cuda_copy(V4.data(), dV, V4.size(), cudaMemcpyDeviceToHost));
  CK(cuda_copy(Ks.data(), dKs, Ks.size() * sizeof(float), cudaMemcpyDeviceToHost));
  CK(cuda_copy(Vs.data(), dVs, Vs.size() * sizeof(float), cudaMemcpyDeviceToHost));

  const std::string tag = "hd " + std::to_string(hd) + " G " + std::to_string(nh / nkv) + " rows " +
                          std::to_string(rows) + " ctx " + std::to_string(ctx) + (qk_norm ? "" : " no q/k norms");
  // Compare writer output against R=1 row-by-row attn_prep AND against ops::kv_nvfp4_pack on the exact device K/V
  // values (for no-qk-norm V, float32 inputs are exact; for K after norm+rope, float32 rounding can differ by 1 ULP vs
  // double prep_head, so check bit-exactness across R=1 vs batch vs 3-chunk AND check V memcmp against host pack!).
  {
    uint8_t *dK1 = dev<uint8_t>(K4.size()), *dV1 = dev<uint8_t>(V4.size());
    float *dKs1 = dev<float>(Ks.size()), *dVs1 = dev<float>(Vs.size());
    float* dq1 = dev<float>(size_t(rows) * nh * hd);
    CK(cudaMemset(dK1, 0xCC, K4.size()));
    CK(cudaMemset(dV1, 0xCC, V4.size()));
    KvRef kv1{dK1, dV1, dKs1, dVs1};
    kv1.fmt = kv_storage::KvFormat::nvfp4;
    for (int r = 0; r < rows; ++r) {
      attn_prep(dqkv + size_t(r) * ld, ld, 0, 2 * nh * hd, 2 * nh * hd + nkv * hd, dqn, dkn, offset, 1e-6f, theta, rot,
                nh, nkv, hd, 1, P, kPosPosition, false, dq1 + size_t(r) * nh * hd, kv1, 0, r);
    }
    CK(cudaDeviceSynchronize());
    std::vector<uint8_t> K1(size_t(rows) * pr), V1(size_t(rows) * pr);
    std::vector<float> Ks1(size_t(rows) * nkv), Vs1(size_t(rows) * nkv);
    CK(cuda_copy(K1.data(), dK1 + size_t(ctx) * pr, K1.size(), cudaMemcpyDeviceToHost));
    CK(cuda_copy(V1.data(), dV1 + size_t(ctx) * pr, V1.size(), cudaMemcpyDeviceToHost));
    CK(cuda_copy(Ks1.data(), dKs1 + size_t(ctx) * nkv, Ks1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cuda_copy(Vs1.data(), dVs1 + size_t(ctx) * nkv, Vs1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    bool same_r1 = std::memcmp(K1.data(), K4.data() + size_t(ctx) * pr, K1.size()) == 0 &&
                   std::memcmp(V1.data(), V4.data() + size_t(ctx) * pr, V1.size()) == 0 &&
                   std::memcmp(Ks1.data(), Ks.data() + size_t(ctx) * nkv, Ks1.size() * sizeof(float)) == 0 &&
                   std::memcmp(Vs1.data(), Vs.data() + size_t(ctx) * nkv, Vs1.size() * sizeof(float)) == 0;
    // Also check chunked prefill (3 chunks) when rows >= 9.
    if (rows >= 9) {
      CK(cudaMemset(dK1, 0xDD, K4.size()));
      CK(cudaMemset(dV1, 0xDD, V4.size()));
      const int c1 = rows / 3, c2 = 2 * rows / 3;
      const int starts[3] = {0, c1, c2}, counts[3] = {c1, c2 - c1, rows - c2};
      for (int ci = 0; ci < 3; ++ci)
        attn_prep(dqkv + size_t(starts[ci]) * ld, ld, 0, 2 * nh * hd, 2 * nh * hd + nkv * hd, dqn, dkn, offset, 1e-6f,
                  theta, rot, nh, nkv, hd, counts[ci], P, kPosPosition, false, dq1 + size_t(starts[ci]) * nh * hd, kv1,
                  0, starts[ci]);
      CK(cudaDeviceSynchronize());
      CK(cuda_copy(K1.data(), dK1 + size_t(ctx) * pr, K1.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(V1.data(), dV1 + size_t(ctx) * pr, V1.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(Ks1.data(), dKs1 + size_t(ctx) * nkv, Ks1.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CK(cuda_copy(Vs1.data(), dVs1 + size_t(ctx) * nkv, Vs1.size() * sizeof(float), cudaMemcpyDeviceToHost));
      same_r1 &= std::memcmp(K1.data(), K4.data() + size_t(ctx) * pr, K1.size()) == 0 &&
                 std::memcmp(V1.data(), V4.data() + size_t(ctx) * pr, V1.size()) == 0 &&
                 std::memcmp(Ks1.data(), Ks.data() + size_t(ctx) * nkv, Ks1.size() * sizeof(float)) == 0 &&
                 std::memcmp(Vs1.data(), Vs.data() + size_t(ctx) * nkv, Vs1.size() * sizeof(float)) == 0;
    }
    // Check V bytes & row factors memcmp-equal ops::kv_nvfp4_pack bit-for-bit (V has no norm/rope, so identical float32).
    bool v_pack_exact = true;
    std::vector<uint8_t> ref_row(pr, 0xFFu);
    std::vector<float> ref_inv(size_t(nkv), 0.f), vf_row(size_t(nkv) * hd);
    for (int r = 0; r < rows; ++r) {
      for (int j = 0; j < nkv; ++j)
        for (int d = 0; d < hd; ++d)
          vf_row[size_t(j) * hd + d] = float(qkv[size_t(r) * ld + 2 * nh * hd + nkv * hd + j * hd + d]);
      ops::kv_nvfp4_pack(vf_row.data(), nkv, hd, ref_row.data(), ref_inv.data());
      v_pack_exact &= std::memcmp(ref_row.data(), V4.data() + size_t(ctx + r) * pr, pr) == 0 &&
                      std::memcmp(ref_inv.data(), Vs.data() + size_t(ctx + r) * nkv, size_t(nkv) * sizeof(float)) == 0;
    }
    std::printf("  %-4s %-48s\n", same_r1 ? "ok" : "FAIL", ("nvfp4 attn_prep R=1/batch/chunked bit-exact " + tag).c_str());
    if (!same_r1) ++g_fail;
    std::printf("  %-4s %-48s\n", v_pack_exact ? "ok" : "FAIL", ("nvfp4 attn_prep V memcmp == kv_nvfp4_pack " + tag).c_str());
    if (!v_pack_exact) ++g_fail;
    CK(cudaFree(dK1));
    CK(cudaFree(dV1));
    CK(cudaFree(dKs1));
    CK(cudaFree(dVs1));
    CK(cudaFree(dq1));
  }

  // Decode the stored NVFP4 cache via ops::kv_nvfp4_unpack for the float64 attention reference.
  Vec Kr(size_t(total) * nkv * hd), Vr(size_t(total) * nkv * hd);
  for (int pos = 0; pos < total; ++pos) {
    ops::kv_nvfp4_unpack(K4.data() + size_t(pos) * pr, Ks.data() + size_t(pos) * nkv, nkv, hd,
                         Kr.data() + size_t(pos) * nkv * hd);
    ops::kv_nvfp4_unpack(V4.data() + size_t(pos) * pr, Vs.data() + size_t(pos) * nkv, nkv, hd,
                         Vr.data() + size_t(pos) * nkv * hd);
  }
  Vec q(size_t(rows) * nh * hd), out(size_t(rows) * nh * hd);
  for (int r = 0; r < rows; ++r)
    for (int h = 0; h < nh; ++h) {
      double* qr = &q[(size_t(r) * nh + h) * hd];
      ops::prep_head(&qkv[size_t(r) * ld + h * hd], qw, hd, 1e-6, offset, ctx + r, theta, rot, qr);
      ops::attend(qr, Kr.data(), Vr.data(), ctx + r + 1, nkv, hd, h / (nh / nkv), 1.0 / std::sqrt(hd),
                  &out[(size_t(r) * nh + h) * hd]);
      for (int d = 0; d < hd; ++d)
        out[(size_t(r) * nh + h) * hd + d] *= ops::sigmoid(qkv[size_t(r) * ld + nh * hd + h * hd + d]);
    }

  const int splits = 5;
  const float scale = float(1.0 / std::sqrt(hd));
  float* part = dev<float>(attention_partial_floats(rows, nh, hd, splits));
  // 1) GQA float32 split-K (rows_mma = false) vs float64 and R=1 bit-exactness.
  {
    KernelOptions oc = *TL.opt;
    oc.rows_mma = false;
    Launch LC = TL;
    LC.opt = &oc;
    attention_split(dq, kv, nh, nkv, hd, rows, true, rows, scale, P, dqkv + nh * hd, ld, dout, nh * hd, part, splits, LC);
    expect("attention, nvfp4 gqa " + tag, down(dout, out.size()), out, ctx > 1000 ? 1e-4 : 2e-5);
    const Vec all = down(dout, out.size());
    float* dout1 = dev<float>(out.size());
    for (int r = 0; r < rows; ++r)
      attention_split(dq + size_t(r) * nh * hd, kv, nh, nkv, hd, 1, true, 1, scale, P,
                      dqkv + size_t(r) * ld + nh * hd, ld, dout1 + size_t(r) * nh * hd, nh * hd, part, splits, LC, r);
    expect("attention, nvfp4 gqa, row by row: same bits " + tag, down(dout1, out.size()), all, 0);
    CK(cudaFree(dout1));
  }
  // 2) attention_rows_mma: from 0, from middle row, 3 parts — vs float64 and row-by-row bit-exactness.
  {
    struct Choice {
      const char* name;
      int from, parts;
    };
    const Choice choices[] = {{"rows_mma", 0, 0},
                              {"rows_mma from middle", ctx + rows / 2 + 1, 0},
                              {"rows_mma 3 parts", 0, 3}};
    float* doutc = dev<float>(out.size());
    for (const Choice& c : choices) {
      KernelOptions o = *TL.opt;
      o.rows_mma = true;
      o.rows_mma_from = c.from;
      o.rows_mma_parts = c.parts;
      Launch LC = TL;
      LC.opt = &o;
      attention_split(dq, kv, nh, nkv, hd, rows, true, rows, scale, P, dqkv + nh * hd, ld, doutc, nh * hd, part, splits,
                      LC);
      expect(std::string("attention, nvfp4 ") + c.name + " " + tag, down(doutc, out.size()), out,
             rows_tolerance(true, c.parts, hd, ctx));
      const Vec rows_all = down(doutc, out.size());
      for (int r = 0; r < rows; ++r)
        attention_split(dq + size_t(r) * nh * hd, kv, nh, nkv, hd, 1, true, 1, scale, P,
                        dqkv + size_t(r) * ld + nh * hd, ld, doutc + size_t(r) * nh * hd, nh * hd, part, splits, LC, r);
      expect(std::string("attention, nvfp4 ") + c.name + ", row by row: same bits " + tag, down(doutc, out.size()),
             rows_all, 0);
    }
    CK(cudaFree(doutc));
  }
  // 3) Branching draft tree: GQA and rows_mma tree rounds must match decoding each path alone bit-for-bit.
  if (rows >= 5 && rows <= FLYX_MAX_ROWS) {
    TreeRows htree{};
    htree.n = rows;
    // Row 0 = root; rows 1..rows/2 = branch A; rows rows/2+1..rows-1 = branch B off root 0.
    const int mid = rows / 2;
    htree.depth[0] = 0;
    htree.path[0][0] = 0;
    for (int r = 1; r <= mid; ++r) {
      htree.depth[r] = r;
      for (int d = 0; d <= r; ++d) htree.path[r][d] = static_cast<unsigned char>(d);
    }
    for (int r = mid + 1; r < rows; ++r) {
      const int dep = r - mid;
      htree.depth[r] = dep;
      htree.path[r][0] = 0;
      for (int d = 1; d <= dep; ++d) htree.path[r][d] = static_cast<unsigned char>(mid + d);
    }
    TreeRows* dtree = dev<TreeRows>(1);
    CK(cuda_copy(dtree, &htree, sizeof(TreeRows), cudaMemcpyHostToDevice));
    uint8_t *dKt = dev<uint8_t>(K4.size()), *dVt = dev<uint8_t>(V4.size());
    float *dKst = dev<float>(Ks.size()), *dVst = dev<float>(Vs.size());
    CK(cuda_copy(dKt, dK, size_t(ctx) * pr, cudaMemcpyDeviceToDevice));
    CK(cuda_copy(dVt, dV, size_t(ctx) * pr, cudaMemcpyDeviceToDevice));
    CK(cuda_copy(dKst, dKs, size_t(ctx) * nkv * sizeof(float), cudaMemcpyDeviceToDevice));
    CK(cuda_copy(dVst, dVs, size_t(ctx) * nkv * sizeof(float), cudaMemcpyDeviceToDevice));
    KvRef kvt{dKt, dVt, dKst, dVst};
    kvt.fmt = kv_storage::KvFormat::nvfp4;
    float* dqt = dev<float>(size_t(rows) * nh * hd);
    attn_prep(dqkv, ld, 0, 2 * nh * hd, 2 * nh * hd + nkv * hd, dqn, dkn, offset, 1e-6f, theta, rot, nh, nkv, hd, rows,
              P, kPosPosition, false, dqt, kvt, 0, 0, dtree);
    float *dtout = dev<float>(out.size()), *dpath = dev<float>(size_t(nh) * hd);
    for (bool use_mma : {false, true}) {
      KernelOptions o = *TL.opt;
      o.rows_mma = use_mma;
      o.rows_mma_from = 0;
      Launch LC = TL;
      LC.opt = &o;
      attention_split(dqt, kvt, nh, nkv, hd, rows, true, rows, scale, P, dqkv + nh * hd, ld, dtout, nh * hd, part,
                      splits, LC, 0, 0, dtree);
      const Vec tree_out = down(dtout, out.size());
      // Decode branch B's last leaf (row rows-1) as a chain along its path and compare bit-for-bit.
      uint8_t *dKc = dev<uint8_t>(K4.size()), *dVc = dev<uint8_t>(V4.size());
      float *dKsc = dev<float>(Ks.size()), *dVsc = dev<float>(Vs.size());
      CK(cuda_copy(dKc, dK, size_t(ctx) * pr, cudaMemcpyDeviceToDevice));
      CK(cuda_copy(dVc, dV, size_t(ctx) * pr, cudaMemcpyDeviceToDevice));
      CK(cuda_copy(dKsc, dKs, size_t(ctx) * nkv * sizeof(float), cudaMemcpyDeviceToDevice));
      CK(cuda_copy(dVsc, dVs, size_t(ctx) * nkv * sizeof(float), cudaMemcpyDeviceToDevice));
      KvRef kvc{dKc, dVc, dKsc, dVsc};
      kvc.fmt = kv_storage::KvFormat::nvfp4;
      const int leaf = rows - 1, dep = htree.depth[leaf];
      float* dqc = dev<float>(size_t(nh) * hd);
      for (int d = 0; d <= dep; ++d) {
        const int sr = int(htree.path[leaf][d]);
        attn_prep(dqkv + size_t(sr) * ld, ld, 0, 2 * nh * hd, 2 * nh * hd + nkv * hd, dqn, dkn, offset, 1e-6f, theta,
                  rot, nh, nkv, hd, 1, P, kPosPosition, false, dqc, kvc, 0, d);
      }
      attention_split(dqc, kvc, nh, nkv, hd, 1, true, 1, scale, P, dqkv + size_t(leaf) * ld + nh * hd, ld, dpath,
                      nh * hd, part, splits, LC, dep);
      const Vec leaf_got(tree_out.begin() + size_t(leaf) * nh * hd, tree_out.begin() + size_t(leaf + 1) * nh * hd);
      expect(std::string("attention, nvfp4 tree leaf == chain (") + (use_mma ? "rows_mma" : "gqa") + ") " + tag,
             leaf_got, down(dpath, size_t(nh) * hd), 0);
      CK(cudaFree(dKc));
      CK(cudaFree(dVc));
      CK(cudaFree(dKsc));
      CK(cudaFree(dVsc));
      CK(cudaFree(dqc));
    }
    // 4) compact_kv on NVFP4 rows: compact branch B [0, mid+1, ..., rows-1] to [0..dep] and compare byte-exact.
    {
      htree.n_taken = htree.depth[rows - 1];
      for (int d = 0; d <= htree.n_taken; ++d) htree.taken[d] = int(htree.path[rows - 1][d]);
      CK(cuda_copy(dtree, &htree, sizeof(TreeRows), cudaMemcpyHostToDevice));
      DevParams hp{};
      hp.start = ctx;
      DevParams* dP_start = dev<DevParams>(1);
      CK(cuda_copy(dP_start, &hp, sizeof(DevParams), cudaMemcpyHostToDevice));
      std::vector<uint8_t> beforeK(size_t(total) * pr), beforeV(size_t(total) * pr);
      std::vector<float> beforeKs(size_t(total) * nkv), beforeVs(size_t(total) * nkv);
      CK(cuda_copy(beforeK.data(), dKt, beforeK.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(beforeV.data(), dVt, beforeV.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(beforeKs.data(), dKst, beforeKs.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CK(cuda_copy(beforeVs.data(), dVst, beforeVs.size() * sizeof(float), cudaMemcpyDeviceToHost));
      KvRows row_desc{int(pr), nkv, kvt};
      KvRows* d_desc = dev<KvRows>(1);
      CK(cuda_copy(d_desc, &row_desc, sizeof(KvRows), cudaMemcpyHostToDevice));
      compact_kv(d_desc, 1, int(pr), dP_start, dtree, 0);
      CK(cudaDeviceSynchronize());
      std::vector<uint8_t> afterK(size_t(total) * pr), afterV(size_t(total) * pr);
      std::vector<float> afterKs(size_t(total) * nkv), afterVs(size_t(total) * nkv);
      CK(cuda_copy(afterK.data(), dKt, afterK.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(afterV.data(), dVt, afterV.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(afterKs.data(), dKst, afterKs.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CK(cuda_copy(afterVs.data(), dVst, afterVs.size() * sizeof(float), cudaMemcpyDeviceToHost));
      bool ok = true;
      for (int d = 1; d <= htree.n_taken; ++d) {
        const int src = ctx + htree.taken[d], dst = ctx + d;
        ok &= std::memcmp(afterK.data() + size_t(dst) * pr, beforeK.data() + size_t(src) * pr, pr) == 0 &&
              std::memcmp(afterV.data() + size_t(dst) * pr, beforeV.data() + size_t(src) * pr, pr) == 0 &&
              std::memcmp(afterKs.data() + size_t(dst) * nkv, beforeKs.data() + size_t(src) * nkv,
                          size_t(nkv) * sizeof(float)) == 0 &&
              std::memcmp(afterVs.data() + size_t(dst) * nkv, beforeVs.data() + size_t(src) * nkv,
                          size_t(nkv) * sizeof(float)) == 0;
      }
      std::printf("  %-4s %-48s\n", ok ? "ok" : "FAIL", ("nvfp4 compact_kv byte-exact " + tag).c_str());
      if (!ok) ++g_fail;
      CK(cudaFree(d_desc));
      CK(cudaFree(dP_start));
    }
    CK(cudaFree(dtree));
    CK(cudaFree(dKt));
    CK(cudaFree(dVt));
    CK(cudaFree(dKst));
    CK(cudaFree(dVst));
    CK(cudaFree(dqt));
    CK(cudaFree(dtout));
    CK(cudaFree(dpath));
  }
  // 5) attention_flash: dispatches k_flash_gqa (HD=128/256 with G%4==0 or G==6) or k_flash_prefill;
  // check vs float64, split passes bit-exact, k_flash_prefill packed vs 1-head, windowed flash (with history),
  // and HB=2 vs HB=3 bit-exact on HD=256 G=6.
  if (attention_flash(dq, kv, nh, nkv, hd, rows, scale, P, dqkv + nh * hd, ld, dout, nh * hd, TL)) {
    const bool uses_gqa = (hd == 128 || hd == 256) && ((nh >= 4 * nkv && nh % (4 * nkv) == 0) || nh == 6 * nkv);
    // k_flash_gqa keeps e2m1*e4m3 exact in binary16 and scales by ks/vs in float32 (compare vs exact out);
    // k_flash_prefill rounds (e2m1*sv)*inv to binary16 before MMA (compare vs out_f16).
    Vec Kr16 = Kr, Vr16 = Vr;
    round_f16(Kr16);
    round_f16(Vr16);
    Vec out_f16(out.size());
    for (int r = 0; r < rows; ++r)
      for (int h = 0; h < nh; ++h) {
        double* o = &out_f16[(size_t(r) * nh + h) * hd];
        ops::attend(&q[(size_t(r) * nh + h) * hd], Kr16.data(), Vr16.data(), ctx + r + 1, nkv, hd, h / (nh / nkv),
                    1.0 / std::sqrt(hd), o);
        for (int d = 0; d < hd; ++d) o[d] *= ops::sigmoid(qkv[size_t(r) * ld + nh * hd + h * hd + d]);
      }
    const Vec whole = down(dout, out.size());
    expect(std::string("attention, nvfp4 flash (") + (uses_gqa ? "gqa" : "prefill") + ") " + tag, whole,
           uses_gqa ? out : out_f16, 3e-3);
    if (rows > 1)
      expect_flash_splits("attention, nvfp4 flash " + tag, dq, kv, nh, nkv, hd, rows, P, dqkv + nh * hd, ld, whole);
    if (nh / nkv >= 2) {
      float *d1 = dev<float>(out.size()), *d2 = dev<float>(out.size());
      const bool ok1 =
          attention_flash_prefill_cfg(1, dq, kv, nh, nkv, hd, rows, scale, P, dqkv + nh * hd, ld, d1, nh * hd, TL);
      const bool ok2 =
          attention_flash_prefill_cfg(2, dq, kv, nh, nkv, hd, rows, scale, P, dqkv + nh * hd, ld, d2, nh * hd, TL);
      if (ok1) expect("attention, nvfp4 flash_prefill 1-head " + tag, down(d1, out.size()), out_f16, 3e-3);
      if (ok1 && ok2)
        expect("attention, nvfp4 flash_prefill packed == 1-head " + tag, down(d2, out.size()), down(d1, out.size()), 0);
      CK(cudaFree(d1));
      CK(cudaFree(d2));
    }
    // Windowed flash across kFlashWindowAlign (exercises History=true on complete historical windows at HD=256 G=6).
    const int W = kFlashWindowAlign, first = 2 * W;
    if (total > first) {
      float* state = dev<float>(size_t(rows) * nh * kFlashStateFloats(hd));
      float* dw = dev<float>(out.size());
      uint8_t *sk = dev<uint8_t>(size_t(W) * pr), *sv = dev<uint8_t>(size_t(W) * pr);
      for (int lo = 0; lo < total; lo += (lo == 0 ? first : W)) {
        const int hi = std::min(total, lo + (lo == 0 ? first : W));
        FlashWindow fw;
        fw.k_lo = lo;
        fw.k_hi = hi;
        fw.state = state;
        fw.first = lo == 0;
        fw.last = hi == total;
        fw.history = hi <= ctx;
        KvRef wk = kv;
        if (lo > 0) {
          CK(cuda_copy(sk, dK + size_t(lo) * pr, size_t(hi - lo) * pr, cudaMemcpyDeviceToDevice));
          CK(cuda_copy(sv, dV + size_t(lo) * pr, size_t(hi - lo) * pr, cudaMemcpyDeviceToDevice));
          wk.k = sk - size_t(lo) * pr;
          wk.v = sv - size_t(lo) * pr;
        }
        attention_flash(dq, wk, nh, nkv, hd, rows, scale, P, dqkv + nh * hd, ld, dw, nh * hd, TL, 0, fw);
      }
      expect("attention, nvfp4 flash windows: same bits " + tag, down(dw, out.size()), whole, 0);
      CK(cudaFree(state));
      CK(cudaFree(dw));
      CK(cudaFree(sk));
      CK(cudaFree(sv));
    }
    // HD=256 G=6: verify HB=2 (rows=512, both History=false and History=true) matches HB=3 bit-for-bit on rows 0..rows-1.
    if (hd == 256 && nh == 24 && nkv == 4 && rows > 16 && rows < 512) {
      constexpr int kBig = 512;
      const int big_total = ctx + kBig;
      float* dq5 = dev<float>(size_t(kBig) * nh * hd);
      float* dg5 = dev<float>(size_t(kBig) * nh * hd);
      float* do5 = dev<float>(size_t(kBig) * nh * hd);
      uint8_t *dK5 = dev<uint8_t>(size_t(big_total) * pr), *dV5 = dev<uint8_t>(size_t(big_total) * pr);
      float *dKs5 = dev<float>(size_t(big_total) * nkv), *dVs5 = dev<float>(size_t(big_total) * nkv);
      CK(cudaMemset(dq5, 0, size_t(kBig) * nh * hd * sizeof(float)));
      CK(cudaMemset(dg5, 0, size_t(kBig) * nh * hd * sizeof(float)));
      CK(cudaMemset(dK5, 0, size_t(big_total) * pr));
      CK(cudaMemset(dV5, 0, size_t(big_total) * pr));
      CK(cudaMemset(dKs5, 0, size_t(big_total) * nkv * sizeof(float)));
      CK(cudaMemset(dVs5, 0, size_t(big_total) * nkv * sizeof(float)));
      CK(cuda_copy(dq5, dq, size_t(rows) * nh * hd * sizeof(float), cudaMemcpyDeviceToDevice));
      for (int r = 0; r < rows; ++r)
        CK(cuda_copy(dg5 + size_t(r) * nh * hd, dqkv + size_t(r) * ld + nh * hd, size_t(nh) * hd * sizeof(float),
                     cudaMemcpyDeviceToDevice));
      CK(cuda_copy(dK5, dK, size_t(total) * pr, cudaMemcpyDeviceToDevice));
      CK(cuda_copy(dV5, dV, size_t(total) * pr, cudaMemcpyDeviceToDevice));
      CK(cuda_copy(dKs5, dKs, size_t(total) * nkv * sizeof(float), cudaMemcpyDeviceToDevice));
      CK(cuda_copy(dVs5, dVs, size_t(total) * nkv * sizeof(float), cudaMemcpyDeviceToDevice));
      KvRef kv5{dK5, dV5, dKs5, dVs5};
      kv5.fmt = kv_storage::KvFormat::nvfp4;
      attention_flash(dq5, kv5, nh, nkv, hd, kBig, scale, P, dg5, nh * hd, do5, nh * hd, TL);
      expect("attention, nvfp4 flash gqa HB=2 == HB=3 " + tag, down(do5, out.size()), whole, 0);
      // Windowed HB=2 exercising History=true on [0, 128), [128, 192), ...
      float* st5 = dev<float>(size_t(kBig) * nh * kFlashStateFloats(hd));
      for (int lo = 0; lo < big_total; lo += (lo == 0 ? first : W)) {
        const int hi = std::min(big_total, lo + (lo == 0 ? first : W));
        FlashWindow fw;
        fw.k_lo = lo;
        fw.k_hi = hi;
        fw.state = st5;
        fw.first = lo == 0;
        fw.last = hi == big_total;
        fw.history = hi <= ctx;
        attention_flash(dq5, kv5, nh, nkv, hd, kBig, scale, P, dg5, nh * hd, do5, nh * hd, TL, 0, fw);
      }
      expect("attention, nvfp4 flash gqa HB=2 history windows == HB=3 " + tag, down(do5, out.size()), whole, 0);
      for (void* p : std::initializer_list<void*>{dq5, dg5, do5, dK5, dV5, dKs5, dVs5, st5}) CK(cudaFree(p));
    }
  }
  // 6) Deferred V-scale edges: row factors spanning 2^+-40, masked huge V scale (1e25), and all-zero V rows.
  if (total >= 16) {
    std::vector<uint8_t> V4e(V4.begin(), V4.begin() + size_t(total) * pr);
    std::vector<float> Vse(size_t(total) * nkv, 1.f);
    for (int pos = 0; pos < total; ++pos) {
      if (pos % 7 == 0) {
        std::memset(V4e.data() + size_t(pos) * pr, 0, pr);
        for (int h = 0; h < nkv; ++h) Vse[size_t(pos) * nkv + h] = 1.f;  // all-zero V row
      } else {
        const float sv = (pos < total / 3)       ? 1e-12f
                         : (pos < 2 * total / 3) ? 1e12f
                         : (pos == total - 1)    ? 1e25f  // masked future key for rows < rows - 1
                                                 : 1.f;
        for (int h = 0; h < nkv; ++h) Vse[size_t(pos) * nkv + h] = sv;
      }
    }
    uint8_t* dVe = dev<uint8_t>(V4e.size());
    float* dVse = dev<float>(Vse.size());
    CK(cuda_copy(dVe, V4e.data(), V4e.size(), cudaMemcpyHostToDevice));
    CK(cuda_copy(dVse, Vse.data(), Vse.size() * sizeof(float), cudaMemcpyHostToDevice));
    Vec Vre(size_t(total) * nkv * hd);
    for (int pos = 0; pos < total; ++pos)
      ops::kv_nvfp4_unpack(V4e.data() + size_t(pos) * pr, Vse.data() + size_t(pos) * nkv, nkv, hd,
                           Vre.data() + size_t(pos) * nkv * hd);
    Vec out_e(out.size());
    for (int r = 0; r < rows; ++r)
      for (int h = 0; h < nh; ++h) {
        double* o = &out_e[(size_t(r) * nh + h) * hd];
        ops::attend(&q[(size_t(r) * nh + h) * hd], Kr.data(), Vre.data(), ctx + r + 1, nkv, hd, h / (nh / nkv),
                    1.0 / std::sqrt(hd), o);
        for (int d = 0; d < hd; ++d) o[d] *= ops::sigmoid(qkv[size_t(r) * ld + nh * hd + h * hd + d]);
      }
    KvRef kve{dK, dVe, dKs, dVse};
    kve.fmt = kv_storage::KvFormat::nvfp4;
    KernelOptions o = *TL.opt;
    o.rows_mma = true;
    o.rows_mma_from = 0;
    Launch LC = TL;
    LC.opt = &o;
    attention_split(dq, kve, nh, nkv, hd, rows, true, rows, scale, P, dqkv + nh * hd, ld, dout, nh * hd, part, splits,
                    LC);
    expect("attention, nvfp4 extreme V-scale & zero V (rows_mma) " + tag, down(dout, out.size()), out_e,
           rows_tolerance(true, 0, hd, ctx));
    // Also exercise k_flash_gqa deferred V-scale multi-binade & huge masked future scale (0 * +INF safety).
    const bool uses_gqa = (hd == 128 || hd == 256) && ((nh >= 4 * nkv && nh % (4 * nkv) == 0) || nh == 6 * nkv);
    if (uses_gqa && attention_flash(dq, kve, nh, nkv, hd, rows, scale, P, dqkv + nh * hd, ld, dout, nh * hd, TL)) {
      expect("attention, nvfp4 extreme V-scale & zero V (flash gqa) " + tag, down(dout, out.size()), out_e, 3e-3);
    }
    CK(cudaFree(dVe));
    CK(cudaFree(dVse));
  }
  // 7) kv_window on NVFP4 ring rows: byte-exact copy of data + row factors.
  if (total >= 12) {
    const int ring = 10, sink = 2, win = 6;
    KvRef rsrc = kv;
    rsrc.ring = ring;
    rsrc.sink = sink;
    uint8_t *dKw = dev<uint8_t>(size_t(sink + win) * pr), *dVw = dev<uint8_t>(size_t(sink + win) * pr);
    float *dKsw = dev<float>(size_t(sink + win) * nkv), *dVsw = dev<float>(size_t(sink + win) * nkv);
    KvRef rdst{dKw, dVw, dKsw, dVsw};
    rdst.fmt = kv_storage::KvFormat::nvfp4;
    DevParams *dPin = params(total - 1), *dPout = dev<DevParams>(1);
    kv_window(rsrc, rdst, nkv, hd, win, dPin, dPout, 0, 0);
    CK(cudaDeviceSynchronize());
    const int qpos = total - 1, first = std::max(0, qpos - win + 1);
    const int head = first > sink ? sink : 0, from = first > sink ? first : 0;
    const int n = std::max(0, head + qpos - from + 1);
    std::vector<uint8_t> wK(size_t(n) * pr), wV(size_t(n) * pr);
    std::vector<float> wKs(size_t(n) * nkv), wVs(size_t(n) * nkv);
    CK(cuda_copy(wK.data(), dKw, wK.size(), cudaMemcpyDeviceToHost));
    CK(cuda_copy(wV.data(), dVw, wV.size(), cudaMemcpyDeviceToHost));
    CK(cuda_copy(wKs.data(), dKsw, wKs.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cuda_copy(wVs.data(), dVsw, wVs.size() * sizeof(float), cudaMemcpyDeviceToHost));
    bool ok = true;
    for (int r = 0; r < n; ++r) {
      const int lp = r < head ? r : from + (r - head);
      const int cell = rsrc.slot_of(lp);
      ok &= std::memcmp(wK.data() + size_t(r) * pr, K4.data() + size_t(cell) * pr, pr) == 0 &&
            std::memcmp(wV.data() + size_t(r) * pr, V4.data() + size_t(cell) * pr, pr) == 0 &&
            std::memcmp(wKs.data() + size_t(r) * nkv, Ks.data() + size_t(cell) * nkv,
                        size_t(nkv) * sizeof(float)) == 0 &&
            std::memcmp(wVs.data() + size_t(r) * nkv, Vs.data() + size_t(cell) * nkv,
                        size_t(nkv) * sizeof(float)) == 0;
    }
    std::printf("  %-4s %-48s\n", ok ? "ok" : "FAIL", ("nvfp4 kv_window ring copy byte-exact " + tag).c_str());
    if (!ok) ++g_fail;
    CK(cudaFree(dKw));
    CK(cudaFree(dVw));
    CK(cudaFree(dKsw));
    CK(cudaFree(dVsw));
    CK(cudaFree(dPin));
    CK(cudaFree(dPout));
  }

  for (void* p : std::initializer_list<void*>{dK, dV, dKs, dVs, dqkv, dq, dout, dqn, dkn, P, part})
    if (p) CK(cudaFree(p));
}

// Strata attention. attn_prep writes the low-bit copy: every value within half a step of the
// rotated K / V (the grid from the head's least to its largest value, in binary16).  The tensor-core scan: the copy's
// attention (the partials combined) against float64 attention over the copy as stored, and each pair's log-sum-exp;
// with every pair refined, the cache's own attention; a row's output alone == among the round's rows, bit for bit
// (rule 4).  The first KV head's values are 30 times the others' (its copy's steps far past 4, which p times a step
// must hold in binary16).
void test_strata_layout(int hd, int nh, int nkv, int rows, int ctx, int bits, kv_storage::KvFormat fmt, bool compact) {
  const bool fp8 = fmt == kv_storage::KvFormat::fp8;
  const bool nvfp4 = fmt == kv_storage::KvFormat::nvfp4;
  const bool scaled = fp8 || nvfp4;
  seed("strata", hd, nh, nkv, rows, ctx, bits, int(fmt));
  const int G = nh / nkv, ld = 2 * nh * hd + 2 * nkv * hd, total = ctx + rows, cap = total + 16, slots = 64;
  const int rot = hd < 64 ? hd : 64, words = strata_words(hd, bits);
  const int stored_words = compact ? 24 : words;
  const double theta = 1e7, scale = 1.0 / std::sqrt(hd);
  const float offset = 1.0f;
  Vec qkv = randv(size_t(total) * ld), qn = randv(hd, 0.2), kn = randv(hd, 0.2);
  for (int pos = 0; pos < total; ++pos)
    for (int d = 0; d < hd; ++d) qkv[size_t(pos) * ld + 2 * nh * hd + nkv * hd + d] *= 30;
  const size_t nv = size_t(cap) * nkv * hd;
  const size_t row_bytes = size_t(kv_storage::row_bytes(nkv, hd, fmt));
  const size_t head_bytes = size_t(kv_storage::row_bytes(1, hd, fmt));
  void* dK = dev<uint8_t>(size_t(cap) * row_bytes);
  void* dV = dev<uint8_t>(size_t(cap) * row_bytes);
  float* dKs = scaled ? dev<float>(size_t(cap) * nkv) : nullptr;
  float* dVs = scaled ? dev<float>(size_t(cap) * nkv) : nullptr;
  const size_t ncode = size_t(strata_positions(cap)) * nkv * stored_words;
  uint32_t *dkq = dev<uint32_t>(ncode), *dvq = dev<uint32_t>(ncode);
  __half2 *dkqs = dev<__half2>(size_t(cap) * nkv), *dvqs = dev<__half2>(size_t(cap) * nkv);
  KvRef kv{dK, dV, dKs, dVs, dkq, dvq, dkqs, dvqs, bits, stored_words, 0};
  kv.fmt = fmt;
  float *dqkv = up(qkv), *dqn = up(qn), *dkn = up(kn), *dq = dev<float>(size_t(total) * nh * hd);
  attn_prep(dqkv, ld, 0, 2 * nh * hd, 2 * nh * hd + nkv * hd, dqn, dkn, offset, 1e-6f, theta, rot, nh, nkv, hd, total,
            params(0), kPosPosition, false, dq, kv, 0);
  CK(cudaDeviceSynchronize());
  // the copy as stored, decoded: Kq and Vq [total][nkv][hd] (rotated basis)
  std::vector<uint32_t> kq(ncode), vq(ncode);
  std::vector<__half2> kqs(size_t(cap) * nkv), vqs(kqs.size());
  CK(cuda_copy(kq.data(), dkq, ncode * 4, cudaMemcpyDeviceToHost));
  CK(cuda_copy(vq.data(), dvq, ncode * 4, cudaMemcpyDeviceToHost));
  CK(cuda_copy(kqs.data(), dkqs, kqs.size() * 4, cudaMemcpyDeviceToHost));
  CK(cuda_copy(vqs.data(), dvqs, vqs.size() * 4, cudaMemcpyDeviceToHost));
  KvRef native = kv;
  if (compact) {
    const size_t tiles = ncode / 384, canonical = tiles * 416;
    std::vector<uint32_t> kc(canonical), vc(canonical), baseline(canonical);
    for (size_t t = 0; t < tiles; ++t) {
      strata_snapshot_tile<true, false>(kq.data() + t * 384, kc.data() + t * 416);
      strata_snapshot_tile<false, false>(vq.data() + t * 384, vc.data() + t * 416);
    }
    kq.swap(kc);
    vq.swap(vc);
    native.words = words;
    native.k = dev<uint8_t>(size_t(cap) * row_bytes);
    native.v = dev<uint8_t>(size_t(cap) * row_bytes);
    native.ks = scaled ? dev<float>(size_t(cap) * nkv) : nullptr;
    native.vs = scaled ? dev<float>(size_t(cap) * nkv) : nullptr;
    native.kq = dev<uint32_t>(canonical);
    native.vq = dev<uint32_t>(canonical);
    native.kqs = dev<__half2>(kqs.size());
    native.vqs = dev<__half2>(vqs.size());
    attn_prep(dqkv, ld, 0, 2 * nh * hd, 2 * nh * hd + nkv * hd, dqn, dkn, offset, 1e-6f, theta, rot, nh, nkv, hd,
              total, params(0), kPosPosition, false, dq, native, 0);
    CK(cuda_copy(baseline.data(), native.kq, canonical * 4, cudaMemcpyDeviceToHost));
    bool equal = kq == baseline;
    CK(cuda_copy(baseline.data(), native.vq, canonical * 4, cudaMemcpyDeviceToHost));
    equal &= vq == baseline;
    std::vector<__half2> grids(kqs.size());
    CK(cuda_copy(grids.data(), native.kqs, grids.size() * 4, cudaMemcpyDeviceToHost));
    equal &= std::memcmp(kqs.data(), grids.data(), grids.size() * 4) == 0;
    CK(cuda_copy(grids.data(), native.vqs, grids.size() * 4, cudaMemcpyDeviceToHost));
    equal &= std::memcmp(vqs.data(), grids.data(), grids.size() * 4) == 0;
    std::printf("  %s compact3 writer matches every canonical K/V word and grid\n", equal ? "ok" : "FAIL");
    if (!equal) ++g_fail;
  }
  if (!compact && total >= 32) {
    // Staged prefill Strata write (strata_base = 16) into a garbage-filled buffer must match direct writes
    // byte-for-byte, including any unused padding words (e.g. hd=128, bits=3 where kwords < words).
    const int base = 16, nr = 16;
    const size_t sw = size_t(nr) * size_t(nkv) * size_t(stored_words), sg = size_t(nr) * size_t(nkv);
    KvRef staged = kv;
    staged.kq = dev<uint32_t>(sw);
    staged.vq = dev<uint32_t>(sw);
    staged.kqs = dev<__half2>(sg);
    staged.vqs = dev<__half2>(sg);
    CK(cudaMemset(staged.kq, 0xcd, sw * sizeof(uint32_t)));
    CK(cudaMemset(staged.vq, 0xcd, sw * sizeof(uint32_t)));
    CK(cudaMemset(staged.kqs, 0xcd, sg * sizeof(__half2)));
    CK(cudaMemset(staged.vqs, 0xcd, sg * sizeof(__half2)));
    attn_prep(dqkv + size_t(base) * ld, ld, 0, 2 * nh * hd, 2 * nh * hd + nkv * hd, dqn, dkn, offset, 1e-6f, theta, rot,
              nh, nkv, hd, nr, params(base), kPosPosition, false, dq + size_t(base) * nh * hd, staged, 0, 0, nullptr,
              base);
    std::vector<uint32_t> skq(sw), svq(sw);
    std::vector<__half2> skqs(sg), svqs(sg);
    CK(cuda_copy(skq.data(), staged.kq, sw * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cuda_copy(svq.data(), staged.vq, sw * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cuda_copy(skqs.data(), staged.kqs, sg * sizeof(__half2), cudaMemcpyDeviceToHost));
    CK(cuda_copy(svqs.data(), staged.vqs, sg * sizeof(__half2), cudaMemcpyDeviceToHost));
    const size_t woff = strata_words_at(base, 0, nkv, stored_words), goff = size_t(base) * size_t(nkv);
    bool stg_eq = std::equal(skq.begin(), skq.end(), kq.begin() + woff) &&
                  std::equal(svq.begin(), svq.end(), vq.begin() + woff) &&
                  std::memcmp(skqs.data(), kqs.data() + goff, sg * sizeof(__half2)) == 0 &&
                  std::memcmp(svqs.data(), vqs.data() + goff, sg * sizeof(__half2)) == 0;
    std::printf("  %s strata_base=%d staged write matches direct words (including padding) and grids\n",
                stg_eq ? "ok" : "FAIL", base);
    if (!stg_eq) ++g_fail;
    CK(cudaFree(staged.kq));
    CK(cudaFree(staged.vq));
    CK(cudaFree(staged.kqs));
    CK(cudaFree(staged.vqs));
  }
  const StrataLayout SL(hd, bits);
  const uint32_t mask = (1u << bits) - 1u;
  Vec Kq(size_t(total) * nkv * hd), Vq(Kq.size());
  for (int pos = 0; pos < total; ++pos)
    for (int j = 0; j < nkv; ++j) {
      const size_t at16 = strata_words_at(pos, j, nkv, words), g = size_t(pos) * nkv + j;
      const double klo = __low2float(kqs[g]), kst = __high2float(kqs[g]);
      const double vlo = __low2float(vqs[g]), vst = __high2float(vqs[g]);
      for (int d = 0; d < hd; ++d) {
        int i = 0, sh = 0;
        SL.k_code(pos & 15, d, &i, &sh);
        Kq[g * hd + d] = klo + (((kq[at16 + i] >> sh) & mask) + 0.5) * kst;
        SL.v_code(pos & 15, d, &i, &sh);
        Vq[g * hd + d] = vlo + (((vq[at16 + i] >> sh) & mask) + 0.5) * vst;
      }
    }
  auto rotate = [&](double* x) {  // x <- H x / sqrt(hd)
    for (int len = 1; len < hd; len <<= 1)
      for (int i = 0; i < hd; i += 2 * len)
        for (int k = i; k < i + len; ++k) {
          const double a = x[k], b = x[k + len];
          x[k] = a + b;
          x[k + len] = a - b;
        }
    for (int d = 0; d < hd; ++d) x[d] /= std::sqrt(double(hd));
  };
  // the writer: within half a step of the rotated K / V (and binary16's rounding of the grid's ends)
  double worst = 0;
  for (int pos = 0; pos < total; ++pos)
    for (int j = 0; j < nkv; ++j) {
      const double* vsrc = &qkv[size_t(pos) * ld + 2 * nh * hd + nkv * hd + j * hd];
      Vec k(hd), v(vsrc, vsrc + hd);
      ops::rmsnorm(&qkv[size_t(pos) * ld + 2 * nh * hd + j * hd], kn.data(), hd, 1e-6, offset, k.data());
      ops::rope(k.data(), pos, theta, rot);
      rotate(k.data());
      rotate(v.data());
      const size_t g = size_t(pos) * nkv + j;
      for (int kvi = 0; kvi < 2; ++kvi) {
        const Vec& x = kvi ? v : k;
        const double st = __high2float((kvi ? vqs : kqs)[g]);
        double xl = x[0], xh = x[0];
        for (double e : x) xl = std::min(xl, e), xh = std::max(xh, e);
        const double limit = 0.5 * st + (std::fabs(xl) + std::fabs(xh)) / 1024 + 1e-6;
        for (int d = 0; d < hd; ++d) worst = std::max(worst, std::fabs((kvi ? Vq : Kq)[g * hd + d] - x[d]) / limit);
      }
    }
  const std::string tag = "hd " + std::to_string(hd) + " G " + std::to_string(G) + " rows " + std::to_string(rows) +
                          " ctx " + std::to_string(ctx) + " " + std::to_string(bits) + "b" +
                          (nvfp4 ? " nvfp4" : fp8 ? " fp8" : "") + (compact ? " compact" : "");
  auto verdict = [&](bool ok, const std::string& what, double x) {
    std::printf("  %-4s %-48s %.2f (limit 1)\n", ok ? "ok" : "FAIL", what.c_str(), x);
    if (!ok) ++g_fail;
  };
  verdict(worst <= 1.0, "strata copy written, error / half step " + tag, worst);
  // the round: rows at ctx .. total - 1
  const Vec qall = down(dq, size_t(total) * nh * hd);
  auto setup = [&](StrataScratch& x, int n, int denom, int per_chunk = kStrataSelChunk) {
    x.how.denom = denom;
    x.how.least = 1;
    x.lse_stride = ((cap + 1) / 2 + 7) / 8 * 8;
    x.sel_stride = std::max(1, (cap + 1) / 2);
    x.chunks = std::clamp((x.lse_stride + per_chunk - 1) / per_chunk, 1, kStrataSelChunks);
    x.lse = dev<__half>(size_t(n) * nh * x.lse_stride);
    x.sel = dev<int>(size_t(n) * nkv * x.sel_stride);
    x.sel_n = dev<int>(size_t(n) * nkv);
    x.cand = nullptr;
    x.cand_key = nullptr;
    x.cand_n = nullptr;
    if (x.chunks > 1) {
      x.cand = dev<int>(size_t(n) * nkv * x.chunks * x.sel_stride);
      x.cand_key = dev<uint32_t>(size_t(n) * nkv * x.chunks * x.sel_stride);
      x.cand_n = dev<int>(size_t(n) * nkv * x.chunks);
    }
    x.delta = dev<float>(size_t(n) * nkv * kStrataSlices * G * (2 * hd + 1));
    x.qr = dev<float>(size_t(n) * nh * hd);
    CK(cudaMemset(x.lse, 0x7f, size_t(n) * nh * x.lse_stride * 2));
  };
  StrataScratch sc;
  setup(sc, rows, 16);
  const size_t np = attention_partial_floats(rows, nh, hd, slots);
  float *part = dev<float>(np), *dout = dev<float>(size_t(rows) * nh * hd);
  const float* dqr = dq + size_t(ctx) * nh * hd;
  DevParams* P = params(ctx);
  attention_strata(dqr, kv, sc, nh, nkv, hd, rows, float(scale), P, nullptr, 0, dout, nh * hd, part, slots, TL);
  CK(cudaDeviceSynchronize());
  const Vec pa = down(part, np), all = down(dout, size_t(rows) * nh * hd);
  std::vector<uint16_t> lse(size_t(rows) * nh * sc.lse_stride);
  CK(cuda_copy(lse.data(), sc.lse, lse.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
  if (compact) {
    std::vector<uint32_t> packed_out(all.size()), native_out(all.size()), packed_part(np), native_part(np);
    std::vector<uint16_t> native_lse(lse.size());
    CK(cuda_copy(packed_out.data(), dout, packed_out.size() * 4, cudaMemcpyDeviceToHost));
    CK(cuda_copy(packed_part.data(), part, np * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemset(sc.lse, 0x7f, lse.size() * sizeof(uint16_t)));
    attention_strata(dqr, native, sc, nh, nkv, hd, rows, float(scale), P, nullptr, 0, dout, nh * hd, part, slots, TL);
    CK(cuda_copy(native_out.data(), dout, native_out.size() * 4, cudaMemcpyDeviceToHost));
    CK(cuda_copy(native_part.data(), part, np * 4, cudaMemcpyDeviceToHost));
    CK(cuda_copy(native_lse.data(), sc.lse, native_lse.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    const bool equal = packed_out == native_out && packed_part == native_part && lse == native_lse;
    verdict(equal, "compact3 native scan partials, pair scores and corrected output bits " + tag, equal ? 0 : 2);
    attention_strata(dqr, kv, sc, nh, nkv, hd, rows, float(scale), P, nullptr, 0, dout, nh * hd, part, slots, TL);
  }
  Vec got(size_t(rows) * nh * hd, 0.0), want(got.size(), 0.0);
  double lworst = 0;
  for (int r = 0; r < rows; ++r)
    for (int h = 0; h < nh; ++h) {
      const int n = ctx + r + 1, used = attn_split_used(n, slots), j = h / G;
      double* gr = &got[(size_t(r) * nh + h) * hd];
      double M = -INFINITY, Ls = 0;  // the scan's partials combined (rotated basis)
      for (int s2 = 0; s2 < used; ++s2) M = std::max(M, pa[((size_t(r) * nh + h) * slots + s2) * (hd + 2)]);
      for (int s2 = 0; s2 < used; ++s2) {
        const double* x = &pa[((size_t(r) * nh + h) * slots + s2) * (hd + 2)];
        if (std::isinf(x[0])) continue;
        const double f = std::exp(x[0] - M);
        Ls += x[1] * f;
        for (int d = 0; d < hd; ++d) gr[d] += x[2 + d] * f;
      }
      for (int d = 0; d < hd; ++d) gr[d] /= Ls;
      // float64 over the copy as stored
      Vec qr(qall.begin() + (size_t(ctx + r) * nh + h) * hd, qall.begin() + (size_t(ctx + r) * nh + h + 1) * hd);
      rotate(qr.data());
      Vec s(n);
      double mx = -INFINITY;
      for (int k = 0; k < n; ++k) {
        double dot = 0;
        for (int d = 0; d < hd; ++d) dot += qr[d] * Kq[(size_t(k) * nkv + j) * hd + d];
        s[k] = dot * scale;
        mx = std::max(mx, s[k]);
      }
      double sum = 0;
      for (int k = 0; k < n; ++k) sum += std::exp(s[k] - mx);
      double* wr = &want[(size_t(r) * nh + h) * hd];
      for (int k = 0; k < n; ++k) {
        const double p = std::exp(s[k] - mx) / sum;
        for (int d = 0; d < hd; ++d) wr[d] += p * Vq[(size_t(k) * nkv + j) * hd + d];
      }
      for (int i = 0; 2 * i < n; ++i) {
        const double a = s[2 * i], b = 2 * i + 1 < n ? s[2 * i + 1] : -INFINITY, m2 = std::max(a, b);
        const double ref = m2 + std::log(std::exp(a - m2) + (std::isinf(b) ? 0.0 : std::exp(b - m2)));
        const double x = __half2float(__ushort_as_half(lse[(size_t(r) * nh + h) * sc.lse_stride + i]));
        const double error = std::fabs(x - ref) / (std::fabs(ref) / 1024 + 4e-3);
        // The unwritten sentinel is a NaN, which std::max would silently ignore.
        lworst = std::isfinite(error) ? std::max(lworst, error) : INFINITY;
      }
    }
  expect("strata scan: the copy's attention " + tag, got, want, 3e-3);
  verdict(lworst <= 1.0, "strata scan: the pairs' log-sum-exps " + tag, lworst);
  if (hd == 256 && G == 6) {
    // Eight splits keep both launch ranges populated even in the thousand-key case.
    const int split_slots = 8;
    const size_t pn = attention_partial_floats(rows, nh, hd, split_slots), on = size_t(rows) * nh * hd;
    auto result = [&](cudaEvent_t ready) {
      CK(cudaMemset(part, ready ? 0xff : 0, pn * sizeof(float)));
      attention_strata(dqr, kv, sc, nh, nkv, hd, rows, float(scale), P, nullptr, 0, dout, nh * hd, part,
                       split_slots, TL, 0, ready);
      std::vector<uint32_t> bits_out(pn + on);
      CK(cuda_copy(bits_out.data(), part, pn * sizeof(float), cudaMemcpyDeviceToHost));
      CK(cuda_copy(bits_out.data() + pn, dout, on * sizeof(float), cudaMemcpyDeviceToHost));
      return bits_out;
    };
    const auto original = result(nullptr);
    cudaEvent_t ready;
    CK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    CK(cudaEventRecord(ready));
    const bool equal = result(ready) == original;
    CK(cudaEventDestroy(ready));
    verdict(equal, "strata scan: two launches, identical partials and output " + tag, equal ? 0 : 2);
  }
  if (hd == 256 && G == 6 && rows > 1) {
    // Exercise the full gather-offset array on a moderate input, with more than 32 nonempty chunks.
    auto first_row = [&](const StrataScratch& x, int run_rows) {
      attention_strata(dqr, kv, x, nh, nkv, hd, run_rows, float(scale), P, nullptr, 0, dout, nh * hd, part, slots, TL);
      const int k = x.how.groups(ctx + 1);
      std::vector<uint32_t> bits(size_t(nkv) * (k + 1) + nh * hd);
      CK(cuda_copy(bits.data(), x.sel_n, nkv * sizeof(int), cudaMemcpyDeviceToHost));
      for (int h = 0; h < nkv; ++h)
        CK(cuda_copy(bits.data() + nkv + h * k, x.sel + size_t(h) * x.sel_stride, k * sizeof(int),
                     cudaMemcpyDeviceToHost));
      CK(cuda_copy(bits.data() + nkv * (k + 1), dout, nh * hd * sizeof(float), cudaMemcpyDeviceToHost));
      return bits;
    };
    const auto expected = first_row(sc, rows);
    StrataScratch many;
    setup(many, 1, 16, 1);
    const bool same = many.chunks == kStrataSelChunks && first_row(many, 1) == expected;
    verdict(same, "strata, maximum chunks vs one: pair IDs and output bits " + tag, same ? 0.0 : 2.0);
  }
  const StrataSel sparse{INT_MAX, 0, 0, 0}, longest{INT_MAX, 0, INT_MAX, INT_MAX / 2 + 1};
  const bool bounds = sparse.groups(INT_MAX) == 1 && longest.groups(INT_MAX) == INT_MAX / 2 + 1 &&
                      longest.groups(3) == 2 && longest.recent_only() && !StrataSel{1, 0, 15, 7}.recent_only() &&
                      !StrataSel{1, 9, 16, 8}.recent_only() && !StrataSel{0, 0, 16, 8}.recent_only();
  verdict(bounds, "strata pair-count bounds and recent-only eligibility", bounds ? 0.0 : 2.0);
  // Both selectors must return the same ordered pairs: the correction accumulates them in list order.
  // This window covers all pairs in the first row and part of the last row of a multirow pass.
  for (bool mma : {false, true}) {
    StrataScratch recent = sc;
    recent.how = {1 << 20, 0, 2 * (ctx / 2 + 1), ctx / 2 + 1};
    KernelOptions options;
    options.strata_mma = mma;
    Launch launch = TL;
    launch.opt = &options;
    const size_t counts = size_t(rows) * nkv, pairs = counts * recent.sel_stride, outputs = size_t(rows) * nh * hd;
    auto selected = [&](__half* scores) {
      recent.lse = scores;
      CK(cudaMemset(recent.sel, 0xff, pairs * sizeof(int)));
      attention_strata(dqr, kv, recent, nh, nkv, hd, rows, float(scale), P, nullptr, 0, dout, nh * hd, part, slots,
                       launch);
      std::vector<uint32_t> bits(counts + pairs + outputs);
      CK(cuda_copy(bits.data(), recent.sel_n, counts * sizeof(int), cudaMemcpyDeviceToHost));
      CK(cuda_copy(bits.data() + counts, recent.sel, pairs * sizeof(int), cudaMemcpyDeviceToHost));
      CK(cuda_copy(bits.data() + counts + pairs, dout, outputs * sizeof(float), cudaMemcpyDeviceToHost));
      return bits;
    };
    const auto generic = selected(sc.lse);
    const bool same = recent.how.recent_only() && selected(nullptr) == generic;
    verdict(same, std::string("strata recent pairs and output bits, ") + (mma ? "MMA " : "cores ") + tag,
            same ? 0.0 : 2.0);
  }
  {  // a row alone: the same bits
    StrataScratch one;
    setup(one, 1, 16);
    float* d1 = dev<float>(size_t(nh) * hd);
    bool same = true;
    for (int r = 0; r < rows; ++r) {
      attention_strata(dqr + size_t(r) * nh * hd, kv, one, nh, nkv, hd, 1, float(scale), params(ctx + r), nullptr, 0,
                       d1, nh * hd, part, slots, TL);
      const Vec x = down(d1, size_t(nh) * hd);
      same = same && std::equal(x.begin(), x.end(), all.begin() + size_t(r) * nh * hd);
    }
    verdict(same, "strata, a row alone: the same bits " + tag, same ? 0.0 : 2.0);
  }
  {  // a copy in host memory read in chunks of the scan's splits (the copy ring, StrataChunks), its pairs' codes
     // refined from the last chunk's buffer where it holds them (a copy in one chunk: all of them) and from the home in
     // page-locked host memory before it: the partials, pair scores and output of the copy whole
    KvRef home = kv;
    home.kq = host_mapped(dkq, ncode);
    home.vq = host_mapped(dvq, ncode);
    home.kqs = host_mapped(dkqs, size_t(cap) * nkv);
    home.vqs = host_mapped(dvqs, size_t(cap) * nkv);
    const size_t outs = size_t(rows) * nh * hd, scores = size_t(rows) * nh * sc.lse_stride;
    for (bool mma : {true, false}) {
      KernelOptions options;
      options.strata_mma = mma;
      Launch launch = TL;
      launch.opt = &options;
      auto run = [&](const KvRef& at, const StrataChunks* chunks) {
        CK(cudaMemset(part, 0, np * sizeof(float)));
        CK(cudaMemset(sc.lse, 0x7f, scores * sizeof(__half)));
        attention_strata(dqr, at, sc, nh, nkv, hd, rows, float(scale), P, nullptr, 0, dout, nh * hd, part, slots,
                         launch, 0, nullptr, nullptr, {}, chunks);
        std::vector<uint32_t> bits(outs + np + (scores + 1) / 2);
        CK(cuda_copy(bits.data(), dout, outs * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cuda_copy(bits.data() + outs, part, np * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cuda_copy(bits.data() + outs + np, sc.lse, scores * sizeof(__half), cudaMemcpyDeviceToHost));
        return bits;
      };
      const auto whole = run(kv, nullptr);
      const int splits = strata_scan_splits(slots, mma);
      bool same = true;
      for (int n : {1, 2, 8, 64}) {
        if (n > splits) continue;
        const StrataChunks chunks = chunked_copy(kv, nkv, cap, stored_words, ctx, rows, splits, n, TL.st);
        same = same && run(home, &chunks) == whole;
      }
      verdict(same, std::string("strata, a copy in chunks of 1 to 64 splits: the same bits, ") +
                        (mma ? "MMA " : "cores ") + tag, same ? 0.0 : 2.0);
    }
    for (const void* h : {static_cast<const void*>(home.kq), static_cast<const void*>(home.vq),
                          static_cast<const void*>(home.kqs), static_cast<const void*>(home.vqs)})
      CK(cudaFreeHost(const_cast<void*>(h)));
  }
  if (rows * G > 8) {  // a scan of rows over two warps' columns or more: the CTA-packed kernel (strata_cta2, 3 and 4
                       // bits always) and a warp each, the same partials, pair scores and output bits
    const size_t outs = size_t(rows) * nh * hd, scores = size_t(rows) * nh * sc.lse_stride;
    auto run = [&](bool cta2) {
      KernelOptions options;
      options.strata_cta2 = cta2;
      Launch launch = TL;
      launch.opt = &options;
      CK(cudaMemset(part, 0, np * sizeof(float)));
      CK(cudaMemset(sc.lse, 0x7f, scores * sizeof(__half)));
      attention_strata(dqr, kv, sc, nh, nkv, hd, rows, float(scale), P, nullptr, 0, dout, nh * hd, part, slots, launch);
      std::vector<uint32_t> bits(outs + np + (scores + 1) / 2);
      CK(cuda_copy(bits.data(), dout, outs * sizeof(float), cudaMemcpyDeviceToHost));
      CK(cuda_copy(bits.data() + outs, part, np * sizeof(float), cudaMemcpyDeviceToHost));
      CK(cuda_copy(bits.data() + outs + np, sc.lse, scores * sizeof(__half), cudaMemcpyDeviceToHost));
      return bits;
    };
    // (The default, CTA-packed where it applies, is the scan checked against float64 above.)
    const bool same = run(true) == run(false);
    verdict(same, "strata scan, CTA-packed and a warp each: the same bits " + tag, same ? 0.0 : 2.0);
  }
  {  // every pair refined: the cache's attention.  The copy's attention is taken out as the scan sums it (q and p in
     // one binary16 part, 3e-3 as attention_rows_mma's) and the pairs' copy values put back as the correction sums
     // them (float32): the scan's rounding, scaled by the copy's mass over the cache's, twice the one part's limit.
    StrataScratch every;
    setup(every, rows, 1);
    attention_strata(dqr, kv, every, nh, nkv, hd, rows, float(scale), P, nullptr, 0, dout, nh * hd, part, slots, TL);
    Vec Kr(nv), Vr(nv), exact(size_t(rows) * nh * hd);
    if (scaled) {
      std::vector<uint8_t> k_raw(size_t(cap) * row_bytes), v_raw(size_t(cap) * row_bytes);
      std::vector<float> ks(size_t(cap) * nkv), vs(ks.size());
      CK(cuda_copy(k_raw.data(), dK, k_raw.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(v_raw.data(), dV, v_raw.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(ks.data(), dKs, ks.size() * 4, cudaMemcpyDeviceToHost));
      CK(cuda_copy(vs.data(), dVs, vs.size() * 4, cudaMemcpyDeviceToHost));
      if (nvfp4) {
        for (int pos = 0; pos < total; ++pos) {
          ops::kv_nvfp4_unpack(k_raw.data() + size_t(pos) * row_bytes, ks.data() + size_t(pos) * nkv, nkv, hd,
                               Kr.data() + size_t(pos) * nkv * hd);
          ops::kv_nvfp4_unpack(v_raw.data() + size_t(pos) * row_bytes, vs.data() + size_t(pos) * nkv, nkv, hd,
                               Vr.data() + size_t(pos) * nkv * hd);
        }
      } else {
        for (size_t i = 0; i < nv; ++i)
          Kr[i] = e4m3_value(k_raw[i]) * ks[i / hd], Vr[i] = e4m3_value(v_raw[i]) * vs[i / hd];
      }
      // Every row selects every completed pair. Four hot slots per head force collisions as well as duplicate claims.
      if (rows > 1 && ctx >= 32) {
        KvRef cached = kv;
        cached.hot_bits = 2;
        cached.host_from = 0;
        const int columns = 1 << cached.hot_bits, slots_total = nkv * columns;
        cached.hot_tag = dev<int32_t>(slots_total);
        cached.hot_claim = dev<int32_t>(slots_total);
        cached.hot = dev<uint8_t>(size_t(slots_total) * 4 * head_bytes);
        cached.hot_scale = dev<float>(slots_total * 4);
        CK(cudaMemset(cached.hot_tag, 0xff, slots_total * sizeof(int32_t)));
        CK(cudaMemset(cached.hot_claim, 0x7f, slots_total * sizeof(int32_t)));
        std::vector<uint32_t> cold(exact.size()), held(exact.size());
        CK(cuda_copy(cold.data(), dout, cold.size() * sizeof(float), cudaMemcpyDeviceToHost));
        attention_strata(dqr, cached, every, nh, nkv, hd, rows, float(scale), P, nullptr, 0, dout, nh * hd, part, slots,
                         TL);
        CK(cuda_copy(held.data(), dout, held.size() * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<int32_t> tags(slots_total), claims(slots_total), winners(columns, INT_MAX);
        std::vector<uint8_t> bytes(size_t(slots_total) * 4 * head_bytes);
        std::vector<float> scales(slots_total * 4);
        CK(cuda_copy(tags.data(), cached.hot_tag, tags.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cuda_copy(claims.data(), cached.hot_claim, claims.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cuda_copy(bytes.data(), cached.hot, bytes.size(), cudaMemcpyDeviceToHost));
        CK(cuda_copy(scales.data(), cached.hot_scale, scales.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int q = 0; 2 * q + 1 < ctx; ++q) {
          const int sl = cached.hot_slot(q);
          winners[sl] = std::min(winners[sl], q);
        }
        bool same = cold == held;
        for (int sl = 0; sl < slots_total; ++sl) {
          const int q = winners[sl % columns], head = sl / columns;
          if (q == INT_MAX) {
            same &= tags[sl] == -1 && claims[sl] == kHotFree;
            continue;
          }
          same &= tags[sl] == q && claims[sl] == kHotFree;
          for (int p = 0; p < 4; ++p) {
            const auto& source = p < 2 ? k_raw : v_raw;
            const int pos = 2 * q + (p & 1);
            const size_t src = size_t(pos) * nkv + head, dst = size_t(sl) * 4 + p;
            same &= scales[dst] == (p < 2 ? ks : vs)[src];
            const uint8_t* got_h = bytes.data() + dst * head_bytes;
            if (nvfp4) {
              const size_t cb = size_t(hd >> 1), sb = size_t(hd >> 4);
              const uint8_t* srow = source.data() + size_t(pos) * row_bytes;
              same &= std::equal(got_h, got_h + cb, srow + size_t(head) * cb);
              same &= std::equal(got_h + cb, got_h + cb + sb, srow + size_t(nkv) * cb + size_t(head) * sb);
              for (size_t z = cb + sb; z < head_bytes; ++z) same &= (got_h[z] == 0);
            } else {
              same &= std::equal(got_h, got_h + head_bytes, source.data() + src * head_bytes);
            }
          }
        }
        verdict(same,
                std::string("strata hot-slot winners, ") + (nvfp4 ? "NVFP4" : "FP8") + " bytes, scales and output bits " +
                    tag,
                same ? 0.0 : 2.0);
        // Shifted round chunk (P past committed P_hot): pairs at or past P_hot->position must never enter kv.hot.
        KvRef shifted = cached;
        shifted.host_from = ctx - 4;
        CK(cudaMemset(shifted.hot_tag, 0xff, slots_total * sizeof(int32_t)));
        CK(cudaMemset(shifted.hot_claim, 0x7f, slots_total * sizeof(int32_t)));
        DevParams* P_hot = params(ctx - 4);
        attention_strata(dqr, shifted, every, nh, nkv, hd, rows, float(scale), P, nullptr, 0, dout, nh * hd, part,
                         slots, TL, 0, nullptr, P_hot);
        CK(cuda_copy(held.data(), dout, held.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cuda_copy(tags.data(), shifted.hot_tag, tags.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cuda_copy(claims.data(), shifted.hot_claim, claims.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        bool clean = cold == held;
        for (int sl = 0; sl < slots_total; ++sl) clean &= tags[sl] == -1 && claims[sl] == kHotFree;
        verdict(clean, "strata shifted P_hot refuses uncommitted draft pairs " + tag, clean ? 0.0 : 2.0);
      }
    } else {
      Kr = down_f16(static_cast<kv16*>(dK), nv);
      Vr = down_f16(static_cast<kv16*>(dV), nv);
    }
    if (rows > 1 && ctx >= 64) {
      // Pageable host K/V gather (cold miss with forced hot collisions, warm hit, CUDA graph host node, and hot=null):
      // cold positions [sink, ring_lo) live ONLY in pageable RAM (absent from the GPU tail ring).
      std::vector<uint8_t> k_page(size_t(cap) * row_bytes), v_page(size_t(cap) * row_bytes);
      CK(cuda_copy(k_page.data(), dK, k_page.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(v_page.data(), dV, v_page.size(), cudaMemcpyDeviceToHost));
      std::vector<float> ks_page, vs_page;
      if (scaled) {
        ks_page.resize(size_t(cap) * nkv);
        vs_page.resize(size_t(cap) * nkv);
        CK(cuda_copy(ks_page.data(), dKs, ks_page.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cuda_copy(vs_page.data(), dVs, vs_page.size() * sizeof(float), cudaMemcpyDeviceToHost));
      }
      const int sink = 8, ring_safe = 16, ring_tail = 32, ring_slots = sink + ring_tail;
      std::vector<uint8_t> k_ring_h(size_t(ring_slots) * row_bytes, 0x5au), v_ring_h(size_t(ring_slots) * row_bytes, 0x5au);
      std::vector<float> ks_ring_h(scaled ? size_t(ring_slots) * nkv : 0, -999.f);
      std::vector<float> vs_ring_h(scaled ? size_t(ring_slots) * nkv : 0, -999.f);
      auto put_ring = [&](int pos) {
        const int sl = pos < sink ? pos : sink + (pos - sink) % ring_tail;
        std::memcpy(k_ring_h.data() + size_t(sl) * row_bytes, k_page.data() + size_t(pos) * row_bytes, row_bytes);
        std::memcpy(v_ring_h.data() + size_t(sl) * row_bytes, v_page.data() + size_t(pos) * row_bytes, row_bytes);
        if (scaled) {
          std::memcpy(ks_ring_h.data() + size_t(sl) * nkv, ks_page.data() + size_t(pos) * nkv, nkv * sizeof(float));
          std::memcpy(vs_ring_h.data() + size_t(sl) * nkv, vs_page.data() + size_t(pos) * nkv, nkv * sizeof(float));
        }
      };
      for (int p = 0; p < sink; ++p) put_ring(p);
      for (int p = std::max(sink, total - ring_tail); p < total; ++p) put_ring(p);
      uint8_t* dK_ring = dev<uint8_t>(k_ring_h.size());
      uint8_t* dV_ring = dev<uint8_t>(v_ring_h.size());
      CK(cuda_copy(dK_ring, k_ring_h.data(), k_ring_h.size(), cudaMemcpyHostToDevice));
      CK(cuda_copy(dV_ring, v_ring_h.data(), v_ring_h.size(), cudaMemcpyHostToDevice));
      float *dKs_ring = nullptr, *dVs_ring = nullptr;
      if (scaled) {
        dKs_ring = dev<float>(ks_ring_h.size());
        dVs_ring = dev<float>(vs_ring_h.size());
        CK(cuda_copy(dKs_ring, ks_ring_h.data(), ks_ring_h.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cuda_copy(dVs_ring, vs_ring_h.data(), vs_ring_h.size() * sizeof(float), cudaMemcpyHostToDevice));
      }
      const size_t max_misses = size_t(rows) * size_t(nkv) * size_t(every.sel_stride);
      int32_t* miss_map = dev<int32_t>(max_misses + 1);
      auto align256 = [](size_t n) { return (n + 255) / 256 * 256; };
      const size_t req_off = 0;
      const size_t cnt_off = align256(max_misses * sizeof(PageGatherReq));
      const size_t bkv_off = cnt_off + 256;
      const size_t bsc_off = bkv_off + align256(max_misses * 4 * head_bytes);
      const size_t pinned_bytes = bsc_off + align256(max_misses * 4 * sizeof(float));
      void *ph = nullptr, *pd = nullptr;
      CK(cudaHostAlloc(&ph, pinned_bytes, cudaHostAllocMapped));
      CK(cudaHostGetDevicePointer(&pd, ph, 0));
      auto *hb = static_cast<uint8_t*>(ph), *db = static_cast<uint8_t*>(pd);
      PageGatherCtx pctx{};
      pctx.k_page = k_page.data() + size_t(sink) * row_bytes;
      pctx.v_page = v_page.data() + size_t(sink) * row_bytes;
      pctx.ks_page = scaled ? ks_page.data() + size_t(sink) * nkv : nullptr;
      pctx.vs_page = scaled ? vs_page.data() + size_t(sink) * nkv : nullptr;
      pctx.req_host = reinterpret_cast<PageGatherReq*>(hb + req_off);
      pctx.req_dev = reinterpret_cast<PageGatherReq*>(db + req_off);
      pctx.miss_count_host = reinterpret_cast<int32_t*>(hb + cnt_off);
      pctx.miss_count_dev = miss_map + max_misses;
      pctx.miss_map = miss_map;
      pctx.bounce_kv_host = hb + bkv_off;
      pctx.bounce_kv_dev = db + bkv_off;
      pctx.bounce_scale_host = reinterpret_cast<float*>(hb + bsc_off);
      pctx.bounce_scale_dev = reinterpret_cast<float*>(db + bsc_off);
      pctx.nkv = nkv;
      pctx.hd = hd;
      pctx.fmt = fmt;
      pctx.max_misses = int(max_misses);
      pctx.cap = cap;
      pctx.device_positions = sink;

      std::vector<uint32_t> ref_bits(exact.size()), got_bits(exact.size());
      CK(cuda_copy(ref_bits.data(), dout, ref_bits.size() * sizeof(float), cudaMemcpyDeviceToHost));

      KvRef pkv = kv;
      pkv.k = dK_ring;
      pkv.v = dV_ring;
      pkv.ks = dKs_ring;
      pkv.vs = dVs_ring;
      pkv.ks_far = pkv.vs_far = nullptr;
      pkv.scale_split = INT32_MAX;
      pkv.ring = ring_slots;
      pkv.sink = sink;
      pkv.host_from = sink;
      pkv.ring_safe = ring_safe;
      pkv.page_ctx = &pctx;
      pkv.hot_bits = 2;  // 4 hot slots per KV head -> forced collisions + duplicate claims across rows
      const int cols = 1 << pkv.hot_bits, slots_total = nkv * cols;
      pkv.hot_tag = dev<int32_t>(slots_total);
      pkv.hot_claim = dev<int32_t>(slots_total);
      pkv.hot = dev<uint8_t>(size_t(slots_total) * 4 * head_bytes);
      pkv.hot_scale = scaled ? dev<float>(slots_total * 4) : nullptr;
      CK(cudaMemset(pkv.hot_tag, 0xff, slots_total * sizeof(int32_t)));
      CK(cudaMemset(pkv.hot_claim, 0x7f, slots_total * sizeof(int32_t)));
      // The setup above is on the legacy stream, which the non-blocking pst does not wait for: done before pst's
      // passes claim the slots (on a GPU other processes share, the fills could land after the claims otherwise).
      CK(cudaDeviceSynchronize());

      cudaStream_t pst = nullptr;
      CK(cudaStreamCreateWithFlags(&pst, cudaStreamNonBlocking));
      Launch PL = TL;
      PL.st = pst;

      // 1) Cold cache miss + collisions -> bit-identical to pinned; verify hot_tag winners & cleared claims.
      CK(cudaMemsetAsync(dout, 0, got_bits.size() * sizeof(float), pst));
      attention_strata(dqr, pkv, every, nh, nkv, hd, rows, float(scale), P, nullptr, 0, dout, nh * hd, part, slots, PL);
      CK(cudaStreamSynchronize(pst));
      CK(cuda_copy(got_bits.data(), dout, got_bits.size() * sizeof(float), cudaMemcpyDeviceToHost));
      const bool bits1 = ref_bits == got_bits;
      std::vector<int32_t> tags(slots_total), claims(slots_total), winners(cols, INT_MAX);
      CK(cuda_copy(tags.data(), pkv.hot_tag, tags.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
      CK(cuda_copy(claims.data(), pkv.hot_claim, claims.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
      const int ring_lo = std::max(sink, (ctx > ring_safe ? (ctx - ring_safe) : 0) & ~1);
      for (int q = sink / 2; 2 * q + 1 < ring_lo; ++q) {
        const int sl = pkv.hot_slot(q);
        winners[sl] = std::min(winners[sl], q);
      }
      const int cold_pairs = (ring_lo - sink) / 2;
      const int installs = nkv * int(std::count_if(winners.begin(), winners.end(), [](int q) { return q != INT_MAX; }));
      const int warm_misses = rows * (nkv * cold_pairs - installs);
      const int misses1 = *pctx.miss_count_host;
      bool slots1 = true;
      for (int sl = 0; sl < slots_total; ++sl) {
        const int q = winners[sl % cols];
        slots1 &= (tags[sl] == (q == INT_MAX ? -1 : q)) && (claims[sl] == kHotFree);
      }
      // 2) Warm cache hit + CUDA graph capture/launch (with cudaLaunchHostFunc node).
      cudaGraph_t g = nullptr;
      cudaGraphExec_t ge = nullptr;
      CK(cudaStreamBeginCapture(pst, cudaStreamCaptureModeThreadLocal));
      attention_strata(dqr, pkv, every, nh, nkv, hd, rows, float(scale), P, nullptr, 0, dout, nh * hd, part, slots, PL);
      CK(cudaStreamEndCapture(pst, &g));
      CK(cudaGraphInstantiate(&ge, g, 0));
      CK(cudaGraphDestroy(g));
      CK(cudaMemsetAsync(dout, 0, got_bits.size() * sizeof(float), pst));
      *pctx.miss_count_host = -1;
      CK(cudaGraphLaunch(ge, pst));
      CK(cudaStreamSynchronize(pst));
      CK(cuda_copy(got_bits.data(), dout, got_bits.size() * sizeof(float), cudaMemcpyDeviceToHost));
      const bool bits2 = ref_bits == got_bits;
      const int misses2 = *pctx.miss_count_host;
      CK(cudaGraphExecDestroy(ge));
      // 3) No hot cache (hot == nullptr): every cold pair read via miss_map + bounce.
      KvRef pkv_nohot = pkv;
      pkv_nohot.hot = nullptr;
      pkv_nohot.hot_tag = pkv_nohot.hot_claim = nullptr;
      pkv_nohot.hot_scale = nullptr;
      CK(cudaMemsetAsync(dout, 0, got_bits.size() * sizeof(float), pst));
      attention_strata(dqr, pkv_nohot, every, nh, nkv, hd, rows, float(scale), P, nullptr, 0, dout, nh * hd, part, slots,
                       PL);
      CK(cudaStreamSynchronize(pst));
      CK(cuda_copy(got_bits.data(), dout, got_bits.size() * sizeof(float), cudaMemcpyDeviceToHost));
      const bool bits3 = ref_bits == got_bits;
      const int misses3 = *pctx.miss_count_host;
      const int want1 = warm_misses + installs, want2 = warm_misses, want3 = rows * nkv * cold_pairs;
      const bool ok_page =
          bits1 && bits2 && bits3 && slots1 && misses1 == want1 && misses2 == want2 && misses3 == want3;
      if (!ok_page)
        std::printf("    the three passes: bits %s %s %s, misses %d %d %d (want %d %d %d), slots after the first %s\n",
                    bits1 ? "same" : "differ", bits2 ? "same" : "differ", bits3 ? "same" : "differ", misses1, misses2,
                    misses3, want1, want2, want3, slots1 ? "right" : "wrong");
      verdict(ok_page, "strata pageable host gather (cold, graph+warm, no-hot) " + tag, ok_page ? 0.0 : 2.0);
      // Restore dout for the float64 reference comparison below.
      CK(cuda_copy(dout, ref_bits.data(), ref_bits.size() * sizeof(float), cudaMemcpyHostToDevice));

      CK(cudaStreamDestroy(pst));
      CK(cudaFreeHost(ph));
      for (void* p : std::initializer_list<void*>{dK_ring, dV_ring, dKs_ring, dVs_ring, miss_map, pkv.hot_tag,
                                                  pkv.hot_claim, pkv.hot, pkv.hot_scale})
        if (p) CK(cudaFree(p));
    }
    for (int r = 0; r < rows; ++r)
      for (int h = 0; h < nh; ++h)
        ops::attend(&qall[(size_t(ctx + r) * nh + h) * hd], Kr.data(), Vr.data(), ctx + r + 1, nkv, hd, h / G, scale,
                    &exact[(size_t(r) * nh + h) * hd]);
    expect("strata, every pair refined: the cache's attention " + tag, down(dout, exact.size()), exact, 6e-3);
  }
}

// Bit-exactness across selection chunk granularities, PER specializations (4/8/16/32), single-chunk direct-to-sel
// fast path (chunks == 1 with null cand buffers), multi-chunk register-cached path (total_c <= 8192), overflow path
// (total_c > 8192), heavy ties in lse, recent_pairs priority, k == 0, and k >= ng.
void strata_select_chunks_case() {
  seed("strata_select_chunks", 0);
  constexpr int hd = 32, nh = 4, nkv = 2, G = nh / nkv, rows = 2, bits = 2, slots = 64;
  constexpr int ctx = 32701, total = ctx + rows, cap = 32768;
  const int words = strata_words(hd, bits);
  const float scale = float(1.0 / std::sqrt(double(hd)));
  const size_t nv = size_t(cap) * nkv * hd, ncode = size_t(strata_positions(cap)) * nkv * words;
  Vec q = randv(size_t(rows) * nh * hd);
  Vec V = randv(nv);
  Vec K_rand = randv(nv);
  Vec K_tied(nv, 0.0);
  const Vec K_pat = randv(size_t(4) * nkv * hd);
  for (int pos = 0; pos < total; ++pos) {
    const int pat = (pos >> 1) & 3;
    for (int h = 0; h < nkv; ++h)
      for (int d = 0; d < hd; ++d)
        K_tied[(size_t(pos) * nkv + h) * hd + d] = K_pat[(size_t(pat) * nkv + h) * hd + d];
  }
  kv16 *dK = dev<kv16>(nv), *dV = up_f16(V);
  uint32_t *dkq = dev<uint32_t>(ncode), *dvq = dev<uint32_t>(ncode);
  __half2 *dkqs = dev<__half2>(size_t(cap) * nkv), *dvqs = dev<__half2>(size_t(cap) * nkv);
  float *dq = up(q), *dout = dev<float>(size_t(rows) * nh * hd);
  const size_t np = attention_partial_floats(rows, nh, hd, slots);
  float* part = dev<float>(np);
  DevParams* P = params(ctx);
  const KvRef kv{dK, dV, nullptr, nullptr, dkq, dvq, dkqs, dvqs, bits, words, 0};

  auto run_cfg = [&](int lse_stride, int per_chunk, StrataSel how, bool expect_direct, int* out_chunks = nullptr) {
    StrataScratch x{};
    x.how = how;
    x.lse_stride = lse_stride;
    x.sel_stride = std::max(1, how.groups(cap));
    x.chunks = std::clamp((x.lse_stride + per_chunk - 1) / per_chunk, 1, kStrataSelChunks);
    if (out_chunks) *out_chunks = x.chunks;
    x.lse = dev<__half>(size_t(rows) * nh * x.lse_stride);
    x.sel = dev<int>(size_t(rows) * nkv * x.sel_stride);
    x.sel_n = dev<int>(size_t(rows) * nkv);
    if (x.chunks > 1) {
      x.cand = dev<int>(size_t(rows) * nkv * x.chunks * x.sel_stride);
      x.cand_key = dev<uint32_t>(size_t(rows) * nkv * x.chunks * x.sel_stride);
      x.cand_n = dev<int>(size_t(rows) * nkv * x.chunks);
    }
    x.delta = dev<float>(size_t(rows) * nkv * kStrataSlices * G * (2 * hd + 1));
    x.qr = dev<float>(size_t(rows) * nh * hd);
    CK(cudaMemset(x.lse, 0x7f, size_t(rows) * nh * x.lse_stride * sizeof(__half)));
    CK(cudaMemset(x.sel, 0xff, size_t(rows) * nkv * x.sel_stride * sizeof(int)));
    CK(cudaMemset(x.sel_n, 0xff, size_t(rows) * nkv * sizeof(int)));
    CK(cudaMemset(dout, 0, size_t(rows) * nh * hd * sizeof(float)));
    attention_strata(dq, kv, x, nh, nkv, hd, rows, scale, P, nullptr, 0, dout, nh * hd, part, slots, TL);
    CK(cudaDeviceSynchronize());
    const size_t n_cnt = size_t(rows) * nkv;
    const size_t n_out = size_t(rows) * nh * hd;
    std::vector<int> sel_n(n_cnt);
    CK(cuda_copy(sel_n.data(), x.sel_n, n_cnt * sizeof(int), cudaMemcpyDeviceToHost));
    std::vector<uint32_t> bits_out;
    bits_out.reserve(n_cnt + n_cnt * size_t(x.sel_stride) + n_out);
    for (int v : sel_n) bits_out.push_back(uint32_t(v));
    bool valid = !expect_direct || (x.chunks == 1 && x.cand == nullptr);
    for (size_t rh = 0; valid && rh < n_cnt; ++rh) {
      const int n_sel = sel_n[rh];
      if (n_sel < 0 || n_sel > x.sel_stride) {
        valid = false;
        break;
      }
      if (n_sel > 0) {
        std::vector<int> row_sel(static_cast<size_t>(n_sel));
        CK(cuda_copy(row_sel.data(), x.sel + rh * x.sel_stride, static_cast<size_t>(n_sel) * sizeof(int),
                     cudaMemcpyDeviceToHost));
        for (int s : row_sel) bits_out.push_back(uint32_t(s));
      }
    }
    if (valid) {
      const size_t off = bits_out.size();
      bits_out.resize(off + n_out);
      CK(cuda_copy(bits_out.data() + off, dout, n_out * sizeof(float), cudaMemcpyDeviceToHost));
    } else {
      bits_out.clear();
    }
    for (void* p : std::initializer_list<void*>{x.lse, x.sel, x.sel_n, x.cand, x.cand_key, x.cand_n, x.delta, x.qr})
      if (p) CK(cudaFree(p));
    return bits_out;
  };

  for (int tied = 0; tied < 2; ++tied) {
    const Vec& Kh = tied ? K_tied : K_rand;
    std::vector<uint16_t> kh16(Kh.size());
    for (size_t i = 0; i < Kh.size(); ++i) kh16[i] = to_f16(Kh[i]);
    CK(cuda_copy(dK, kh16.data(), kh16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    materialize_strata_from_kv(kv, nkv, hd, 0, total, 0);

    // 0 < k < ng with recent_pairs > 0: per_chunk = 16384 (chunks=1 direct, PER=32), 8192 (chunks=2, PER=16),
    // 4096 (chunks=4, PER=8), 2048 (chunks=8, PER=4), and 8 (chunks=128 overflow > 8192).
    const StrataSel how{64, 32, 40, 256};
    const int lse_full = ((cap + 1) / 2 + 7) / 8 * 8;  // 16384
    const auto ref = run_cfg(lse_full, 16384, how, true);
    bool same = !ref.empty();
    for (int per_chunk : {8192, 4096, 2048, 8}) {
      int ch = 0;
      const auto got = run_cfg(lse_full, per_chunk, how, false, &ch);
      same = same && (got == ref) && (per_chunk != 8 || ch == kStrataSelChunks);
    }
    // k == 0 edge case: direct (chunks == 1) vs multi-chunk (chunks == 8).
    const StrataSel how_zero{0, 0, 0, 0};
    const auto ref_zero = run_cfg(lse_full, 16384, how_zero, true);
    const auto got_zero = run_cfg(lse_full, 2048, how_zero, false);
    same = same && !ref_zero.empty() && ref_zero == got_zero && ref_zero[0] == 0u;
    const std::string label = tied ? "strata selection chunks 8/2048/4096/8192/16384 (heavy ties)"
                                   : "strata selection chunks 8/2048/4096/8192/16384 (random)";
    std::printf("  %-4s %-56s\n", same ? "ok" : "FAIL", label.c_str());
    if (!same) ++g_fail;
  }

  // Direct single-chunk path (chunks == 1, null cand) across all four PER values (4/8/16/32) + k >= ng edge case.
  {
    DevParams* P_short = params(101);
    std::swap(P, P_short);
    const StrataSel how_mid{16, 1, 0, 256};
    const auto ref_d4 = run_cfg(2048, 16384, how_mid, true);
    bool same = !ref_d4.empty() && run_cfg(4096, 16384, how_mid, true) == ref_d4 &&
                run_cfg(8192, 16384, how_mid, true) == ref_d4 && run_cfg(16384, 16384, how_mid, true) == ref_d4 &&
                run_cfg(2048, 16, how_mid, false) == ref_d4;
    const StrataSel how_all{1, 1, 0, 0};  // k >= ng (ng = 51 for r=0, 52 for r=1)
    const auto ref_all = run_cfg(64, 16384, how_all, true);
    const auto got_all = run_cfg(64, 16, how_all, false);
    same = same && !ref_all.empty() && ref_all == got_all && ref_all[0] == 51u && ref_all[nkv] == 52u;
    std::printf("  %-4s %-56s\n", same ? "ok" : "FAIL", "strata selection direct PER=4/8/16/32 & k>=ng bit-exact");
    if (!same) ++g_fail;
    std::swap(P, P_short);
    CK(cudaFree(P_short));
  }

  for (void* p : std::initializer_list<void*>{dK, dV, dkq, dvq, dkqs, dvqs, dq, dout, part, P}) CK(cudaFree(p));
}

void test_strata(int hd, int nh, int nkv, int rows, int ctx, int bits, kv_storage::KvFormat fmt) {
  test_strata_layout(hd, nh, nkv, rows, ctx, bits, fmt, false);
  if (hd == 256 && bits == 3) test_strata_layout(hd, nh, nkv, rows, ctx, bits, fmt, true);
  if (hd == 32 && nh == 4 && nkv == 2 && ctx == 100 && fmt == kv_storage::KvFormat::binary16) strata_select_chunks_case();
}

void test_strata(int hd, int nh, int nkv, int rows, int ctx, int bits, bool fp8) {
  test_strata(hd, nh, nkv, rows, ctx, bits, fp8 ? kv_storage::KvFormat::fp8 : kv_storage::KvFormat::binary16);
}

void strata_g16_unpacked_case();

// A 2-bit copy's scan of the row counts rounds have (1 to 16), on the CTA-packed kernel (strata_cta2: two warps'
// columns or more, 2 to 4 warps, a CTA along x or more: 10 and 12 rows of 3 query heads a KV head take CTAs of 4
// warps, 12 two of them) and a warp each: the same partials, pair scores and output bits.
// test_strata holds both against float64 at some of these shapes; here each row count, at a context that ends inside
// a tile.
void test_strata_cta2_rows(int hd, int nh, int nkv, int ctx) {
  seed("strata_cta2_rows", hd, nh, nkv, ctx);
  constexpr int kMostRows = 16, bits = 2, slots = 64;
  const int G = nh / nkv, ld = 2 * nh * hd + 2 * nkv * hd, total = ctx + kMostRows, cap = total + 16;
  const int rot = hd < 64 ? hd : 64, words = strata_words(hd, bits);
  const double scale = 1.0 / std::sqrt(hd);
  Vec qkv = randv(size_t(total) * ld), qn = randv(hd, 0.2), kn = randv(hd, 0.2);
  const size_t nv = size_t(cap) * nkv * hd, ncode = size_t(strata_positions(cap)) * nkv * words;
  uint32_t *dkq = dev<uint32_t>(ncode), *dvq = dev<uint32_t>(ncode);
  __half2 *dkqs = dev<__half2>(size_t(cap) * nkv), *dvqs = dev<__half2>(size_t(cap) * nkv);
  const KvRef kv{dev<uint8_t>(nv), dev<uint8_t>(nv), dev<float>(size_t(cap) * nkv), dev<float>(size_t(cap) * nkv),
                 dkq, dvq, dkqs, dvqs, bits, words, 0};
  float *dqkv = up(qkv), *dqn = up(qn), *dkn = up(kn), *dq = dev<float>(size_t(total) * nh * hd);
  attn_prep(dqkv, ld, 0, 2 * nh * hd, 2 * nh * hd + nkv * hd, dqn, dkn, 1.0f, 1e-6f, 1e7, rot, nh, nkv, hd, total,
            params(0), kPosPosition, false, dq, kv, 0);
  StrataScratch sc;
  sc.how.denom = 16;
  sc.how.least = 1;
  sc.lse_stride = ((cap + 1) / 2 + 7) / 8 * 8;
  sc.sel_stride = std::max(1, (cap + 1) / 2);
  sc.chunks = std::clamp((sc.lse_stride + kStrataSelChunk - 1) / kStrataSelChunk, 1, kStrataSelChunks);
  const int n = kMostRows;
  sc.lse = dev<__half>(size_t(n) * nh * sc.lse_stride);
  sc.sel = dev<int>(size_t(n) * nkv * sc.sel_stride);
  sc.sel_n = dev<int>(size_t(n) * nkv);
  if (sc.chunks > 1) {
    sc.cand = dev<int>(size_t(n) * nkv * sc.chunks * sc.sel_stride);
    sc.cand_key = dev<uint32_t>(size_t(n) * nkv * sc.chunks * sc.sel_stride);
    sc.cand_n = dev<int>(size_t(n) * nkv * sc.chunks);
  }
  sc.delta = dev<float>(size_t(n) * nkv * kStrataSlices * G * (2 * hd + 1));
  sc.qr = dev<float>(size_t(n) * nh * hd);
  const size_t np = attention_partial_floats(n, nh, hd, slots);
  float *part = dev<float>(np), *dout = dev<float>(size_t(n) * nh * hd);
  DevParams* P = params(ctx);
  bool same = true;
  std::string rows_seen;
  for (const int rows : {1, 2, 3, 4, 6, 8, 10, 12, 16}) {
    const size_t outs = size_t(rows) * nh * hd, scores = size_t(rows) * nh * sc.lse_stride;
    auto run = [&](bool cta2) {
      KernelOptions options;
      options.strata_cta2 = cta2;
      Launch launch = TL;
      launch.opt = &options;
      CK(cudaMemset(part, 0, np * sizeof(float)));
      CK(cudaMemset(sc.lse, 0x7f, scores * sizeof(__half)));
      attention_strata(dq + size_t(ctx) * nh * hd, kv, sc, nh, nkv, hd, rows, float(scale), P, nullptr, 0, dout,
                       nh * hd, part, slots, launch);
      std::vector<uint32_t> bits_out(outs + np + (scores + 1) / 2);
      CK(cuda_copy(bits_out.data(), dout, outs * sizeof(float), cudaMemcpyDeviceToHost));
      CK(cuda_copy(bits_out.data() + outs, part, np * sizeof(float), cudaMemcpyDeviceToHost));
      CK(cuda_copy(bits_out.data() + outs + np, sc.lse, scores * sizeof(__half), cudaMemcpyDeviceToHost));
      return bits_out;
    };
    const bool ok = run(true) == run(false);
    same = same && ok;
    rows_seen += (rows_seen.empty() ? "" : ",") + std::to_string(rows) + (ok ? "" : "!");
  }
  std::printf("  %-4s strata 2-bit scan, CTA-packed and a warp each, rows %s: the same bits (hd %d G %d ctx %d)\n",
              same ? "ok" : "FAIL", rows_seen.c_str(), hd, G, ctx);
  if (!same) ++g_fail;
  if (hd == 128 && nh == 32 && nkv == 2) {
    strata_g16_unpacked_case();
  }
}

// Gate 4 regression for G = 16 (> 8 query heads per KV head) when a multi-row speculative round straddles a split
// boundary (!packed: ctx = 127 straddles 128->129 with empty+nonempty rows in split 1; ctx = 255 straddles 256->257
// with distinct my_cks [128,256) vs [96,192) in split 1 and empty+nonempty rows in split 2). Verifies 0-ULP bit
// identity of part, lse, and out against R = 1 row-by-row (for both 1-warp and CTA-packed scans, 2-bit and 3-bit),
// plus agreement with float64 exact attention when every pair is refined.
void strata_g16_unpacked_case() {
  constexpr int hd = 128, nh = 32, nkv = 2, G = nh / nkv, kMostRows = 16, slots = 64, rot = 64;
  const int ld = 2 * nh * hd + 2 * nkv * hd;
  const double scale = 1.0 / std::sqrt(double(hd));
  for (int ctx : {127, 255}) {
    const int total = ctx + kMostRows, cap = total + 16;
    const size_t nv = size_t(cap) * nkv * hd;
    for (int bits : {2, 3}) {
      seed("strata_g16_unpacked", ctx, bits);
      const int words = strata_words(hd, bits);
      const size_t ncode = size_t(strata_positions(cap)) * nkv * words;
      Vec qkv = randv(size_t(total) * ld), qn = randv(hd, 0.2), kn = randv(hd, 0.2);
      kv16 *dK = dev<kv16>(nv), *dV = dev<kv16>(nv);
      uint32_t *dkq = dev<uint32_t>(ncode), *dvq = dev<uint32_t>(ncode);
      __half2 *dkqs = dev<__half2>(size_t(cap) * nkv), *dvqs = dev<__half2>(size_t(cap) * nkv);
      const KvRef kv{dK, dV, nullptr, nullptr, dkq, dvq, dkqs, dvqs, bits, words, 0};
      float *dqkv = up(qkv), *dqn = up(qn), *dkn = up(kn), *dq = dev<float>(size_t(total) * nh * hd);
      DevParams* P0 = params(0);
      attn_prep(dqkv, ld, 0, 2 * nh * hd, 2 * nh * hd + nkv * hd, dqn, dkn, 1.0f, 1e-6f, 1e7, rot, nh, nkv, hd, total,
                P0, kPosPosition, false, dq, kv, 0);
      CK(cudaDeviceSynchronize());

      const Vec qall = down(dq, size_t(total) * nh * hd);
      const Vec Kr = down_f16(dK, nv), Vr = down_f16(dV, nv);
      const float* dqr = dq + size_t(ctx) * nh * hd;

      // how = {0, 0, 0, 0} (copy alone) and {1, 1, 0, 0} (every pair refined) both run the full scan writing part and
      // lse while skipping multi-chunk candidate gathering, staying compatible across StrataScratch layouts.
      StrataScratch sc{};
      sc.lse_stride = ((cap + 1) / 2 + 7) / 8 * 8;
      sc.sel_stride = std::max(1, (cap + 1) / 2);
      sc.chunks = 1;
      sc.lse = dev<__half>(size_t(kMostRows) * nh * sc.lse_stride);
      sc.sel = dev<int>(size_t(kMostRows) * nkv * sc.sel_stride);
      sc.sel_n = dev<int>(size_t(kMostRows) * nkv);
      sc.delta = dev<float>(size_t(kMostRows) * nkv * kStrataSlices * G * (2 * hd + 1));
      sc.qr = dev<float>(size_t(kMostRows) * nh * hd);

      const size_t row_out = size_t(nh) * hd;
      const size_t row_part = attention_partial_floats(1, nh, hd, slots);
      const size_t row_lse = size_t(nh) * sc.lse_stride;
      float* part = dev<float>(size_t(kMostRows) * row_part);
      float* dout = dev<float>(size_t(kMostRows) * row_out);
      DevParams* P = params(ctx);
      std::vector<DevParams*> P_row(kMostRows, nullptr);
      for (int r = 0; r < kMostRows; ++r) P_row[r] = params(ctx + r);

      auto run_one = [&](int rows, const DevParams* dp, const float* q_ptr, StrataSel how, bool cta2,
                         std::vector<uint32_t>& out_bits, std::vector<uint32_t>& part_bits,
                         std::vector<uint16_t>& lse_bits) {
        sc.how = how;
        KernelOptions options;
        options.strata_cta2 = cta2;
        Launch launch = TL;
        launch.opt = &options;
        const size_t n_out = size_t(rows) * row_out;
        const size_t n_part = size_t(rows) * row_part;
        const size_t n_lse = size_t(rows) * row_lse;
        CK(cudaMemset(dout, 0x5a, n_out * sizeof(float)));
        CK(cudaMemset(part, 0x5a, n_part * sizeof(float)));
        CK(cudaMemset(sc.lse, 0x7f, n_lse * sizeof(__half)));
        CK(cudaMemset(sc.sel, 0xff, size_t(rows) * nkv * sc.sel_stride * sizeof(int)));
        CK(cudaMemset(sc.sel_n, 0xff, size_t(rows) * nkv * sizeof(int)));
        attention_strata(q_ptr, kv, sc, nh, nkv, hd, rows, float(scale), dp, nullptr, 0, dout, nh * hd, part, slots,
                         launch);
        CK(cudaDeviceSynchronize());
        out_bits.resize(n_out);
        part_bits.resize(n_part);
        lse_bits.resize(n_lse);
        CK(cuda_copy(out_bits.data(), dout, n_out * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cuda_copy(part_bits.data(), part, n_part * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cuda_copy(lse_bits.data(), sc.lse, n_lse * sizeof(__half), cudaMemcpyDeviceToHost));
      };

      for (int mode = 0; mode < 2; ++mode) {
        const StrataSel how = mode == 0 ? StrataSel{0, 0, 0, 0} : StrataSel{1, 1, 0, 0};
        std::vector<uint32_t> ref_out(size_t(kMostRows) * row_out), ref_part(size_t(kMostRows) * row_part);
        std::vector<uint16_t> ref_lse(size_t(kMostRows) * row_lse);
        std::vector<uint32_t> o1, p1;
        std::vector<uint16_t> l1;
        for (int r = 0; r < kMostRows; ++r) {
          run_one(1, P_row[r], dqr + size_t(r) * row_out, how, false, o1, p1, l1);
          std::copy(o1.begin(), o1.end(), ref_out.begin() + ptrdiff_t(size_t(r) * row_out));
          std::copy(p1.begin(), p1.end(), ref_part.begin() + ptrdiff_t(size_t(r) * row_part));
          std::copy(l1.begin(), l1.end(), ref_lse.begin() + ptrdiff_t(size_t(r) * row_lse));
        }

        for (int cm = 0; cm < (bits == 2 ? 2 : 1); ++cm) {
          const bool cta2 = bits == 2 ? (cm == 1) : true;
          bool same_part = true, same_lse = true, same_out = true;
          for (int rows : {3, 5, 8, 16}) {
            std::vector<uint32_t> got_out, got_part;
            std::vector<uint16_t> got_lse;
            run_one(rows, P, dqr, how, cta2, got_out, got_part, got_lse);
            same_part &= std::equal(got_part.begin(), got_part.end(), ref_part.begin());
            same_lse &= std::equal(got_lse.begin(), got_lse.end(), ref_lse.begin());
            same_out &= std::equal(got_out.begin(), got_out.end(), ref_out.begin());
          }
          const bool ok = same_part && same_lse && same_out;
          std::printf("  %-4s strata G=16 unpacked R={3,5,8,16} == R=1 (ctx %d %db cta2=%d %s: part=%d lse=%d out=%d)\n",
                      ok ? "ok" : "FAIL", ctx, bits, int(cta2), mode == 0 ? "copy" : "all", int(same_part),
                      int(same_lse), int(same_out));
          if (!ok) ++g_fail;
        }

        if (mode == 1) {
          Vec exact(size_t(kMostRows) * row_out);
          for (int r = 0; r < kMostRows; ++r)
            for (int h = 0; h < nh; ++h)
              ops::attend(&qall[(size_t(ctx + r) * nh + h) * hd], Kr.data(), Vr.data(), ctx + r + 1, nkv, hd, h / G,
                          scale, &exact[(size_t(r) * nh + h) * hd]);
          const std::string tag = "ctx " + std::to_string(ctx) + " " + std::to_string(bits) + "b G=16 R=16";
          expect("strata G=16 unpacked all-refined vs f64 " + tag, down(dout, exact.size()), exact, 6e-3);
        }
      }

      for (DevParams* pr : P_row) CK(cudaFree(pr));
      for (void* ptr : std::initializer_list<void*>{dK, dV, dkq, dvq, dkqs, dvqs, dqkv, dqn, dkn, dq, P0, P, sc.lse,
                                                    sc.sel, sc.sel_n, sc.delta, sc.qr, part, dout})
        if (ptr) CK(cudaFree(ptr));
    }
  }
}

void test_pageable_kv_ops() {
  seed("pageable_kv_ops", 0);
  // The device's part of the caches in tiers (tiered_device_bytes, tiered_device_positions): rows that divide the
  // mapping's 2 MiB end it on a row at once; rows of 768 bytes (3 KV heads of 128, binary16) asked for 13,000
  // positions end the first cache inside row 10,922 and the next, given those, at 8,192, where every cache then
  // agrees; rows of 2,560 and 1,024 bytes together agree on a position both end a row at.
  {
    const size_t gran = size_t(2) << 20;
    struct TierCase {
      int asked;
      std::vector<size_t> rows;
      int want;
    };
    bool ok_tiers = tiered_device_bytes(13000, 768, gran, false) == 4 * gran &&
                    tiered_device_bytes(10922, 768, gran, false) == 3 * gran &&
                    tiered_device_bytes(8192, 768, gran, false) == size_t(8192) * 768 &&
                    tiered_device_bytes(17000, 128, gran, true) == size_t(16384) * 128;
    for (const TierCase& tc : {TierCase{13000, {768}, 8192}, TierCase{15000, {768}, 8192}, TierCase{17000, {128}, 16384},
                               TierCase{17000, {2560}, 16384}, TierCase{20000, {2560, 1024}, 16384},
                               TierCase{5000, {2560, 768}, 0}, TierCase{100, {1024}, 0}, TierCase{0, {768}, 0}})
      for (bool even : {false, true}) {
        const int got = tiered_device_positions(tc.asked, tc.rows.data(), int(tc.rows.size()), gran, even);
        bool whole = got == tc.want && (!even || got % 2 == 0);
        for (size_t row : tc.rows) whole = whole && tiered_device_bytes(got, row, gran, even) == size_t(got) * row;
        ok_tiers = ok_tiers && whole;
      }
    std::printf("  %-4s tiered caches' device part: one position, a whole row of every cache\n", ok_tiers ? "ok" : "FAIL");
    g_fail += !ok_tiers;
  }
  // Test both aligned ring_pad=0 (nkv=4, row=1024) and unaligned ring_pad=1 (nkv=10, hd=128, binary16 -> row=2560,
  // non-divisor of 2 MiB VMM granule where slot `sink` straddles the VMM boundary and must stay untouched).
  struct RingCase {
    int nkv, hd, ring_pad;
    bool fp8;
    const char* name;
  };
  for (const RingCase rc : {RingCase{4, 128, 0, false, "binary16"}, RingCase{4, 128, 0, true, "fp8"},
                            RingCase{10, 128, 1, false, "binary16 nkv=10 ring_pad=1"},
                            RingCase{10, 128, 1, true, "fp8 nkv=10 ring_pad=1"}}) {
    const int nkv = rc.nkv, hd = rc.hd, elem = rc.fp8 ? 1 : int(sizeof(kv16));
    const bool fp8 = rc.fp8;
    const size_t row_bytes = size_t(nkv) * hd * elem;
    const int sink = 8, ring_base = sink + rc.ring_pad, tail = 32, ring = ring_base + tail, cap = 96;
    const int pos0 = 68, span = 12;  // wraps around tail boundary (68-8)%32 = 28 -> 28..31, 0..7
    std::vector<uint8_t> k_ring(size_t(ring) * row_bytes), v_ring(size_t(ring) * row_bytes);
    for (size_t i = 0; i < k_ring.size(); ++i) {
      k_ring[i] = uint8_t((i * 131 + 17 + (fp8 ? 3 : 0)) & 0xffu);
      v_ring[i] = uint8_t((i * 73 + 53 + (fp8 ? 9 : 0)) & 0xffu);
    }
    if (rc.ring_pad) {
      std::memset(k_ring.data() + size_t(sink) * row_bytes, 0xee, row_bytes);
      std::memset(v_ring.data() + size_t(sink) * row_bytes, 0xee, row_bytes);
    }
    std::vector<float> ks_ring(size_t(ring) * nkv), vs_ring(size_t(ring) * nkv);
    for (size_t i = 0; i < ks_ring.size(); ++i) {
      ks_ring[i] = 0.05f * float(i + 1);
      vs_ring[i] = 0.07f * float(i + 1);
    }
    if (rc.ring_pad) {
      for (int h = 0; h < nkv; ++h) ks_ring[size_t(sink) * nkv + h] = vs_ring[size_t(sink) * nkv + h] = -777.f;
    }
    uint8_t* dk = dev<uint8_t>(k_ring.size());
    uint8_t* dv = dev<uint8_t>(v_ring.size());
    uint8_t* dvk = dev<uint8_t>(size_t(cap) * row_bytes);
    uint8_t* dvv = dev<uint8_t>(size_t(cap) * row_bytes);
    CK(cuda_copy(dk, k_ring.data(), k_ring.size(), cudaMemcpyHostToDevice));
    CK(cuda_copy(dv, v_ring.data(), v_ring.size(), cudaMemcpyHostToDevice));
    CK(cudaMemset(dvk, 0, size_t(cap) * row_bytes));
    CK(cudaMemset(dvv, 0, size_t(cap) * row_bytes));
    float *dks = nullptr, *dvs = nullptr, *dvks = nullptr, *dvvs = nullptr;
    KvStageScales sc{};
    if (fp8) {
      dks = dev<float>(ks_ring.size());
      dvs = dev<float>(vs_ring.size());
      dvks = dev<float>(size_t(cap) * nkv);
      dvvs = dev<float>(size_t(cap) * nkv);
      CK(cuda_copy(dks, ks_ring.data(), ks_ring.size() * sizeof(float), cudaMemcpyHostToDevice));
      CK(cuda_copy(dvs, vs_ring.data(), vs_ring.size() * sizeof(float), cudaMemcpyHostToDevice));
      CK(cudaMemset(dvks, 0, size_t(cap) * nkv * sizeof(float)));
      CK(cudaMemset(dvvs, 0, size_t(cap) * nkv * sizeof(float)));
      sc = {dks, dvs, dvks, dvvs, nkv};
    }
    DevParams* P = params(pos0);
    kv_stage_ring(dk, dvk, dv, dvv, row_bytes, sink, ring_base, ring, pos0 - 6, cap, P, 0, span, kStageAll, 4, nullptr,
                  sc);
    CK(cudaDeviceSynchronize());
    std::vector<uint8_t> gk(size_t(cap) * row_bytes), gv(size_t(cap) * row_bytes);
    CK(cuda_copy(gk.data(), dvk, gk.size(), cudaMemcpyDeviceToHost));
    CK(cuda_copy(gv.data(), dvv, gv.size(), cudaMemcpyDeviceToHost));
    std::vector<float> gks(fp8 ? size_t(cap) * nkv : 0), gvs(fp8 ? size_t(cap) * nkv : 0);
    if (fp8) {
      CK(cuda_copy(gks.data(), dvks, gks.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CK(cuda_copy(gvs.data(), dvvs, gvs.size() * sizeof(float), cudaMemcpyDeviceToHost));
    }
    bool ok_stage = true;
    for (int p = pos0 - 6; p < pos0 + span; ++p) {
      const int sl = p < sink ? p : ring_base + (p - sink) % tail;
      ok_stage &= std::equal(gk.data() + size_t(p) * row_bytes, gk.data() + size_t(p + 1) * row_bytes,
                             k_ring.data() + size_t(sl) * row_bytes);
      ok_stage &= std::equal(gv.data() + size_t(p) * row_bytes, gv.data() + size_t(p + 1) * row_bytes,
                             v_ring.data() + size_t(sl) * row_bytes);
      if (fp8) {
        ok_stage &= std::equal(gks.data() + size_t(p) * nkv, gks.data() + size_t(p + 1) * nkv,
                               ks_ring.data() + size_t(sl) * nkv);
        ok_stage &= std::equal(gvs.data() + size_t(p) * nkv, gvs.data() + size_t(p + 1) * nkv,
                               vs_ring.data() + size_t(sl) * nkv);
      }
    }
    std::printf("  %-4s kv_stage_ring wrap-around copy %s\n", ok_stage ? "ok" : "FAIL", rc.name);
    g_fail += !ok_stage;

    // kv_drain_pageable: drain committed round rows (pos0 .. pos0+span-1) to mapped pinned drain ring slot.
    const int max_rows = 16;
    const unsigned long long seq_no = 11;
    const int rslot = int(seq_no % kRing);
    DevParams hp{};
    hp.position = pos0 + span;
    hp.seq_no = seq_no;
    CK(cuda_copy(P, &hp, sizeof(hp), cudaMemcpyHostToDevice));
    flyx_round_result hring[kRing]{};
    hring[rslot].position = pos0 + span;
    hring[rslot].n_tokens = span;
    hring[rslot].seq_no = seq_no;
    flyx_round_result* dring = dev<flyx_round_result>(kRing);
    CK(cuda_copy(dring, hring, sizeof(hring), cudaMemcpyHostToDevice));
    const size_t kv_sz = size_t(kRing) * max_rows * row_bytes;
    const size_t sc_sz = fp8 ? size_t(kRing) * max_rows * nkv * sizeof(float) : 0;
    void *dh = nullptr, *dd = nullptr;
    CK(cudaHostAlloc(&dh, 2 * kv_sz + 2 * sc_sz, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&dd, dh, 0));
    std::memset(dh, 0, 2 * kv_sz + 2 * sc_sz);
    auto *hb = static_cast<uint8_t*>(dh), *db = static_cast<uint8_t*>(dd);
    PageDrainLayer dl{};
    dl.k = dk;
    dl.v = dv;
    dl.ks = dks;
    dl.vs = dvs;
    dl.drain_k = db;
    dl.drain_v = db + kv_sz;
    dl.drain_ks = fp8 ? reinterpret_cast<float*>(db + 2 * kv_sz) : nullptr;
    dl.drain_vs = fp8 ? reinterpret_cast<float*>(db + 2 * kv_sz + sc_sz) : nullptr;
    dl.row_bytes = row_bytes;
    dl.device_positions = sink;
    dl.ring_base = ring_base;
    dl.ring = ring;
    dl.nkv = nkv;
    PageDrainLayer* ddl = dev<PageDrainLayer>(1);
    CK(cuda_copy(ddl, &dl, sizeof(dl), cudaMemcpyHostToDevice));
    kv_drain_pageable(ddl, 1, P, dring, max_rows, nullptr);
    CK(cudaDeviceSynchronize());
    bool ok_drain = true;
    const uint8_t* hk = hb;
    const uint8_t* hv = hb + kv_sz;
    const float* hks = fp8 ? reinterpret_cast<const float*>(hb + 2 * kv_sz) : nullptr;
    const float* hvs = fp8 ? reinterpret_cast<const float*>(hb + 2 * kv_sz + sc_sz) : nullptr;
    for (int r = 0; r < span; ++r) {
      const int p = pos0 + r;
      const int sl = ring_base + (p - sink) % tail;
      const size_t dst_row = size_t(rslot) * max_rows + size_t(r);
      ok_drain &= std::equal(hk + dst_row * row_bytes, hk + (dst_row + 1) * row_bytes,
                             k_ring.data() + size_t(sl) * row_bytes);
      ok_drain &= std::equal(hv + dst_row * row_bytes, hv + (dst_row + 1) * row_bytes,
                             v_ring.data() + size_t(sl) * row_bytes);
      if (fp8) {
        ok_drain &= std::equal(hks + dst_row * nkv, hks + (dst_row + 1) * nkv, ks_ring.data() + size_t(sl) * nkv);
        ok_drain &= std::equal(hvs + dst_row * nkv, hvs + (dst_row + 1) * nkv, vs_ring.data() + size_t(sl) * nkv);
      }
    }
    std::printf("  %-4s kv_drain_pageable round drain %s\n", ok_drain ? "ok" : "FAIL", rc.name);
    g_fail += !ok_drain;

    CK(cudaFreeHost(dh));
    for (void* p : std::initializer_list<void*>{dk, dv, dvk, dvv, dks, dvs, dvks, dvvs, P, dring, ddl})
      if (p) CK(cudaFree(p));
  }

  // Real VMM non-divisor regression (nkv=10, hd=128, binary16 -> row=2560, dev=4 MiB -> device_rows=1638,
  // 1638*2560 = 4,193,280 < 4,194,304): verify writing staged row `device_rows` into `vw` (which shares `hd` with
  // `va`) does NOT overwrite the wrapped ring token at slot `ring_base = 1639` in `va`.
  {
    auto get_fn = [](const char* name, auto* fn) {
      void* p = nullptr;
      cudaDriverEntryPointQueryResult q{};
      if (cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q) != cudaSuccess ||
          q != cudaDriverEntryPointSuccess || !p)
        return false;
      *fn = reinterpret_cast<std::remove_pointer_t<decltype(fn)>>(p);
      return true;
    };
    decltype(&cuMemGetAllocationGranularity) fn_gran = nullptr;
    decltype(&cuMemAddressReserve) fn_res = nullptr;
    decltype(&cuMemAddressFree) fn_free = nullptr;
    decltype(&cuMemCreate) fn_create = nullptr;
    decltype(&cuMemRelease) fn_rel = nullptr;
    decltype(&cuMemMap) fn_map = nullptr;
    decltype(&cuMemUnmap) fn_unmap = nullptr;
    decltype(&cuMemSetAccess) fn_acc = nullptr;
    if (get_fn("cuMemGetAllocationGranularity", &fn_gran) && get_fn("cuMemAddressReserve", &fn_res) &&
        get_fn("cuMemAddressFree", &fn_free) && get_fn("cuMemCreate", &fn_create) &&
        get_fn("cuMemRelease", &fn_rel) && get_fn("cuMemMap", &fn_map) && get_fn("cuMemUnmap", &fn_unmap) &&
        get_fn("cuMemSetAccess", &fn_acc)) {
      int dev_id = 0;
      CK(cudaGetDevice(&dev_id));
      CUmemAllocationProp dp{};
      dp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
      dp.location = {CU_MEM_LOCATION_TYPE_DEVICE, dev_id};
      size_t gran = 0;
      if (fn_gran(&gran, &dp, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS && gran > 0) {
        const size_t row = 10 * 128 * sizeof(kv16);  // 2560 bytes: does not divide 2 MiB
        size_t dev_b = 2 * gran;
        while (dev_b >= gran && ((dev_b / row) & 1)) dev_b -= gran;
        const int device_rows = int(dev_b / row);
        const int ring_pad = (dev_b > 0 && (dev_b % row) != 0) ? 1 : 0;
        const int ring_base = device_rows + ring_pad;
        const int tail = 64;
        const size_t ring_vmm = ((size_t(tail + ring_pad) * row + gran - 1) / gran) * gran;
        CUdeviceptr va = 0, vw = 0;
        CUmemGenericAllocationHandle hd = 0, hr = 0, hs = 0;
        CUmemAccessDesc acc{};
        acc.location = {CU_MEM_LOCATION_TYPE_DEVICE, dev_id};
        acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (fn_res(&va, dev_b + ring_vmm, gran, 0, 0) == CUDA_SUCCESS &&
            fn_res(&vw, dev_b + gran, gran, 0, 0) == CUDA_SUCCESS &&
            fn_create(&hd, dev_b, &dp, 0) == CUDA_SUCCESS && fn_create(&hr, ring_vmm, &dp, 0) == CUDA_SUCCESS &&
            fn_create(&hs, gran, &dp, 0) == CUDA_SUCCESS) {
          fn_map(va, dev_b, 0, hd, 0);
          fn_map(va + dev_b, ring_vmm, 0, hr, 0);
          fn_map(vw, dev_b, 0, hd, 0);
          fn_map(vw + dev_b, gran, 0, hs, 0);
          fn_acc(va, dev_b + ring_vmm, &acc, 1);
          fn_acc(vw, dev_b + gran, &acc, 1);
          std::vector<uint8_t> recent_tok(row, 0xa5u), old_tok(row, 0x3cu), got_recent(row, 0u);
          // Wrapped token at pos = device_rows + tail lands in slot `ring_base` of `va`.
          KvRef kr{};
          kr.ring = ring_base + tail;
          kr.sink = device_rows;
          kr.ring_pad = ring_pad;
          const int wrapped_slot = kr.slot_of(device_rows + tail);
          CK(cuda_copy(reinterpret_cast<uint8_t*>(va) + size_t(wrapped_slot) * row, recent_tok.data(), row,
                       cudaMemcpyHostToDevice));
          // Staging old token `device_rows` into `vw + device_rows * row` writes into shared `hd` tail bytes.
          CK(cuda_copy(reinterpret_cast<uint8_t*>(vw) + size_t(device_rows) * row, old_tok.data(), row,
                       cudaMemcpyHostToDevice));
          CK(cuda_copy(got_recent.data(), reinterpret_cast<uint8_t*>(va) + size_t(wrapped_slot) * row, row,
                       cudaMemcpyDeviceToHost));
          const bool ok_vmm = (ring_pad == 1) && (wrapped_slot == device_rows + 1) && (got_recent == recent_tok);
          std::printf("  %-4s VMM unaligned row=2560 view staging preserves wrapped tail ring\n",
                      ok_vmm ? "ok" : "FAIL");
          g_fail += !ok_vmm;
          fn_unmap(vw + dev_b, gran);
          fn_unmap(vw, dev_b);
          fn_unmap(va + dev_b, ring_vmm);
          fn_unmap(va, dev_b);
        }
        if (hs) fn_rel(hs);
        if (hr) fn_rel(hr);
        if (hd) fn_rel(hd);
        if (vw) fn_free(vw, dev_b + gran);
        if (va) fn_free(va, dev_b + ring_vmm);
      }
    }
  }

  // Windowed attention_split (SplitWindow): must reproduce single-pass attention_split bit-for-bit across
  // k_attention_gqa, k_attention_rows_mma (and mixed rows across rows_mma_from), and per-head k_attention.
  // A row's splits are 128 keys at ctx 400 (each window inside one split), 96 at 280 and 160 at 1100, where a split
  // ends inside a window: the split before it reads the state the launch before left while the one after it leaves
  // its own, two blocks of one launch; and windows of 384 keys at 1100, which hold a whole split between those two.
  struct WindowCase {
    int ctx, win_len;
  };
  for (const WindowCase wc : {WindowCase{400, 64}, WindowCase{280, 64}, WindowCase{1100, 64}, WindowCase{1100, 384}}) {
    const int hd = 128, nh = 8, nkv = 2, rows = 9, ctx = wc.ctx, cap = ctx + rows + 16, splits = 8;
    const int from = 64, win_len = wc.win_len, end = ctx + rows;
    const float scale = float(1.0 / std::sqrt(hd));
    const Vec q = randv(size_t(rows) * nh * hd), gate = randv(size_t(rows) * nh * hd);
    Vec Kc = randv(size_t(cap) * nkv * hd), Vc = randv(size_t(cap) * nkv * hd);
    round_f16(Kc);
    round_f16(Vc);
    float* dq = up(q);
    float* dgate = up(gate);
    float* part = dev<float>(attention_partial_floats(rows, nh, hd, splits));
    const size_t plane = size_t(rows) * nh * kSplitStateFloats(hd);  // read from one, written to the other
    float* split_st = dev<float>(2 * plane);
    float* dref = dev<float>(size_t(rows) * nh * hd);
    float* dgot = dev<float>(size_t(rows) * nh * hd);
    DevParams* P = params(ctx);
    for (bool fp8 : {false, true}) {
      const size_t elem = fp8 ? 1 : sizeof(kv16);
      const size_t row_bytes = size_t(nkv) * hd * elem;
      void *dK = nullptr, *dV = nullptr, *dKw = nullptr, *dVw = nullptr;
      float *dKs = nullptr, *dVs = nullptr, *dKsw = nullptr, *dVsw = nullptr;
      if (fp8) {
        std::vector<uint8_t> kq(size_t(cap) * nkv * hd), vq(size_t(cap) * nkv * hd);
        std::vector<float> ks(size_t(cap) * nkv), vs(size_t(cap) * nkv);
        for (int p = 0; p < cap; ++p)
          for (int h = 0; h < nkv; ++h) {
            const size_t base = (size_t(p) * nkv + h) * hd;
            double km = 0, vm = 0;
            for (int d = 0; d < hd; ++d) km = std::max(km, std::fabs(Kc[base + d])), vm = std::max(vm, std::fabs(Vc[base + d]));
            ks[size_t(p) * nkv + h] = float(km > 0 ? km / 448.0 : 1.0);
            vs[size_t(p) * nkv + h] = float(vm > 0 ? vm / 448.0 : 1.0);
            for (int d = 0; d < hd; ++d) {
              kq[base + d] = uint8_t(__nv_cvt_float_to_fp8(float(Kc[base + d] / ks[size_t(p) * nkv + h]),
                                                           __NV_SATFINITE, __NV_E4M3));
              vq[base + d] = uint8_t(__nv_cvt_float_to_fp8(float(Vc[base + d] / vs[size_t(p) * nkv + h]),
                                                           __NV_SATFINITE, __NV_E4M3));
            }
          }
        dK = dev<uint8_t>(kq.size());
        dV = dev<uint8_t>(vq.size());
        CK(cuda_copy(dK, kq.data(), kq.size(), cudaMemcpyHostToDevice));
        CK(cuda_copy(dV, vq.data(), vq.size(), cudaMemcpyHostToDevice));
        dKs = dev<float>(ks.size());
        dVs = dev<float>(vs.size());
        CK(cuda_copy(dKs, ks.data(), ks.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cuda_copy(dVs, vs.data(), vs.size() * sizeof(float), cudaMemcpyHostToDevice));
        dKw = dev<uint8_t>(size_t(win_len) * row_bytes);
        dVw = dev<uint8_t>(size_t(win_len) * row_bytes);
        dKsw = dev<float>(size_t(win_len) * nkv);
        dVsw = dev<float>(size_t(win_len) * nkv);
      } else {
        dK = up_f16(Kc);
        dV = up_f16(Vc);
        dKw = dev<kv16>(size_t(win_len) * nkv * hd);
        dVw = dev<kv16>(size_t(win_len) * nkv * hd);
      }
      struct Mode {
        const char* name;
        bool mma;
        int mma_from, attn;
      };
      std::vector<Mode> modes = {
          {"gqa fp32", false, 0, kAttnAuto},
          {"rows_mma all", true, 0, kAttnAuto},
          {"rows_mma+gqa mixed", true, ctx + 4, kAttnAuto},
      };
      if (!fp8) modes.push_back({"per-head", false, 0, kAttnPerHead});
      for (const Mode& md : modes) {
        KernelOptions o{};
        o.rows_mma = md.mma;
        o.rows_mma_from = md.mma_from;
        o.attention = md.attn;
        Launch L = TL;
        L.opt = &o;
        KvRef full{dK, dV, dKs, dVs};
        CK(cudaMemset(dref, 0, size_t(rows) * nh * hd * sizeof(float)));
        attention_split(dq, full, nh, nkv, hd, rows, true, 0, scale, P, dgate, nh * hd, dref, nh * hd, part, splits, L);
        std::vector<uint32_t> ref_bits(size_t(rows) * nh * hd), got_bits(size_t(rows) * nh * hd);
        CK(cuda_copy(ref_bits.data(), dref, ref_bits.size() * sizeof(float), cudaMemcpyDeviceToHost));

        CK(cudaMemset(part, 0xaa, attention_partial_floats(rows, nh, hd, splits) * sizeof(float)));
        CK(cudaMemset(split_st, 0x55, 2 * plane * sizeof(float)));
        CK(cudaMemset(dgot, 0, size_t(rows) * nh * hd * sizeof(float)));
        SplitWindow sw;
        int launches = 0;
        auto swap_state = [&] {  // as regions/layers.cpp attn_windows does before every launch
          sw.state = split_st + size_t(launches & 1) * plane;
          sw.carry = split_st + size_t((launches + 1) & 1) * plane;
          ++launches;
        };
        // First window: device prefix [0, from).
        sw.k_lo = 0;
        sw.k_hi = from;
        sw.first = true;
        sw.last = false;
        swap_state();
        attention_split(dq, full, nh, nkv, hd, rows, true, 0, scale, P, dgate, nh * hd, dgot, nh * hd, part, splits, L,
                        0, 0, nullptr, sw);
        sw.first = false;
        const int nwin = (end - from + win_len - 1) / win_len;
        for (int wi = 0; wi < nwin; ++wi) {
          const int w0 = from + wi * win_len, w1 = std::min(end, w0 + win_len), wn = w1 - w0;
          CK(cuda_copy(dKw, static_cast<const uint8_t*>(dK) + size_t(w0) * row_bytes, size_t(wn) * row_bytes,
                       cudaMemcpyDeviceToDevice));
          CK(cuda_copy(dVw, static_cast<const uint8_t*>(dV) + size_t(w0) * row_bytes, size_t(wn) * row_bytes,
                       cudaMemcpyDeviceToDevice));
          KvRef wkv{reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(dKw) - size_t(w0) * row_bytes),
                    reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(dVw) - size_t(w0) * row_bytes), dKs, dVs};
          if (fp8) {
            CK(cuda_copy(dKsw, dKs + size_t(w0) * nkv, size_t(wn) * nkv * sizeof(float), cudaMemcpyDeviceToDevice));
            CK(cuda_copy(dVsw, dVs + size_t(w0) * nkv, size_t(wn) * nkv * sizeof(float), cudaMemcpyDeviceToDevice));
            wkv.ks_far = reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(dKsw) - size_t(w0) * nkv * sizeof(float));
            wkv.vs_far = reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(dVsw) - size_t(w0) * nkv * sizeof(float));
            wkv.scale_split = from;
          }
          sw.k_lo = w0;
          sw.k_hi = w1;
          sw.last = (wi + 1 == nwin);
          swap_state();
          attention_split(dq, wkv, nh, nkv, hd, rows, true, 0, scale, P, dgate, nh * hd, dgot, nh * hd, part, splits, L,
                          0, 0, nullptr, sw);
        }
        CK(cuda_copy(got_bits.data(), dgot, got_bits.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const bool ok_sw = (got_bits == ref_bits);
        std::printf("  %-4s SplitWindow bit-identical (%s, %s, %d keys, windows of %d)\n", ok_sw ? "ok" : "FAIL",
                    md.name, fp8 ? "fp8" : "binary16", ctx, win_len);
        g_fail += !ok_sw;
      }
      for (void* p : std::initializer_list<void*>{dK, dV, dKw, dVw, dKs, dVs, dKsw, dVsw})
        if (p) CK(cudaFree(p));
    }
    for (void* p : std::initializer_list<void*>{dq, dgate, part, split_st, dref, dgot, P}) CK(cudaFree(p));
  }
}

// ring_publish: the pass's entry of the result ring (P->seq_no % kRing) reaches the mapped host mirror word for word,
// past the ring's end too, and every other entry of the mirror keeps what it held (the host may be reading it).
void test_ring_publish() {
  constexpr size_t kEntry = sizeof(flyx_round_result), kBytes = kEntry * kRing;
  std::vector<unsigned char> ring(kBytes);
  for (size_t i = 0; i < kBytes; ++i) ring[i] = static_cast<unsigned char>(i * 131 + 7);
  flyx_round_result* ring_dev = dev<flyx_round_result>(kRing);
  CK(cuda_copy(ring_dev, ring.data(), kBytes, cudaMemcpyHostToDevice));
  unsigned char* host = nullptr;
  CK(cudaHostAlloc(reinterpret_cast<void**>(&host), kBytes, cudaHostAllocMapped));
  flyx_round_result* host_dev = nullptr;
  CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&host_dev), host, 0));
  DevParams* P = params(0);
  bool ok = true;
  for (unsigned long long seq : {1ull, 2ull, static_cast<unsigned long long>(kRing), kRing + 5ull, 3ull * kRing - 1}) {
    std::memset(host, 0xA5, kBytes);
    CK(cuda_copy(&P->seq_no, &seq, sizeof(seq), cudaMemcpyHostToDevice));
    ring_publish(ring_dev, host_dev, P, 0);
    CK(cudaDeviceSynchronize());
    const size_t slot = size_t(seq % kRing);
    for (size_t i = 0; i < kBytes; ++i) {
      const bool own = i / kEntry == slot;
      ok = ok && host[i] == (own ? ring[i] : 0xA5);
    }
  }
  std::printf("  %-4s ring_publish: the pass's entry, word for word, and no other\n", ok ? "ok" : "FAIL");
  g_fail += !ok;
  CK(cudaFreeHost(host));
  for (void* p : std::initializer_list<void*>{ring_dev, P}) CK(cudaFree(p));
}

// A tree round of more than 16 rows (up to FLYX_MAX_WIDE_ROWS; docs/design/tree-verification.md): row r, its K/V in
// the round's slot base + r, attends to the keys before the round and to its ancestors' in depth order with the bits
// of decoding its path alone: one row at position base + depth[r] over a cache whose slots base .. base + depth[r]
// hold its path's K/V.  Through attention(), which takes the split kernels for a tree (never prefill's), with every
// kernel choice: by the row's own key count (a context about rows_attention_from: some rows on tensor cores, the
// others on the float32 kernels), the float32 kernels alone, the tensor cores for every row, per head.  Against
// float64 too (the keys a row reads).
void test_attention_tree(int hd, int nh, int nkv, int ctx) {
  std::printf("tree rows past 16 (hd %d, %d heads on %d, context %d)\n", hd, nh, nkv, ctx);
  seed("attention tree", hd, nh, nkv, ctx);
  const int most = FLYX_MAX_WIDE_ROWS, cap = ctx + most + 16, splits = 64, row = nh * hd;
  const float scale = float(1.0 / std::sqrt(hd));
  Vec Kc = randv(size_t(cap) * nkv * hd), Vc = randv(size_t(cap) * nkv * hd);
  round_f16(Kc);
  round_f16(Vc);
  kv16 *dK = up_f16(Kc), *dV = up_f16(Vc), *dKr = up_f16(Kc), *dVr = up_f16(Vc);
  const size_t slot_bytes = size_t(nkv) * hd * sizeof(kv16);
  DevParams* P = params(ctx);
  TreeRows* dtree = dev<TreeRows>(1);
  float* part = dev<float>(attention_partial_floats(most, nh, hd, splits));
  float* part1 = dev<float>(attention_partial_floats(1, nh, hd, splits));
  float *dout = dev<float>(size_t(most) * row), *d1 = dev<float>(row);
  // parent(r) of rows 1 ..: the chain (depth 31 at row 31), a random tree, a trunk of 40 rows and random branches
  struct Shape {
    const char* name;
    int rows, trunk;
  };
  for (const Shape sh : {Shape{"a chain", 32, 32}, Shape{"a random tree", 32, 1},
                         Shape{"a trunk, then branches", 64, 40}, Shape{"a random tree", 17, 1}}) {
    const int rows = sh.rows;
    TreeRows t{};
    t.n = rows;
    for (int r = 1; r < rows; ++r) {
      const int p = r < sh.trunk ? r - 1 : int(rng() % uint32_t(r));
      t.depth[r] = t.depth[p] + 1;
      for (int d = 0; d < t.depth[r]; ++d) t.path[r][d] = t.path[p][d];
      t.path[r][t.depth[r]] = static_cast<unsigned char>(r);
    }
    int deepest = 0;
    for (int r = 0; r < rows; ++r) deepest = std::max(deepest, t.depth[r]);
    CK(cuda_copy(dtree, &t, sizeof(t), cudaMemcpyHostToDevice));
    const Vec q = randv(size_t(rows) * row);
    float* dq = up(q);
    const std::string tag = std::string(sh.name) + " of " + std::to_string(rows) + " rows (depth " +
                            std::to_string(deepest) + ")";
    // float64: row r's keys, the context's then its path's
    {
      Vec want(size_t(rows) * row);
      for (int r = 0; r < rows; ++r) {
        const int n = ctx + t.depth[r] + 1;
        Vec Kr(size_t(n) * nkv * hd), Vr(Kr.size());
        for (int j = 0; j < n; ++j) {
          const int s = j < ctx ? j : ctx + t.path[r][j - ctx];
          std::copy_n(&Kc[size_t(s) * nkv * hd], size_t(nkv) * hd, &Kr[size_t(j) * nkv * hd]);
          std::copy_n(&Vc[size_t(s) * nkv * hd], size_t(nkv) * hd, &Vr[size_t(j) * nkv * hd]);
        }
        for (int h = 0; h < nh; ++h)
          ops::attend(&q[(size_t(r) * nh + h) * hd], Kr.data(), Vr.data(), n, nkv, hd, h / (nh / nkv), scale,
                      &want[(size_t(r) * nh + h) * hd]);
      }
      Launch LR = TL;
      LR.round_rows = true;  // a round's rows (a sequence's own buffers): never the prefill kernels
      attention(dq, KvRef{dK, dV, nullptr, nullptr}, nh, nkv, hd, rows, true, 0, scale, P, nullptr, 0, dout, row,
                part, splits, LR, 0, 0, dtree);
      const bool tc_rows = ctx + deepest + 1 >= attention_rows_mma_from(opts(LR), nh, nkv, hd);
      expect("attention, " + tag, down(dout, want.size()), want,
             rows_tolerance(tc_rows, opts(LR).rows_mma_parts, hd, ctx));
    }
    struct Choice {
      const char* name;
      bool mma;
      int from, attention;
    };
    const KernelOptions defaults{};
    for (const Choice c : {Choice{"by the row's keys", true, defaults.rows_mma_from, kAttnAuto},
                           Choice{"float32 kernels", false, 0, kAttnAuto}, Choice{"tensor cores", true, 0, kAttnAuto},
                           Choice{"per head", false, 0, kAttnPerHead}}) {
      KernelOptions o;
      o.rows_mma = c.mma;
      o.rows_mma_from = c.from;
      o.attention = c.attention;
      Launch L = TL;
      L.opt = &o;
      L.round_rows = true;  // a round's rows (a sequence's own buffers): never the prefill kernels
      attention(dq, KvRef{dK, dV, nullptr, nullptr}, nh, nkv, hd, rows, true, 0, scale, P, nullptr, 0, dout, row, part,
                splits, L, 0, 0, dtree);
      const Vec all = down(dout, size_t(rows) * row);
      bool same = true;
      for (int r = 0; r < rows; ++r) {
        for (int d = 0; d <= t.depth[r]; ++d) {  // the path's K/V where decoding it alone has them
          CK(cuda_copy(reinterpret_cast<char*>(dKr) + size_t(ctx + d) * slot_bytes,
                       reinterpret_cast<char*>(dK) + size_t(ctx + t.path[r][d]) * slot_bytes, slot_bytes,
                       cudaMemcpyDeviceToDevice));
          CK(cuda_copy(reinterpret_cast<char*>(dVr) + size_t(ctx + d) * slot_bytes,
                       reinterpret_cast<char*>(dV) + size_t(ctx + t.path[r][d]) * slot_bytes, slot_bytes,
                       cudaMemcpyDeviceToDevice));
        }
        attention(dq + size_t(r) * row, KvRef{dKr, dVr, nullptr, nullptr}, nh, nkv, hd, 1, true, 1, scale, P, nullptr,
                  0, d1, row, part1, splits, L, t.depth[r]);
        const Vec one = down(d1, row);
        same &= std::equal(one.begin(), one.end(), all.begin() + size_t(r) * row);
      }
      std::printf("  %-4s %s, %s: every row the bits of decoding its path alone\n", same ? "ok" : "FAIL", tag.c_str(),
                  c.name);
      g_fail += !same;
    }
    CK(cudaFree(dq));
  }
  for (void* p : std::initializer_list<void*>{dK, dV, dKr, dVr, P, dtree, part, part1, dout, d1}) CK(cudaFree(p));
}

namespace {

// Sliding-window attention (k_attention_rows_mma for rounds R <= 16, k_flash_gqa EXT / k_flash_prefill_pipe /
// k_flash_prefill512 for prefill R = 100): verifies Gate 1 (vs float64 ops::attend_range / ops::attend_range_sink),
// ring-buffer wrap-around bit-exactness (ring == window + 128 vs flat ring == 0), Gate 4 row-count independence (R = 1
// vs R = 4, 8, 16), per-head fallback (rows_mma = false), and prefill chunk invariance (splitting R = 100 across tile
// boundaries).
void swa_case(int nh, int nkv, int hd, int window, int pos, bool sinks) {
  constexpr int R_max = 100, R_round = 16;
  const int ring = window + 128;
  const int T = pos + R_max;
  const int G = nh / nkv;
  const int qw = nh * hd;
  const double scale = 1.0 / std::sqrt(double(hd));
  seed("attention_swa", nh, nkv, hd, window, pos, int(sinks));

  Vec q = randv(size_t(R_max) * qw, 1.0);
  Vec K = randv(size_t(T) * nkv * hd, 1.0), V = randv(size_t(T) * nkv * hd, 1.0);
  for (double& x : q) x = double(float(x));
  round_f16(K);
  round_f16(V);
  Vec sink = randv(size_t(nh), 2.0);
  for (double& x : sink) x = double(float(x));

  // Build ring cache [ring, nkv, hd] holding the last `ring` logical positions of [0, T).
  // Since ring = window + 128 > window + R_max - 1, every row r in [0, R_max) sees its exact unoverwritten window.
  const size_t kv_row = size_t(nkv) * hd;
  Vec Kring(size_t(ring) * kv_row, 0.0), Vring(size_t(ring) * kv_row, 0.0);
  for (int p = std::max(0, T - ring); p < T; ++p) {
    const int cell = p % ring;
    std::copy_n(&K[size_t(p) * kv_row], kv_row, &Kring[size_t(cell) * kv_row]);
    std::copy_n(&V[size_t(p) * kv_row], kv_row, &Vring[size_t(cell) * kv_row]);
  }

  // Float64 reference for rows 0..15 (full round coverage) plus sampled rows across all tiles of R_max = 100
  // (all 100 rows when work <= 2e8; rows 0..16, every 7th row, and 99 for window == 2048).
  std::vector<int> ref_rows;
  if (size_t(R_max) * size_t(nh) * size_t(window) * size_t(hd) <= 200000000ull) {
    ref_rows.resize(R_max);
    for (int r = 0; r < R_max; ++r) ref_rows[size_t(r)] = r;
  } else {
    for (int r = 0; r <= R_round; ++r) ref_rows.push_back(r);
    for (int r = R_round + 7; r < R_max - 1; r += 7) ref_rows.push_back(r);
    ref_rows.push_back(R_max - 1);
  }
  Vec want_ref(ref_rows.size() * qw);
  for (size_t ri = 0; ri < ref_rows.size(); ++ri) {
    const int r = ref_rows[ri], qpos = pos + r;
    const int from = std::max(0, qpos + 1 - window);
    for (int h = 0; h < nh; ++h) {
      double* o = &want_ref[(ri * nh + h) * hd];
      if (sinks)
        ops::attend_range_sink(&q[(size_t(r) * nh + h) * hd], K.data(), V.data(), from, qpos + 1, nkv, hd, h / G,
                               scale, sink[size_t(h)], o);
      else
        ops::attend_range(&q[(size_t(r) * nh + h) * hd], K.data(), V.data(), from, qpos + 1, nkv, hd, h / G, scale, o);
    }
  }
  const Vec want16(want_ref.begin(), want_ref.begin() + ptrdiff_t(size_t(R_round) * qw));

  kv16 *dK_flat = up_f16(K), *dV_flat = up_f16(V);
  kv16 *dK_ring = up_f16(Kring), *dV_ring = up_f16(Vring);
  float *dq = up(q), *ds = sinks ? up(sink) : nullptr;
  float *dout_flat = dev<float>(size_t(R_max) * qw), *dout_ring = dev<float>(size_t(R_max) * qw);
  float *dout_r1 = dev<float>(size_t(R_round) * qw);
  float *dpart = dev<float>(attention_partial_floats(R_round, nh, hd, kRoundSplits));
  DevParams* P = params(pos);
  const KvRef kv_flat{dK_flat, dV_flat, nullptr, nullptr};
  KvRef kv_ring{dK_ring, dV_ring, nullptr, nullptr};
  kv_ring.ring = ring;

  const std::string tag = "hd=" + std::to_string(hd) + " G=" + std::to_string(G) + " win=" + std::to_string(window) +
                          " pos=" + std::to_string(pos) + (sinks ? " sinks" : "");
  const int max_active = std::min(pos + R_round, window);
  // attention_split's switch to the tensor-core rows kernel: a window's at head dim 256 or less, else (head dim 512)
  // attention_rows_mma_from's
  const int mma_from =
      hd <= 256 ? std::min(opts(TL).rows_mma_from, 512) : attention_rows_mma_from(opts(TL), nh, nkv, hd);
  const bool any_mma = max_active >= mma_from;
  const double round_tol = rows_tolerance(any_mma, 0, hd, max_active);

  // 1) Decode R = 1 row by row (rows 0..15) on both flat and ring caches (default crossover: k_attention below
  //    512 active keys, k_attention_rows_mma at >= 512 active keys).
  for (int r = 0; r < R_round; ++r) {
    attention_split(dq + size_t(r) * qw, kv_flat, nh, nkv, hd, 1, true, 0, float(scale), P, nullptr, 0,
                    dout_r1 + size_t(r) * qw, qw, dpart, kRoundSplits, TL, r, window, nullptr, SplitWindow{}, ds);
  }
  const Vec r1_flat = down(dout_r1, size_t(R_round) * qw);
  for (int r = 0; r < R_round; ++r) {
    attention_split(dq + size_t(r) * qw, kv_ring, nh, nkv, hd, 1, true, 0, float(scale), P, nullptr, 0,
                    dout_r1 + size_t(r) * qw, qw, dpart, kRoundSplits, TL, r, window, nullptr, SplitWindow{}, ds);
  }
  const Vec r1_ring = down(dout_r1, size_t(R_round) * qw);
  expect("swa R=1 flat vs f64 " + tag, r1_flat, want16, round_tol);
  expect("swa R=1 ring == flat " + tag, r1_ring, r1_flat, 0.0);

  // 2) Speculative round widths R in {4, 8, 16}: Gate 4 bit-identical to R = 1 on both flat and ring
  //    (including rounds straddling the 512-key crossover within the same block).
  for (int R : {4, 8, 16}) {
    const size_t n = size_t(R) * qw;
    const Vec r1_slice(r1_flat.begin(), r1_flat.begin() + ptrdiff_t(n));
    attention_split(dq, kv_flat, nh, nkv, hd, R, true, 0, float(scale), P, nullptr, 0, dout_flat, qw, dpart,
                    kRoundSplits, TL, 0, window, nullptr, SplitWindow{}, ds);
    attention_split(dq, kv_ring, nh, nkv, hd, R, true, 0, float(scale), P, nullptr, 0, dout_ring, qw, dpart,
                    kRoundSplits, TL, 0, window, nullptr, SplitWindow{}, ds);
    expect("swa R=" + std::to_string(R) + " flat == R=1 " + tag, down(dout_flat, n), r1_slice, 0.0);
    expect("swa R=" + std::to_string(R) + " ring == R=1 " + tag, down(dout_ring, n), r1_slice, 0.0);
  }

  // 2b) For narrow windows / short contexts below the 512 crossover, also explicitly exercise k_attention_rows_mma
  //     via rows_mma_from = 0 (Gate 1 vs f64, ring == flat, and R=16 == R=1 bit-identical).
  if (!any_mma && hd <= 256) {
    KernelOptions o = opts(TL);
    o.rows_mma_from = 0;
    Launch Lm = TL;
    Lm.opt = &o;
    const double mma_tol = rows_tolerance(true, 0, hd, max_active);
    for (int r = 0; r < R_round; ++r) {
      attention_split(dq + size_t(r) * qw, kv_flat, nh, nkv, hd, 1, true, 0, float(scale), P, nullptr, 0,
                      dout_r1 + size_t(r) * qw, qw, dpart, kRoundSplits, Lm, r, window, nullptr, SplitWindow{}, ds);
    }
    const Vec mma_r1_flat = down(dout_r1, size_t(R_round) * qw);
    attention_split(dq, kv_flat, nh, nkv, hd, R_round, true, 0, float(scale), P, nullptr, 0, dout_flat, qw, dpart,
                    kRoundSplits, Lm, 0, window, nullptr, SplitWindow{}, ds);
    attention_split(dq, kv_ring, nh, nkv, hd, R_round, true, 0, float(scale), P, nullptr, 0, dout_ring, qw, dpart,
                    kRoundSplits, Lm, 0, window, nullptr, SplitWindow{}, ds);
    expect("swa mma R=1 flat vs f64 " + tag, mma_r1_flat, want16, mma_tol);
    expect("swa mma R=16 flat == R=1 " + tag, down(dout_flat, size_t(R_round) * qw), mma_r1_flat, 0.0);
    expect("swa mma R=16 ring == R=1 " + tag, down(dout_ring, size_t(R_round) * qw), mma_r1_flat, 0.0);
  }

  // 3) Per-head float32 fallback (rows_mma = false) at R = 16 vs float64 and ring == flat.
  {
    KernelOptions o = opts(TL);
    o.rows_mma = false;
    Launch Lf = TL;
    Lf.opt = &o;
    attention_split(dq, kv_flat, nh, nkv, hd, R_round, true, 0, float(scale), P, nullptr, 0, dout_flat, qw, dpart,
                    kRoundSplits, Lf, 0, window, nullptr, SplitWindow{}, ds);
    attention_split(dq, kv_ring, nh, nkv, hd, R_round, true, 0, float(scale), P, nullptr, 0, dout_ring, qw, dpart,
                    kRoundSplits, Lf, 0, window, nullptr, SplitWindow{}, ds);
    const Vec got_f32 = down(dout_flat, size_t(R_round) * qw);
    expect("swa R=16 per-head f32 vs f64 " + tag, got_f32, want16,
           rows_tolerance(false, 0, hd, std::min(pos + R_round, window)));
    expect("swa R=16 per-head ring == flat " + tag, down(dout_ring, size_t(R_round) * qw), got_f32, 0.0);
  }

  // 4) Prefill R = 100 (k_flash_gqa EXT for hd=128/256 !sinks; k_flash_prefill_pipe for hd=64; k_flash_prefill512
  //    for hd=512): Gate 1 vs float64, ring == flat bit-identical, and chunk invariance across split boundaries.
  {
    const bool takes_flash = attention_flash_takes(kv_flat, hd, R_max, window, TL);
    std::printf("  %-4s swa R=100 attention_flash_takes %s\n", takes_flash ? "ok" : "FAIL", tag.c_str());
    g_fail += !takes_flash;
    attention(dq, kv_flat, nh, nkv, hd, R_max, true, 0, float(scale), P, nullptr, 0, dout_flat, qw, nullptr, 0, TL, 0,
              window, nullptr, ds);
    attention(dq, kv_ring, nh, nkv, hd, R_max, true, 0, float(scale), P, nullptr, 0, dout_ring, qw, nullptr, 0, TL, 0,
              window, nullptr, ds);
    const Vec prefill_flat = down(dout_flat, size_t(R_max) * qw);
    const Vec prefill_ring = down(dout_ring, size_t(R_max) * qw);
    Vec got_sampled(ref_rows.size() * qw);
    for (size_t ri = 0; ri < ref_rows.size(); ++ri) {
      std::copy_n(prefill_flat.begin() + ptrdiff_t(size_t(ref_rows[ri]) * qw), qw,
                  got_sampled.begin() + ptrdiff_t(ri * qw));
    }
    expect("swa R=100 prefill flat vs f64 " + tag, got_sampled, want_ref, 3e-3);
    expect("swa R=100 prefill ring == flat " + tag, prefill_ring, prefill_flat, 0.0);

    // Chunk invariance (numerics.md K): two passes via attention_flash with pos_add at warp/tile offsets,
    // on both flat and ring caches, must match the single 100-row pass bit-for-bit.
    float* dsplit = dev<float>(size_t(R_max) * qw);
    for (bool use_ring : {false, true}) {
      FlashWindow fw;
      fw.sinks = ds;
      fw.sliding = window;
      fw.ring = use_ring ? ring : 0;
      const KvRef& kv_use = use_ring ? kv_ring : kv_flat;
      double worst = 0.0;
      int worst_s = 0;
      for (int s : {1, 7, 15, 16, 17, 37}) {
        attention_flash(dq, kv_use, nh, nkv, hd, s, float(scale), P, nullptr, 0, dsplit, qw, TL, 0, fw);
        attention_flash(dq + size_t(s) * qw, kv_use, nh, nkv, hd, R_max - s, float(scale), P, nullptr, 0,
                        dsplit + size_t(s) * qw, qw, TL, s, fw);
        const double err = relative_error(down(dsplit, size_t(R_max) * qw), prefill_flat);
        if (err > worst) worst = err, worst_s = s;
      }
      const std::string what =
          "swa R=100 prefill splits (" + std::string(use_ring ? "ring" : "flat") + "): same bits " + tag;
      std::printf("  %-4s %-48s rel err %.2e (tol 0e+00)", worst == 0.0 ? "ok" : "FAIL", what.c_str(), worst);
      if (worst != 0.0) std::printf(" (worst s=%d)", worst_s);
      std::printf("\n");
      if (worst != 0.0) ++g_fail;
    }
    CK(cudaFree(dsplit));
  }

  for (void* p : std::initializer_list<void*>{dK_flat, dV_flat, dK_ring, dV_ring, dq, ds, dout_flat, dout_ring, dout_r1,
                                              dpart, P})
    if (p) CK(cudaFree(p));
}

// Tree verification (TreeRows, 32 rows) with sliding window + ring wrap-around + optional sinks:
// verifies Gate 1 vs float64 and Gate 4 (every tree row bit-identical to decoding its own path alone at R = 1).
void swa_tree_case(int nh, int nkv, int hd, int window, int pos, bool sinks, bool force_mma = false) {
  constexpr int rows = 32;
  const int ring = window + 128;
  const int T = pos + rows;
  const int G = nh / nkv;
  const int qw = nh * hd;
  const double scale = 1.0 / std::sqrt(double(hd));
  seed("attention_swa_tree", nh, nkv, hd, window, pos, int(sinks));

  TreeRows t{};
  t.n = rows;
  int max_depth = 0;
  for (int r = 1; r < rows; ++r) {
    const int p = int(rng() % uint32_t(r));
    t.depth[r] = t.depth[p] + 1;
    max_depth = std::max(max_depth, int(t.depth[r]));
    for (int d = 0; d < t.depth[r]; ++d) t.path[r][d] = t.path[p][d];
    t.path[r][t.depth[r]] = static_cast<unsigned char>(r);
  }

  Vec q = randv(size_t(rows) * qw, 1.0);
  Vec K = randv(size_t(T) * nkv * hd, 1.0), V = randv(size_t(T) * nkv * hd, 1.0);
  for (double& x : q) x = double(float(x));
  round_f16(K);
  round_f16(V);
  Vec sink = randv(size_t(nh), 2.0);
  for (double& x : sink) x = double(float(x));

  const size_t kv_row = size_t(nkv) * hd;
  const size_t slot_bytes = kv_row * sizeof(kv16);
  Vec Kring(size_t(ring) * kv_row, 0.0), Vring(size_t(ring) * kv_row, 0.0);
  for (int p = std::max(0, T - ring); p < T; ++p) {
    const int cell = p % ring;
    std::copy_n(&K[size_t(p) * kv_row], kv_row, &Kring[size_t(cell) * kv_row]);
    std::copy_n(&V[size_t(p) * kv_row], kv_row, &Vring[size_t(cell) * kv_row]);
  }

  // Float64 reference over each row's path keys within its sliding window.
  Vec want(size_t(rows) * qw);
  for (int r = 0; r < rows; ++r) {
    const int qpos = pos + t.depth[r];
    const int from = std::max(0, qpos + 1 - window);
    const int len = qpos + 1 - from;
    Vec Kr(size_t(len) * kv_row), Vr(size_t(len) * kv_row);
    for (int j = 0; j < len; ++j) {
      const int kpos = from + j;
      const int src = kpos < pos ? kpos : pos + int(t.path[r][kpos - pos]);
      std::copy_n(&K[size_t(src) * kv_row], kv_row, &Kr[size_t(j) * kv_row]);
      std::copy_n(&V[size_t(src) * kv_row], kv_row, &Vr[size_t(j) * kv_row]);
    }
    for (int h = 0; h < nh; ++h) {
      double* o = &want[(size_t(r) * nh + h) * hd];
      if (sinks)
        ops::attend_range_sink(&q[(size_t(r) * nh + h) * hd], Kr.data(), Vr.data(), 0, len, nkv, hd, h / G, scale,
                               sink[size_t(h)], o);
      else
        ops::attend_range(&q[(size_t(r) * nh + h) * hd], Kr.data(), Vr.data(), 0, len, nkv, hd, h / G, scale, o);
    }
  }

  kv16 *dK = up_f16(Kring), *dV = up_f16(Vring), *dKr = up_f16(Kring), *dVr = up_f16(Vring);
  float *dq = up(q), *ds = sinks ? up(sink) : nullptr;
  float *dout = dev<float>(size_t(rows) * qw), *d1 = dev<float>(qw);
  float *part = dev<float>(attention_partial_floats(rows, nh, hd, kRoundSplits));
  float *part1 = dev<float>(attention_partial_floats(1, nh, hd, kRoundSplits));
  DevParams* P = params(pos);
  TreeRows* dtree = dev<TreeRows>(1);
  CK(cuda_copy(dtree, &t, sizeof(t), cudaMemcpyHostToDevice));
  KvRef kv{dK, dV, nullptr, nullptr};
  kv.ring = ring;
  KvRef kvr{dKr, dVr, nullptr, nullptr};
  kvr.ring = ring;

  KernelOptions o = opts(TL);
  if (force_mma) o.rows_mma_from = 0;
  Launch LR = TL;
  LR.opt = &o;
  LR.round_rows = true;
  attention(dq, kv, nh, nkv, hd, rows, true, 0, float(scale), P, nullptr, 0, dout, qw, part, kRoundSplits, LR, 0,
            window, dtree, ds);
  const Vec all = down(dout, size_t(rows) * qw);
  const std::string tag = "hd=" + std::to_string(hd) + " G=" + std::to_string(G) + " win=" + std::to_string(window) +
                          " pos=" + std::to_string(pos) + (sinks ? " sinks" : "") + (force_mma ? " mma" : "");
  const int max_active = std::min(pos + max_depth + 1, window);
  const bool any_mma = hd <= 256 && max_active >= std::min(o.rows_mma_from, 512);
  expect("swa tree 32 rows vs f64 " + tag, all, want, rows_tolerance(any_mma, 0, hd, max_active));

  bool same = true;
  for (int r = 0; r < rows; ++r) {
    CK(cuda_copy(dKr, dK, size_t(ring) * slot_bytes, cudaMemcpyDeviceToDevice));
    CK(cuda_copy(dVr, dV, size_t(ring) * slot_bytes, cudaMemcpyDeviceToDevice));
    for (int d = 0; d <= t.depth[r]; ++d) {
      const int dst_slot = (pos + d) % ring;
      const int src_slot = (pos + int(t.path[r][d])) % ring;
      CK(cuda_copy(reinterpret_cast<char*>(dKr) + size_t(dst_slot) * slot_bytes,
                   reinterpret_cast<char*>(dK) + size_t(src_slot) * slot_bytes, slot_bytes, cudaMemcpyDeviceToDevice));
      CK(cuda_copy(reinterpret_cast<char*>(dVr) + size_t(dst_slot) * slot_bytes,
                   reinterpret_cast<char*>(dV) + size_t(src_slot) * slot_bytes, slot_bytes, cudaMemcpyDeviceToDevice));
    }
    attention(dq + size_t(r) * qw, kvr, nh, nkv, hd, 1, true, 0, float(scale), P, nullptr, 0, d1, qw, part1,
              kRoundSplits, LR, t.depth[r], window, nullptr, ds);
    const Vec one = down(d1, qw);
    same &= std::equal(one.begin(), one.end(), all.begin() + ptrdiff_t(size_t(r) * qw));
  }
  std::printf("  %-4s swa tree 32 rows == path alone R=1 %s\n", same ? "ok" : "FAIL", tag.c_str());
  g_fail += !same;

  for (void* p : std::initializer_list<void*>{dK, dV, dKr, dVr, dq, ds, dout, d1, part, part1, P, dtree})
    if (p) CK(cudaFree(p));
}

}  // namespace

void test_attention_swa() {
  std::printf("sliding-window attention (grouped MMA + flash GQA EXT + flash 512)\n");
  // Muse Glimmer 1.5 SWA: hd=128, G=16 (32/2), window=128 and window=2048 across pos=0, window-10, ring+77,
  // plus pos=504 (len=505..520 for R=16) straddling the 512-key k_attention / k_attention_rows_mma crossover.
  for (int window : {128, 2048}) {
    const int ring = window + 128;
    for (int pos : {0, window - 10, ring + 77}) swa_case(32, 2, 128, window, pos, false);
  }
  swa_case(32, 2, 128, 2048, 504, false);
  // Gemma 4 SWA: hd=256, G=4 (16/4) and G=8 (16/2), window=128 and window=2048 (including pos=504 crossover).
  for (int nkv : {4, 2}) {
    for (int pos : {0, 128 - 10, 128 + 128 + 77}) swa_case(16, nkv, 256, 128, pos, false);
    for (int pos : {504, 2048 - 10, 2048 + 128 + 77}) swa_case(16, nkv, 256, 2048, pos, false);
  }
  // gpt-oss SWA: hd=64, G=8 (64/8), window=128, sinks=false and sinks=true.
  for (bool sinks : {false, true}) {
    for (int pos : {0, 128 - 10, 128 + 128 + 77}) swa_case(64, 8, 64, 128, pos, sinks);
  }
  // Minimum sliding window edge case (window = 1) with ring wrap-around.
  swa_case(32, 2, 128, 1, 129 + 77, false);
  // Head dim 512 (no model's sliding layers have it yet): k_flash_prefill512's window and ring over 16-key tiles, 16
  // heads over 2 (G = 8) at window 128 and at 1024, where a round's rows reach the rows kernel's 16384 / nh keys;
  // 4 over 2 with sinks; window 1.
  for (int pos : {0, 128 - 10, 128 + 128 + 77}) swa_case(16, 2, 512, 128, pos, false);
  for (int pos : {1024 - 10, 1024 + 128 + 77}) swa_case(16, 2, 512, 1024, pos, false);
  swa_case(4, 2, 512, 128, 128 + 128 + 77, true);
  swa_case(4, 2, 512, 1, 129 + 77, false);
  // Tree verification (32 rows) with sliding window + ring wrap-around:
  // window=2048 straddling the 512-key crossover at pos=509, plus window=128 on both default k_attention and
  // forced rows_mma_from=0 (Muse Glimmer 1.5 G=16 and gpt-oss G=8+sinks).
  swa_tree_case(32, 2, 128, 2048, 509, false, false);
  swa_tree_case(32, 2, 128, 128, 256 + 77, false, false);
  swa_tree_case(32, 2, 128, 128, 256 + 77, false, true);
  swa_tree_case(64, 8, 64, 128, 256 + 77, true, false);
  swa_tree_case(64, 8, 64, 128, 256 + 77, true, true);
}

namespace {
// Whether two outputs hold the same bits (negative zeros apart from positive ones).
bool same_bits(const Vec& a, const Vec& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}
void expect_same_bits(const std::string& what, const Vec& got, const Vec& want) {
  const bool same = same_bits(got, want);
  std::printf("  %-4s %s: same bits\n", same ? "ok" : "FAIL", what.c_str());
  if (!same) ++g_fail;
}

// A cache for the packed prefill's tests: positions [0, total) of nkv heads, random; FP8 (e4m3 codes, a scale a
// position and head, as attn_prep writes them) or binary16, the latter flat or as a ring of `slots` slots (position p
// at p % slots, its last `slots` positions); K and V the values the kernel reads (an FP8 code times its scale).
struct PackedCache {
  Vec K, V;
  KvRef kv;
  std::vector<void*> bufs;
  PackedCache(int total, int nkv, int hd, bool fp8, int slots) {
    const size_t kv_row = size_t(nkv) * hd;
    K.resize(size_t(total) * kv_row);
    V.resize(K.size());
    if (fp8) {
      std::vector<uint8_t> K8(K.size()), V8(K.size());
      std::vector<float> Ks(size_t(total) * nkv), Vs(Ks.size());
      for (int pos = 0; pos < total; ++pos)
        for (int j = 0; j < nkv; ++j)
          for (int v = 0; v < 2; ++v) {
            const Vec x = randv(hd);
            double amax = 1e-30;
            for (double y : x) amax = std::max(amax, std::fabs(y));
            const float sc = float(amax) / 448.f;
            (v ? Vs : Ks)[size_t(pos) * nkv + j] = sc;
            for (int d = 0; d < hd; ++d) {
              const size_t at = (size_t(pos) * nkv + j) * hd + d;
              const uint8_t b = __nv_cvt_float_to_fp8(float(x[d]) / sc, __NV_SATFINITE, __NV_E4M3);
              (v ? V8 : K8)[at] = b;
              (v ? V : K)[at] = e4m3_value(b) * sc;
            }
          }
      kv = KvRef{up_plane(K8), up_plane(V8), up_plane(Ks), up_plane(Vs)};
      bufs = {kv.k, kv.v, kv.ks, kv.vs};
      return;
    }
    K = randv(K.size());
    V = randv(V.size());
    round_f16(K);
    round_f16(V);
    Vec Kc(size_t(slots) * kv_row, 0.0), Vc(Kc.size(), 0.0);
    for (int p = std::max(0, total - slots); p < total; ++p) {
      std::copy_n(&K[size_t(p) * kv_row], kv_row, &Kc[size_t(p % slots) * kv_row]);
      std::copy_n(&V[size_t(p) * kv_row], kv_row, &Vc[size_t(p % slots) * kv_row]);
    }
    kv = KvRef{up_f16(Kc), up_f16(Vc), nullptr, nullptr};
    if (slots < total) kv.ring = slots;
    bufs = {kv.k, kv.v};
  }
  PackedCache(const PackedCache&) = delete;
  PackedCache& operator=(const PackedCache&) = delete;
  ~PackedCache() {
    for (void* p : bufs) CK(cudaFree(p));
  }
};

// GQA packing of the per-head prefill kernel (k_flash_prefill, attention_flash_prefill_cfg): two query heads of a KV
// head a block (each key and value tile read, and an FP8 one converted, once for both) against a head a block, on
// `rows` causal rows after `ctx` keys; window > 0: a sliding window (binary16 caches), over a ring of window + 128
// slots where `ring`; sinks: a sink a head.  Two heads a block: within 3e-3 of float64 attention on the q and caches
// the kernel reads, and every row the bits a head a block gives it (the same code a warp on the same tiles); passes
// split at rows off a warp's 16 and off the 64-row blocks, each part packed or not, and windows of 64 keys with the
// softmax state carried, give one pass's bits (numerics.md K).
void flash_packed_case(int hd, int nh, int nkv, int rows, int ctx, bool fp8, int window, bool ring, bool sinks) {
  seed("flash packed", hd, nh, nkv, rows, ctx, fp8 ? 1 : 0, window, ring ? 1 : 0, sinks ? 1 : 0);
  const int G = nh / nkv, qw = nh * hd, total = ctx + rows;
  const double scale = 1.0 / std::sqrt(double(hd));
  const std::string tag = "hd " + std::to_string(hd) + " G " + std::to_string(G) + " (" + std::to_string(nh) +
                          " over " + std::to_string(nkv) + ") rows " + std::to_string(rows) + " ctx " +
                          std::to_string(ctx) + (fp8 ? " fp8" : "") +
                          (window > 0 ? " window " + std::to_string(window) : "") + (ring ? " ring" : "") +
                          (sinks ? " sinks" : "");
  Vec q = randv(size_t(rows) * qw), gate = randv(size_t(rows) * qw), sink = randv(size_t(nh), 2.0);
  for (Vec* v : {&q, &gate, &sink})
    for (double& x : *v) x = double(float(x));
  const PackedCache cache(total, nkv, hd, fp8, ring ? window + 128 : total);  // a ring: rows <= 128 see all their keys
  Vec want(size_t(rows) * qw);
  for (int r = 0; r < rows; ++r)
    for (int h = 0; h < nh; ++h) {
      const int qpos = ctx + r, from = window > 0 ? std::max(0, qpos + 1 - window) : 0;
      const double* qr = &q[(size_t(r) * nh + h) * hd];
      double* o = &want[(size_t(r) * nh + h) * hd];
      if (sinks)
        ops::attend_range_sink(qr, cache.K.data(), cache.V.data(), from, qpos + 1, nkv, hd, h / G, scale,
                               sink[size_t(h)], o);
      else
        ops::attend_range(qr, cache.K.data(), cache.V.data(), from, qpos + 1, nkv, hd, h / G, scale, o);
      for (int d = 0; d < hd; ++d) o[d] *= ops::sigmoid(gate[(size_t(r) * nh + h) * hd + d]);
    }
  float *dq = up(q), *dgate = up(gate), *dsink = sinks ? up(sink) : nullptr;
  float *d1 = dev<float>(want.size()), *d2 = dev<float>(want.size()), *dx = dev<float>(want.size());
  float* state = dev<float>(size_t(rows) * nh * kFlashStateFloats(hd));
  DevParams* P = params(ctx);
  FlashWindow fw;
  fw.sinks = dsink;
  fw.sliding = window;
  fw.ring = cache.kv.ring;
  // rows [first, first + count) of the pass with `heads` query heads a block, into out's rows
  auto run = [&](int heads, float* out, int first, int count, const FlashWindow& w) {
    return attention_flash_prefill_cfg(heads, dq + size_t(first) * qw, cache.kv, nh, nkv, hd, count, float(scale), P,
                                       dgate + size_t(first) * qw, qw, out + size_t(first) * qw, qw, TL, first, w);
  };
  if (!run(1, d1, 0, rows, fw) || !run(2, d2, 0, rows, fw)) {
    std::printf("  FAIL flash, two heads a block %s: refused\n", tag.c_str());
    ++g_fail;
  } else {
    const Vec one = down(d1, want.size()), packed = down(d2, want.size());
    expect("flash, two heads a block, vs float64 " + tag, packed, want, 3e-3);
    expect_same_bits("flash, two heads a block = a head a block " + tag, packed, one);
    // passes split at rows: both packed, the wide one packed and the narrow one not, and the other way round
    const int layouts[3][2] = {{2, 2}, {2, 1}, {1, 2}};  // heads a block of the rows before the split, after it
    int split_fail = 0;
    for (const int s : {1, 7, 16, 17, 63, 64, 65})
      for (const auto& hl : layouts) {
        if (s >= rows) continue;
        CK(cudaMemset(dx, 0, want.size() * sizeof(float)));
        run(hl[0], dx, 0, s, fw);
        run(hl[1], dx, s, rows - s, fw);
        if (!same_bits(down(dx, want.size()), packed) && !split_fail++)
          std::printf("  (first differing split: at row %d, %d then %d heads a block)\n", s, hl[0], hl[1]);
      }
    std::printf("  %-4s flash, two heads a block, passes split at rows 1..65 %s: same bits\n",
                split_fail ? "FAIL" : "ok", tag.c_str());
    g_fail += split_fail != 0;
    // windows of keys, the softmax state carried from one to the next
    int windows = 0;
    for (int w0 = 0; w0 < total; w0 += kFlashWindowAlign, ++windows) {
      FlashWindow ww = fw;
      ww.k_lo = w0;
      ww.k_hi = std::min(total, w0 + kFlashWindowAlign);
      ww.state = state;
      ww.first = w0 == 0;
      ww.last = ww.k_hi == total;
      run(2, dx, 0, rows, ww);
    }
    expect_same_bits("flash, two heads a block, in " + std::to_string(windows) + " windows of keys " + tag,
                     down(dx, want.size()), packed);
  }
  for (void* p : std::initializer_list<void*>{dq, dgate, dsink, d1, d2, dx, state, P})
    if (p) CK(cudaFree(p));
}

// attention_flash's own choice on a pass long enough for the packed grid to give every SM a block (it packs there
// where the device has the shared memory, and keeps a head a block on the short pass): the per-head kernel's bits
// either way, for shapes it gives that kernel.
void flash_packed_dispatch(int hd, int nh, int nkv, bool fp8, int window, bool sinks) {
  seed("flash packed dispatch", hd, nh, nkv, fp8 ? 1 : 0, window, sinks ? 1 : 0);
  int sms = 0;
  CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  const int G = nh / nkv, qw = nh * hd, ctx = 77;
  const int per_tile = nkv * ((G + 1) / 2);  // packed blocks a 64-row tile
  const int long_rows = 64 * ((sms + per_tile - 1) / per_tile) + 17, short_rows = 37;
  const std::string tag = "hd " + std::to_string(hd) + " G " + std::to_string(G) + " (" + std::to_string(nh) +
                          " over " + std::to_string(nkv) + ")" + (fp8 ? " fp8" : "") +
                          (window > 0 ? " window " + std::to_string(window) : "") + (sinks ? " sinks" : "");
  const PackedCache cache(ctx + long_rows, nkv, hd, fp8, ctx + long_rows);
  Vec q = randv(size_t(long_rows) * qw), sink = randv(size_t(nh), 2.0);
  float *dq = up(q), *dsink = sinks ? up(sink) : nullptr;
  float *da = dev<float>(q.size()), *d1 = dev<float>(q.size());
  DevParams* P = params(ctx);
  FlashWindow fw;
  fw.sinks = dsink;
  fw.sliding = window;
  const float sc = float(1.0 / std::sqrt(double(hd)));
  for (const int rows : {short_rows, long_rows}) {
    const size_t n = size_t(rows) * qw;
    const bool took = attention_flash(dq, cache.kv, nh, nkv, hd, rows, sc, P, nullptr, 0, da, qw, TL, 0, fw);
    const bool ran = attention_flash_prefill_cfg(1, dq, cache.kv, nh, nkv, hd, rows, sc, P, nullptr, 0, d1, qw, TL, 0,
                                                 fw);
    if (!took || !ran) {
      std::printf("  FAIL flash dispatch %s rows %d: refused\n", tag.c_str(), rows);
      ++g_fail;
      continue;
    }
    expect_same_bits("attention_flash = a head a block, " + std::to_string(rows) + " rows " + tag, down(da, n),
                     down(d1, n));
  }
  for (void* p : std::initializer_list<void*>{dq, dsink, da, d1, P})
    if (p) CK(cudaFree(p));
}

// numerics.md K at the key tiles' edges, for k_flash_prefill's tiles of 64 keys (32 at head dim 256) and k_flash_gqa's
// of 16 (a position a multiple of 64 starts a tile of each): a pass cut where a tile starts, one before and one past
// it, and 15, 16, 17, 31, 32, 33 and 63 past it, gives one pass's bits, as does a pass in three (cut at a tile's start
// and inside a later one, and off both); so do the keys a window of 64 at a time, the softmax state carried (the
// windows every row follows marked history).  The whole pass within 3e-3 of float64 on the q and caches the kernel
// reads.  heads 1 or 2: k_flash_prefill with a query head or two of a KV head a block (attention_flash_prefill_cfg);
// 0: attention_flash's own choice (k_flash_gqa where G is a multiple of 4 at head dims 128 and 256).  A ring holds
// window + 100 slots (no tile's multiple: tiles wrap inside), so rows <= 100 see all their keys.
void flash_tiles_case(int hd, int nh, int nkv, int rows, int ctx, bool fp8, int window, bool ring, bool sinks,
                      int heads) {
  seed("flash tiles", hd, nh, nkv, rows, ctx, fp8 ? 1 : 0, window, ring ? 1 : 0, sinks ? 1 : 0, heads);
  const int G = nh / nkv, qw = nh * hd, total = ctx + rows;
  const double scale = 1.0 / std::sqrt(double(hd));
  const char* layout = heads == 0 ? "attention_flash" : heads == 1 ? "a head a block" : "two heads a block";
  const std::string tag = std::string(layout) + ", hd " + std::to_string(hd) + " G " + std::to_string(G) + " (" +
                          std::to_string(nh) + " over " + std::to_string(nkv) + ") rows " + std::to_string(rows) +
                          " ctx " + std::to_string(ctx) + (fp8 ? " fp8" : "") +
                          (window > 0 ? " window " + std::to_string(window) : "") + (ring ? " ring" : "") +
                          (sinks ? " sinks" : "");
  Vec q = randv(size_t(rows) * qw), gate = randv(size_t(rows) * qw), sink = randv(size_t(nh), 2.0);
  for (Vec* v : {&q, &gate, &sink})
    for (double& x : *v) x = double(float(x));
  const PackedCache cache(total, nkv, hd, fp8, ring ? window + 100 : total);
  Vec want(size_t(rows) * qw);
  for (int r = 0; r < rows; ++r)
    for (int h = 0; h < nh; ++h) {
      const int qpos = ctx + r, from = window > 0 ? std::max(0, qpos + 1 - window) : 0;
      const double* qr = &q[(size_t(r) * nh + h) * hd];
      double* o = &want[(size_t(r) * nh + h) * hd];
      if (sinks)
        ops::attend_range_sink(qr, cache.K.data(), cache.V.data(), from, qpos + 1, nkv, hd, h / G, scale,
                               sink[size_t(h)], o);
      else
        ops::attend_range(qr, cache.K.data(), cache.V.data(), from, qpos + 1, nkv, hd, h / G, scale, o);
      for (int d = 0; d < hd; ++d) o[d] *= ops::sigmoid(gate[(size_t(r) * nh + h) * hd + d]);
    }
  float *dq = up(q), *dgate = up(gate), *dsink = sinks ? up(sink) : nullptr;
  float *dw = dev<float>(want.size()), *dx = dev<float>(want.size());
  float* state = dev<float>(size_t(rows) * nh * kFlashStateFloats(hd));
  DevParams* P = params(ctx);
  FlashWindow fw;
  fw.sinks = dsink;
  fw.sliding = window;
  fw.ring = cache.kv.ring;
  const float sc = float(scale);
  // rows [first, first + count) of the pass, into out's rows
  auto run = [&](float* out, int first, int count, const FlashWindow& w) {
    const float* qf = dq + size_t(first) * qw;
    const float* gf = dgate + size_t(first) * qw;
    float* of = out + size_t(first) * qw;
    if (heads == 0) return attention_flash(qf, cache.kv, nh, nkv, hd, count, sc, P, gf, qw, of, qw, TL, first, w);
    return attention_flash_prefill_cfg(heads, qf, cache.kv, nh, nkv, hd, count, sc, P, gf, qw, of, qw, TL, first, w);
  };
  if (!run(dw, 0, rows, fw)) {
    std::printf("  FAIL flash tiles %s: refused\n", tag.c_str());
    ++g_fail;
  } else {
    const Vec whole = down(dw, want.size());
    expect("flash tiles vs float64, " + tag, whole, want, 3e-3);
    // the rows of the first pass of each cut: about every multiple of 64 inside the pass
    std::vector<int> cuts;
    const int b0 = (ctx / 64 + 1) * 64;
    for (int b = b0; b - 1 < total; b += 64)
      for (const int d : {-1, 0, 1, 15, 16, 17, 31, 32, 33, 63})
        if (b + d > ctx && b + d < total && std::find(cuts.begin(), cuts.end(), b + d - ctx) == cuts.end())
          cuts.push_back(b + d - ctx);
    int fails = 0;
    for (const int c : cuts) {
      CK(cudaMemset(dx, 0, want.size() * sizeof(float)));
      run(dx, 0, c, fw);
      run(dx, c, rows - c, fw);
      if (!same_bits(down(dx, want.size()), whole) && !fails++)
        std::printf("  (first differing cut: %d rows, then %d)\n", c, rows - c);
    }
    // in three: at a tile's start and 17 into the tile after the next, one past a tile's start and one short of the
    // next, one short of a tile's start and halfway into its tile
    const int three[3][2] = {{b0 - ctx, b0 + 81 - ctx}, {b0 + 1 - ctx, b0 + 63 - ctx}, {b0 - 1 - ctx, b0 + 32 - ctx}};
    int passes3 = 0;
    for (const auto& c : three) {
      if (c[0] <= 0 || c[1] <= c[0] || c[1] >= rows) continue;
      CK(cudaMemset(dx, 0, want.size() * sizeof(float)));
      run(dx, 0, c[0], fw);
      run(dx, c[0], c[1] - c[0], fw);
      run(dx, c[1], rows - c[1], fw);
      ++passes3;
      if (!same_bits(down(dx, want.size()), whole) && !fails++)
        std::printf("  (first differing cut: %d, %d and %d rows)\n", c[0], c[1] - c[0], rows - c[1]);
    }
    std::printf("  %-4s flash tiles, %zu passes in two and %d in three about the key tiles' edges %s: same bits\n",
                fails ? "FAIL" : "ok", cuts.size(), passes3, tag.c_str());
    g_fail += fails != 0;
    // windows of keys, the softmax state carried from one to the next
    CK(cudaMemset(dx, 0, want.size() * sizeof(float)));
    int windows = 0, refused = 0;
    for (int w0 = 0; w0 < total; w0 += kFlashWindowAlign, ++windows) {
      FlashWindow ww = fw;
      ww.k_lo = w0;
      ww.k_hi = std::min(total, w0 + kFlashWindowAlign);
      ww.state = state;
      ww.first = w0 == 0;
      ww.last = ww.k_hi == total;
      ww.history = ww.k_hi <= ctx;
      refused += !run(dx, 0, rows, ww);
    }
    if (refused) {
      std::printf("  FAIL flash tiles %s: %d of %d windows of keys refused\n", tag.c_str(), refused, windows);
      ++g_fail;
    } else {
      expect_same_bits("flash tiles, in " + std::to_string(windows) + " windows of keys " + tag, down(dx, want.size()),
                       whole);
    }
  }
  for (void* p : std::initializer_list<void*>{dq, dgate, dsink, dw, dx, state, P})
    if (p) CK(cudaFree(p));
}
}  // namespace

void test_attention_flash_packed() {
  std::printf("prefill attention, two query heads of a KV head a block (k_flash_prefill's GQA packing)\n");
  // every group, an odd one's last block one head: head dim 128, binary16, 100 rows (a block of 64 rows and one of
  // 36) after 50 keys (rows off the key tiles)
  for (const int G : {2, 3, 4, 5, 8, 16}) flash_packed_case(128, 2 * G, 2, 100, 50, false, 0, false, false);
  flash_packed_case(128, 16, 8, 100, 300, true, 0, false, false);    // Qwen3-0.6B's 16 over 8, FP8
  flash_packed_case(128, 40, 8, 70, 130, false, 0, false, false);    // Qwen3-14B's 40 over 8 (G 5), binary16
  flash_packed_case(128, 10, 2, 100, 50, true, 0, false, false);     // G 5 on FP8
  flash_packed_case(256, 8, 4, 100, 3000, true, 0, false, false);    // G 2 at head dim 256, deep in the context
  flash_packed_case(256, 10, 2, 37, 200, false, 0, false, false);    // G 5 at head dim 256
  flash_packed_case(256, 16, 2, 100, 50, true, 0, false, false);     // G 8 at head dim 256, FP8
  flash_packed_case(64, 64, 8, 100, 200, true, 0, false, true);      // gpt-oss's global layers on FP8 (sinks)
  flash_packed_case(64, 10, 2, 77, 64, true, 0, false, false);       // G 5 at head dim 64, FP8
  flash_packed_case(32, 4, 2, 100, 9, false, 0, false, false);       // the tiny model's 4 over 2
  flash_packed_case(32, 6, 2, 40, 9, true, 0, false, false);         // G 3 at head dim 32, FP8
  // sliding windows (binary16): flat and over a ring, short of a tile (37) and past a block (128, 1024); sinks
  flash_packed_case(128, 4, 2, 100, 300, false, 128, false, false);
  flash_packed_case(128, 4, 2, 100, 300, false, 128, true, false);
  flash_packed_case(128, 10, 2, 100, 200, false, 37, true, true);
  flash_packed_case(256, 8, 4, 100, 1100, false, 1024, true, false);
  flash_packed_case(256, 6, 2, 100, 50, false, 0, false, true);      // sinks alone, G 3
  // attention_flash's choice on the shapes it gives the per-head kernel: G 2 and 5 at head dim 128, G 2 at 256 on FP8,
  // gpt-oss's FP8 global layers (sinks), the tiny model's, and a sliding window at G 2
  flash_packed_dispatch(128, 16, 8, false, 0, false);
  flash_packed_dispatch(128, 40, 8, false, 0, false);
  flash_packed_dispatch(256, 8, 4, true, 0, false);
  flash_packed_dispatch(64, 64, 8, true, 0, true);
  flash_packed_dispatch(32, 4, 2, false, 0, false);
  flash_packed_dispatch(128, 4, 2, false, 128, false);
  // what attention_flash_prefill_cfg refuses: a layout other than one head a block or two, two heads where G is 1,
  // heads of 64 on binary16 caches (k_flash_prefill_pipe's) and a sliding window on FP8 caches
  {
    seed("flash packed refusals");
    const PackedCache b16(64, 2, 64, false, 64), f8(64, 2, 128, true, 64);
    float *dq = dev<float>(size_t(17) * 4 * 128), *dout = dev<float>(size_t(17) * 4 * 128);
    DevParams* P = params(0);
    FlashWindow slide;
    slide.sliding = 32;
    auto takes = [&](int heads, const KvRef& kv, int nh, int hd, const FlashWindow& w) {
      return attention_flash_prefill_cfg(heads, dq, kv, nh, 2, hd, 17, 0.1f, P, nullptr, 0, dout, nh * hd, TL, 0, w);
    };
    const bool refused = !takes(3, f8.kv, 4, 128, FlashWindow{}) && !takes(2, f8.kv, 2, 128, FlashWindow{}) &&
                         !takes(1, b16.kv, 4, 64, FlashWindow{}) && !takes(1, f8.kv, 4, 128, slide);
    CK(cudaDeviceSynchronize());
    std::printf("  %-4s attention_flash_prefill_cfg refuses 3 heads a block, 2 at G 1, binary16 heads of 64 and FP8 "
                "sliding windows\n",
                refused ? "ok" : "FAIL");
    g_fail += !refused;
    for (void* p : std::initializer_list<void*>{dq, dout, P}) CK(cudaFree(p));
  }
}

// k_flash_prefill's and k_flash_gqa's key tiles: passes cut about their edges and the keys in windows bit for bit
// against one pass, and against float64 (flash_tiles_case)
void test_attention_flash_tiles() {
  std::printf("prefill attention about the key tiles' edges (numerics.md K)\n");
  // k_flash_prefill, two query heads a block: head dim 128 (q in registers), binary16 and FP8 (staged, G 3: an odd
  // group's last block has a head's warps with no head), head dim 256 (q in shared memory, tiles of 32; FP8 converted
  // as it lands), sliding windows flat and over rings that wrap inside a tile, sinks, head dims 64 and 32 on FP8
  flash_tiles_case(128, 4, 2, 100, 300, false, 0, false, false, 2);
  flash_tiles_case(128, 6, 2, 100, 300, true, 0, false, false, 2);
  flash_tiles_case(256, 4, 2, 100, 300, false, 0, false, false, 2);
  flash_tiles_case(256, 6, 2, 90, 200, true, 0, false, false, 2);
  flash_tiles_case(128, 4, 2, 100, 400, false, 200, false, false, 2);
  flash_tiles_case(128, 4, 2, 100, 400, false, 160, true, false, 2);
  flash_tiles_case(256, 4, 2, 100, 400, false, 100, true, true, 2);
  flash_tiles_case(64, 16, 2, 100, 300, true, 0, false, true, 2);  // gpt-oss's G 8 over FP8, sinks
  flash_tiles_case(32, 4, 2, 80, 70, false, 0, false, false, 2);
  // ... a query head a block (every piece of a tile a thread loads its own at 128 threads)
  flash_tiles_case(128, 4, 2, 100, 300, true, 0, false, false, 1);
  flash_tiles_case(32, 4, 2, 100, 150, true, 0, false, false, 1);
  // k_flash_gqa at head dim 128 (attention_flash's choice for G 4 and 8: Qwen3-8B's 32 over 8, Qwen3-32B's 64 over 8),
  // binary16 and FP8, and at 256 on FP8 (G 4: Qwen3.5's 16 over 4)
  flash_tiles_case(128, 8, 2, 100, 300, false, 0, false, false, 0);
  flash_tiles_case(128, 8, 2, 100, 300, true, 0, false, false, 0);
  flash_tiles_case(128, 16, 2, 70, 500, false, 0, false, false, 0);
  flash_tiles_case(128, 16, 2, 70, 500, true, 0, false, false, 0);
  flash_tiles_case(256, 8, 2, 100, 300, true, 0, false, false, 0);
}


namespace {

// A cache for the rows kernel's tests (k_attention_rows_mma): positions [0, total) of nkv heads, random, binary16 or
// FP8 (e4m3 codes, a scale a position and head, as attn_prep writes them); K and V the values the kernels read.
struct RowsCache {
  int total, nkv, hd;
  bool fp8;
  Vec K, V;
  std::vector<uint8_t> K8, V8;
  std::vector<float> Ks, Vs;
  RowsCache(int total_, int nkv_, int hd_, bool fp8_) : total(total_), nkv(nkv_), hd(hd_), fp8(fp8_) {
    const size_t n = size_t(total) * nkv * hd;
    if (!fp8) {
      K = randv(n);
      V = randv(n);
      round_f16(K);
      round_f16(V);
      return;
    }
    K.resize(n);
    V.resize(n);
    K8.resize(n);
    V8.resize(n);
    Ks.resize(size_t(total) * nkv);
    Vs.resize(Ks.size());
    for (int pos = 0; pos < total; ++pos)
      for (int j = 0; j < nkv; ++j)
        for (int v = 0; v < 2; ++v) {
          const Vec x = randv(hd);
          double amax = 1e-30;
          for (double y : x) amax = std::max(amax, std::fabs(y));
          const float sc = float(amax) / 448.f;
          (v ? Vs : Ks)[size_t(pos) * nkv + j] = sc;
          for (int d = 0; d < hd; ++d) {
            const size_t at = (size_t(pos) * nkv + j) * hd + d;
            const uint8_t b = __nv_cvt_float_to_fp8(float(x[d]) / sc, __NV_SATFINITE, __NV_E4M3);
            (v ? V8 : K8)[at] = b;
            (v ? V : K)[at] = e4m3_value(b) * sc;
          }
        }
  }
  // On the device, each KV head `rep` times over (rep heads where there was one: G query heads a KV head laid out as
  // a KV head a query head when rep = G), and as a ring of `slots` slots where slots < total (position p at p % slots,
  // the last `slots` positions); the buffers to free go to bufs.
  KvRef up(int rep, int slots, std::vector<void*>& bufs) const {
    const int heads = nkv * rep;
    const int first = std::max(0, total - slots);
    auto spread = [&](auto& out, const auto& in, int width) {  // in: [total][nkv][width] -> out: [slots][heads][width]
      for (int pos = first; pos < total; ++pos)
        for (int j = 0; j < heads; ++j)
          std::copy_n(&in[(size_t(pos) * nkv + j / rep) * width], width,
                      &out[(size_t(pos % slots) * heads + j) * width]);
    };
    KvRef kv;
    if (fp8) {
      std::vector<uint8_t> k8(size_t(slots) * heads * hd, 0), v8(k8.size(), 0);
      std::vector<float> ks(size_t(slots) * heads, 0.f), vs(ks.size(), 0.f);
      spread(k8, K8, hd);
      spread(v8, V8, hd);
      spread(ks, Ks, 1);
      spread(vs, Vs, 1);
      kv = KvRef{up_plane(k8), up_plane(v8), up_plane(ks), up_plane(vs)};
      bufs.insert(bufs.end(), {kv.k, kv.v, kv.ks, kv.vs});
    } else {
      Vec k(size_t(slots) * heads * hd, 0.0), v(k.size(), 0.0);
      spread(k, K, hd);
      spread(v, V, hd);
      kv = KvRef{up_f16(k), up_f16(v), nullptr, nullptr};
      bufs.insert(bufs.end(), {kv.k, kv.v});
    }
    if (slots < total) kv.ring = slots;
    return kv;
  }
};

// The tensor-core rows kernel for every row (rows_mma_from 0) with G query heads on each of nkv KV heads, rows from
// position ctx: a block's (row, query head) pairs in its warps' MMA columns, the next row's heads in a warp's free
// columns where G is not a multiple of 8 (numerics.md, attention_rows_mma).  window > 0: a sliding window, flat and
// over a ring that wraps (window + 31 slots); sinks: a sink a head; gate: an output gate.  Each row decoded alone is
// within the float32 sums' tolerance of float64 attention on the q and caches the kernel reads, and rounds of 4, 8,
// 16 and 24 rows (a wide round: blocks of 8 rows) give every row those bits; over the ring too.  The partials of the
// splits past a row's own (attn_split_used) stay unwritten (they are poisoned first: k_attention_combine never reads
// them), and the G query heads laid out as a KV head each (the K/V repeated, the same parts) give the same bits: a
// column's bits do not depend on where in a warp it sits.
void rows_packed_case(int hd, int G, int nkv, int ctx, bool fp8, int window, bool sinks, bool gate) {
  constexpr int kMost = 24;
  const int nh = G * nkv, qw = nh * hd, total = ctx + kMost, splits = kRoundSplits;
  seed("attention rows packed", hd, G, nkv, ctx, fp8 ? 1 : 0, window, sinks ? 1 : 0, gate ? 1 : 0);
  const float scale = float(1.0 / std::sqrt(double(hd)));
  Vec q = randv(size_t(kMost) * qw), gv = gate ? randv(size_t(kMost) * qw) : Vec(),
      sv = sinks ? randv(size_t(nh), 2.0) : Vec();
  for (Vec* v : {&q, &gv, &sv})
    for (double& x : *v) x = double(float(x));
  const RowsCache cache(total, nkv, hd, fp8);
  const std::string tag = "hd " + std::to_string(hd) + " G " + std::to_string(G) + " (" + std::to_string(nh) +
                          " over " + std::to_string(nkv) + ") ctx " + std::to_string(ctx) + (fp8 ? " fp8" : "") +
                          (window > 0 ? " window " + std::to_string(window) : "") + (sinks ? " sinks" : "") +
                          (gate ? " gate" : "");
  // float64: row r at position ctx + r, its keys [lo, ctx + r + 1)
  auto keys_of = [&](int r, int* lo) {
    const int p = ctx + r;
    *lo = window > 0 ? std::max(0, p - window + 1) : 0;
    return p + 1 - *lo;
  };
  Vec want(size_t(kMost) * qw);
  for (int r = 0; r < kMost; ++r)
    for (int h = 0; h < nh; ++h) {
      int lo = 0;
      const int n = keys_of(r, &lo), end = lo + n;
      const double* qr = &q[(size_t(r) * nh + h) * hd];
      double* o = &want[(size_t(r) * nh + h) * hd];
      if (sinks)
        ops::attend_range_sink(qr, cache.K.data(), cache.V.data(), lo, end, nkv, hd, h / G, scale, sv[size_t(h)], o);
      else
        ops::attend_range(qr, cache.K.data(), cache.V.data(), lo, end, nkv, hd, h / G, scale, o);
      if (gate)
        for (int d = 0; d < hd; ++d) o[d] *= ops::sigmoid(gv[(size_t(r) * nh + h) * hd + d]);
    }
  std::vector<void*> bufs;
  const KvRef flat = cache.up(1, total, bufs);
  float *dq = up(q), *dg = gate ? up(gv) : nullptr, *ds = sinks ? up(sv) : nullptr;
  float* dout = dev<float>(want.size());
  const size_t part_n = attention_partial_floats(kMost, nh, hd, splits);
  float* part = dev<float>(part_n);
  DevParams* P = params(ctx);
  KernelOptions o = opts(TL);
  o.rows_mma = true;
  o.rows_mma_from = 0;  // every row on the tensor-core kernel
  Launch L = TL;
  L.opt = &o;
  // the rows [r0, r0 + rows) of the round on kv (kv_heads KV heads), the partials poisoned (NaN) first
  auto run = [&](const KvRef& kv, int kv_heads, int rows, int r0) {
    CK(cudaMemset(part, 0xFF, part_n * sizeof(float)));
    attention_split(dq + size_t(r0) * qw, kv, nh, kv_heads, hd, rows, true, 0, scale, P,
                    dg ? dg + size_t(r0) * qw : nullptr, qw, dout + size_t(r0) * qw, qw, part, splits, L, r0, window,
                    nullptr, SplitWindow{}, ds);
  };
  for (int r = 0; r < kMost; ++r) run(flat, nkv, 1, r);
  const Vec alone = down(dout, want.size());
  const int widest = window > 0 ? std::min(window, total) : total;
  expect("rows kernel, each row alone " + tag, alone, want, rows_tolerance(true, 0, hd, widest));
  for (const int R : {4, 8, 16, kMost}) {
    run(flat, nkv, R, 0);
    const size_t n = size_t(R) * qw;
    expect_same_bits("rows kernel, a round of " + std::to_string(R) + " rows: each row's bits alone " + tag,
                     down(dout, n), Vec(alone.begin(), alone.begin() + ptrdiff_t(n)));
  }
  {  // the round of kMost rows just run: no partial past a row's own splits written
    std::vector<uint32_t> bits(part_n);
    CK(cuda_copy(bits.data(), part, part_n * sizeof(float), cudaMemcpyDeviceToHost));
    bool untouched = true;
    for (int r = 0; r < kMost; ++r) {
      int lo = 0;
      const int used = attn_split_used(keys_of(r, &lo), splits);
      for (int h = 0; h < nh; ++h)
        for (int sp = used; sp < splits; ++sp)
          for (int e = 0; e < hd + 2; ++e)
            untouched &= bits[((size_t(r) * nh + h) * splits + sp) * (hd + 2) + e] == 0xFFFFFFFFu;
    }
    std::printf("  %-4s rows kernel, the splits past each row's own left unwritten %s\n", untouched ? "ok" : "FAIL",
                tag.c_str());
    g_fail += !untouched;
  }
  if (window > 0) {  // over a ring whose slots wrap inside the round's windows
    const KvRef ring = cache.up(1, window + 31, bufs);
    run(ring, nkv, kMost, 0);
    expect_same_bits("rows kernel, a round of " + std::to_string(kMost) + " rows over a ring of " +
                         std::to_string(window + 31) + " slots: each row's bits alone " + tag,
                     down(dout, want.size()), alone);
  }
  if (G > 1) {  // the query heads as KV heads of their own: the same column bits elsewhere in the warps (both default to 1 part)
    const KvRef each = cache.up(G, total, bufs);
    run(each, nh, kMost, 0);
    expect_same_bits("rows kernel, a KV head a query head (the K/V repeated): the grouped bits " + tag,
                     down(dout, want.size()), alone);
  }
  for (void* p : bufs) CK(cudaFree(p));
  for (void* p : std::initializer_list<void*>{dq, dg, ds, dout, part, P})
    if (p) CK(cudaFree(p));
}

// A tree round of `rows` rows (TreeRows: a random tree) on the tensor-core rows kernel for every row: within the
// float32 sums' tolerance of float64 attention over each row's context and path, and every row the bits of decoding
// its path alone (its path's K/V where decoding it has them).  Where G is not a multiple of 8 a warp holds more than
// one row, each of whose round tiles is its own step (the warp's other rows' columns take exact no-ops there).
void rows_packed_tree_case(int hd, int G, int nkv, int ctx, bool fp8, int window, int rows) {
  const int nh = G * nkv, qw = nh * hd, total = ctx + rows, splits = kRoundSplits;
  seed("attention rows packed tree", hd, G, nkv, ctx, fp8 ? 1 : 0, window, rows);
  const float scale = float(1.0 / std::sqrt(double(hd)));
  TreeRows t{};
  t.n = rows;
  int deepest = 0;
  for (int r = 1; r < rows; ++r) {
    const int p = int(rng() % uint32_t(r));
    t.depth[r] = t.depth[p] + 1;
    for (int d = 0; d < t.depth[r]; ++d) t.path[r][d] = t.path[p][d];
    t.path[r][t.depth[r]] = static_cast<unsigned char>(r);
    deepest = std::max(deepest, t.depth[r]);
  }
  Vec q = randv(size_t(rows) * qw);
  for (double& x : q) x = double(float(x));
  const RowsCache cache(total, nkv, hd, fp8);
  const std::string tag = "a random tree of " + std::to_string(rows) + " rows (depth " + std::to_string(deepest) +
                          "), hd " + std::to_string(hd) + " G " + std::to_string(G) + " ctx " + std::to_string(ctx) +
                          (fp8 ? " fp8" : "") + (window > 0 ? " window " + std::to_string(window) : "");
  const size_t kv_row = size_t(nkv) * hd;
  Vec want(size_t(rows) * qw);
  for (int r = 0; r < rows; ++r) {  // row r's keys: the context's, then its path's
    const int n = ctx + t.depth[r] + 1, lo = window > 0 ? std::max(0, n - window) : 0;
    Vec Kr(size_t(n) * kv_row), Vr(Kr.size());
    for (int j = 0; j < n; ++j) {
      const int s = j < ctx ? j : ctx + t.path[r][j - ctx];
      std::copy_n(&cache.K[size_t(s) * kv_row], kv_row, &Kr[size_t(j) * kv_row]);
      std::copy_n(&cache.V[size_t(s) * kv_row], kv_row, &Vr[size_t(j) * kv_row]);
    }
    for (int h = 0; h < nh; ++h)
      ops::attend_range(&q[(size_t(r) * nh + h) * hd], Kr.data(), Vr.data(), lo, n, nkv, hd, h / G, scale,
                        &want[(size_t(r) * nh + h) * hd]);
  }
  std::vector<void*> bufs;
  const KvRef kv = cache.up(1, total, bufs), path_kv = cache.up(1, total, bufs);
  float *dq = up(q), *dout = dev<float>(want.size()), *d1 = dev<float>(size_t(qw));
  float* part = dev<float>(attention_partial_floats(rows, nh, hd, splits));
  TreeRows* dtree = dev<TreeRows>(1);
  CK(cuda_copy(dtree, &t, sizeof(t), cudaMemcpyHostToDevice));
  DevParams* P = params(ctx);
  KernelOptions o = opts(TL);
  o.rows_mma = true;
  o.rows_mma_from = 0;
  Launch L = TL;
  L.opt = &o;
  attention_split(dq, kv, nh, nkv, hd, rows, true, 0, scale, P, nullptr, 0, dout, qw, part, splits, L, 0, window,
                  dtree);
  const Vec all = down(dout, want.size());
  expect("rows kernel, " + tag, all, want, rows_tolerance(true, 0, hd, ctx));
  // a position's bytes in each plane: binary16 or e4m3 K and V, and FP8's scales
  const size_t kv_bytes = kv_row * (fp8 ? 1 : sizeof(kv16)), sc_bytes = size_t(nkv) * sizeof(float);
  auto move = [&](void* dst, const void* src, size_t bytes, int to, int from) {
    CK(cuda_copy(static_cast<char*>(dst) + size_t(to) * bytes, static_cast<const char*>(src) + size_t(from) * bytes,
                 bytes, cudaMemcpyDeviceToDevice));
  };
  bool same = true;
  for (int r = 0; r < rows; ++r) {
    for (int d = 0; d <= t.depth[r]; ++d) {  // the path's K/V where decoding it alone has them
      const int to = ctx + d, from = ctx + t.path[r][d];
      move(path_kv.k, kv.k, kv_bytes, to, from);
      move(path_kv.v, kv.v, kv_bytes, to, from);
      if (fp8) {
        move(path_kv.ks, kv.ks, sc_bytes, to, from);
        move(path_kv.vs, kv.vs, sc_bytes, to, from);
      }
    }
    attention_split(dq + size_t(r) * qw, path_kv, nh, nkv, hd, 1, true, 0, scale, P, nullptr, 0, d1, qw, part, splits,
                    L, t.depth[r], window);
    const Vec one = down(d1, size_t(qw));
    same &= same_bits(one, Vec(all.begin() + ptrdiff_t(size_t(r) * qw), all.begin() + ptrdiff_t(size_t(r + 1) * qw)));
  }
  std::printf("  %-4s rows kernel, %s: every row the bits of decoding its path alone\n", same ? "ok" : "FAIL",
              tag.c_str());
  g_fail += !same;
  for (void* p : bufs) CK(cudaFree(p));
  for (void* p : std::initializer_list<void*>{dq, dout, d1, part, dtree, P}) CK(cudaFree(p));
}

}  // namespace

// k_attention_rows_mma with its (row, query head) pairs packed in its warps' columns, every row on it
// (rows_packed_case, rows_packed_tree_case)
void test_attention_rows_packed() {
  std::printf("decode and verification attention on tensor cores, a block's (row, query head) pairs in its warps' "
              "columns\n");
  // every group a KV head has (3, 5, 6 and 12 off a warp's 8 columns; G 1 eight rows a warp), head dim 128, binary16,
  // rows after 1020 keys (the round crosses 1024: rows of 8 splits and of 9 in one block)
  for (const int G : {1, 2, 3, 4, 5, 6, 8, 12, 16}) rows_packed_case(128, G, 2, 1020, false, 0, false, false);
  // FP8 caches (a column's output scale its own row's, rows sharing a warp)
  for (const int G : {1, 4, 5, 6, 16}) rows_packed_case(128, G, 2, 1020, true, 0, false, false);
  // head dims 32, 64 and 256, rows off the key tiles, sinks and gates
  rows_packed_case(32, 4, 2, 200, false, 0, false, true);
  rows_packed_case(64, 4, 2, 300, false, 0, true, false);
  rows_packed_case(64, 6, 2, 300, true, 0, false, true);
  rows_packed_case(256, 2, 2, 300, false, 0, false, false);
  rows_packed_case(256, 5, 2, 300, false, 0, true, true);
  rows_packed_case(256, 4, 2, 300, true, 0, false, false);
  rows_packed_case(256, 6, 2, 300, true, 0, true, false);
  // sliding windows, flat and over a ring (Muse Glimmer 1.5's drafter's G 4 over 8, its target's G 16 over 2)
  rows_packed_case(128, 4, 8, 1000, false, 300, true, true);
  rows_packed_case(128, 16, 2, 1500, false, 512, false, true);
  rows_packed_case(128, 6, 2, 700, false, 200, true, false);
  rows_packed_case(64, 5, 2, 400, false, 160, false, false);
  rows_packed_case(128, 4, 2, 1000, true, 300, true, true);
  rows_packed_case(256, 3, 2, 600, true, 250, false, true);
  // trees of 16 and 24 rows: two rows a warp at G 4, eight at G 1, a row's two warps at G 16
  rows_packed_tree_case(128, 4, 2, 300, false, 0, 16);
  rows_packed_tree_case(128, 4, 2, 300, true, 0, 24);
  rows_packed_tree_case(128, 1, 2, 300, false, 0, 24);
  rows_packed_tree_case(64, 5, 2, 200, false, 0, 16);
  rows_packed_tree_case(128, 6, 2, 1020, true, 0, 16);
  rows_packed_tree_case(128, 16, 2, 300, false, 0, 24);
  rows_packed_tree_case(256, 4, 2, 300, false, 0, 16);
  rows_packed_tree_case(128, 4, 2, 700, false, 200, 16);
}

namespace {

// A sequence's cache of `slots` positions in a format, zeroed: K, V and (FP8, NVFP4) their scales.
struct SeqsCache {
  KvRef kv;
  size_t bytes = 0, scales = 0;  // of K (as of V), of K's scales (as of V's)
};
SeqsCache seqs_cache(int slots, int nkv, int hd, kv_storage::KvFormat fmt, int ring) {
  SeqsCache c;
  c.bytes = size_t(slots) * size_t(kv_storage::row_bytes(nkv, hd, fmt));
  c.kv.k = dev<uint8_t>(c.bytes);
  c.kv.v = dev<uint8_t>(c.bytes);
  c.kv.fmt = fmt;
  c.kv.ring = ring;
  if (fmt != kv_storage::KvFormat::binary16) {
    c.scales = size_t(slots) * nkv * sizeof(float);
    c.kv.ks = dev<float>(size_t(slots) * nkv);
    c.kv.vs = dev<float>(size_t(slots) * nkv);
  }
  return c;
}
void free_cache(const SeqsCache& c) {
  for (void* p : std::initializer_list<void*>{c.kv.k, c.kv.v, c.kv.ks, c.kv.vs})
    if (p) CK(cudaFree(p));
}

const char* seqs_format(kv_storage::KvFormat fmt) {
  return fmt == kv_storage::KvFormat::nvfp4 ? "NVFP4" : fmt == kv_storage::KvFormat::fp8 ? "FP8" : "binary16";
}

// A scratch's rows from `first` on, of K values: what a round of several sequences hands a sequence's own launch.
Scratch scratch_from_row(const Scratch& sc, int first, int K, bool q8) {
  Scratch out = sc;
  const size_t off = size_t(first) * size_t(K);
  if (q8) {
    out.q8 += off;
    out.q8_scale += off / 32;
    out.q8_sums += off / 16;
    out.q8_round_cap -= off;
  } else {
    out.planes += off;
    out.planes_rows -= first;
  }
  return out;
}

enum SeqsInto { kSeqsRows, kSeqsParts, kSeqsEight };  // float32 rows; the split's bf16 parts; its 8 bits
struct SeqsCase {
  int hd, rot, nh, nkv;
  kv_storage::KvFormat fmt;
  std::vector<int> rows;       // each sequence's rows
  int ctx_lo, ctx_hi;          // each sequence's position: one of [ctx_lo, ctx_hi]
  int gap = 0;                 // rows of no sequence before the last sequence's
  int window = 0, ring = 0;
  SeqsInto into = kSeqsRows;
  bool also = false;           // beside the split's parts or 8 bits, the rows in float32 (attention's also)
  int from = -1;               // KernelOptions::rows_mma_from (-1: as it is)
  int parts = 0;               // ... rows_mma_parts
  bool q_e4m3 = false, fp8_mma = false, per_head = false;
  bool sinks = false, qk_norm = true, yarn = false, sections = false, bias = false;
  bool table = false;   // the pairs' rotary factors a table of the layer's own
  bool q_only = false;  // the prep of a layer that reads another's K/V: q alone, no cache written
  float v_eps = 0.f;
  int pos_add = 0;        // the rows so far past the sequence's base (a draft step's: its step - 1)
  bool by_start = false;  // a context's prep alone: from the round's start, a round that did nothing skipped
};

// One launch of attn_prep_seqs and of attention_seqs for the case's sequences against attn_prep and attention for
// each sequence on its own rows: q, every sequence's cache whole, and the output rows, byte for byte; the rows of no
// sequence as they were, and off the position (pos_add, by_start) those of a sequence whose round did nothing where
// the prep skips it.
void seqs_case(const SeqsCase& c, const std::string& how) {
  const int n = int(c.rows.size()), nh = c.nh, nkv = c.nkv, hd = c.hd, w = nh * hd;
  const int ld = 2 * w + 2 * nkv * hd, k_off = 2 * w, v_off = k_off + nkv * hd;  // [q | gate | k | v]
  seed("attention of several sequences", hd, c.rot, nh, nkv, int(c.fmt), n, c.ctx_lo, c.ctx_hi, c.window, c.ring,
       int(c.into), c.from, c.parts, int(c.per_head), int(c.sinks), int(c.yarn), int(c.sections), int(c.table),
       int(c.q_only));
  const bool off = c.pos_add != 0 || c.by_start;  // (the cases at the position keep the inputs they have)
  if (off)
    seed("attention of several sequences off the position", hd, c.rot, nh, nkv, int(c.fmt), n, c.ctx_lo, c.ctx_hi,
         c.window, c.ring, int(c.into), c.from, int(c.per_head), c.pos_add, int(c.by_start));
  const int pos_sel = c.by_start ? kPosStart : kPosPosition;
  const double theta = 1e6;
  KernelOptions ko = opts(TL);
  if (c.from >= 0) ko.rows_mma_from = c.from;
  ko.rows_mma_parts = c.parts;
  ko.rows_mma_q8 = c.q_e4m3;
  ko.fp8_mma = c.fp8_mma;
  if (c.per_head) ko.attention = kAttnPerHead;
  Launch L = TL;
  L.opt = &ko;
  MRoPE mrope{};
  if (c.yarn) {  // the layer's YaRN factors, the plain ones of its theta and dims registered beside them
    mrope.yarn = RopeYaRN::from(ops::rope_yarn_params(8.0, 64, 32.0, 1.0, 0.0, 1.0, 0));
    rope_register(theta, c.rot);
    rope_register(theta, c.rot, mrope.yarn);
  }
  if (c.sections) {
    mrope.sec[0] = c.rot / 8;
    mrope.sec[1] = c.rot / 8;
    mrope.sec[2] = c.rot / 4;
  }
  double* drope = nullptr;
  if (c.table) {
    std::vector<double> factors(size_t(c.rot / 2));
    for (double& f : factors) f = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    drope = dev<double>(factors.size());
    CK(cuda_copy(drope, factors.data(), factors.size() * sizeof(double), cudaMemcpyHostToDevice));
  }
  // The sequences: rows one after the other, a position, a rotary offset and two caches each (attn_prep's and
  // attention's, [0]; the one launch's, [1]) holding the same positions before it.
  struct Seq {
    int first, rows, pos;
    int filled;    // the positions its caches hold before the launch: those before pos + max(pos_add, 0)
    bool skipped;  // its round did nothing and the prep skips such
    DevParams* P;
    SeqsCache cache[2];
  };
  std::vector<Seq> seqs(static_cast<size_t>(n));
  int total = 0, deepest = 0;
  for (int i = 0; i < n; ++i) {
    Seq& q = seqs[size_t(i)];
    if (i == n - 1) total += c.gap;
    q.first = total;
    q.rows = c.rows[size_t(i)];
    q.pos = c.ctx_lo + int(rng() % unsigned(c.ctx_hi - c.ctx_lo + 1));
    q.filled = q.pos + std::max(c.pos_add, 0);
    total += q.rows;
    deepest = std::max(deepest, q.filled);
    DevParams hp{};
    // (by the round's start: the position another, so that a kernel reading the wrong one gives other bytes)
    hp.position = c.by_start ? q.pos + 1 + i % 3 : q.pos;
    hp.start = c.by_start ? q.pos : 0;
    hp.noop = off && n > 2 && i == 1;
    q.skipped = c.by_start && hp.noop;
    hp.rope_delta = c.sections ? 3 * i : 0;
    q.P = dev<DevParams>(1);
    CK(cuda_copy(q.P, &hp, sizeof(hp), cudaMemcpyHostToDevice));
  }
  const float offset = 1.0f, scale = float(1.0 / std::sqrt(hd));
  const int splits = round_splits(hd, nkv);
  float *dqn = c.qk_norm ? up(randv(hd, 0.2)) : nullptr, *dkn = c.qk_norm ? up(randv(hd, 0.2)) : nullptr;
  float* dbias = c.bias ? up(randv(size_t(ld), 0.5)) : nullptr;
  float* dsinks = c.sinks ? up(randv(nh)) : nullptr;
  // The positions before the round: rows of one random buffer (a sequence's from a row of its own), through attn_prep.
  const int before = deepest + n;
  float *dpre = up(randv(size_t(std::max(before, 1)) * ld)), *dqpre = dev<float>(size_t(std::max(before, 1)) * w);
  DevParams* P0 = params(0);
  for (int i = 0; i < n; ++i) {
    Seq& q = seqs[size_t(i)];
    const int slots = c.ring > 0 ? c.ring : q.filled + q.rows + 16;
    for (int k = 0; k < 2; ++k) q.cache[k] = seqs_cache(slots, nkv, hd, c.fmt, c.ring);
    const int start = c.ring > 0 ? std::max(0, q.filled - c.ring) : 0;  // a ring holds its last positions
    if (q.filled > start)
      attn_prep(dpre + size_t(i + start) * ld, ld, 0, k_off, v_off, dqn, dkn, offset, 1e-6f, theta, c.rot, nh, nkv, hd,
                q.filled - start, P0, kPosPosition, false, dqpre, q.cache[0].kv, 0, start, nullptr, 0, mrope, dbias,
                nullptr, c.v_eps, drope);
    CK(cudaDeviceSynchronize());
    CK(cuda_copy(q.cache[1].kv.k, q.cache[0].kv.k, q.cache[0].bytes, cudaMemcpyDeviceToDevice));
    CK(cuda_copy(q.cache[1].kv.v, q.cache[0].kv.v, q.cache[0].bytes, cudaMemcpyDeviceToDevice));
    if (q.cache[0].scales) {
      CK(cuda_copy(q.cache[1].kv.ks, q.cache[0].kv.ks, q.cache[0].scales, cudaMemcpyDeviceToDevice));
      CK(cuda_copy(q.cache[1].kv.vs, q.cache[0].kv.vs, q.cache[0].scales, cudaMemcpyDeviceToDevice));
    }
  }
  float* dqkv = up(randv(size_t(total) * ld));
  float *dq[2] = {dev<float>(size_t(total) * w), dev<float>(size_t(total) * w)};
  float *dout[2] = {dev<float>(size_t(total) * w), dev<float>(size_t(total) * w)};
  float* part = dev<float>(attention_partial_floats(total, nh, hd, splits));
  const Scratch& sc = *TL.scratch;
  const bool q8 = c.into == kSeqsEight;
  std::vector<uint8_t> out[2], beside[2];  // (beside: the float32 rows of a case with also)
  bool took = true;
  for (int k = 0; k < 2; ++k) {  // a launch a sequence, then one launch
    CK(cudaMemset(dq[k], 0xff, size_t(total) * w * 4));
    CK(cudaMemset(dout[k], 0xff, size_t(total) * w * 4));
    if (c.into == kSeqsParts)
      for (int i = 0; i < 3; ++i) CK(cudaMemset(sc.plane(i, total, w, "test"), 0xff, size_t(total) * w * 2));
    if (q8) poison_q8(sc, size_t(total) * w);
    float* y = c.into == kSeqsRows ? dout[k] : nullptr;
    float* also = c.also ? dout[k] : nullptr;
    if (k == 0) {
      for (const Seq& q : seqs) {
        if (!q.rows) continue;
        attn_prep(dqkv + size_t(q.first) * ld, ld, 0, k_off, v_off, dqn, dkn, offset, 1e-6f, theta, c.rot, nh,
                  c.q_only ? 0 : nkv, hd, q.rows, q.P, pos_sel, c.by_start, dq[0] + size_t(q.first) * w,
                  c.q_only ? KvRef{} : q.cache[0].kv, 0, c.pos_add, nullptr, 0, mrope, dbias, nullptr, c.v_eps,
                  drope);
        if (c.by_start) continue;
        const Scratch own = scratch_from_row(sc, q.first, w, q8);
        Launch seq_L = L;
        if (!y) seq_L.scratch = &own;
        attention(dq[0] + size_t(q.first) * w, q.cache[0].kv, nh, nkv, hd, q.rows, true, 0, scale, q.P,
                  dqkv + size_t(q.first) * ld + w, ld, y ? y + size_t(q.first) * w : nullptr, w, part, splits, seq_L,
                  c.pos_add, c.window, nullptr, dsinks, FlashForms{}, q8,
                  also ? also + size_t(q.first) * w : nullptr);
      }
    } else {
      std::vector<AttnSeq> table, prep;  // (the prep's: no cache where it makes q alone)
      for (const Seq& q : seqs) {
        table.push_back(AttnSeq{q.cache[1].kv, q.P, q.first, q.rows});
        prep.push_back(AttnSeq{c.q_only ? KvRef{} : q.cache[1].kv, q.P, q.first, q.rows});
      }
      took = attention_seqs_takes(table.data(), n, nh, nkv, hd, c.window, L);
      if (took)
        attn_prep_seqs(prep.data(), n, dqkv, ld, 0, k_off, v_off, dqn, dkn, offset, 1e-6f, theta, c.rot, nh,
                       c.q_only ? 0 : nkv, hd, dq[1], 0, mrope, dbias, c.v_eps, drope, pos_sel, c.by_start, c.pos_add);
      if (took && !c.by_start)
        attention_seqs(table.data(), n, dq[1], nh, nkv, hd, scale, dqkv + w, ld, y, w, part, splits, L, c.window,
                       dsinks, q8, c.pos_add, also);
    }
    if (also) beside[k] = down_bytes(dout[k], size_t(total) * w * 4);
    if (c.into == kSeqsRows) {
      out[k] = down_bytes(dout[k], size_t(total) * w * 4);
    } else if (c.into == kSeqsParts) {
      for (int i = 0; i < 3; ++i) {
        const auto plane = down_bytes(sc.plane(i, total, w, "test"), size_t(total) * w * 2);
        out[k].insert(out[k].end(), plane.begin(), plane.end());
      }
    } else {
      const Q8Rows rows8 = q8_rows(total, w);
      out[k].assign(reinterpret_cast<const uint8_t*>(rows8.q.data()),
                    reinterpret_cast<const uint8_t*>(rows8.q.data()) + rows8.q.size());
      for (const std::vector<float>* f : {&rows8.d, &rows8.sums})
        out[k].insert(out[k].end(), reinterpret_cast<const uint8_t*>(f->data()),
                      reinterpret_cast<const uint8_t*>(f->data() + f->size()));
    }
  }
  SameBytes same;
  if (!took) same.differ = "attention_seqs_takes refuses them";
  const std::vector<uint8_t> q1 = down_bytes(dq[1], size_t(total) * w * 4);
  same.add("q", q1, down_bytes(dq[0], size_t(total) * w * 4));
  same.add("the output rows", out[1], out[0]);
  if (c.also) same.add("the float32 rows beside them", beside[1], beside[0]);
  for (int i = 0; i < n; ++i) {
    const SeqsCache &a = seqs[size_t(i)].cache[0], &b = seqs[size_t(i)].cache[1];
    const std::string of = " of sequence " + std::to_string(i);
    same.add("K" + of, down_bytes(b.kv.k, b.bytes), down_bytes(a.kv.k, a.bytes));
    same.add("V" + of, down_bytes(b.kv.v, b.bytes), down_bytes(a.kv.v, a.bytes));
    if (a.scales) {
      same.add("K's scales" + of, down_bytes(b.kv.ks, b.scales), down_bytes(a.kv.ks, a.scales));
      same.add("V's scales" + of, down_bytes(b.kv.vs, b.scales), down_bytes(a.kv.vs, a.scales));
    }
  }
  // Every row of a sequence written, no other: q (but a skipped sequence's), and the output where the attention ran
  // into float32 rows (the ones beside staged rows too).
  bool exact = true;
  for (int r = 0, i = 0; r < total; ++r) {
    while (i < n && r >= seqs[size_t(i)].first + seqs[size_t(i)].rows) ++i;
    const bool held = i < n && r >= seqs[size_t(i)].first;
    auto untouched = [&](const std::vector<uint8_t>& rows32) {
      const auto row = rows32.begin() + size_t(r) * w * 4;
      return std::all_of(row, row + size_t(w) * 4, [](uint8_t b) { return b == 0xff; });
    };
    exact = exact && (held && !seqs[size_t(i)].skipped) != untouched(q1) &&
            (c.into != kSeqsRows || (held && !c.by_start) != untouched(out[1])) &&
            (!c.also || (held && !c.by_start) != untouched(beside[1]));
  }
  if (!exact) same.differ += std::string(same.differ.empty() ? "" : ", ") + "rows written that no sequence has";
  std::string what = "hd " + std::to_string(hd) + ", " + std::to_string(nh) + " heads over " + std::to_string(nkv) +
                     ", " + seqs_format(c.fmt) + ", " + std::to_string(n) + " sequences, " + std::to_string(total) +
                     " rows at " + std::to_string(c.ctx_lo) + ".." + std::to_string(c.ctx_hi);
  if (c.pos_add) what += (c.pos_add > 0 ? " + " : " - ") + std::to_string(std::abs(c.pos_add));
  if (c.by_start) what += " from the round's start, the prep alone";
  if (c.window) what += ", window " + std::to_string(c.window);
  if (c.ring) what += " in a ring of " + std::to_string(c.ring);
  what += c.into == kSeqsRows ? "" : c.into == kSeqsParts ? ", bf16 parts" : ", 8 bits";
  if (c.also) what += " and float32 rows";
  same.report(what + (how.empty() ? "" : ", " + how));
  for (const Seq& q : seqs) {
    CK(cudaFree(q.P));
    free_cache(q.cache[0]);
    free_cache(q.cache[1]);
  }
  for (void* p : std::initializer_list<void*>{dqn, dkn, dbias, dsinks, drope, dpre, dqpre, P0, dqkv, dq[0], dq[1],
                                              dout[0], dout[1], part})
    if (p) CK(cudaFree(p));
}

// The draft steps of chains of different widths on the same caches (EAGLE-4's sequences in lockstep, the widest
// first): step i takes the sequences whose chains reach it, a row each at its position - 1 + i, in one launch of
// attn_prep_seqs and of attention_seqs against attn_prep and attention a sequence (a chain of its own's), each on
// caches of its own that hold the same positions before the first step.  A chain of three steps or more starts
// within its steps of kAttnMinSplitKeys keys: without a window its rows' keys fill one split at its first steps and
// two by its last, through the steps before a row alone.  Every step's q and output rows and, after the last step,
// every cache whole, byte for byte; a step's launch as many kernels as one sequence's own.
void seqs_chains(int hd, int rot, int nh, int nkv, kv_storage::KvFormat fmt, const std::vector<int>& widths,
                 int window, int ring, int from) {
  const int n = int(widths.size()), w = nh * hd;
  const int ld = w + 2 * nkv * hd, k_off = w, v_off = k_off + nkv * hd;  // [q | k | v]
  seed("attention of several sequences, chains", hd, rot, nh, nkv, int(fmt), n, widths[0], window, ring, from);
  const double theta = 1e6;
  const float scale = float(1.0 / std::sqrt(hd));
  KernelOptions ko = opts(TL);
  if (from >= 0) ko.rows_mma_from = from;
  Launch L = TL;
  L.opt = &ko;
  cudaStream_t cap;
  CK(cudaStreamCreateWithFlags(&cap, cudaStreamNonBlocking));
  Launch captured = L;
  captured.st = cap;
  struct Seq {
    int pos;
    DevParams* P;
    SeqsCache cache[2];  // a launch a sequence's, the one launch's
  };
  std::vector<Seq> seqs(static_cast<size_t>(n));
  int deepest = 0;
  for (int j = 0; j < n; ++j) {
    Seq& q = seqs[size_t(j)];
    q.pos = kAttnMinSplitKeys - 1 - int(rng() % unsigned(std::max(1, widths[size_t(j)] - 2)));
    deepest = std::max(deepest, q.pos);
    q.P = params(q.pos);
  }
  float *dpre = up(randv(size_t(deepest + n) * ld)), *dqpre = dev<float>(size_t(deepest + n) * w);
  DevParams* P0 = params(0);
  for (int i = 0; i < n; ++i) {
    Seq& q = seqs[size_t(i)];
    const int slots = ring > 0 ? ring : q.pos + widths[0] + 16;
    for (int k = 0; k < 2; ++k) q.cache[k] = seqs_cache(slots, nkv, hd, fmt, ring);
    const int start = ring > 0 ? std::max(0, q.pos - ring) : 0;  // a ring holds its last positions
    attn_prep(dpre + size_t(i + start) * ld, ld, 0, k_off, v_off, nullptr, nullptr, 0.f, 0.f, theta, rot, nh, nkv, hd,
              q.pos - start, P0, kPosPosition, false, dqpre, q.cache[0].kv, 0, start);
    CK(cudaDeviceSynchronize());
    CK(cuda_copy(q.cache[1].kv.k, q.cache[0].kv.k, q.cache[0].bytes, cudaMemcpyDeviceToDevice));
    CK(cuda_copy(q.cache[1].kv.v, q.cache[0].kv.v, q.cache[0].bytes, cudaMemcpyDeviceToDevice));
    if (q.cache[0].scales) {
      CK(cuda_copy(q.cache[1].kv.ks, q.cache[0].kv.ks, q.cache[0].scales, cudaMemcpyDeviceToDevice));
      CK(cuda_copy(q.cache[1].kv.vs, q.cache[0].kv.vs, q.cache[0].scales, cudaMemcpyDeviceToDevice));
    }
  }
  const size_t row_bytes = size_t(w) * sizeof(float);
  float *dq[2] = {dev<float>(size_t(n) * w), dev<float>(size_t(n) * w)};
  float *dout[2] = {dev<float>(size_t(n) * w), dev<float>(size_t(n) * w)};
  float* part = dev<float>(attention_partial_floats(n, nh, hd, kRoundSplits));
  SameBytes same;
  int own_kernels = 0, step_kernels = 0;
  for (int i = 0, m = n; i < widths[0] && same.differ.empty(); ++i) {
    while (widths[size_t(m - 1)] <= i) --m;
    float* dqkv = up(randv(size_t(m) * ld));
    std::vector<AttnSeq> table;
    for (int j = 0; j < m; ++j) table.push_back(AttnSeq{seqs[size_t(j)].cache[1].kv, seqs[size_t(j)].P, j, 1});
    const auto own = [&](int j, const Launch& on) {
      const Seq& q = seqs[size_t(j)];
      attn_prep(dqkv + size_t(j) * ld, ld, 0, k_off, v_off, nullptr, nullptr, 0.f, 0.f, theta, rot, nh, nkv, hd, 1, q.P,
                kPosPosition, false, dq[0] + size_t(j) * w, q.cache[0].kv, on.st, i - 1);
      attention(dq[0] + size_t(j) * w, q.cache[0].kv, nh, nkv, hd, 1, true, 0, scale, q.P, nullptr, 0,
                dout[0] + size_t(j) * w, w, part, kRoundSplits, on, i - 1, window);
    };
    const auto together = [&](const Launch& on) {
      attn_prep_seqs(table.data(), m, dqkv, ld, 0, k_off, v_off, nullptr, nullptr, 0.f, 0.f, theta, rot, nh, nkv, hd,
                     dq[1], on.st, MRoPE{}, nullptr, 0.f, nullptr, kPosPosition, false, i - 1);
      attention_seqs(table.data(), m, dq[1], nh, nkv, hd, scale, nullptr, 0, dout[1], w, part, kRoundSplits, on, window,
                     nullptr, false, i - 1);
    };
    if (attention_seqs_takes(table.data(), m, nh, nkv, hd, window, L)) {
      for (int j = 0; j < m; ++j) own(j, L);
      together(L);
      const std::string step = "step " + std::to_string(i);
      same.add(step + "'s q", down_bytes(dq[1], size_t(m) * row_bytes), down_bytes(dq[0], size_t(m) * row_bytes));
      same.add(step + "'s output rows", down_bytes(dout[1], size_t(m) * row_bytes),
               down_bytes(dout[0], size_t(m) * row_bytes));
      if (i == 0) {
        own_kernels = kernel_launches(cap, [&] { own(0, captured); });
        step_kernels = kernel_launches(cap, [&] { together(captured); });
      }
    } else {
      same.differ = "attention_seqs_takes refuses a step's sequences";
    }
    CK(cudaFree(dqkv));
  }
  for (int i = 0; i < n; ++i) {
    const SeqsCache &a = seqs[size_t(i)].cache[0], &b = seqs[size_t(i)].cache[1];
    const std::string of = " of sequence " + std::to_string(i);
    same.add("K" + of, down_bytes(b.kv.k, b.bytes), down_bytes(a.kv.k, a.bytes));
    same.add("V" + of, down_bytes(b.kv.v, b.bytes), down_bytes(a.kv.v, a.bytes));
    if (a.scales) {
      same.add("K's scales" + of, down_bytes(b.kv.ks, b.scales), down_bytes(a.kv.ks, a.scales));
      same.add("V's scales" + of, down_bytes(b.kv.vs, b.scales), down_bytes(a.kv.vs, a.scales));
    }
  }
  same.add("a step's kernels: one sequence's", {uint8_t(step_kernels)}, {uint8_t(own_kernels)});
  std::string chains;
  for (int width : widths) chains += (chains.empty() ? "" : ", ") + std::to_string(width);
  std::string what = "hd " + std::to_string(hd) + ", " + std::to_string(nh) + " heads over " + std::to_string(nkv) +
                     ", " + seqs_format(fmt) + ", chains of " + chains + " draft steps, " +
                     std::to_string(step_kernels) + " kernels a step";
  if (window) what += ", window " + std::to_string(window);
  if (ring) what += " in a ring of " + std::to_string(ring);
  if (from >= 0) what += ", tensor cores from " + std::to_string(from) + " keys";
  same.report(what);
  CK(cudaStreamDestroy(cap));
  for (const Seq& q : seqs) {
    CK(cudaFree(q.P));
    free_cache(q.cache[0]);
    free_cache(q.cache[1]);
  }
  for (void* p : std::initializer_list<void*>{dpre, dqpre, P0, dq[0], dq[1], dout[0], dout[1], part}) CK(cudaFree(p));
}

// What one launch does not take: attention_seqs_takes says so, and attention_seqs refuses the table; attn_prep_seqs
// refuses what the kernels' table does not hold.  Among it the sequences whose own launch of the tensor-core rows
// kernel a GPU's table gives warps and blocks of its own (variants/attention_rows.h: FP8 caches; the RTX 5070 Ti's
// table, named, has them for every row count of a round): the table keeps deciding, the kernels it names are the ones
// such a sequence's own launch runs, and without that kernel, or on binary16 caches, one launch takes the sequences.
void seqs_refusals() {
  const int nh = 8, nkv = 2, hd = 64, w = nh * hd, ld = w + 2 * nkv * hd;  // [q | k | v]
  const auto fp16 = kv_storage::KvFormat::binary16, fp8 = kv_storage::KvFormat::fp8;
  SeqsCache a = seqs_cache(64, nkv, hd, fp16, 0), b = seqs_cache(64, nkv, hd, fp16, 0);
  SeqsCache e = seqs_cache(64, nkv, hd, fp8, 0), f = seqs_cache(64, nkv, hd, fp8, 0);
  DevParams* P = params(8);
  constexpr int kRows = 2 * FLYX_MAX_ROWS, kSplits = 64;
  float *q = dev<float>(size_t(kRows) * w), *out = dev<float>(size_t(kRows) * w), *qkv = dev<float>(size_t(kRows) * ld);
  float* part = dev<float>(attention_partial_floats(kRows, nh, hd, kSplits));
  auto takes = [&](const std::vector<AttnSeq>& t, int window = 0, const Launch& L = TL) {
    const bool ok = attention_seqs_takes(t.data(), int(t.size()), nh, nkv, hd, window, L);
    bool thrown = false;
    try {
      attention_seqs(t.data(), int(t.size()), q, nh, nkv, hd, 0.125f, nullptr, 0, out, w, part, kSplits, L, window);
    } catch (const std::invalid_argument&) {
      thrown = true;
    }
    return ok && !thrown ? 1 : !ok && thrown ? 0 : -1;  // -1: the two disagree
  };
  // The launches under that table, with the rows kernel and without it.  held: the loaded code has the table's
  // kernels (a release build compiles them into the code a GPU of that table runs); elsewhere a sequence's own
  // launch runs the default ones under the table too, and one launch takes the sequences.
  KernelOptions tabled = opts(TL);
  tabled.tuning = gemm_tuning_named("rtx5070ti");
  KernelOptions grouped = tabled;
  grouped.rows_mma = false;
  Launch table_L = TL, grouped_L = TL;
  table_L.opt = &tabled;
  grouped_L.opt = &grouped;
  const bool held = gemm_tuning_compiled_for(tabled.tuning, compiled_arch());
  const int tabled_fp8 = held ? 0 : 1;
  // The kernels a sequence's own launch of 3 rows of a cache runs.
  cudaStream_t cap;
  CK(cudaStreamCreateWithFlags(&cap, cudaStreamNonBlocking));
  auto own = [&](const KvRef& kv, const Launch& L) {
    Launch on = L;
    on.st = cap;
    return launched_kernels(cap, [&] {
      attention(q, kv, nh, nkv, hd, 3, true, 0, 0.125f, P, nullptr, 0, out, w, part, kSplits, on);
    });
  };
  auto preps = [&](const std::vector<AttnSeq>& t) {  // whether attn_prep_seqs takes the table
    try {
      attn_prep_seqs(t.data(), int(t.size()), qkv, ld, 0, w, w + nkv * hd, nullptr, nullptr, 0.f, 1e-6f, 1e6, hd, nh,
                     nkv, hd, q, 0);
    } catch (const std::invalid_argument&) {
      return 0;
    }
    return 1;
  };
  auto with = [](AttnSeq s, auto change) {
    change(s.kv);
    return s;
  };
  const AttnSeq s0{a.kv, P, 0, 2}, s1{b.kv, P, 2, 3};
  const AttnSeq e0{e.kv, P, 0, 2}, e1{f.kv, P, 2, 3};
  std::vector<AttnSeq> many;
  for (int i = 0; i <= kRoundSeqs; ++i) many.push_back(AttnSeq{a.kv, P, i, 1});
  static uint32_t codes[1];
  struct Check {
    const char* what;
    int got, want;
  };
  const Check checks[] = {
      {"two sequences of one format", takes({s0, s1}), 1},
      {"a sequence of no rows beside them, its cache of another format", takes({s0, AttnSeq{e.kv, P, 2, 0}, s1}), 1},
      {"caches of two formats", takes({s0, AttnSeq{e.kv, P, 2, 3}}), 0},
      {"a cache with a low-bit copy", takes({s0, with(s1, [](KvRef& kv) { kv.kq = codes; })}), 0},
      {"a cache written in host memory too", takes({s0, with(s1, [](KvRef& kv) { kv.host_writes = true; })}), 0},
      {"a cache with positions in host memory", takes({s0, with(s1, [](KvRef& kv) { kv.host_from = 4; })}), 0},
      {"a cache with scales in host memory", takes({s0, with(s1, [](KvRef& kv) { kv.scale_split = 4; })}), 0},
      {"a pageable layer's cache",
       takes({s0, with(s1, [](KvRef& kv) { kv.page_ctx = reinterpret_cast<PageGatherCtx*>(codes); })}), 0},
      {"a cache that keeps first positions beside one that keeps none",
       takes({s0, with(s1, [](KvRef& kv) { kv.sink = 4; })}), 0},
      {"a block drafter's cache beside a target's", takes({s0, with(s1, [](KvRef& kv) { kv.saturate = true; })}), 0},
      {"a ring that keeps first positions, on the per-head kernel",
       takes({with(s0, [](KvRef& kv) { kv.ring = 32, kv.sink = 4; }),
              with(s1, [](KvRef& kv) { kv.ring = 32, kv.sink = 4; })}, 8), 0},
      {"rows of two sequences that cross", takes({s0, AttnSeq{b.kv, P, 1, 3}}), 0},
      {"a sequence of more than 16 rows", takes({AttnSeq{a.kv, P, 0, FLYX_MAX_ROWS + 1}}), 0},
      {"a first row past 255", takes({s0, AttnSeq{b.kv, P, UINT8_MAX + 1, 3}}), 0},
      {"more than 16 sequences", takes(many), 0},
      {"two sequences of FP8 caches", takes({e0, e1}), 1},
      {"FP8 caches whose rows' launch a GPU's table gives warps and blocks of its own (rtx5070ti)",
       takes({e0, e1}, 0, table_L), tabled_fp8},
      {"FP8 caches under that table, the tensor-core rows kernel off", takes({e0, e1}, 0, grouped_L), 1},
      {"binary16 caches under that table", takes({s0, s1}, 0, table_L), 1},
      {"the prep of two sequences of one format", preps({s0, s1}), 1},
      {"the prep of caches of two formats", preps({s0, AttnSeq{e.kv, P, 2, 3}}), 0},
      {"the prep of a cache with a low-bit copy", preps({s0, with(s1, [](KvRef& kv) { kv.kq = codes; })}), 0},
      {"the prep of a cache written in host memory too",
       preps({s0, with(s1, [](KvRef& kv) { kv.host_writes = true; })}), 0},
  };
  for (const Check& k : checks) {
    const bool ok = k.got == k.want;
    std::printf("  %-4s %s: %s\n", ok ? "ok" : "FAIL", k.what, k.want ? "taken" : "refused");
    g_fail += !ok;
  }
  // What the table decides is the kernels of a sequence's own launch: others than without the table for FP8 caches
  // (where the loaded code holds them), the same for binary16 ones.
  const bool other = own(e.kv, table_L) != own(e.kv, TL), same16 = own(a.kv, table_L) == own(a.kv, TL);
  const bool decides = tabled.tuning >= 0 && other == held && same16;
  std::printf("  %-4s under that table a sequence's own launch runs %s kernels on FP8 caches, and its own on binary16 "
              "ones\n", decides ? "ok" : "FAIL", held ? "the table's" : "the default");
  g_fail += !decides;
  CK(cudaStreamDestroy(cap));
  free_cache(a);
  free_cache(b);
  free_cache(e);
  free_cache(f);
  CK(cudaDeviceSynchronize());
  for (void* p : std::initializer_list<void*>{P, q, out, qkv, part}) CK(cudaFree(p));
}

// The kernels attn_prep_seqs and attention_seqs launch, as a round graph holds them (expect_graph_params): the prep,
// each format's tensor-core and grouped kernels, the per-head kernel, the combine with sinks and without.
void seqs_graph_params() {
  using kv_storage::KvFormat;
  const int nh = 8, nkv = 2, hd = 64, w = nh * hd, ld = w + 2 * nkv * hd;  // [q | k | v]
  constexpr int kRows = 5, kSplits = 64;
  DevParams* P = params(8);
  float *q = dev<float>(size_t(kRows) * w), *out = dev<float>(size_t(kRows) * w), *qkv = dev<float>(size_t(kRows) * ld);
  float *part = dev<float>(attention_partial_floats(kRows, nh, hd, kSplits)), *sinks = dev<float>(nh);
  cudaStream_t cap;
  CK(cudaStreamCreateWithFlags(&cap, cudaStreamNonBlocking));
  std::set<void*> kernels;
  for (const KvFormat fmt : {KvFormat::binary16, KvFormat::fp8, KvFormat::nvfp4}) {
    SeqsCache a = seqs_cache(64, nkv, hd, fmt, 0), b = seqs_cache(64, nkv, hd, fmt, 0);
    const AttnSeq t[2] = {{a.kv, P, 0, 2}, {b.kv, P, 2, 3}};
    for (const bool per_head : {false, true}) {
      if (per_head && fmt != KvFormat::binary16) continue;  // the per-head kernel reads binary16 caches
      KernelOptions ko = opts(TL);
      if (per_head) ko.attention = kAttnPerHead;
      Launch on = TL;
      on.st = cap;
      on.opt = &ko;
      const std::set<void*> own = launched_kernels(cap, [&] {
        attn_prep_seqs(t, 2, qkv, ld, 0, w, w + nkv * hd, nullptr, nullptr, 0.f, 1e-6f, 1e6, hd, nh, nkv, hd, q, cap);
        attention_seqs(t, 2, q, nh, nkv, hd, 0.125f, nullptr, 0, out, w, part, kSplits, on, 0,
                       per_head ? sinks : nullptr);
      });
      kernels.insert(own.begin(), own.end());
    }
    free_cache(a);
    free_cache(b);
  }
  CK(cudaStreamDestroy(cap));
  expect_graph_params("the launches' kernels", kernels);
  for (void* p : std::initializer_list<void*>{P, q, out, qkv, part, sinks}) CK(cudaFree(p));
}

}  // namespace

// attn_prep_seqs and attention_seqs in the attention part of the run, a case a kernel attention_split has for a
// round's rows (seqs_case: four sequences of 1 to 8 rows): each format's tensor-core and grouped kernels in one launch,
// the sequence of 8 rows with keys on both sides of rows_mma_from; the per-head kernel, with sinks.  Off the position
// a case each: a draft step's rows (three sequences, a row each past its position), such rows with keys past
// kAttnMinSplitKeys by the steps before them alone (the splits a row's keys fill are those of its position with
// them), and a context's prep from the round's start.  Then what one launch refuses (seqs_refusals) and its kernels'
// parameters, which a round graph's kernel node holds (seqs_graph_params).  The other shapes:
// test_attention_seqs_shapes.
void test_attention_seqs() {
  std::printf("attention of several sequences in one launch\n");
  using kv_storage::KvFormat;
  const std::vector<int> round16 = {5, 2, 8, 1};
  for (const KvFormat fmt : {KvFormat::binary16, KvFormat::fp8, KvFormat::nvfp4}) {
    SeqsCase c{64, 64, 8, 2, fmt, round16, 88, 94};
    c.from = 96;
    seqs_case(c, "tensor cores from 96 keys");
  }
  SeqsCase heads{32, 8, 4, 2, KvFormat::binary16, round16, 0, 100};
  heads.per_head = heads.sinks = true;
  seqs_case(heads, "per head, sinks");
  SeqsCase step{64, 64, 8, 2, KvFormat::binary16, {1, 1, 1}, 88, 100};
  step.from = 96;
  step.pos_add = 3;
  seqs_case(step, "a draft step, tensor cores from 96 keys");
  SeqsCase across{64, 64, 8, 2, KvFormat::binary16, {1, 1, 1}, 116, 127};
  across.pos_add = 14;
  seqs_case(across, "a draft step across 128 keys");
  SeqsCase context{64, 64, 8, 2, KvFormat::binary16, round16, 0, 40};
  context.by_start = true;
  context.pos_add = -1;
  seqs_case(context, "a context");
  seqs_refusals();
  seqs_graph_params();
}

// attn_prep_seqs and attention_seqs over their shapes (seqs_case; a long family of the run, test_round_seqs): 2 to 16
// sequences of 1 to 16 rows, of none, at different positions, up to 64 rows in all; every format of cache; each
// kernel attention_split has for a round's rows (grouped, per head, tensor cores, the latter two in one launch across
// rows_mma_from) with one and two rows a block; sliding windows flat and over a ring that wraps; sinks; the split's
// bf16 parts and 8 bits, alone and with the float32 rows beside them (also); YaRN beside the plain factors of its
// theta, M-RoPE sections with a sequence's own offset, a layer's own rotary table, a bias, v normed; a prep that
// makes q alone.  Off the position: a draft step's rows (1, 2, 3 and 16 sequences, a row each, at the first step and
// at later ones; every format; the tiny models' heads and the 27B's; a sliding window flat and over a ring that
// wraps; every sequence's keys past kAttnMinSplitKeys by the steps before its row alone, on the tensor cores and on
// the grouped kernel), the steps of chains of different widths on the same caches (seqs_chains), and a context's prep
// from the round's start (1 to 16 rows a sequence, up to 64 in all, a round that did nothing skipped, a sequence at
// position 0, a ring).
void test_attention_seqs_shapes() {
  std::printf("attention of several sequences in one launch, its shapes\n");
  using kv_storage::KvFormat;
  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, 0));
  const bool fp8_cores = prop.major * 10 + prop.minor >= 90;  // as the backend sets KernelOptions::fp8_mma
  const std::vector<int> two = {1, 16}, five = {3, 0, 16, 1, 7};
  const std::vector<int> sixteen = {1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 4, 3};  // 64 rows
  const std::vector<int> plain(16, 1), round16 = {5, 2, 8, 1};
  for (const KvFormat fmt : {KvFormat::binary16, KvFormat::fp8, KvFormat::nvfp4}) {
    // Qwen3.5-4B's heads (G 4: two rows a block of the grouped kernel)
    for (const auto& rows : {two, five, sixteen, plain}) {
      SeqsCase c{64, 64, 8, 2, fmt, rows, 5, 300};
      c.gap = rows.size() == 5 ? 2 : 0;
      seqs_case(c, "");
      c.from = 96;  // rows on both sides of it: the tensor cores and the grouped kernel in one launch
      seqs_case(c, "tensor cores from 96 keys");
    }
    for (const SeqsInto into : {kSeqsParts, kSeqsEight})
      for (const auto& rows : {plain, round16}) {
        SeqsCase c{64, 64, 8, 2, fmt, rows, 40, 200};
        c.into = into;
        c.from = 96;
        seqs_case(c, "tensor cores from 96 keys");
        c.also = true;  // the rows an adapter on the out projection reads
        seqs_case(c, "tensor cores from 96 keys");
      }
    // the 27B's heads (G 6 of 256 dims: one row a block of the grouped kernel), no q/k norms
    SeqsCase big{256, 64, 12, 2, fmt, five, 30, 200};
    big.qk_norm = false;
    seqs_case(big, "no q/k norms");
    big.from = 64;
    big.parts = 3;
    seqs_case(big, "tensor cores from 64 keys, three parts");
    // sinks, a bias, v normed; M-RoPE sections, a rotary offset a sequence
    SeqsCase oss{64, 64, 16, 2, fmt, five, 20, 150};
    oss.sinks = oss.bias = true;
    oss.v_eps = 1e-6f;
    seqs_case(oss, "sinks, bias, v normed");
    SeqsCase sections{128, 64, 8, 4, fmt, round16, 10, 90};
    sections.sections = true;
    seqs_case(sections, "M-RoPE sections");
    // the rotary factors a table of the layer's own (proportional rotary's)
    SeqsCase own{64, 64, 8, 2, fmt, five, 10, 90};
    own.table = true;
    seqs_case(own, "the layer's rotary table");
    // YaRN, 1 to 16 rows a sequence, positions on both sides of its original context
    for (const auto& rows : {two, five, sixteen}) {
      SeqsCase c{64, 64, 8, 2, fmt, rows, 30, 120};
      c.yarn = true;
      seqs_case(c, "YaRN");
    }
  }
  // q in e4m3 over FP8 caches, on the binary16 tensor cores and on the FP8 ones
  for (const bool fp8_mma : {false, true}) {
    if (fp8_mma && !fp8_cores) continue;
    SeqsCase c{128, 64, 16, 2, KvFormat::fp8, five, 5, 300};
    c.from = 0;
    c.q_e4m3 = true;
    c.fp8_mma = fp8_mma;
    seqs_case(c, fp8_mma ? "q in e4m3" : "q in e4m3 on binary16");
  }
  // the per-head kernel (binary16 caches): by the options, and at head dim 512 below its tensor cores' keys
  SeqsCase heads{32, 8, 4, 2, KvFormat::binary16, sixteen, 0, 100};
  heads.per_head = true;
  seqs_case(heads, "per head");
  SeqsCase wide{512, 128, 4, 2, KvFormat::binary16, five, 4050, 4100};
  seqs_case(wide, "per head below 4096 keys, tensor cores from them");
  // a layer that reads another's K/V: its prep makes q alone
  SeqsCase reads{64, 64, 8, 2, KvFormat::binary16, five, 10, 90};
  reads.q_only = true;
  seqs_case(reads, "q alone, another layer's K/V");
  // G 16 (two warps a row on the tensor cores) and G 1
  SeqsCase g16{128, 64, 32, 2, KvFormat::fp8, two, 100, 400};
  g16.from = 128;
  seqs_case(g16, "tensor cores from 128 keys");
  SeqsCase g1{32, 32, 4, 4, KvFormat::nvfp4, sixteen, 0, 60};
  seqs_case(g1, "");
  // sliding windows: the per-head kernel alone (a window the tensor cores' rows do not reach), both kernels, flat and
  // over a ring the positions wrap in; FP8 caches (every row on the tensor cores)
  for (const int ring : {0, 80}) {
    SeqsCase c{64, 64, 8, 2, KvFormat::binary16, five, 10, 500};
    c.window = 48;
    c.ring = ring;
    c.from = 64;
    seqs_case(c, "per head");
  }
  for (const int ring : {0, 160}) {
    SeqsCase c{128, 64, 8, 2, KvFormat::binary16, sixteen, 20, 600};
    c.window = 96;
    c.ring = ring;
    c.from = 64;
    seqs_case(c, "tensor cores from 64 keys");
    c.sinks = true;
    seqs_case(c, "tensor cores from 64 keys, sinks");
  }
  SeqsCase w8{64, 64, 8, 2, KvFormat::fp8, five, 10, 500};
  w8.window = 100;
  w8.ring = 128;
  seqs_case(w8, "");
  // a draft step's rows: the step before the position (the first), and later ones
  const std::vector<int> one(1, 1), pair(2, 1), three(3, 1);
  for (const KvFormat fmt : {KvFormat::binary16, KvFormat::fp8, KvFormat::nvfp4})
    for (const auto& rows : {one, pair, three, plain})
      for (const int pos_add : {-1, 4, 14}) {
        SeqsCase c{64, 64, 8, 2, fmt, rows, 80, 110};
        c.from = 96;
        c.pos_add = pos_add;
        seqs_case(c, "a draft step, tensor cores from 96 keys");
      }
  for (const int pos_add : {-1, 6}) {
    SeqsCase tiny{32, 32, 4, 2, KvFormat::binary16, three, 5, 60};  // the tiny models' heads
    tiny.qk_norm = false;
    tiny.pos_add = pos_add;
    seqs_case(tiny, "a draft step, no q/k norms");
    SeqsCase big{256, 64, 12, 2, KvFormat::binary16, plain, 30, 200};  // the 27B's
    big.qk_norm = false;
    big.pos_add = pos_add;
    seqs_case(big, "a draft step, no q/k norms");
    for (const int ring : {0, 80}) {
      SeqsCase c{64, 64, 8, 2, KvFormat::binary16, three, 10, 500};
      c.window = 48;
      c.ring = ring;
      c.from = 64;
      c.pos_add = pos_add;
      seqs_case(c, "a draft step, per head");
    }
  }
  // a later step of sequences whose keys are past kAttnMinSplitKeys by the steps before it alone, every one of them:
  // the splits a row's keys fill are those of its position with those steps
  for (const KvFormat fmt : {KvFormat::binary16, KvFormat::fp8, KvFormat::nvfp4})
    for (const auto& rows : {three, plain}) {
      SeqsCase c{64, 64, 8, 2, fmt, rows, 116, 127};
      c.from = 96;
      c.pos_add = 14;
      seqs_case(c, "a draft step across 128 keys, tensor cores from 96 keys");
    }
  SeqsCase across{256, 64, 12, 2, KvFormat::binary16, plain, 116, 127};  // the 27B's heads
  across.qk_norm = false;
  across.pos_add = 14;
  seqs_case(across, "a draft step across 128 keys, no q/k norms");
  SeqsCase tiny_across{32, 32, 4, 2, KvFormat::binary16, three, 122, 127};  // the tiny models'
  tiny_across.qk_norm = false;
  tiny_across.pos_add = 6;
  seqs_case(tiny_across, "a draft step across 128 keys, no q/k norms");
  // (the tensor cores from the keys a chain passes on its way: its first steps on the grouped kernel)
  seqs_chains(64, 64, 8, 2, KvFormat::binary16, {7, 3, 1}, 0, 0, kAttnMinSplitKeys);
  seqs_chains(64, 64, 8, 2, KvFormat::fp8, {7, 3, 1}, 0, 0, kAttnMinSplitKeys);
  seqs_chains(256, 64, 12, 2, KvFormat::binary16, {5, 5, 2}, 0, 0, -1);
  seqs_chains(32, 32, 4, 2, KvFormat::binary16, {7, 3, 1}, 24, 40, -1);  // a window of 24 over a ring that wraps
  std::vector<int> widths;
  for (int i = 0; i < kRoundSeqs; ++i) widths.push_back(std::max(1, FLYX_MAX_ROWS - 1 - i));
  seqs_chains(64, 64, 8, 2, KvFormat::binary16, widths, 0, 0, kAttnMinSplitKeys);
  // a context's prep: from the round's start, a round that did nothing skipped
  for (const KvFormat fmt : {KvFormat::binary16, KvFormat::fp8})
    for (const auto& rows : {one, two, round16, sixteen, plain}) {
      SeqsCase c{64, 64, 8, 2, fmt, rows, 0, 300};
      c.by_start = true;
      c.pos_add = -1;
      seqs_case(c, "a context");
    }
  SeqsCase first{64, 64, 8, 2, KvFormat::binary16, round16, 0, 0};  // (its first row before the cache's first slot)
  first.by_start = true;
  first.pos_add = -1;
  seqs_case(first, "a context");
  SeqsCase ringed{64, 64, 8, 2, KvFormat::binary16, sixteen, 10, 500};
  ringed.window = 48;
  ringed.ring = 80;
  ringed.by_start = true;
  ringed.pos_add = -1;
  seqs_case(ringed, "a context");
}

}  // namespace flyx::optest
