// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Gemma 4's pieces against their float64 references (ops/): E2B's and E4B's per-layer inputs (per_layer_inputs) and
// their MLPs' per-layer gate (per_layer_gate); their assistants' clustered head (cluster_candidates, gather_logits,
// map_ids); a norm after a projection added to the residual and the layer's scalar (norm_add); the embedding's scale
// (scale_rows, on a stream and on a Launch); GELU's tanh form in the gated rows (swiglu); attn_prep on its global
// layers (v as k's projection, normed without a weight; proportional rotary from the table its bind makes: a quarter
// of the head turned at the whole head's frequencies) and its sliding ones (v normed); its experts (26B-A4B): the
// routed weights times each expert's scale (moe_route, moe_route_counted) and GELU (tanh) of the gate times up, on
// bf16, Q8_0 and NVFP4 experts, gate and up of the last over scales of their own as GGML's NVFP4 stores them.
#include "tests/backends/cuda/op_test.cuh"

#include "backends/cuda/kernels/expert_groups.h"
#include "ops/activation/ref.h"
#include "ops/draft/ref.h"
#include "ops/dtype/ggml.h"
#include "ops/dtype/ref.h"
#include "ops/moe/ref.h"
#include "ops/norm/ref.h"
#include "ops/per_layer/ref.h"
#include "ops/rope/ref.h"

namespace flyx::optest {
namespace {

// x = (x + rmsnorm(y) w) * s over spread (rows <= 16, n > 512) and single-CTA (rows > 16 or aliasing) paths,
// with and without the scalar, across VEC=4 (with post-cache tail), VEC=2 (n % 4 == 2 or 8-byte aligned),
// post-cache tail (8704), odd-width / unaligned scalar fallback, and aliasing (x == y in-place / disjoint guard).
void norm_add_case() {
  auto download_u32 = [](const float* p, size_t count) {
    CK(cudaDeviceSynchronize());
    std::vector<uint32_t> out(count);
    CK(cuda_copy(out.data(), p, count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    return out;
  };
  const double s = 0.6182;
  float* ds = up(Vec{s});
  for (const int n : {3840, 4096, 5120, 6656, 8192, 8704, 4098, 5123}) {
    const int rows = n == 3840 ? 20 : 16;
    seed("gemma4_norm_add", n, rows);
    const Vec x = randv(size_t(rows) * n, 4.0), y = randv(size_t(rows) * n, 30.0), w = randv(n, 0.5);
    float* dw = up(w);
    for (const bool scaled : {false, true}) {
      Vec want(x.size()), normed(n);
      for (int r = 0; r < rows; ++r) {
        ops::rmsnorm(&y[size_t(r) * n], w.data(), n, 1e-6, 0.0, normed.data());
        for (int c = 0; c < n; ++c)
          want[size_t(r) * n + c] = (float(x[size_t(r) * n + c]) + normed[size_t(c)]) * (scaled ? float(s) : 1.0);
      }
      float *dx = up(x), *dy = up(y), *dx1 = up(Vec(x.begin(), x.begin() + n));
      norm_add(dx, n, dy, n, dw, 0.f, 1e-6f, scaled ? ds : nullptr, rows, n, 0);
      norm_add(dx1, n, dy, n, dw, 0.f, 1e-6f, scaled ? ds : nullptr, 1, n, 0);
      const Vec got = down(dx, x.size());
      const std::string tag = " (n=" + std::to_string(n) + (scaled ? ", scaled)" : ")");
      expect("norm_add" + tag, got, want, 1e-5);
      expect("norm_add" + tag + ": a row alone, the same bits", down(dx1, size_t(n)), Vec(got.begin(), got.begin() + n),
             0);
      for (void* p : {static_cast<void*>(dx), static_cast<void*>(dy), static_cast<void*>(dx1)}) CK(cudaFree(p));
    }
    CK(cudaFree(dw));
  }

  // Wide-hidden and partial 512-block tail (n = 4100, 6656, 8192, 8704) plus n = 512 spread threshold:
  // Gate 1 (vs float64) and Gate 4 (0-ULP bit-identical across spread rows=1,8,16 and single-CTA rows=17,32).
  for (const int n : {512, 4100, 6656, 8192, 8704}) {
    constexpr int RMax = 32;
    seed("gemma4_norm_add_spread", n, RMax);
    Vec x0 = randv(size_t(RMax) * n, 4.0), y = randv(size_t(RMax) * n, 30.0), w = randv(size_t(n), 0.5);
    for (double& v : x0) v = float(v);
    for (double& v : y) v = float(v);
    for (double& v : w) v = float(v);
    float *dx0 = up(x0), *dy = up(y), *dw = up(w), *dx_ref = dev<float>(x0.size()), *dx_r = dev<float>(x0.size());
    bool all_ok = true;
    double worst_err = 0.0;
    for (const float off : {0.0f, 1.0f}) {
      for (const bool scaled : {false, true}) {
        Vec want(x0.size()), normed(static_cast<size_t>(n));
        for (int r = 0; r < RMax; ++r) {
          ops::rmsnorm(&y[size_t(r) * n], w.data(), n, 1e-6, double(off), normed.data());
          for (int c = 0; c < n; ++c)
            want[size_t(r) * n + c] = (x0[size_t(r) * n + c] + normed[size_t(c)]) * (scaled ? double(float(s)) : 1.0);
        }
        CK(cuda_copy(dx_ref, dx0, x0.size() * sizeof(float), cudaMemcpyDeviceToDevice));
        norm_add(dx_ref, n, dy, n, dw, off, 1e-6f, scaled ? ds : nullptr, RMax, n, 0);
        const Vec got_32 = down(dx_ref, x0.size());
        const std::vector<uint32_t> bits_32 = download_u32(dx_ref, x0.size());
        const double err = relative_error(got_32, want);
        worst_err = std::max(worst_err, err);
        if (!(err <= 1e-5)) {
          all_ok = false;
          std::printf("  FAIL norm_add spread/tail f64 (n=%d off=%.0f scaled=%d err=%.2e)\n", n, off, int(scaled), err);
        }
        for (const int R : {1, 8, 16, 17}) {
          const size_t cnt = size_t(R) * n;
          CK(cuda_copy(dx_r, dx0, cnt * sizeof(float), cudaMemcpyDeviceToDevice));
          norm_add(dx_r, n, dy, n, dw, off, 1e-6f, scaled ? ds : nullptr, R, n, 0);
          const std::vector<uint32_t> bits_r = download_u32(dx_r, cnt);
          if (!std::equal(bits_r.begin(), bits_r.end(), bits_32.begin())) {
            all_ok = false;
            std::printf("  FAIL norm_add spread vs single-CTA 0-ULP (n=%d R=%d off=%.0f scaled=%d)\n", n, R, off,
                        int(scaled));
          }
        }
      }
    }
    char label[96];
    std::snprintf(label, sizeof label, "norm_add spread/single-CTA 0-ULP (n=%d)", n);
    std::printf("  %-4s %-48s rel err %.2e (tol 1e-05)\n", all_ok ? "ok" : "FAIL", label, worst_err);
    g_fail += !all_ok;
    for (void* p : {static_cast<void*>(dx0), static_cast<void*>(dy), static_cast<void*>(dw),
                    static_cast<void*>(dx_ref), static_cast<void*>(dx_r)})
      CK(cudaFree(p));
  }

  // Aliasing contract (matching rmsnorm): exact in-place (x == y && ldx == ldy, ldx >= n) is safe for all n on
  // single-CTA k_norm_add and must not take spread, adjacent disjoint slices in one buffer (both x < y and y < x)
  // take spread cleanly, and the n = 1024 partial-overlap check below verifies that the disjoint guard rejects
  // shifted overlap in either direction without taking spread (within the single-CTA cached prefix, n <= 4096).
  {
    bool alias_ok = true;
    for (const int n : {4100, 6656, 8192}) {
      for (const int R : {1, 8, 16}) {
        seed("gemma4_norm_add_alias", n, R);
        Vec y = randv(size_t(R) * n, 12.0), w = randv(size_t(n), 0.5);
        for (double& v : y) v = float(v);
        for (double& v : w) v = float(v);
        Vec want(y.size()), normed(static_cast<size_t>(n));
        for (int r = 0; r < R; ++r) {
          ops::rmsnorm(&y[size_t(r) * n], w.data(), n, 1e-6, 1.0, normed.data());
          for (int c = 0; c < n; ++c)
            want[size_t(r) * n + c] = (y[size_t(r) * n + c] + normed[size_t(c)]) * double(float(s));
        }
        float *dx_sep = up(y), *dy_sep = up(y), *dx_inplace = up(y), *dw = up(w);
        norm_add(dx_sep, n, dy_sep, n, dw, 1.f, 1e-6f, ds, R, n, 0);
        norm_add(dx_inplace, n, dx_inplace, n, dw, 1.f, 1e-6f, ds, R, n, 0);
        const auto bits_sep = download_u32(dx_sep, y.size());
        const auto bits_in = download_u32(dx_inplace, y.size());
        const double err = relative_error(down(dx_inplace, y.size()), want);
        if (bits_in != bits_sep || !(err <= 1e-5)) {
          alias_ok = false;
          std::printf("  FAIL norm_add in-place x==y (n=%d R=%d err=%.2e)\n", n, R, err);
        }
        const size_t cnt = y.size();
        float* dbuf = dev<float>(2 * cnt);
        CK(cuda_copy(dbuf, dy_sep, cnt * sizeof(float), cudaMemcpyDeviceToDevice));
        CK(cuda_copy(dbuf + cnt, dy_sep, cnt * sizeof(float), cudaMemcpyDeviceToDevice));
        norm_add(dbuf, n, dbuf + cnt, n, dw, 1.f, 1e-6f, ds, R, n, 0);
        if (download_u32(dbuf, cnt) != bits_sep) {
          alias_ok = false;
          std::printf("  FAIL norm_add adjacent disjoint x<y (n=%d R=%d)\n", n, R);
        }
        CK(cuda_copy(dbuf, dy_sep, cnt * sizeof(float), cudaMemcpyDeviceToDevice));
        CK(cuda_copy(dbuf + cnt, dy_sep, cnt * sizeof(float), cudaMemcpyDeviceToDevice));
        norm_add(dbuf + cnt, n, dbuf, n, dw, 1.f, 1e-6f, ds, R, n, 0);
        if (download_u32(dbuf + cnt, cnt) != bits_sep) {
          alias_ok = false;
          std::printf("  FAIL norm_add adjacent disjoint y<x (n=%d R=%d)\n", n, R);
        }
        for (void* p : {static_cast<void*>(dx_sep), static_cast<void*>(dy_sep), static_cast<void*>(dx_inplace),
                        static_cast<void*>(dw), static_cast<void*>(dbuf)})
          CK(cudaFree(p));
      }
    }
    // Verify the disjoint guard rejects shifted partial overlap in both directions (n = 1024 <= 4096 cached prefix).
    {
      const int n = 1024, shift = 256;
      seed("gemma4_norm_add_partial_overlap", n, shift);
      Vec buf = randv(size_t(n + shift), 8.0), w = randv(size_t(n), 0.5);
      for (double& v : buf) v = float(v);
      for (double& v : w) v = float(v);
      float *dw = up(w), *dbuf = dev<float>(buf.size());
      float *dx_ref = up(Vec(buf.begin(), buf.begin() + n)),
            *dy_ref = up(Vec(buf.begin() + shift, buf.begin() + shift + n));
      norm_add(dx_ref, n, dy_ref, n, dw, 0.f, 1e-6f, ds, 1, n, 0);
      CK(cuda_copy(dbuf, as_f32(buf).data(), buf.size() * sizeof(float), cudaMemcpyHostToDevice));
      norm_add(dbuf, n, dbuf + shift, n, dw, 0.f, 1e-6f, ds, 1, n, 0);
      if (download_u32(dbuf, size_t(n)) != download_u32(dx_ref, size_t(n))) {
        alias_ok = false;
        std::printf("  FAIL norm_add partial overlap x<y\n");
      }
      CK(cuda_copy(dx_ref, as_f32(Vec(buf.begin() + shift, buf.begin() + shift + n)).data(), size_t(n) * sizeof(float),
                   cudaMemcpyHostToDevice));
      CK(cuda_copy(dy_ref, as_f32(Vec(buf.begin(), buf.begin() + n)).data(), size_t(n) * sizeof(float),
                   cudaMemcpyHostToDevice));
      norm_add(dx_ref, n, dy_ref, n, dw, 0.f, 1e-6f, ds, 1, n, 0);
      CK(cuda_copy(dbuf, as_f32(buf).data(), buf.size() * sizeof(float), cudaMemcpyHostToDevice));
      norm_add(dbuf + shift, n, dbuf, n, dw, 0.f, 1e-6f, ds, 1, n, 0);
      if (download_u32(dbuf + shift, size_t(n)) != download_u32(dx_ref, size_t(n))) {
        alias_ok = false;
        std::printf("  FAIL norm_add partial overlap y<x\n");
      }
      for (void* p : {static_cast<void*>(dw), static_cast<void*>(dbuf), static_cast<void*>(dx_ref),
                      static_cast<void*>(dy_ref)})
        CK(cudaFree(p));
    }
    std::printf("  %-4s %-48s\n", alias_ok ? "ok" : "FAIL", "norm_add aliasing (x==y, adjacent, partial)");
    g_fail += !alias_ok;
  }

  // Unaligned pointer and non-multiple-of-4 stride fallbacks (k_norm_add_spread<1>, k_norm_add<1>, k_norm_add<2>)
  // match aligned VEC=4 bit-for-bit across spread (R <= 16) and single-CTA (R > 16).
  for (const int n : {4100, 6656, 8704}) {
    constexpr int RMax = 17;
    const int ldx_odd = n + 3, ldy_odd = n + 5;
    const int ldx_even = n + 2, ldy_even = n + 2;
    seed("gemma4_norm_add_unaligned", n, RMax);
    Vec x0 = randv(size_t(RMax) * n, 4.0), y = randv(size_t(RMax) * n, 25.0), w = randv(size_t(n), 0.5);
    for (double& v : x0) v = float(v);
    for (double& v : y) v = float(v);
    for (double& v : w) v = float(v);
    float *dx_al = up(x0), *dy_al = up(y), *dw_al = up(w);
    norm_add(dx_al, n, dy_al, n, dw_al, 1.f, 1e-6f, ds, RMax, n, 0);
    const auto bits_al = download_u32(dx_al, x0.size());
    bool ok = true;

    Vec x_pad(size_t(RMax) * ldx_odd + 1, 0.0), y_pad(size_t(RMax) * ldy_odd + 1, 0.0), w_pad(size_t(n) + 1, 0.0);
    for (int r = 0; r < RMax; ++r) {
      std::copy_n(&x0[size_t(r) * n], n, &x_pad[1 + size_t(r) * ldx_odd]);
      std::copy_n(&y[size_t(r) * n], n, &y_pad[1 + size_t(r) * ldy_odd]);
    }
    std::copy_n(w.data(), n, &w_pad[1]);
    float *dx_u = dev<float>(x_pad.size()), *dy_u = up(y_pad), *dw_u = up(w_pad);
    for (const int R : {1, 8, 16, 17}) {
      CK(cuda_copy(dx_u, as_f32(x_pad).data(), x_pad.size() * sizeof(float), cudaMemcpyHostToDevice));
      norm_add(dx_u + 1, ldx_odd, dy_u + 1, ldy_odd, dw_u + 1, 1.f, 1e-6f, ds, R, n, 0);
      const auto got_u = download_u32(dx_u + 1, size_t(R) * ldx_odd);
      for (int r = 0; r < R; ++r) {
        if (!std::equal(got_u.begin() + ptrdiff_t(size_t(r) * ldx_odd),
                        got_u.begin() + ptrdiff_t(size_t(r) * ldx_odd + n),
                        bits_al.begin() + ptrdiff_t(size_t(r) * n))) {
          ok = false;
          std::printf("  FAIL norm_add unaligned VEC=1 (n=%d R=%d row=%d)\n", n, R, r);
          break;
        }
      }
    }

    Vec x_e(size_t(RMax) * ldx_even + 2, 0.0), y_e(size_t(RMax) * ldy_even + 2, 0.0), w_e(size_t(n) + 2, 0.0);
    for (int r = 0; r < RMax; ++r) {
      std::copy_n(&x0[size_t(r) * n], n, &x_e[2 + size_t(r) * ldx_even]);
      std::copy_n(&y[size_t(r) * n], n, &y_e[2 + size_t(r) * ldy_even]);
    }
    std::copy_n(w.data(), n, &w_e[2]);
    float *dx_e = up(x_e), *dy_e = up(y_e), *dw_e = up(w_e);
    norm_add(dx_e + 2, ldx_even, dy_e + 2, ldy_even, dw_e + 2, 1.f, 1e-6f, ds, RMax, n, 0);
    const auto got_e = download_u32(dx_e + 2, size_t(RMax) * ldx_even);
    for (int r = 0; r < RMax; ++r) {
      if (!std::equal(got_e.begin() + ptrdiff_t(size_t(r) * ldx_even),
                      got_e.begin() + ptrdiff_t(size_t(r) * ldx_even + n),
                      bits_al.begin() + ptrdiff_t(size_t(r) * n))) {
        ok = false;
        std::printf("  FAIL norm_add 8-byte aligned VEC=2 (n=%d row=%d)\n", n, r);
        break;
      }
    }
    char label[96];
    std::snprintf(label, sizeof label, "norm_add unaligned/VEC2 fallback 0-ULP (n=%d)", n);
    std::printf("  %-4s %-48s\n", ok ? "ok" : "FAIL", label);
    g_fail += !ok;
    for (void* p : {static_cast<void*>(dx_al), static_cast<void*>(dy_al), static_cast<void*>(dw_al),
                    static_cast<void*>(dx_u), static_cast<void*>(dy_u), static_cast<void*>(dw_u),
                    static_cast<void*>(dx_e), static_cast<void*>(dy_e), static_cast<void*>(dw_e)})
      CK(cudaFree(p));
  }

  // Active PDL Rule 5 verification (write_late -> norm_add(Launch) and chained norm_add -> rmsnorm_split(q8=true)):
  // fails immediately if x, y, or scale is read ahead of pdl_wait() or if norm_add / k_rmsnorm_q8 races on x.
  expect_dependents_start_early();
  {
    KernelOptions ko_plain = opts(TL), ko_pdl = opts(TL);
    ko_plain.pdl = false;
    ko_pdl.pdl = true;
    cudaStream_t lst = late_stream();
    auto clear_q8 = [](const Scratch& sc, int R, int H) {
      const size_t cnt = size_t(R) * size_t(H);
      CK(cudaMemset(sc.q8, 0xA5, cnt));
      CK(cudaMemset(sc.q8_scale, 0xA5, (cnt / 32) * sizeof(float)));
      if (R <= 16) CK(cudaMemset(sc.q8_sums, 0xA5, (cnt / 16) * sizeof(float)));
    };

    // (a) Muse Glimmer 1.5 exact width H = 6656 at R in {1, 8, 17}:
    //     - write_late(x, y, scale) -> norm_add(L_pdl) (k_norm_add_spread<4> for R=1,8; k_norm_add<4,8> for R=17)
    //     - chained write_late(x, y, scale) -> norm_add(L_pdl) -> rmsnorm_split(q8=true, L_pdl) (no sync between)
    //     - direct write_late(x) -> rmsnorm_split(q8=true, L_pdl) (k_rmsnorm_q8<None,4> / k_rmsnorm<float,Q8,4>)
    constexpr int H = 6656, kMaxR = 17;
    seed("gemma4_norm_add_pdl", H, kMaxR);
    Vec x0 = randv(size_t(kMaxR) * H, 4.0), y = randv(size_t(kMaxR) * H, 25.0);
    Vec pw = randv(static_cast<size_t>(H), 0.5), nw = randv(static_cast<size_t>(H), 0.4);
    for (double& v : x0) v = float(v);
    for (double& v : y) v = float(v);
    for (double& v : pw) v = float(v);
    for (double& v : nw) v = float(v);

    float *dx0 = up(x0), *dy = up(y), *dpw = up(pw), *dnw = up(nw);
    float *dx_ref = dev<float>(x0.size()), *dx_plain = dev<float>(x0.size());
    float *dx_live = dev<float>(x0.size()), *dy_live = dev<float>(y.size()), *ds_live = dev<float>(1);
    const size_t sc_bytes = scratch_bytes(kMaxR, H, false, false);
    auto* sc_mem = dev<uint8_t>(sc_bytes);
    const Scratch sc = scratch_in(sc_mem, sc_bytes, kMaxR, H, false, false);
    Launch L_plain = TL, L_late = TL;
    L_plain.scratch = &sc;
    L_plain.opt = &ko_plain;
    L_late.st = lst;
    L_late.scratch = &sc;
    L_late.opt = &ko_pdl;

    bool ok_pdl = true;
    for (const int R : {1, 8, 17}) {
      const size_t cnt = size_t(R) * H;
      const size_t bytes = cnt * sizeof(float);
      for (const bool scaled : {false, true}) {
        const float* sc_ref = scaled ? ds : nullptr;
        // Non-PDL stream + Launch reference
        CK(cuda_copy(dx_ref, dx0, bytes, cudaMemcpyDeviceToDevice));
        clear_q8(sc, R, H);
        norm_add(dx_ref, H, dy, H, dpw, 1.f, 1e-6f, sc_ref, R, H, 0);
        const auto ref_x = download_u32(dx_ref, cnt);
        rmsnorm_split(dx_ref, H, dnw, 0.f, 1e-6f, R, H, L_plain, true);
        const Q8Rows ref_q8 = q8_rows_of(sc, 0, R, H, R <= 16);

        // Non-PDL Launch overload matches stream overload at 0 ULP
        CK(cuda_copy(dx_plain, dx0, bytes, cudaMemcpyDeviceToDevice));
        norm_add(dx_plain, H, dy, H, dpw, 1.f, 1e-6f, sc_ref, R, H, L_plain);
        if (download_u32(dx_plain, cnt) != ref_x) {
          ok_pdl = false;
          std::printf("  FAIL norm_add Launch(pdl=0) != stream (H=%d R=%d scaled=%d)\n", H, R, int(scaled));
        }

        // write_late(x, y[, scale]) -> norm_add(L_late) -> rmsnorm_split(q8=true, L_late)
        clear_q8(sc, R, H);
        const LateSpan spans[3] = {{dx_live, dx0, bytes}, {dy_live, dy, bytes}, {ds_live, ds, sizeof(float)}};
        write_late(spans, scaled ? 3 : 2, lst);
        norm_add(dx_live, H, dy_live, H, dpw, 1.f, 1e-6f, scaled ? ds_live : nullptr, R, H, L_late);
        rmsnorm_split(dx_live, H, dnw, 0.f, 1e-6f, R, H, L_late, true);
        const auto got_x = download_u32(dx_live, cnt);
        const Q8Rows got_q8 = q8_rows_of(sc, 0, R, H, R <= 16);
        if (got_x != ref_x || !(got_q8 == ref_q8)) {
          ok_pdl = false;
          std::printf("  FAIL write_late -> norm_add -> rmsnorm_split(q8) (H=%d R=%d scaled=%d)\n", H, R, int(scaled));
        }
      }

      // Direct write_late(x) -> rmsnorm_split(q8=true, L_late)
      clear_q8(sc, R, H);
      rmsnorm_split(dx0, H, dnw, 1.f, 1e-6f, R, H, L_plain, true);
      const Q8Rows want_q8 = q8_rows_of(sc, 0, R, H, R <= 16);
      clear_q8(sc, R, H);
      const LateSpan x_span{dx_live, dx0, bytes};
      write_late(&x_span, 1, lst);
      rmsnorm_split(dx_live, H, dnw, 1.f, 1e-6f, R, H, L_late, true);
      if (!(q8_rows_of(sc, 0, R, H, R <= 16) == want_q8)) {
        ok_pdl = false;
        std::printf("  FAIL write_late -> rmsnorm_split(q8) (H=%d R=%d)\n", H, R);
      }
    }

    // (b) Fallback PDL paths: unaligned k_norm_add_spread<1> (R=8) & k_norm_add<1> (R=17),
    //     VEC=2 k_norm_add<2> (H=6658, R=17), single-CTA H=512 (R=8), and in-place x==y (H=6656, R=8).
    {
      // Unaligned +1 float offset (H=6656, ldx=H+3, ldy=H+5)
      const int ldx_u = H + 3, ldy_u = H + 5;
      Vec xu(size_t(kMaxR) * ldx_u + 1, 0.0), yu(size_t(kMaxR) * ldy_u + 1, 0.0), wu(static_cast<size_t>(H) + 1, 0.0);
      for (int r = 0; r < kMaxR; ++r) {
        std::copy_n(&x0[size_t(r) * H], H, &xu[1 + size_t(r) * ldx_u]);
        std::copy_n(&y[size_t(r) * H], H, &yu[1 + size_t(r) * ldy_u]);
      }
      std::copy_n(pw.data(), H, &wu[1]);
      float *dxu_src = up(xu), *dyu_src = up(yu), *dwu = up(wu);
      float *dxu_ref = dev<float>(xu.size()), *dxu_live = dev<float>(xu.size()), *dyu_live = dev<float>(yu.size());
      for (const int R : {8, 17}) {
        const size_t x_cnt = size_t(R) * ldx_u, y_cnt = size_t(R) * ldy_u;
        CK(cuda_copy(dxu_ref + 1, dxu_src + 1, x_cnt * sizeof(float), cudaMemcpyDeviceToDevice));
        norm_add(dxu_ref + 1, ldx_u, dyu_src + 1, ldy_u, dwu + 1, 1.f, 1e-6f, ds, R, H, 0);
        const auto ref_u = download_u32(dxu_ref + 1, x_cnt);
        const LateSpan spans[3] = {{dxu_live + 1, dxu_src + 1, x_cnt * sizeof(float)},
                                   {dyu_live + 1, dyu_src + 1, y_cnt * sizeof(float)},
                                   {ds_live, ds, sizeof(float)}};
        write_late(spans, 3, lst);
        norm_add(dxu_live + 1, ldx_u, dyu_live + 1, ldy_u, dwu + 1, 1.f, 1e-6f, ds_live, R, H, L_late);
        if (download_u32(dxu_live + 1, x_cnt) != ref_u) {
          ok_pdl = false;
          std::printf("  FAIL write_late -> norm_add unaligned VEC=1 (R=%d)\n", R);
        }
      }
      for (void* p : {static_cast<void*>(dxu_src), static_cast<void*>(dyu_src), static_cast<void*>(dwu),
                      static_cast<void*>(dxu_ref), static_cast<void*>(dxu_live), static_cast<void*>(dyu_live)})
        CK(cudaFree(p));

      // Single-CTA H=512 (R=8, VEC=4) and in-place x==y (H=6656, R=8, VEC=4)
      {
        const int n512 = 512, r8 = 8;
        const size_t c512 = size_t(r8) * n512;
        CK(cuda_copy(dx_ref, dx0, c512 * sizeof(float), cudaMemcpyDeviceToDevice));
        norm_add(dx_ref, n512, dy, n512, dpw, 0.f, 1e-6f, ds, r8, n512, 0);
        const auto ref_512 = download_u32(dx_ref, c512);
        const LateSpan sp512[3] = {{dx_live, dx0, c512 * sizeof(float)},
                                   {dy_live, dy, c512 * sizeof(float)},
                                   {ds_live, ds, sizeof(float)}};
        write_late(sp512, 3, lst);
        norm_add(dx_live, n512, dy_live, n512, dpw, 0.f, 1e-6f, ds_live, r8, n512, L_late);
        if (download_u32(dx_live, c512) != ref_512) {
          ok_pdl = false;
          std::printf("  FAIL write_late -> norm_add single-CTA (n=512 R=8)\n");
        }

        const size_t c_in = size_t(r8) * H;
        CK(cuda_copy(dx_ref, dx0, c_in * sizeof(float), cudaMemcpyDeviceToDevice));
        norm_add(dx_ref, H, dx_ref, H, dpw, 1.f, 1e-6f, ds, r8, H, 0);
        const auto ref_in = download_u32(dx_ref, c_in);
        const LateSpan sp_in[2] = {{dx_live, dx0, c_in * sizeof(float)}, {ds_live, ds, sizeof(float)}};
        write_late(sp_in, 2, lst);
        norm_add(dx_live, H, dx_live, H, dpw, 1.f, 1e-6f, ds_live, r8, H, L_late);
        if (download_u32(dx_live, c_in) != ref_in) {
          ok_pdl = false;
          std::printf("  FAIL write_late -> norm_add in-place x==y (H=6656 R=8)\n");
        }
      }

      // Single-CTA VEC=2 (H=6658, R=17)
      {
        const int h2 = 6658, r17 = 17;
        seed("gemma4_norm_add_pdl_vec2", h2, r17);
        Vec x2 = randv(size_t(r17) * h2, 3.0), y2 = randv(size_t(r17) * h2, 20.0), w2 = randv(static_cast<size_t>(h2), 0.5);
        for (double& v : x2) v = float(v);
        for (double& v : y2) v = float(v);
        for (double& v : w2) v = float(v);
        float *dx2_s = up(x2), *dy2_s = up(y2), *dw2 = up(w2);
        float *dx2_r = up(x2), *dx2_l = dev<float>(x2.size()), *dy2_l = dev<float>(y2.size());
        norm_add(dx2_r, h2, dy2_s, h2, dw2, 1.f, 1e-6f, ds, r17, h2, 0);
        const auto ref_2 = download_u32(dx2_r, x2.size());
        const LateSpan sp2[3] = {{dx2_l, dx2_s, x2.size() * sizeof(float)},
                                 {dy2_l, dy2_s, y2.size() * sizeof(float)},
                                 {ds_live, ds, sizeof(float)}};
        write_late(sp2, 3, lst);
        norm_add(dx2_l, h2, dy2_l, h2, dw2, 1.f, 1e-6f, ds_live, r17, h2, L_late);
        if (download_u32(dx2_l, x2.size()) != ref_2) {
          ok_pdl = false;
          std::printf("  FAIL write_late -> norm_add VEC=2 (H=%d R=%d)\n", h2, r17);
        }
        for (void* p : {static_cast<void*>(dx2_s), static_cast<void*>(dy2_s), static_cast<void*>(dw2),
                        static_cast<void*>(dx2_r), static_cast<void*>(dx2_l), static_cast<void*>(dy2_l)})
          CK(cudaFree(p));
      }
    }

    std::printf("  %-4s %-48s\n", ok_pdl ? "ok" : "FAIL",
                "norm_add + rmsnorm_split(q8) PDL write_late 0-ULP (H=6656)");
    g_fail += !ok_pdl;
    for (void* p : {static_cast<void*>(dx0), static_cast<void*>(dy), static_cast<void*>(dpw), static_cast<void*>(dnw),
                    static_cast<void*>(dx_ref), static_cast<void*>(dx_plain), static_cast<void*>(dx_live),
                    static_cast<void*>(dy_live), static_cast<void*>(ds_live), static_cast<void*>(sc_mem)})
      CK(cudaFree(p));
  }
  CK(cudaFree(ds));
}

// Fused sandwich-norm (norm_add_rmsnorm_split) vs float64 ops::rmsnorm (Gate 1), vs unfused norm_add + rmsnorm_split
// (0-ULP bit-exact, Gate 2), and row-count independence R > 1 vs R = 1 (Gate 4), across H in {256, 2048, 2560, 2816,
// 4096, 5120, 6656, 8192, 8704} (covering kNormCache = 16 boundary and post-cache tail, and the rows of Gemma 4 E4B
// and 26B-A4B, which a one-row round takes in the one launch where its GPU's table says: sandwich_q8_takes), R in {1,
// 4, 8, 16, 37}, offset in {0, 1}, q8 in {false, true}, bf16 in {false, true}, and scale in {null, 1.0, != 1.0}.
void norm_add_rmsnorm_split_case() {
  auto download_u32 = [](const float* p, size_t count) {
    CK(cudaDeviceSynchronize());
    std::vector<uint32_t> out(count);
    CK(cuda_copy(out.data(), p, count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    return out;
  };
  auto download_q8 = [](const Scratch& sc, int rows, int H) {
    CK(cudaDeviceSynchronize());
    Q8Rows r;
    r.q.resize(size_t(rows) * H);
    r.d.resize(size_t(rows) * H / 32);
    CK(cuda_copy(r.q.data(), sc.q8, r.q.size(), cudaMemcpyDeviceToHost));
    CK(cuda_copy(r.d.data(), sc.q8_scale, r.d.size() * sizeof(float), cudaMemcpyDeviceToHost));
    if (rows <= 16) {
      r.sums.resize(size_t(rows) * H / 16);
      CK(cuda_copy(r.sums.data(), sc.q8_sums, r.sums.size() * sizeof(float), cudaMemcpyDeviceToHost));
    }
    return r;
  };
  auto download_u16 = [](const bf16* p, size_t count) {
    CK(cudaDeviceSynchronize());
    std::vector<uint16_t> out(count);
    CK(cuda_copy(out.data(), p, count * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    return out;
  };

  float* ds_one = up(Vec{1.0});
  float* ds_val = up(Vec{0.6182});
  const float* scales[3] = {nullptr, ds_one, ds_val};
  const double scale_d[3] = {1.0, 1.0, double(float(0.6182))};

  for (const int H : {256, 2048, 2560, 2816, 4096, 4128, 5120, 6656, 8192, 8704}) {
    for (const int R : {1, 4, 8, 16, 37}) {
      seed("norm_add_rmsnorm_split", H, R);
      Vec x0 = randv(size_t(R) * H, 4.0), y = randv(size_t(R) * H, 30.0);
      Vec pw = randv(H, 0.5), nw = randv(H, 0.4);
      for (double& v : x0) v = float(v);
      for (double& v : y) v = float(v);
      for (double& v : pw) v = float(v);
      for (double& v : nw) v = float(v);

      float *dx0 = up(x0), *dx_ref = dev<float>(x0.size()), *dx_got = dev<float>(x0.size());
      float *dx_1 = dev<float>(size_t(H)), *dy = up(y), *dpw = up(pw), *dnw = up(nw);
      float *d_also_ref = dev<float>(x0.size()), *d_also_got = dev<float>(x0.size()), *d_also_1 = dev<float>(size_t(H));

      const int sc_rows = std::max(R, 16);
      const size_t sc_bf16_bytes = scratch_bytes(sc_rows, H, false, false);
      const size_t sc_f32_bytes = scratch_bytes(sc_rows, H, false, true);
      auto* sc_bf16_mem = dev<uint8_t>(sc_bf16_bytes);
      auto* sc_f32_mem = dev<uint8_t>(sc_f32_bytes);
      const Scratch sc_bf16 = scratch_in(sc_bf16_mem, sc_bf16_bytes, sc_rows, H, false, false);
      const Scratch sc_f32 = scratch_in(sc_f32_mem, sc_f32_bytes, sc_rows, H, false, true);

      bool all_exact = true, all_f64 = true, all_row1 = true;
      double worst_x_err = 0.0, worst_n_err = 0.0;

      for (const float off : {0.0f, 1.0f}) {
        const float post_eps = off == 1.0f ? 1e-8f : 1e-6f;
        const float next_eps = 1e-6f;
        for (int sm = 0; sm < 3; ++sm) {
          Vec want_x(x0.size()), want_n(x0.size());
          Vec tmp(static_cast<size_t>(H));
          for (int r = 0; r < R; ++r) {
            ops::rmsnorm(&y[size_t(r) * H], pw.data(), H, double(post_eps), double(off), tmp.data());
            for (int c = 0; c < H; ++c)
              want_x[size_t(r) * H + c] = (x0[size_t(r) * H + c] + tmp[size_t(c)]) * scale_d[sm];
            ops::rmsnorm(&want_x[size_t(r) * H], nw.data(), H, double(next_eps), double(off), &want_n[size_t(r) * H]);
          }

          struct Mode {
            bool q8;
            bool bf16;
          };
          const Mode modes[3] = {{true, false}, {false, true}, {false, false}};
          for (const Mode mode : modes) {
            const bool f32_stage = !mode.q8 && !mode.bf16 && R > 16;
            // Exercise both also == nullptr (production path) and also != nullptr (side float32 rows).
            const bool use_also = (mode.q8 && sm == 2) || (!mode.q8 && !mode.bf16 && R <= 16);
            const Scratch& sc = f32_stage ? sc_f32 : sc_bf16;
            Launch L = TL;
            L.scratch = &sc;

            // Unfused reference: norm_add followed by rmsnorm_split.
            CK(cuda_copy(dx_ref, dx0, x0.size() * sizeof(float), cudaMemcpyDeviceToDevice));
            CK(cudaMemset(d_also_ref, 0x5A, x0.size() * sizeof(float)));
            norm_add(dx_ref, H, dy, H, dpw, off, post_eps, scales[sm], R, H, 0);
            rmsnorm_split(dx_ref, H, dnw, off, next_eps, R, H, L, mode.q8, use_also ? d_also_ref : nullptr);

            const std::vector<uint32_t> ref_x = download_u32(dx_ref, x0.size());
            const std::vector<uint32_t> ref_also = use_also ? download_u32(d_also_ref, x0.size()) : std::vector<uint32_t>{};
            Q8Rows ref_q8;
            std::vector<uint16_t> ref_p0, ref_p1, ref_p2, ref_abuf;
            std::vector<uint32_t> ref_af32;
            if (mode.q8) {
              ref_q8 = download_q8(sc, R, H);
            } else if (R <= 16) {
              ref_p0 = download_u16(sc.plane(0, R, H, "ref"), x0.size());
              ref_p1 = download_u16(sc.plane(1, R, H, "ref"), x0.size());
              ref_p2 = download_u16(sc.plane(2, R, H, "ref"), x0.size());
            } else if (mode.bf16) {
              ref_abuf = download_u16(sc.abuf, x0.size());
            } else {
              ref_af32 = download_u32(sc.af32, x0.size());
            }

            // Poison destination buffers before fused launch.
            CK(cuda_copy(dx_got, dx0, x0.size() * sizeof(float), cudaMemcpyDeviceToDevice));
            CK(cudaMemset(d_also_got, 0xA5, x0.size() * sizeof(float)));
            if (mode.q8) {
              CK(cudaMemset(sc.q8, 0xA5, x0.size()));
              CK(cudaMemset(sc.q8_scale, 0xA5, (x0.size() / 32) * sizeof(float)));
              if (R <= 16) CK(cudaMemset(sc.q8_sums, 0xA5, (x0.size() / 16) * sizeof(float)));
            } else if (R <= 16) {
              CK(cudaMemset(sc.plane(0, R, H, "clr"), 0xA5, x0.size() * sizeof(bf16)));
              CK(cudaMemset(sc.plane(1, R, H, "clr"), 0xA5, x0.size() * sizeof(bf16)));
              CK(cudaMemset(sc.plane(2, R, H, "clr"), 0xA5, x0.size() * sizeof(bf16)));
            } else if (mode.bf16) {
              CK(cudaMemset(sc.abuf, 0xA5, x0.size() * sizeof(bf16)));
            } else {
              CK(cudaMemset(sc.af32, 0xA5, x0.size() * sizeof(float)));
            }

            // Fused kernel launch.
            norm_add_rmsnorm_split(dx_got, H, dy, H, dpw, off, post_eps, scales[sm], dnw, off, next_eps, R, H, L,
                                   mode.q8, use_also ? d_also_got : nullptr);

            const std::vector<uint32_t> got_x = download_u32(dx_got, x0.size());
            bool exact = (got_x == ref_x);
            if (use_also) exact = exact && (download_u32(d_also_got, x0.size()) == ref_also);

            Q8Rows got_q8;
            std::vector<uint16_t> got_p0, got_p1, got_p2, got_abuf;
            std::vector<uint32_t> got_af32;
            if (mode.q8) {
              got_q8 = download_q8(sc, R, H);
              exact = exact && (got_q8 == ref_q8);
            } else if (R <= 16) {
              got_p0 = download_u16(sc.plane(0, R, H, "got"), x0.size());
              got_p1 = download_u16(sc.plane(1, R, H, "got"), x0.size());
              got_p2 = download_u16(sc.plane(2, R, H, "got"), x0.size());
              exact = exact && (got_p0 == ref_p0) && (got_p1 == ref_p1) && (got_p2 == ref_p2);
              // Also verify hi_only=true (NVFP4 decode path): matches plane 0 bit-for-bit and leaves planes 1 & 2 untouched.
              if (mode.bf16) {
                CK(cuda_copy(dx_got, dx0, x0.size() * sizeof(float), cudaMemcpyDeviceToDevice));
                CK(cudaMemset(sc.plane(0, R, H, "clr"), 0xA5, x0.size() * sizeof(bf16)));
                CK(cudaMemset(sc.plane(1, R, H, "clr"), 0xA5, x0.size() * sizeof(bf16)));
                CK(cudaMemset(sc.plane(2, R, H, "clr"), 0xA5, x0.size() * sizeof(bf16)));
                norm_add_rmsnorm_split(dx_got, H, dy, H, dpw, off, post_eps, scales[sm], dnw, off, next_eps, R, H, L,
                                       false, use_also ? d_also_got : nullptr, /*hi_only=*/true);
                const auto hi_p0 = download_u16(sc.plane(0, R, H, "hi"), x0.size());
                const auto hi_p1 = download_u16(sc.plane(1, R, H, "hi"), x0.size());
                const auto hi_p2 = download_u16(sc.plane(2, R, H, "hi"), x0.size());
                const bool untouched = std::all_of(hi_p1.begin(), hi_p1.end(), [](uint16_t v) { return v == 0xA5A5u; }) &&
                                       std::all_of(hi_p2.begin(), hi_p2.end(), [](uint16_t v) { return v == 0xA5A5u; });
                exact = exact && (download_u32(dx_got, x0.size()) == ref_x) && (hi_p0 == ref_p0) && untouched;
              }
            } else if (mode.bf16) {
              got_abuf = download_u16(sc.abuf, x0.size());
              exact = exact && (got_abuf == ref_abuf);
            } else {
              got_af32 = download_u32(sc.af32, x0.size());
              exact = exact && (got_af32 == ref_af32);
            }
            if (!exact) {
              all_exact = false;
              std::printf("  FAIL norm_add_rmsnorm_split bit-exact mismatch (H=%d R=%d off=%.0f sm=%d q8=%d bf16=%d)\n",
                          H, R, off, sm, int(mode.q8), int(mode.bf16));
            }

            // Gate 1: check against float64 reference.
            const double x_err = relative_error(down(dx_got, x0.size()), want_x);
            worst_x_err = std::max(worst_x_err, x_err);
            double n_err = 0.0;
            double n_tol = 1e-5;
            if (mode.q8) {
              if (use_also) {
                const Vec also_v = down(d_also_got, x0.size());
                n_err = relative_error(also_v, want_n);
                if (R <= 16 && !(got_q8 == reference_round_q8(also_v, H))) all_f64 = false;
              } else {
                // Dequantize q8 rows and check against float64 reference (1/127 quantization step).
                Vec deq(x0.size());
                const int units = H / 32;
                for (int r = 0; r < R; ++r) {
                  for (int grp = 0; grp < units; ++grp) {
                    const double dg = double(got_q8.d[size_t(r) * units + grp]);
                    for (int lane = 0; lane < 32; ++lane) {
                      int q_idx = 32 * grp + lane;
                      if (R <= 16) {
                        const int span = grp >> 5, in_span = std::min(32, units - (span << 5));
                        q_idx = (span << 10) + (lane >> 4) * 16 * in_span + 16 * (grp & 31) + (lane & 15);
                      }
                      deq[size_t(r) * H + 32 * grp + lane] = double(got_q8.q[size_t(r) * H + q_idx]) * dg;
                    }
                  }
                }
                n_err = relative_error(deq, want_n);
                n_tol = 2e-2;
              }
            } else if (R <= 16) {
              Vec recon(x0.size());
              for (size_t i = 0; i < x0.size(); ++i)
                recon[i] = from_bf16(got_p0[i]) + from_bf16(got_p1[i]) + from_bf16(got_p2[i]);
              n_err = relative_error(recon, want_n);
            } else if (mode.bf16) {
              Vec got_b16(x0.size());
              for (size_t i = 0; i < x0.size(); ++i) got_b16[i] = from_bf16(got_abuf[i]);
              n_err = relative_error(got_b16, want_n);
              n_tol = 1e-2;  // bf16 rounding error (~2^-8)
            } else {
              n_err = relative_error(down(sc.af32, x0.size()), want_n);
            }
            if (n_tol <= 1e-5) worst_n_err = std::max(worst_n_err, n_err);
            if (!(x_err <= 1e-5 && n_err <= n_tol)) {
              all_f64 = false;
              std::printf("  FAIL norm_add_rmsnorm_split f64 (H=%d R=%d off=%.0f sm=%d q8=%d bf16=%d x=%.2e n=%.2e)\n",
                          H, R, off, sm, int(mode.q8), int(mode.bf16), x_err, n_err);
            }

            // Gate 4: row 0 at R > 1 matches a 1-row call bit-for-bit.
            if (R > 1 && sm == 2) {
              Launch L1 = TL;
              L1.scratch = &sc_bf16;
              const bool need_also1 = use_also || f32_stage;
              CK(cuda_copy(dx_1, dx0, size_t(H) * sizeof(float), cudaMemcpyDeviceToDevice));
              CK(cudaMemset(d_also_1, 0xA5, size_t(H) * sizeof(float)));
              norm_add_rmsnorm_split(dx_1, H, dy, H, dpw, off, post_eps, scales[sm], dnw, off, next_eps, 1, H, L1,
                                     mode.q8, need_also1 ? d_also_1 : nullptr);
              const std::vector<uint32_t> x1 = download_u32(dx_1, size_t(H));
              bool row1 = std::equal(x1.begin(), x1.end(), got_x.begin());
              if (use_also) {
                const std::vector<uint32_t> a1 = download_u32(d_also_1, size_t(H));
                row1 = row1 && std::equal(a1.begin(), a1.end(), ref_also.begin());
              } else if (f32_stage) {
                const std::vector<uint32_t> a1 = download_u32(d_also_1, size_t(H));
                row1 = row1 && std::equal(a1.begin(), a1.end(), got_af32.begin());
              }
              if (R <= 16 && mode.q8) {
                const Q8Rows q1 = download_q8(sc_bf16, 1, H);
                row1 = row1 && std::equal(q1.q.begin(), q1.q.end(), got_q8.q.begin()) &&
                       std::memcmp(q1.d.data(), got_q8.d.data(), q1.d.size() * sizeof(float)) == 0 &&
                       std::memcmp(q1.sums.data(), got_q8.sums.data(), q1.sums.size() * sizeof(float)) == 0;
              } else if (R <= 16 && !mode.q8) {
                const auto p0_1 = download_u16(sc_bf16.plane(0, 1, H, "r1"), size_t(H));
                const auto p1_1 = download_u16(sc_bf16.plane(1, 1, H, "r1"), size_t(H));
                const auto p2_1 = download_u16(sc_bf16.plane(2, 1, H, "r1"), size_t(H));
                row1 = row1 && std::equal(p0_1.begin(), p0_1.end(), got_p0.begin()) &&
                       std::equal(p1_1.begin(), p1_1.end(), got_p1.begin()) &&
                       std::equal(p2_1.begin(), p2_1.end(), got_p2.begin());
              }
              if (!row1) {
                all_row1 = false;
                std::printf("  FAIL norm_add_rmsnorm_split Gate 4 row0 vs R=1 (H=%d R=%d off=%.0f q8=%d bf16=%d)\n",
                            H, R, off, int(mode.q8), int(mode.bf16));
              }
            }
          }
        }
      }

      const bool ok = all_exact && all_f64 && all_row1;
      std::printf("  %-4s norm_add_rmsnorm_split (H=%4d, R=%2d)        max f64 err x=%.2e n=%.2e\n", ok ? "ok" : "FAIL",
                  H, R, worst_x_err, worst_n_err);
      g_fail += !ok;

      for (void* p : {static_cast<void*>(dx0), static_cast<void*>(dx_ref), static_cast<void*>(dx_got),
                      static_cast<void*>(dx_1), static_cast<void*>(dy), static_cast<void*>(dpw),
                      static_cast<void*>(dnw), static_cast<void*>(d_also_ref), static_cast<void*>(d_also_got),
                      static_cast<void*>(d_also_1), static_cast<void*>(sc_bf16_mem), static_cast<void*>(sc_f32_mem)})
        CK(cudaFree(p));
    }
  }

  // Non-trivial strides (ldx > H, ldy > H), mixed offsets (0.0 vs 1.0), and PDL launch flag at Muse 30B width H=6656.
  {
    const int H = 6656, R = 5, ldx = H + 11, ldy = H + 7;
    seed("norm_add_rmsnorm_split_strided", H, R);
    Vec x0 = randv(size_t(R) * ldx, 3.0), y = randv(size_t(R) * ldy, 20.0);
    Vec pw = randv(H, 0.5), nw = randv(H, 0.4);
    for (double& v : x0) v = float(v);
    for (double& v : y) v = float(v);
    for (double& v : pw) v = float(v);
    for (double& v : nw) v = float(v);
    float *dx_ref = up(x0), *dx_got = up(x0), *dy = up(y), *dpw = up(pw), *dnw = up(nw);
    const size_t sc_bytes = scratch_bytes(16, H, false, false);
    auto* sc_mem = dev<uint8_t>(sc_bytes);
    const Scratch sc = scratch_in(sc_mem, sc_bytes, 16, H, false, false);
    KernelOptions ko = opts(TL);
    ko.pdl = true;
    Launch L = TL;
    L.scratch = &sc;
    L.opt = &ko;
    norm_add(dx_ref, ldx, dy, ldy, dpw, 0.f, 1e-8f, ds_val, R, H, 0);
    rmsnorm_split(dx_ref, ldx, dnw, 1.f, 1e-6f, R, H, L, true);
    const std::vector<uint32_t> ref_x = download_u32(dx_ref, x0.size());
    const Q8Rows ref_q8 = download_q8(sc, R, H);
    CK(cudaMemset(sc.q8, 0xA5, size_t(R) * H));
    norm_add_rmsnorm_split(dx_got, ldx, dy, ldy, dpw, 0.f, 1e-8f, ds_val, dnw, 1.f, 1e-6f, R, H, L, true);
    const bool ok = (download_u32(dx_got, x0.size()) == ref_x) && (download_q8(sc, R, H) == ref_q8);
    std::printf("  %-4s %-48s\n", ok ? "ok" : "FAIL", "norm_add_rmsnorm_split strided + mixed offset + pdl (H=6656)");
    g_fail += !ok;
    for (void* p : {static_cast<void*>(dx_ref), static_cast<void*>(dx_got), static_cast<void*>(dy),
                    static_cast<void*>(dpw), static_cast<void*>(dnw), static_cast<void*>(sc_mem)})
      CK(cudaFree(p));
  }

  // Non-multiple-of-4 / odd widths (scalar & float2 tail checks), partial 512-block VEC=4 tail (H=4100), and partial
  // Q8 tail stripe past 8192 (H=8224): bit-identical to unfused norm_add + rmsnorm_split and R=1 vs R=16 (Gate 2 & 4).
  for (const int H : {257, 4098, 4100, 6658, 8224}) {
    const int R = 16;
    const bool test_q8 = (H % 32 == 0);
    seed("norm_add_rmsnorm_split_tail_widths", H, R);
    Vec x0 = randv(size_t(R) * H, 3.0), y = randv(size_t(R) * H, 20.0);
    Vec pw = randv(H, 0.5), nw = randv(H, 0.4);
    for (double& v : x0) v = float(v);
    for (double& v : y) v = float(v);
    for (double& v : pw) v = float(v);
    for (double& v : nw) v = float(v);
    float *dx_ref = up(x0), *dx_got = up(x0), *dx_1 = up(Vec(x0.begin(), x0.begin() + H));
    float *dy = up(y), *dpw = up(pw), *dnw = up(nw);
    const int k_max = ((H + 31) / 32) * 32;
    const size_t sc_bytes = scratch_bytes(16, k_max, false, false);
    auto* sc_mem = dev<uint8_t>(sc_bytes);
    const Scratch sc = scratch_in(sc_mem, sc_bytes, 16, k_max, false, false);
    Launch L = TL;
    L.scratch = &sc;
    bool ok = true;
    for (const bool q8 : (test_q8 ? std::initializer_list<bool>{false, true} : std::initializer_list<bool>{false})) {
      CK(cuda_copy(dx_ref, as_f32(x0).data(), x0.size() * sizeof(float), cudaMemcpyHostToDevice));
      CK(cuda_copy(dx_got, as_f32(x0).data(), x0.size() * sizeof(float), cudaMemcpyHostToDevice));
      CK(cuda_copy(dx_1, as_f32(x0).data(), size_t(H) * sizeof(float), cudaMemcpyHostToDevice));
      norm_add(dx_ref, H, dy, H, dpw, 0.f, 1e-6f, ds_val, R, H, 0);
      rmsnorm_split(dx_ref, H, dnw, 1.f, 1e-6f, R, H, L, q8);
      const auto ref_x = download_u32(dx_ref, x0.size());
      Q8Rows ref_q8;
      std::vector<uint16_t> ref_p0, ref_p1, ref_p2;
      if (q8) {
        ref_q8 = download_q8(sc, R, H);
        CK(cudaMemset(sc.q8, 0xA5, x0.size()));
      } else {
        ref_p0 = download_u16(sc.plane(0, R, H, "rp0"), x0.size());
        ref_p1 = download_u16(sc.plane(1, R, H, "rp1"), x0.size());
        ref_p2 = download_u16(sc.plane(2, R, H, "rp2"), x0.size());
        CK(cudaMemset(sc.plane(0, R, H, "clr"), 0xA5, x0.size() * sizeof(bf16)));
        CK(cudaMemset(sc.plane(1, R, H, "clr"), 0xA5, x0.size() * sizeof(bf16)));
        CK(cudaMemset(sc.plane(2, R, H, "clr"), 0xA5, x0.size() * sizeof(bf16)));
      }
      norm_add_rmsnorm_split(dx_got, H, dy, H, dpw, 0.f, 1e-6f, ds_val, dnw, 1.f, 1e-6f, R, H, L, q8);
      const auto got_x = download_u32(dx_got, x0.size());
      ok = ok && (got_x == ref_x);
      if (q8) ok = ok && (download_q8(sc, R, H) == ref_q8);
      else
        ok = ok && (download_u16(sc.plane(0, R, H, "gp0"), x0.size()) == ref_p0) &&
             (download_u16(sc.plane(1, R, H, "gp1"), x0.size()) == ref_p1) &&
             (download_u16(sc.plane(2, R, H, "gp2"), x0.size()) == ref_p2);
      // Gate 4: R = 1 row 0 matches R = 16 row 0 bit-for-bit.
      norm_add_rmsnorm_split(dx_1, H, dy, H, dpw, 0.f, 1e-6f, ds_val, dnw, 1.f, 1e-6f, 1, H, L, q8);
      const auto x1 = download_u32(dx_1, size_t(H));
      ok = ok && std::equal(x1.begin(), x1.end(), got_x.begin());
    }
    char label[96];
    std::snprintf(label, sizeof label, "norm_add_rmsnorm_split unaligned/tail width (H=%d)", H);
    std::printf("  %-4s %-48s\n", ok ? "ok" : "FAIL", label);
    g_fail += !ok;
    for (void* p : {static_cast<void*>(dx_ref), static_cast<void*>(dx_got), static_cast<void*>(dx_1),
                    static_cast<void*>(dy), static_cast<void*>(dpw), static_cast<void*>(dnw),
                    static_cast<void*>(sc_mem)})
      CK(cudaFree(p));
  }

  // Adversarial rounded-product check (also=null, 3-plane bf16 split): verifies rms_value<true> prevents FMA
  // contraction of next_norm product with the first bf16 subtraction (matching norm_add + rmsnorm_split bit-for-bit).
  {
    const int H = 32;
    Vec x0(H, 0.0), y(H, 0.0), pw(H, 0.0), nw(H, 0.0);
    x0[0] = 1.0 + std::ldexp(1.0, -23);
    nw[0] = 1.0 + std::ldexp(1.0, -22);
    float *dx_ref = up(x0), *dx_got = up(x0), *dy = up(y), *dpw = up(pw), *dnw = up(nw), *d_gen = dev<float>(H);
    const size_t sc_bytes = scratch_bytes(16, H, false, false);
    auto* sc_mem = dev<uint8_t>(sc_bytes);
    const Scratch sc = scratch_in(sc_mem, sc_bytes, 16, H, false, false);
    Launch L = TL;
    L.scratch = &sc;
    norm_add(dx_ref, H, dy, H, dpw, 0.f, 1e-6f, nullptr, 1, H, 0);
    rmsnorm(dx_ref, H, dnw, 0.f, 31.f / 32.f, d_gen, H, 1, H, 0);
    rmsnorm_split(dx_ref, H, dnw, 0.f, 31.f / 32.f, 1, H, L, false);
    const Vec gen = down(d_gen, H);
    const auto rp0 = download_u16(sc.plane(0, 1, H, "rp"), H);
    const auto rp1 = download_u16(sc.plane(1, 1, H, "rp"), H);
    const auto rp2 = download_u16(sc.plane(2, 1, H, "rp"), H);
    CK(cudaMemset(sc.plane(0, 1, H, "clr"), 0xA5, size_t(H) * sizeof(bf16)));
    CK(cudaMemset(sc.plane(1, 1, H, "clr"), 0xA5, size_t(H) * sizeof(bf16)));
    CK(cudaMemset(sc.plane(2, 1, H, "clr"), 0xA5, size_t(H) * sizeof(bf16)));
    norm_add_rmsnorm_split(dx_got, H, dy, H, dpw, 0.f, 1e-6f, nullptr, dnw, 0.f, 31.f / 32.f, 1, H, L, false);
    const auto gp0 = download_u16(sc.plane(0, 1, H, "gp"), H);
    const auto gp1 = download_u16(sc.plane(1, 1, H, "gp"), H);
    const auto gp2 = download_u16(sc.plane(2, 1, H, "gp"), H);
    const double three = 3 * std::ldexp(1.0, -23);
    const bool witness = gen[0] == 1.0 + three;
    const bool rounded = !witness || (from_bf16(gp0[0]) == 1.0 && from_bf16(gp1[0]) == three && gp2[0] == 0);
    const bool ok = (gp0 == rp0) && (gp1 == rp1) && (gp2 == rp2) && rounded;
    std::printf("  %-4s %-48s\n", ok ? "ok" : "FAIL", "norm_add_rmsnorm_split rounded product 3-plane split");
    g_fail += !ok;
    for (void* p : {static_cast<void*>(dx_ref), static_cast<void*>(dx_got), static_cast<void*>(dy),
                    static_cast<void*>(dpw), static_cast<void*>(dnw), static_cast<void*>(d_gen),
                    static_cast<void*>(sc_mem)})
      CK(cudaFree(p));
  }

  // Wide-hidden and partial-512-block VEC=4 tail coverage across all four NormStages (HiOnly, Split3, F32, Q8)
  // with every combination of scale (null / non-null) and also (null / non-null), against float64 and unfused 0-ULP.
  for (const int H : {4100, 4128, 6656, 8192}) {
    const bool has_q8 = (H % 32 == 0);
    const int k_max = ((H + 31) / 32) * 32;
    constexpr int RPass = 17, RRound = 8;
    seed("norm_add_rmsnorm_split_vec4_stages", H);
    Vec x0 = randv(size_t(RPass) * H, 4.0), y = randv(size_t(RPass) * H, 25.0);
    Vec pw = randv(size_t(H), 0.5), nw = randv(size_t(H), 0.4);
    for (double& v : x0) v = float(v);
    for (double& v : y) v = float(v);
    for (double& v : pw) v = float(v);
    for (double& v : nw) v = float(v);

    float *dx0 = up(x0), *dx_ref = dev<float>(x0.size()), *dx_got = dev<float>(x0.size());
    float *dy = up(y), *dpw = up(pw), *dnw = up(nw);
    float *d_also_ref = dev<float>(x0.size()), *d_also_got = dev<float>(x0.size());
    const size_t sc_bf16_bytes = scratch_bytes(RPass, k_max, false, false);
    const size_t sc_f32_bytes = scratch_bytes(RPass, k_max, false, true);
    auto* sc_bf16_mem = dev<uint8_t>(sc_bf16_bytes);
    auto* sc_f32_mem = dev<uint8_t>(sc_f32_bytes);
    const Scratch sc_bf16 = scratch_in(sc_bf16_mem, sc_bf16_bytes, RPass, k_max, false, false);
    const Scratch sc_f32 = scratch_in(sc_f32_mem, sc_f32_bytes, RPass, k_max, false, true);

    struct StageCase {
      int R;
      bool q8;
      bool f32;
      bool hi_only;
    };
    const StageCase cases[] = {
        {RRound, false, false, false},  // Split3
        {RRound, false, false, true},   // HiOnly (round plane 0)
        {RPass, false, false, false},   // HiOnly (pass abuf)
        {RPass, false, true, false},    // F32 (pass af32)
        {RRound, true, false, false},   // Q8 (round layout)
        {RPass, true, false, false},    // Q8 (pass layout)
    };

    bool ok = true;
    double worst_x = 0.0, worst_n = 0.0;
    for (const StageCase scase : cases) {
      if (scase.q8 && !has_q8) continue;
      const int R = scase.R;
      const size_t cnt = size_t(R) * H;
      const Scratch& sc = scase.f32 ? sc_f32 : sc_bf16;
      Launch L = TL;
      L.scratch = &sc;

      for (const bool scaled : {false, true}) {
        const float* sc_ptr = scaled ? ds_val : nullptr;
        const double sc_d = scaled ? scale_d[2] : 1.0;
        Vec want_x(cnt), want_n(cnt), tmp(static_cast<size_t>(H));
        for (int r = 0; r < R; ++r) {
          ops::rmsnorm(&y[size_t(r) * H], pw.data(), H, 1e-6, 1.0, tmp.data());
          for (int c = 0; c < H; ++c) want_x[size_t(r) * H + c] = (x0[size_t(r) * H + c] + tmp[size_t(c)]) * sc_d;
          ops::rmsnorm(&want_x[size_t(r) * H], nw.data(), H, 1e-6, 0.0, &want_n[size_t(r) * H]);
        }

        for (const bool use_also : {false, true}) {
          CK(cuda_copy(dx_ref, dx0, cnt * sizeof(float), cudaMemcpyDeviceToDevice));
          CK(cudaMemset(d_also_ref, 0x5A, cnt * sizeof(float)));
          norm_add(dx_ref, H, dy, H, dpw, 1.f, 1e-6f, sc_ptr, R, H, 0);
          rmsnorm_split(dx_ref, H, dnw, 0.f, 1e-6f, R, H, L, scase.q8, use_also ? d_also_ref : nullptr,
                        scase.hi_only);

          const auto ref_x = download_u32(dx_ref, cnt);
          const auto ref_also = use_also ? download_u32(d_also_ref, cnt) : std::vector<uint32_t>{};
          Q8Rows ref_q8;
          std::vector<uint16_t> ref_p0, ref_p1, ref_p2, ref_abuf;
          std::vector<uint32_t> ref_af32;
          if (scase.q8) {
            ref_q8 = download_q8(sc, R, H);
          } else if (R <= 16) {
            ref_p0 = download_u16(sc.plane(0, R, H, "ref"), cnt);
            if (!scase.hi_only) {
              ref_p1 = download_u16(sc.plane(1, R, H, "ref"), cnt);
              ref_p2 = download_u16(sc.plane(2, R, H, "ref"), cnt);
            }
          } else if (scase.f32) {
            ref_af32 = download_u32(sc.af32, cnt);
          } else {
            ref_abuf = download_u16(sc.abuf, cnt);
          }

          CK(cuda_copy(dx_got, dx0, cnt * sizeof(float), cudaMemcpyDeviceToDevice));
          CK(cudaMemset(d_also_got, 0xA5, cnt * sizeof(float)));
          if (scase.q8) {
            CK(cudaMemset(sc.q8, 0xA5, cnt));
            CK(cudaMemset(sc.q8_scale, 0xA5, (cnt / 32) * sizeof(float)));
            if (R <= 16) CK(cudaMemset(sc.q8_sums, 0xA5, (cnt / 16) * sizeof(float)));
          } else if (R <= 16) {
            CK(cudaMemset(sc.plane(0, R, H, "clr"), 0xA5, cnt * sizeof(bf16)));
            CK(cudaMemset(sc.plane(1, R, H, "clr"), 0xA5, cnt * sizeof(bf16)));
            CK(cudaMemset(sc.plane(2, R, H, "clr"), 0xA5, cnt * sizeof(bf16)));
          } else if (scase.f32) {
            CK(cudaMemset(sc.af32, 0xA5, cnt * sizeof(float)));
          } else {
            CK(cudaMemset(sc.abuf, 0xA5, cnt * sizeof(bf16)));
          }

          norm_add_rmsnorm_split(dx_got, H, dy, H, dpw, 1.f, 1e-6f, sc_ptr, dnw, 0.f, 1e-6f, R, H, L, scase.q8,
                                 use_also ? d_also_got : nullptr, scase.hi_only);

          bool exact = (download_u32(dx_got, cnt) == ref_x);
          if (use_also) exact = exact && (download_u32(d_also_got, cnt) == ref_also);

          const double x_err = relative_error(down(dx_got, cnt), want_x);
          worst_x = std::max(worst_x, x_err);
          double n_err = 0.0, n_tol = 1e-5;
          if (scase.q8) {
            const Q8Rows got_q8 = download_q8(sc, R, H);
            exact = exact && (got_q8 == ref_q8);
            if (use_also) {
              n_err = relative_error(down(d_also_got, cnt), want_n);
            } else {
              Vec deq(cnt);
              const int units = H / 32;
              for (int r = 0; r < R; ++r) {
                for (int grp = 0; grp < units; ++grp) {
                  const double dg = double(got_q8.d[size_t(r) * units + grp]);
                  for (int lane = 0; lane < 32; ++lane) {
                    int q_idx = 32 * grp + lane;
                    if (R <= 16) {
                      const int span = grp >> 5, in_span = std::min(32, units - (span << 5));
                      q_idx = (span << 10) + (lane >> 4) * 16 * in_span + 16 * (grp & 31) + (lane & 15);
                    }
                    deq[size_t(r) * H + 32 * grp + lane] = double(got_q8.q[size_t(r) * H + q_idx]) * dg;
                  }
                }
              }
              n_err = relative_error(deq, want_n);
              n_tol = 2e-2;
            }
          } else if (R <= 16) {
            const auto got_p0 = download_u16(sc.plane(0, R, H, "got"), cnt);
            const auto got_p1 = download_u16(sc.plane(1, R, H, "got"), cnt);
            const auto got_p2 = download_u16(sc.plane(2, R, H, "got"), cnt);
            exact = exact && (got_p0 == ref_p0);
            if (scase.hi_only) {
              const bool untouched =
                  std::all_of(got_p1.begin(), got_p1.end(), [](uint16_t v) { return v == 0xA5A5u; }) &&
                  std::all_of(got_p2.begin(), got_p2.end(), [](uint16_t v) { return v == 0xA5A5u; });
              exact = exact && untouched;
              Vec got_b16(cnt);
              for (size_t i = 0; i < cnt; ++i) got_b16[i] = from_bf16(got_p0[i]);
              n_err = relative_error(got_b16, want_n);
              n_tol = 1e-2;
            } else {
              exact = exact && (got_p1 == ref_p1) && (got_p2 == ref_p2);
              Vec recon(cnt);
              for (size_t i = 0; i < cnt; ++i)
                recon[i] = from_bf16(got_p0[i]) + from_bf16(got_p1[i]) + from_bf16(got_p2[i]);
              n_err = relative_error(recon, want_n);
            }
          } else if (scase.f32) {
            const auto got_af32 = download_u32(sc.af32, cnt);
            exact = exact && (got_af32 == ref_af32);
            n_err = relative_error(down(sc.af32, cnt), want_n);
          } else {
            const auto got_abuf = download_u16(sc.abuf, cnt);
            exact = exact && (got_abuf == ref_abuf);
            Vec got_b16(cnt);
            for (size_t i = 0; i < cnt; ++i) got_b16[i] = from_bf16(got_abuf[i]);
            n_err = relative_error(got_b16, want_n);
            n_tol = 1e-2;
          }
          if (use_also) {
            const double also_err = relative_error(down(d_also_got, cnt), want_n);
            worst_n = std::max(worst_n, also_err);
            if (!(also_err <= 1e-5)) exact = false;
          } else if (n_tol <= 1e-5) {
            worst_n = std::max(worst_n, n_err);
          }
          if (!exact || !(x_err <= 1e-5 && n_err <= n_tol)) {
            ok = false;
            std::printf("  FAIL norm_add_rmsnorm_split vec4 stage (H=%d R=%d q8=%d f32=%d hi=%d sc=%d also=%d)\n", H, R,
                        int(scase.q8), int(scase.f32), int(scase.hi_only), int(scaled), int(use_also));
          }
        }
      }
    }

    char label[96];
    std::snprintf(label, sizeof label, "norm_add_rmsnorm_split VEC4 stages (H=%d)", H);
    std::printf("  %-4s %-48s max f64 err x=%.2e n=%.2e\n", ok ? "ok" : "FAIL", label, worst_x, worst_n);
    g_fail += !ok;
    for (void* p : {static_cast<void*>(dx0), static_cast<void*>(dx_ref), static_cast<void*>(dx_got),
                    static_cast<void*>(dy), static_cast<void*>(dpw), static_cast<void*>(dnw),
                    static_cast<void*>(d_also_ref), static_cast<void*>(d_also_got), static_cast<void*>(sc_bf16_mem),
                    static_cast<void*>(sc_f32_mem)})
      CK(cudaFree(p));
  }

  {  // Where 8-bit staged rows take the one launch: any rows up to kSandwichQ8, a one-row round up to its GPU's width.
    const bool ok = sandwich_q8_takes(kSandwichQ8, 0, 0) && sandwich_q8_takes(kSandwichQ8, 37, 0) &&
                    sandwich_q8_takes(kSandwichQ8, 6, 2816) && !sandwich_q8_takes(kSandwichQ8 + 32, 0, 8192) &&
                    !sandwich_q8_takes(2816, 1, 0) && sandwich_q8_takes(2816, 1, 2816) &&
                    sandwich_q8_takes(2560, 1, 2816) && !sandwich_q8_takes(2560, 2, 2816) &&
                    !sandwich_q8_takes(2816, FLYX_MAX_ROWS, 2816) && !sandwich_q8_takes(3840, 1, 2816) &&
                    !sandwich_q8_takes(1040, 1, 2816) && !sandwich_q8_takes(2832, 1, 2816);
    std::printf("  %-4s %-48s\n", ok ? "ok" : "FAIL", "sandwich_q8_takes: a pass's width, one row's by its table");
    g_fail += !ok;
  }

  CK(cudaFree(ds_one));
  CK(cudaFree(ds_val));
}

// x *= s: each value the float32 product; on a Launch (lora_down's, launched after the kernel before it) the same.
void scale_rows_case() {
  const int n = 2560, rows = 7, ld = n + 5;
  seed("gemma4_scale_rows", n, rows);
  Vec x = randv(size_t(rows) * ld, 2.0);
  for (double& v : x) v = float(v);
  const float s = 50.5f;  // bf16(sqrt(2560))
  Vec want = x;
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < n; ++c) want[size_t(r) * ld + c] = double(float(x[size_t(r) * ld + c]) * s);
  float *dx = up(x), *dx_dependent = up(x);
  scale_rows(dx, ld, n, s, rows, 0);
  scale_rows(dx_dependent, ld, n, s, rows, TL);
  expect("scale_rows: the float32 products, the columns past n kept", down(dx, x.size()), want, 0);
  expect("scale_rows on a Launch (a dependent launch): the same", down(dx_dependent, x.size()), want, 0);
  CK(cudaFree(dx));
  CK(cudaFree(dx_dependent));
}

// act(gate) * up, both activations, against float64 (the float32 functions' error).
void glu_act_case() {
  const int I = 1536, rows = 3, ld = 2 * I + 8;
  seed("gemma4_glu_act", I, rows);
  const Vec gu = randv(size_t(rows) * ld, 3.0);
  float* dgu = up(gu);
  float* dout = dev<float>(size_t(rows) * I);
  for (const int act : {FLYX_MOE_SWIGLU, FLYX_MOE_GELU_TANH}) {
    Vec want(size_t(rows) * I);
    for (int r = 0; r < rows; ++r)
      for (int i = 0; i < I; ++i) {
        const double g = float(gu[size_t(r) * ld + i]), u = float(gu[size_t(r) * ld + I + i]);
        want[size_t(r) * I + i] = ops::glu_act(act, g) * u;
      }
    swiglu(dgu, ld, I, dout, I, rows, 0, act);
    expect(act == FLYX_MOE_GELU_TANH ? "GELU (tanh) gated rows" : "SiLU gated rows", down(dout, want.size()), want,
           2e-6);
  }
  CK(cudaFree(dgu));
  CK(cudaFree(dout));
}

// attn_prep as Gemma 4's layers run it.  global: q|k rows only (v is k's projection), proportional rotary of rot_dim
// over hd from its table, q and k normed with weights; sliding: q|k|v, plain rotary.  v normed without a weight at
// k's eps either way.  Positions near 10^5.
void prep_case(bool global) {
  const int nh = 4, nkv = global ? 1 : 2, hd = global ? 512 : 256, rot = global ? 128 : hd, R = 3;
  const double theta = global ? 1e6 : 1e4, eps = 1e-6;
  seed("gemma4_prep", global, nh, nkv, hd);
  const int ld = (nh + (global ? 1 : 2) * nkv) * hd, k_off = nh * hd, v_off = global ? k_off : (nh + nkv) * hd;
  const Vec qkv = randv(size_t(R) * ld, 2.0), qw = randv(hd, 0.3), kw = randv(hd, 0.3);
  std::vector<double> inv(size_t(hd / 2));  // the global layer's table, as its bind makes it
  if (global) ops::proportional_inv_freq(theta, hd, rot, inv.data());
  const int base = 100000;
  Vec want_q(size_t(R) * nh * hd), want_k(size_t(R) * nkv * hd), want_v(size_t(R) * nkv * hd);
  for (int r = 0; r < R; ++r) {
    for (int h = 0; h < nh + nkv; ++h) {
      const bool q = h < nh;
      const double* src = &qkv[size_t(r) * ld + (q ? 0 : k_off) + (q ? h : h - nh) * hd];
      Vec y(hd);
      ops::rmsnorm(src, q ? qw.data() : kw.data(), hd, eps, 0.0, y.data());
      if (global) ops::rope_proportional(y.data(), base + r, theta, hd, rot);
      else ops::rope(y.data(), base + r, theta, hd);
      std::copy(y.begin(), y.end(), q ? want_q.begin() + ptrdiff_t(r * nh + h) * hd
                                      : want_k.begin() + ptrdiff_t(r * nkv + h - nh) * hd);
    }
    for (int j = 0; j < nkv; ++j)
      ops::rmsnorm(&qkv[size_t(r) * ld + v_off + j * hd], nullptr, hd, eps, 0.0, &want_v[(size_t(r) * nkv + j) * hd]);
  }
  double* d_inv = nullptr;
  if (global) {
    d_inv = dev<double>(inv.size());
    CK(cuda_copy(d_inv, inv.data(), inv.size() * sizeof(double), cudaMemcpyHostToDevice));
  }
  float *d_qkv = up(qkv), *d_qw = up(qw), *d_kw = up(kw), *d_q = dev<float>(want_q.size());
  const size_t cells = size_t(base + R) * nkv * hd;
  kv16 *k16 = dev<kv16>(cells), *v16 = dev<kv16>(cells);
  DevParams P{};
  P.position = base;
  DevParams* dP = dev<DevParams>(1);
  CK(cuda_copy(dP, &P, sizeof(P), cudaMemcpyHostToDevice));
  KvRef kv{k16, v16, nullptr, nullptr};
  if (!global) rope_register(theta, hd);
  attn_prep(d_qkv, ld, 0, k_off, v_off, d_qw, d_kw, 0.f, float(eps), theta, hd, nh, nkv, hd, R, dP, kPosPosition,
            false, d_q, kv, 0, 0, nullptr, 0, MRoPE{}, nullptr, nullptr, float(eps), d_inv);
  const std::string what = global ? "global layer (proportional rotary, v from k)" : "sliding layer";
  expect(what + ": q", down(d_q, want_q.size()), want_q, 2e-6);
  auto cache = [&](const kv16* c) {
    std::vector<kv16> h(size_t(R) * nkv * hd);
    CK(cuda_copy(h.data(), c + size_t(base) * nkv * hd, h.size() * sizeof(kv16), cudaMemcpyDeviceToHost));
    Vec v(h.size());
    for (size_t i = 0; i < h.size(); ++i) v[i] = __half2float(h[i]);
    return v;
  };
  expect(what + ": k (binary16 cache)", cache(k16), want_k, 1e-3);
  expect(what + ": v normed without a weight (binary16 cache)", cache(v16), want_v, 1e-3);
  if (d_inv) CK(cudaFree(d_inv));
  for (void* p : {static_cast<void*>(d_qkv), static_cast<void*>(d_qw), static_cast<void*>(d_kw),
                  static_cast<void*>(d_q), static_cast<void*>(k16), static_cast<void*>(v16), static_cast<void*>(dP)})
    CK(cudaFree(p));
}

// Per-layer inputs (E2B, E4B): each of a row's layers' dim-wide slices normed alone, the table row times its scale
// added, the sum times the mix (ops::per_layer_input_row, on the float32 values the kernel takes); a row alone gives
// a pass's bits.
void per_layer_inputs_case() {
  const int rows = 5, layers = 3, dim = 256, W = layers * dim, ldy = W + 3, ldp = W;
  seed("gemma4_per_layer_inputs", rows, layers, dim);
  Vec y = randv(size_t(rows) * ldy, 3.0), t = randv(size_t(rows) * ldp, 1.0), w = randv(dim, 0.5);
  for (Vec* v : {&y, &t, &w})
    for (double& e : *v) e = float(e);
  const float ts = 16.f, mix = 0.70710677f, eps = 1e-6f;
  Vec want(size_t(rows) * ldp);
  for (int r = 0; r < rows; ++r)
    ops::per_layer_input_row(&y[size_t(r) * ldy], &t[size_t(r) * ldp], layers, dim, w.data(), 0.0, eps, ts, mix,
                             &want[size_t(r) * ldp]);
  float *dy = up(y), *dp = up(t), *dp1 = up(Vec(t.begin(), t.begin() + ldp)), *dw = up(w);
  per_layer_inputs(dy, ldy, dp, ldp, layers, dim, dw, 0.f, eps, ts, mix, rows, 0);
  per_layer_inputs(dy, ldy, dp1, ldp, layers, dim, dw, 0.f, eps, ts, mix, 1, 0);
  const Vec got = down(dp, want.size());
  expect("per_layer_inputs", got, want, 1e-5);
  expect("per_layer_inputs: a row alone, the same bits", down(dp1, size_t(ldp)), Vec(got.begin(), got.begin() + ldp),
         0);
  for (void* q : {static_cast<void*>(dy), static_cast<void*>(dp), static_cast<void*>(dp1), static_cast<void*>(dw)})
    CK(cudaFree(q));
}

// An MLP's per-layer gate: g = act(g) * p, GELU (tanh) and SiLU (ops::per_layer_gate).
void per_layer_gate_case() {
  const int rows = 6, dim = 256, ldg = 300, ldp = 1024;
  seed("gemma4_per_layer_gate", rows, dim);
  const Vec g = randv(size_t(rows) * ldg, 4.0), p = randv(size_t(rows) * ldp, 2.0);
  for (const int act : {FLYX_MOE_GELU_TANH, FLYX_MOE_SWIGLU}) {
    Vec want(g.size());
    for (size_t i = 0; i < g.size(); ++i) want[i] = float(g[i]);
    for (int r = 0; r < rows; ++r)
      for (int k = 0; k < dim; ++k) {
        const double v = float(g[size_t(r) * ldg + k]);
        want[size_t(r) * ldg + k] = ops::per_layer_gate(act, v, float(p[size_t(r) * ldp + k]));
      }
    float *dg = up(g), *dp = up(p);
    per_layer_gate(dg, ldg, dp, ldp, dim, act, rows, 0);
    expect(std::string("per_layer_gate ") + (act == FLYX_MOE_GELU_TANH ? "GELU (tanh)" : "SiLU") +
               ", the columns past dim kept",
           down(dg, want.size()), want, 1e-5);
    CK(cudaFree(dg));
    CK(cudaFree(dp));
  }
}

// The assistant's clustered head (E2B, E4B): its clusters' tokens in turn (ops::cluster_candidates), each scored
// against the bf16 head in float32, the chosen positions mapped back to tokens.
void cluster_head_case() {
  const int V = 512, H = 64, clusters_n = 16, top_k = 4, per = V / clusters_n, C = top_k * per;
  seed("gemma4_cluster_head", V, H, clusters_n);
  Vec head = randv(size_t(V) * H, 0.5), x = randv(H, 1.0);
  round_bf16(head);
  std::vector<int> order(V), clusters = {3, 11, 0, 7};
  for (int i = 0; i < V; ++i) order[size_t(i)] = (i * 37 + 5) % V;
  bf16* dh = up_bf16(head);
  float* dx = up(x);
  int *dorder = dev<int>(V), *dcl = dev<int>(top_k), *dcand = dev<int>(C), *dpos = dev<int>(3), *dids = dev<int>(3);
  float* dscore = dev<float>(C);
  CK(cuda_copy(dorder, order.data(), V * 4, cudaMemcpyHostToDevice));
  CK(cuda_copy(dcl, clusters.data(), top_k * 4, cudaMemcpyHostToDevice));
  cluster_candidates(dcl, top_k, dorder, per, dcand, 0);
  gather_logits(dh, H, dcand, C, dx, dscore, 0);
  std::vector<int> cand(C), want_cand(C), pos = {5, 0, C - 1}, ids(3);
  CK(cuda_copy(cand.data(), dcand, C * 4, cudaMemcpyDeviceToHost));
  ops::cluster_candidates(clusters.data(), top_k, order.data(), per, want_cand.data());
  CK(cuda_copy(dpos, pos.data(), 3 * 4, cudaMemcpyHostToDevice));
  map_ids(dpos, dcand, 3, dids, 0);
  CK(cuda_copy(ids.data(), dids, 3 * 4, cudaMemcpyDeviceToHost));
  bool same = cand == want_cand;
  Vec want(C);
  for (int c = 0; c < C; ++c) {
    double l = 0;
    for (int k = 0; k < H; ++k) l += head[size_t(cand[size_t(c)]) * H + k] * float(x[size_t(k)]);
    want[size_t(c)] = l;
  }
  for (int i = 0; i < 3; ++i) same = same && ids[size_t(i)] == cand[size_t(pos[size_t(i)])];
  std::printf("  %s cluster_candidates, map_ids: the clusters' tokens in turn\n", same ? "ok  " : "FAIL");
  if (!same) ++g_fail;
  expect("gather_logits", down(dscore, size_t(C)), want, 1e-5);
  for (void* q : {static_cast<void*>(dh), static_cast<void*>(dx), static_cast<void*>(dorder), static_cast<void*>(dcl),
                  static_cast<void*>(dcand), static_cast<void*>(dpos), static_cast<void*>(dids),
                  static_cast<void*>(dscore)})
    CK(cudaFree(q));
}

// moe_route as Gemma 4's router runs it (26B-A4B: the top 8 of 128 experts): a softmax over every expert, the top_k
// normalized, each weight times its expert's scale (expert_scale), against ops::moe_route; and moe_route_counted, a
// round's router with its count of each expert's rows, on the same rows: the experts, moe_route's weights bit for bit.
void moe_route_case() {
  const int R = 9, E = 128, top_k = 8;
  seed("gemma4_moe_route", R, E, top_k);
  Vec logits = randv(size_t(R) * E, 2.0), scale = randv(size_t(E), 0.5);
  for (double& v : logits) v = float(v);
  for (double& s : scale) s = float(std::exp(s));
  std::vector<int> want_i(size_t(R) * top_k);
  Vec want_w(size_t(R) * top_k);
  for (int r = 0; r < R; ++r)
    ops::moe_route(&logits[size_t(r) * E], nullptr, E, top_k, false, true, 0.0, 1.0, &want_i[size_t(r) * top_k],
                   &want_w[size_t(r) * top_k], scale.data());
  float *dl = up(logits), *ds = up(scale), *dw = dev<float>(want_w.size());
  int* di = dev<int>(want_i.size());
  moe_route(dl, nullptr, R, E, top_k, false, true, 0.f, 1.f, di, dw, TL, nullptr, false, ds);
  const bool same = down_i(di, want_i.size()) == want_i;
  std::printf("  %-4s %-48s\n", same ? "ok" : "FAIL", "moe_route times each expert's scale: the experts");
  g_fail += !same;
  expect("moe_route times each expert's scale: the weights", down(dw, want_w.size()), want_w, 1e-5);
  const Vec route_w = down(dw, want_w.size());
  std::vector<uint32_t> want_count(E, 0u);
  for (const int e : want_i) ++want_count[e];
  // (rows of one warp each; then one block for every row, which also groups the pairs by expert)
  for (const bool grouped : {false, true}) {
    float* dw2 = dev<float>(want_w.size());
    int* di2 = dev<int>(want_i.size());
    uint32_t* dc = dev<uint32_t>(E);
    CK(cudaMemset(dc, 0, size_t(E) * sizeof(uint32_t)));
    MoeScratch gsc{};
    gsc.pairs = dev<int>(want_i.size());
    gsc.tasks = dev<MoeTask>(want_i.size());
    gsc.n_tasks = dev<int>(1);
    const bool did = moe_route_counted(dl, nullptr, R, E, top_k, false, true, 0.f, 1.f, di2, dw2, dc, TL,
                                       grouped ? &gsc : nullptr, grouped ? 4 : 0, ds);
    std::vector<uint32_t> count(E);
    CK(cuda_copy(count.data(), dc, size_t(E) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    const bool ok = did == grouped && down_i(di2, want_i.size()) == want_i && down(dw2, want_w.size()) == route_w &&
                    count == want_count;
    std::printf("  %-4s %-48s\n", ok ? "ok" : "FAIL",
                grouped ? "moe_route_counted, grouped, with scales: moe_route's"
                        : "moe_route_counted with scales: moe_route's");
    g_fail += !ok;
    for (void* p : {static_cast<void*>(dw2), static_cast<void*>(di2), static_cast<void*>(dc),
                    static_cast<void*>(gsc.pairs), static_cast<void*>(gsc.tasks), static_cast<void*>(gsc.n_tasks)})
      CK(cudaFree(p));
  }
  for (void* p : {static_cast<void*>(dl), static_cast<void*>(ds), static_cast<void*>(dw), static_cast<void*>(di)})
    CK(cudaFree(p));
}

// The experts a case runs: bf16; GGML's Q8_0 with 8-bit inputs (FLYX_ACT_Q8); NVFP4 with gate and up over
// per-expert scales of their own, as GGML's NVFP4 experts store them, stacked under gate's as the bind stacks them.
enum class Experts { bf16, q8_0, nvfp4_apart };

// Random NVFP4 experts [E][N][K] as the kernels read them (ExpertMat q and s; rs is the caller's): e2m1 codes and an
// e4m3 scale near 1 for each 16 values; their values in float64, without rs.
void nvfp4_experts(int E, int N, int K, ExpertMat* w, Vec* f64) {
  std::uniform_int_distribution<int> code_pair(0, 255), block_scale(0x30, 0x3F);  // e4m3 0.5 .. 1.875
  std::vector<uint8_t> q(size_t(E) * N * (K / 2)), s(size_t(E) * N * (K / 16));
  for (uint8_t& b : q) b = uint8_t(code_pair(rng));
  for (uint8_t& b : s) b = uint8_t(block_scale(rng));
  f64->resize(size_t(E) * N * K);
  for (size_t row = 0; row < size_t(E) * N; ++row)
    for (int k = 0; k < K; ++k) {
      const uint8_t pair = q[row * (K / 2) + k / 2];
      (*f64)[row * K + k] = ops::e2m1_to_double(uint8_t((k & 1) ? pair >> 4 : pair & 15)) *
                            ops::e4m3_to_double(s[row * (K / 16) + k / 16]);
    }
  auto upload = [](const std::vector<uint8_t>& h) {
    uint8_t* d = dev<uint8_t>(h.size());
    CK(cuda_copy(d, h.data(), h.size(), cudaMemcpyHostToDevice));
    return d;
  };
  w->q = upload(q);
  w->s = upload(s);
}

// Gemma 4's experts (26B-A4B's routing and activation at smaller widths) over R rows against float64, each GEMM on
// the inputs its kernels take (bf16 experts: float32 in a round of up to 16 rows, bf16 in a prefill pass of more;
// Q8_0: 8 bits; NVFP4: bf16): the routed weights from moe_route with the scales the bind gives it (each expert's,
// times up's over gate's where gate and up have scales of their own); GELU (tanh) of the gate times up
// (FLYX_MOE_GELU_TANH) in the gate|up GEMM's epilogue, moe_act_rows' bits on its raw rows (a bf16 experts' pass:
// moe_act_rows after moe_bf16_pass, against float64 alone); the down GEMM's weighted sum, each expert's product under
// its own scales.  Then each row alone (one-row calls: the rounds' kernels).  A round's rows are that row's bit for
// bit, and so are an NVFP4 pass's, which the tests' options (op_test.cu: moe_nvfp4=1) keep on the 16-row kernel.  A
// Q8_0 pass takes the 64-row prompt kernel under the tests' options (moe_mmq on), another order of the same sums: its
// activations are the row's within the float64 tolerance, and a second run of the pass under moe_mmq=0 (the wide
// kernel, a round's bits) gives the row's activations and outputs bit for bit.  A bf16 experts' pass
// (moe_bf16_pass: not a round's sums) is held to float64 alone.
void moe_case(Experts kind, int R) {
  const int E = 8, top_k = 2, H = 256, I = 192;
  seed("gemma4_moe", int(kind), R, E, top_k, H, I);
  const bool pass = R > FLYX_MAX_ROWS;
  const std::string tag = std::string(kind == Experts::bf16   ? "bf16"
                                      : kind == Experts::q8_0 ? "Q8_0 q8"
                                                              : "NVFP4, gate and up over scales apart") +
                          " R=" + std::to_string(R);
  ExpertMat w_gu{}, w_dn{};
  w_gu.n_experts = w_dn.n_experts = E;
  w_gu.N = 2 * I;
  w_dn.N = H;
  Vec gu, dn;  // [E][2 I][H] (an expert's gate rows, then its up rows) and [E][H][I], each expert under its own scales
  Vec up_over_gate(E, 1.0), routed_scale(E);  // up's scale over the one the stack holds it under; moe_route's scales
  Vec scale = randv(size_t(E), 0.5);          // the experts' own (Gemma 4's per-expert scale)
  for (double& s : scale) s = float(std::exp(s));
  for (int e = 0; e < E; ++e) routed_scale[size_t(e)] = scale[size_t(e)];
  double x_scale = 1.0;  // the rows' scale: the gate's values within GELU's bend
  if (kind == Experts::bf16) {
    gu = randv(size_t(E) * 2 * I * H, 0.1);
    dn = randv(size_t(E) * H * I, 0.1);
    round_bf16(gu);
    round_bf16(dn);
    w_gu.w = up_bf16(gu);
    w_dn.w = up_bf16(dn);
  } else if (kind == Experts::q8_0) {
    auto blocks = [&](int K, ExpertMat* w, Vec* f64) {
      const std::vector<uint8_t> raw = random_blocks(block_type(FLYX_DT_GGML_Q8_0), size_t(E) * w->N * (K / 32));
      f64->resize(size_t(E) * w->N * K);
      for (size_t i = 0; i < f64->size(); ++i) (*f64)[i] = ops::ggml::value(FLYX_DT_GGML_Q8_0, raw.data(), i);
      w->blk = up_blocks(FLYX_DT_GGML_Q8_0, raw, E * w->N);
      w->blk.q8 = true;
    };
    blocks(H, &w_gu, &gu);
    blocks(I, &w_dn, &dn);
    x_scale = 0.03;  // random blocks' values reach 16
  } else {
    nvfp4_experts(E, 2 * I, H, &w_gu, &gu);
    nvfp4_experts(E, H, I, &w_dn, &dn);  // down's scale is in expert_scale, as GGML's converter puts it
    const Vec lg = randv(size_t(E), 0.5), lu = randv(size_t(E), 0.5);
    std::vector<float> sg(static_cast<size_t>(E));
    for (int e = 0; e < E; ++e) {
      const float g = float(0.03 * std::exp(lg[size_t(e)])), u = float(0.03 * std::exp(lu[size_t(e)]));
      sg[size_t(e)] = g;
      up_over_gate[size_t(e)] = double(u) / double(g);
      routed_scale[size_t(e)] = float(scale[size_t(e)]) * (u / g);  // the bind's fold, in float32
      for (int n = 0; n < 2 * I; ++n)
        for (int k = 0; k < H; ++k) gu[(size_t(e) * 2 * I + n) * H + k] *= n < I ? g : u;
    }
    float* d_sg = dev<float>(sg.size());
    CK(cuda_copy(d_sg, sg.data(), sg.size() * sizeof(float), cudaMemcpyHostToDevice));
    w_gu.rs = d_sg;  // the stack of gate and up under gate's scales
  }
  Vec x = randv(size_t(R) * H, x_scale), logits = randv(size_t(R) * E, 1.0);
  for (double& v : x) v = float(v);
  for (double& v : logits) v = float(v);
  std::vector<int> eidx(size_t(R) * top_k);
  Vec ew(size_t(R) * top_k);
  for (int r = 0; r < R; ++r)
    ops::moe_route(&logits[size_t(r) * E], nullptr, E, top_k, false, true, 0.0, 1.0, &eidx[size_t(r) * top_k],
                   &ew[size_t(r) * top_k], scale.data());
  float *d_x = up(x), *d_logits = up(logits), *d_scale = up(routed_scale), *d_ew = dev<float>(ew.size());
  int* d_eidx = dev<int>(eidx.size());
  moe_route(d_logits, nullptr, R, E, top_k, false, true, 0.f, 1.f, d_eidx, d_ew, TL, nullptr, false, d_scale);
  const bool same_experts = down_i(d_eidx, eidx.size()) == eidx;
  std::printf("  %-4s experts' routing %s: float64's experts\n", same_experts ? "ok" : "FAIL", tag.c_str());
  g_fail += !same_experts;
  Vec want_ew(ew.size());
  for (size_t i = 0; i < ew.size(); ++i) want_ew[i] = ew[i] * up_over_gate[size_t(eidx[i])];
  expect("experts' routed weights, up's over gate's in them " + tag, down(d_ew, ew.size()), want_ew, 1e-5);

  // how the expert GEMMs take their rows: bf16 experts float32 in a round, bf16 in a pass; Q8_0 8 bits; NVFP4 bf16
  auto round_in = [&](double* row, int K) {
    if (kind == Experts::q8_0) round_q8_row(row, K);
    else if (kind == Experts::nvfp4_apart || pass)
      for (int i = 0; i < K; ++i) row[i] = ops::round_bf16(row[i]);
  };
  Vec want_gu(size_t(R) * top_k * 2 * I), want_act(size_t(R) * top_k * I);
  for (int slot = 0; slot < R * top_k; ++slot) {
    const int e = eidx[size_t(slot)];
    Vec xr(x.begin() + ptrdiff_t(slot / top_k) * H, x.begin() + ptrdiff_t(slot / top_k + 1) * H), g(size_t(2) * I);
    round_in(xr.data(), H);
    ops::linear_expert_f64(xr.data(), H, gu.data(), e, 2 * I, g.data());
    for (int i = 0; i < I; ++i) {
      const double up_held = g[size_t(I + i)] / up_over_gate[size_t(e)];  // under gate's scale, as the stack holds it
      want_gu[size_t(slot) * 2 * I + i] = g[size_t(i)];
      want_gu[size_t(slot) * 2 * I + I + i] = up_held;
      want_act[size_t(slot) * I + i] = ops::gelu_tanh(g[size_t(i)]) * up_held;
    }
  }
  const MoeScratch msc = moe_scratch(R, top_k, E, H, I);
  const MoeAct act{FLYX_MOE_GELU_TANH, 0.f, 0.f, nullptr};
  float* d_gu = dev<float>(want_gu.size());
  float* d_act_u = dev<float>(want_act.size());
  float* d_act = dev<float>(want_act.size());
  float* d_y = dev<float>(size_t(R) * H);
  moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, act, false, d_gu, 2 * I, &msc, TL);
  moe_act_rows(d_gu, 2 * I, I, act, d_eidx, d_act_u, I, R * top_k, 0);
  const int grouped = moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, act, true, d_act, I, &msc, TL);
  moe_down(d_act, I, w_dn, d_eidx, d_ew, R, top_k, H, I, d_y, H, false, &msc, TL, nullptr, grouped);
  const double tol = kind == Experts::q8_0 ? 5e-5 : 3e-5;
  const Vec got_act = down(d_act, want_act.size()), got_y = down(d_y, size_t(R) * H);
  expect("experts' gate|up " + tag, down(d_gu, want_gu.size()), want_gu, tol);
  expect("experts' GELU (tanh) of gate times up " + tag, got_act, want_act, tol);
  // A GEMM's epilogue against moe_act_rows on its raw rows.  A bf16 experts' pass has no such epilogue: moe_gate_up
  // runs moe_bf16_pass into down_buf, then moe_act_rows itself, the same bits by construction (the float64 check above
  // covers that activation).
  if (!(pass && kind == Experts::bf16))
    expect("experts' activation fused in the GEMM, as moe_act_rows' " + tag, got_act, down(d_act_u, want_act.size()),
           0);
  // the down GEMM on the activations it was given, rounded as it takes its rows: each expert's product under its own
  // scales, up's over gate's put back and the expert's scale in the routed weight
  Vec want_y(size_t(R) * H, 0.0), a(static_cast<size_t>(I)), y(static_cast<size_t>(H));
  for (int slot = 0; slot < R * top_k; ++slot) {
    const int e = eidx[size_t(slot)];
    std::copy_n(got_act.begin() + ptrdiff_t(slot) * I, I, a.begin());
    round_in(a.data(), I);
    ops::linear_expert_f64(a.data(), I, dn.data(), e, H, y.data());
    for (int c = 0; c < H; ++c)
      want_y[size_t(slot / top_k) * H + c] += ew[size_t(slot)] * up_over_gate[size_t(e)] * y[size_t(c)];
  }
  expect("experts' output " + tag, got_y, want_y, tol);
  if (R > 1 && !(pass && kind == Experts::bf16)) {
    float* d_a1 = dev<float>(size_t(top_k) * I);
    float* d_y1 = dev<float>(size_t(H));
    Vec act1(want_act.size()), y1(size_t(R) * H);
    for (int r = 0; r < R; ++r) {
      const int g1 = moe_gate_up(d_x + size_t(r) * H, H, w_gu, d_eidx + size_t(r) * top_k, 1, top_k, I, H, act, true,
                                 d_a1, I, &msc, TL);
      moe_down(d_a1, I, w_dn, d_eidx + size_t(r) * top_k, d_ew + size_t(r) * top_k, 1, top_k, H, I, d_y1, H, false,
               &msc, TL, nullptr, g1);
      const Vec a1 = down(d_a1, size_t(top_k) * I), o1 = down(d_y1, size_t(H));
      std::copy(a1.begin(), a1.end(), act1.begin() + ptrdiff_t(r) * top_k * I);
      std::copy(o1.begin(), o1.end(), y1.begin() + ptrdiff_t(r) * H);
    }
    // A pass of GGML blocks of an moe_mmq type takes the 64-row prompt kernel, whose sums are a round's within the
    // tolerance only (numerics.md); under moe_mmq=0 it takes the wide kernel, which keeps a round's bits.
    const bool prompt_kernel = pass && kind == Experts::q8_0 && opts(TL).moe_mmq;
    expect("experts' activation, each row alone " + tag, got_act, act1, prompt_kernel ? tol : 0);
    // The outputs only where the activations are the same bits: the down GEMM takes them in 8 bits, and a float32
    // step between the pass's activation and the row's can move a value a whole 8-bit step (the pass's output is
    // held to float64 on its own activations above).
    if (!prompt_kernel) {
      expect("experts' output, each row alone " + tag, got_y, y1, 0);
    } else {
      const KernelOptions* entry_opts = TL.opt;
      KernelOptions round_bits = opts(TL);
      round_bits.moe_mmq = false;
      TL.opt = &round_bits;
      const int gw = moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, act, true, d_act, I, &msc, TL);
      moe_down(d_act, I, w_dn, d_eidx, d_ew, R, top_k, H, I, d_y, H, false, &msc, TL, nullptr, gw);
      TL.opt = entry_opts;
      expect("experts' activation, each row alone, moe_mmq=0 " + tag, down(d_act, want_act.size()), act1, 0);
      expect("experts' output, each row alone, moe_mmq=0 " + tag, down(d_y, size_t(R) * H), y1, 0);
    }
    CK(cudaFree(d_a1));
    CK(cudaFree(d_y1));
  }
  free_scratch(msc);
  for (const void* p : std::initializer_list<const void*>{w_gu.w, w_dn.w, w_gu.q, w_gu.s, w_gu.rs, w_dn.q, w_dn.s,
                                                          w_gu.blk.data, w_gu.blk.scales, w_dn.blk.data,
                                                          w_dn.blk.scales})
    if (p) CK(cudaFree(const_cast<void*>(p)));
  for (void* p : std::initializer_list<void*>{d_x, d_logits, d_scale, d_ew, d_eidx, d_gu, d_act_u, d_act, d_y})
    CK(cudaFree(p));
}

}  // namespace

void test_gemma4() {
  std::printf("gemma4\n");
  per_layer_inputs_case();
  per_layer_gate_case();
  cluster_head_case();
  norm_add_case();
  norm_add_rmsnorm_split_case();
  scale_rows_case();
  glu_act_case();
  prep_case(true);
  prep_case(false);
  moe_route_case();
  for (const Experts kind : {Experts::bf16, Experts::q8_0, Experts::nvfp4_apart})
    for (const int R : {1, 8, 37}) moe_case(kind, R);
}

}  // namespace flyx::optest
