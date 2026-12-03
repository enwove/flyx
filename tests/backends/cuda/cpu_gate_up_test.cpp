// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/cpu_gate_up.h"
#include "backends/cuda/runtime/row_pool.h"

#include <charconv>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string_view>

namespace {
using namespace flyx::cuda;
struct Type {
  int dtype;
  const char* name;
};
constexpr Type types[] = {{FLYX_DT_GGML_IQ1_S, "IQ1_S"},     {FLYX_DT_GGML_IQ2_XXS, "IQ2_XXS"},
                          {FLYX_DT_GGML_IQ2_XS, "IQ2_XS"},   {FLYX_DT_GGML_IQ2_S, "IQ2_S"},
                          {FLYX_DT_GGML_IQ3_XXS, "IQ3_XXS"}, {FLYX_DT_GGML_Q4_K, "Q4_K"},
                          {FLYX_DT_GGML_Q8_0, "Q8_0"},       {FLYX_DT_NVFP4, "NVFP4"},
                          {FLYX_DT_GGML_NVFP4, "NVFP4 q8"}};
bool nvfp4_planes(int dtype) { return dtype == FLYX_DT_NVFP4 || dtype == FLYX_DT_GGML_NVFP4; }

size_t row_payload_bytes(int dtype, int k) {
  if (dtype == FLYX_DT_GGML_NVFP4) return size_t(k) / 2;
  if (dtype == FLYX_DT_GGML_Q8_0) return size_t(k);
  return size_t(k / 256) * cpu_gate_up_stride(dtype);
}
size_t row_scale_bytes(int dtype, int k) {
  if (dtype == FLYX_DT_GGML_NVFP4) return size_t(k) / 16;
  if (dtype == FLYX_DT_GGML_Q8_0) return size_t(k / 32) * 2;
  return size_t(k / 256) * cpu_gate_up_scale_bytes(dtype);
}

struct Fixture {
  std::vector<uint8_t> payload, scales;
  std::vector<int8_t> x;
  std::vector<float> dx, xf;
  size_t bytes, scale_bytes;
  CpuGateUpJob job;

  Fixture(int dtype, int k, int n, int rows, size_t experts, uint32_t seed)
      : bytes(size_t(n) * row_payload_bytes(dtype, k)), scale_bytes(size_t(n) * row_scale_bytes(dtype, k)) {
    std::mt19937 rng(seed);
    payload.resize(experts * bytes);
    scales.resize(experts * scale_bytes);
    x.resize(size_t(rows) * k);
    dx.resize(x.size() / 32);
    for (size_t i = 0; i < bytes; ++i) payload[i] = uint8_t(rng());
    if (nvfp4_planes(dtype)) {
      for (size_t i = 0; i < scale_bytes; ++i) scales[i] = uint8_t(rng());  // every e4m3 byte, 0x7F read as 480
    } else {
      for (size_t i = 0; i < scale_bytes / 2; ++i) {
        const uint16_t h = uint16_t((rng() & 0x8000) | (rng() % 0x7c00));  // signed finite halves, subnormals too
        std::memcpy(scales.data() + 2 * i, &h, 2);
      }
    }
    for (size_t e = 1; e < experts; ++e) {
      std::copy_n(payload.data(), bytes, payload.data() + e * bytes);
      std::copy_n(scales.data(), scale_bytes, scales.data() + e * scale_bytes);
    }
    // moe_stage_q8's range; Q8_0 and Q4_K kernels take any byte, -128 too.
    const int span = (dtype == FLYX_DT_GGML_Q8_0 || dtype == FLYX_DT_GGML_Q4_K) ? 256 : 255;
    for (auto& v : x) v = int8_t(int(rng() % span) - (span == 256 ? 128 : 127));
    for (auto& d : dx) d = float(rng() % 65536) / 65536.f;
    // NVFP4's float32 inputs: normal values over a wide range, signed zeros and subnormals among them.
    xf.resize(x.size());
    for (size_t i = 0; i < xf.size(); ++i) {
      const uint32_t r = rng();
      float v = std::ldexp(float(r % 1000003) / 1000003.f, int(r % 41) - 20) * ((r >> 20) & 1 ? -1.f : 1.f);
      if (r % 97 == 0) v = (r & 1) ? -0.f : 0.f;
      if (r % 89 == 0) v = std::ldexp(1.f, -130 - int(r % 15));
      xf[i] = v;
    }
    job.dtype = dtype;
    job.K = k;
    job.gain = -1.3125f;
    job.x = x.data();
    job.dx = dx.data();
    job.xf = xf.data();
    job.rows = rows;
    job.ld_out = n;
    select(0);
  }
  void select(size_t e) {
    job.payload = payload.data() + e * bytes;
    job.scales = scales.data() + e * scale_bytes;
  }
};

float half_value(uint16_t h) {
  const int e = (h >> 10) & 31, m = h & 1023;
  const float v = e ? std::ldexp(float(1024 + m), e - 25) : std::ldexp(float(m), -24);
  return h & 0x8000 ? -v : v;
}

// Independent CPU emulation of GPU k_moe_stage_q8<true> + FQ4_K + moe_dp4a_tile + warp_tree_sum.
// If q8_s_in is non-null, uses those staged 16-element sums (as GPU k_moe_stage_q8<true> produces from int p) directly.
void gpu_emulate_q4_k(const CpuGateUpJob& job, int c0, int c1, float* out, const float* q8_s_in = nullptr) {
  const int K = job.K, blocks = K / 256, units = K / 32;
  const auto* scales = static_cast<const uint16_t*>(job.scales);
  for (int r = 0; r < job.rows; ++r) {
    const size_t xr = size_t(job.x_rows ? job.x_rows[r] : r);
    const size_t dr = size_t(job.out_rows ? job.out_rows[r] : r);
    const int8_t* x = job.x + xr * K;
    const float* dx = job.dx + xr * units;
    // Emulate k_moe_stage_q8<true>: two 16-element sums scaled separately by dg.
    std::vector<float> q8_s_buf;
    const float* q8_s = q8_s_in ? q8_s_in + xr * size_t(units) * 2 : nullptr;
    if (!q8_s) {
      q8_s_buf.resize(size_t(units) * 2);
      for (int u = 0; u < units; ++u) {
        int s0 = 0, s1 = 0;
        for (int i = 0; i < 16; ++i) s0 += int(x[32 * u + i]);
        for (int i = 16; i < 32; ++i) s1 += int(x[32 * u + i]);
        q8_s_buf[2 * u] = dx[u] * float(s0);
        q8_s_buf[2 * u + 1] = dx[u] * float(s1);
      }
      q8_s = q8_s_buf.data();
    }
    for (int n = c0; n < c1; ++n) {
      const uint8_t* row_p = job.payload + size_t(n) * blocks * 144;
      const uint16_t* row_s = scales + size_t(n) * blocks * 2;
      float lane[32] = {};
      for (int l = 0; l < 32; ++l) {
        float ac = 0.f;
        const int G = l % 8;
        for (int u = l; u < units; u += 32) {
          const int blk = u / 8;
          const uint8_t* p = row_p + size_t(blk) * 144;
          const float d0 = half_value(row_s[2 * blk]);
          const float d1 = half_value(row_s[2 * blk + 1]);
          uint32_t s_words[3];
          std::memcpy(s_words, p + 4, 12);
          const int at = 8 * (G & 3);
          const uint32_t sx = (s_words[0] >> at) & 0xFFu;
          const uint32_t sy = (s_words[1] >> at) & 0xFFu;
          const uint32_t sz = (s_words[2] >> at) & 0xFFu;
          const uint32_t sc = G < 4 ? (sx & 63u) : ((sz & 15u) | ((sx >> 6) << 4));
          const uint32_t mn = G < 4 ? (sy & 63u) : ((sz >> 4) | ((sy >> 6) << 4));
          const float f0 = d0 * float(sc);
          const float m0 = (-d1) * float(mn);
          const uint8_t* q = p + 16 + 32 * (G >> 1);
          const int shift = 4 * (G & 1);
          int dp = 0;
          for (int i = 0; i < 32; ++i) {
            const int w = int((q[i] >> shift) & 0x0Fu);
            dp += w * int(x[32 * u + i]);
          }
          ac = std::fmaf(float(dp), dx[u] * f0, ac);
          const volatile float dsx = q8_s[2 * u];
          const volatile float dsy = q8_s[2 * u + 1];
          ac = std::fmaf(dsx + dsy, m0, ac);
        }
        lane[l] = ac;
      }
      for (int o = 1; o < 32; o <<= 1) {
        float tmp[32];
        for (int l = 0; l < 32; ++l) tmp[l] = lane[l] + lane[l ^ o];
        std::copy(tmp, tmp + 32, lane);
      }
      out[dr * job.ld_out + n] = lane[0] * job.gain;
    }
  }
}

// The scalar NVFP4 (on float32 or 8-bit inputs), Q8_0, and Q4_K sums against float64 of the same values (a decoding
// check: the bits are the GPU's, which op_test_hybrid compares): within 1e-5 of the sum of the products' magnitudes.
bool near_float64(const Fixture& f, const std::vector<float>& got, const std::vector<int>& src,
                  const std::vector<int>& dst, int c0, int c1) {
  static constexpr float kFp4[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  const int K = f.job.K;
  for (int r = 0; r < f.job.rows; ++r)
    for (int n = c0; n < c1; ++n) {
      double sum = 0, size = 0;
      if (nvfp4_planes(f.job.dtype)) {
        const uint8_t* q = f.job.payload + size_t(n) * (K / 2);
        const auto* sc = static_cast<const uint8_t*>(f.job.scales) + size_t(n) * (K / 16);
        for (int i = 0; i < K; ++i) {
          const int code = (q[i / 2] >> (4 * (i & 1))) & 15, b = sc[i / 16];
          const double w = (code & 8 ? -1 : 1) * double(kFp4[code & 7]);
          const double scale = (b & 0x80 ? -1 : 1) * ((b & 0x78) ? std::ldexp(1.0 + (b & 7) / 8.0, ((b >> 3) & 15) - 7)
                                                                 : std::ldexp(double(b & 7), -9));
          const double input = f.job.dtype == FLYX_DT_NVFP4
                                   ? double(f.xf[size_t(src[r]) * K + i])
                                   : double(f.x[size_t(src[r]) * K + i]) * double(f.dx[size_t(src[r]) * (K / 32) + i / 32]);
          const double p = w * scale * input;
          sum += p;
          size += std::fabs(p);
        }
      } else if (f.job.dtype == FLYX_DT_GGML_Q4_K) {
        const int blocks = K / 256;
        const uint8_t* row_p = f.job.payload + size_t(n) * blocks * 144;
        const auto* row_s = reinterpret_cast<const uint16_t*>(f.job.scales) + size_t(n) * blocks * 2;
        for (int b = 0; b < blocks; ++b) {
          const uint8_t* p = row_p + size_t(b) * 144;
          const double d0 = double(half_value(row_s[2 * b]));
          const double d1 = double(half_value(row_s[2 * b + 1]));
          for (int G = 0; G < 8; ++G) {
            const int g = G & 3;
            const uint32_t sc = G < 4 ? (p[4 + g] & 63u) : ((p[12 + g] & 15u) | ((p[4 + g] >> 6) << 4));
            const uint32_t mn = G < 4 ? (p[8 + g] & 63u) : ((p[12 + g] >> 4) | ((p[8 + g] >> 6) << 4));
            const double w_scale = d0 * double(sc), w_min = d1 * double(mn);
            const uint8_t* q = p + 16 + 32 * (G >> 1);
            const int shift = 4 * (G & 1);
            const int u = 8 * b + G;
            const double dx = double(f.dx[size_t(src[r]) * (K / 32) + u]);
            for (int i = 0; i < 32; ++i) {
              const int code = (q[i] >> shift) & 15;
              const double xv = double(f.x[size_t(src[r]) * K + 32 * u + i]) * dx;
              const double term_w = (w_scale * double(code)) * xv;
              const double term_m = (-w_min) * xv;
              sum += term_w + term_m;
              size += std::fabs(term_w) + std::fabs(term_m);
            }
          }
        }
      } else {
        const auto* w = reinterpret_cast<const int8_t*>(f.job.payload) + size_t(n) * K;
        const auto* d = reinterpret_cast<const uint16_t*>(f.job.scales) + size_t(n) * (K / 32);
        for (int i = 0; i < K; ++i) {
          const double p = double(w[i]) * double(f.x[size_t(src[r]) * K + i]) *
                           double(f.dx[size_t(src[r]) * (K / 32) + i / 32]) * double(half_value(d[i / 32]));
          sum += p;
          size += std::fabs(p);
        }
      }
      const double want = sum * double(f.job.gain), err = std::fabs(double(got[size_t(dst[r]) * f.job.ld_out + n]) - want);
      if (!(err <= 1e-5 * size * std::fabs(double(f.job.gain)) + 1e-30)) return false;
    }
  return true;
}

bool check_q4_k_edges() {
  constexpr int K = 768, N = 11, R = 9;
  Fixture f(FLYX_DT_GGML_Q4_K, K, N, R, 1, 20260417u);
  // Inject edge values: -128, 127, 0, alternating -128/+127, zero/negative-zero/subnormal halves, zero dx.
  for (int r = 0; r < R; ++r) {
    for (int i = 0; i < K; ++i) {
      if (r == 0) f.x[size_t(r) * K + i] = int8_t(-128);
      else if (r == 1) f.x[size_t(r) * K + i] = int8_t(127);
      else if (r == 2) f.x[size_t(r) * K + i] = int8_t((i & 16) ? -128 : 127);
      else if (r == 3) f.x[size_t(r) * K + i] = int8_t(0);
    }
    if (r == 4) std::fill_n(f.dx.data() + size_t(r) * (K / 32), K / 32, 0.f);
  }
  auto* sc = reinterpret_cast<uint16_t*>(f.scales.data());
  const uint16_t edge_halves[] = {0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x3C00u, 0xBC00u, 0x7BFFu, 0xFBFFu};
  for (size_t i = 0; i < std::min<size_t>(f.scale_bytes / 2, 16); ++i) sc[i] = edge_halves[i % 8];
  // Set row 0 payload to all 0xFF (max codes=15, max scales=63, max mins=63) and row 1 to all 0x00.
  const size_t row_bytes = size_t(K / 256) * 144;
  std::fill_n(f.payload.data(), row_bytes, uint8_t(0xFF));
  std::fill_n(f.payload.data() + row_bytes, row_bytes, uint8_t(0x00));

  std::vector<float> emu(size_t(R) * N, -123.f), got(size_t(R) * N, -123.f);
  f.job.out = emu.data();
  f.job.ld_out = N;
  gpu_emulate_q4_k(f.job, 0, N, emu.data());
  for (auto isa : {CpuIsa::scalar, CpuIsa::avx2, CpuIsa::avx512}) {
    if (isa > cpu_gate_up_isa()) continue;
    got.assign(size_t(R) * N, -123.f);
    f.job.out = got.data();
    cpu_gate_up(f.job, 0, N, isa);
    if (std::memcmp(emu.data(), got.data(), emu.size() * sizeof(float)) != 0) {
      std::fprintf(stderr, "Q4_K edge cases isa=%d differ from GPU emulation\n", int(isa));
      return false;
    }
  }
  return true;
}

// Regression test from float32 activations through clamped q8 staging (matching CUDA q8_of, ops/dtype/ref.h, and
// cpu_situ_exact_stage_q8): on subnormal m/127 (e.g. 128 * 2^-149), v/dg == 128 before clamping; without the
// [-127, 127] clamp, GPU k_moe_stage_q8<true> sums int p == 128 while stored int8_t(128) == -128 makes CPU q4_k_ds
// sum -128.  Verifies that clamped int-p sums match stored-byte sums and Q4_K outputs across scalar, AVX2, and AVX-512.
bool check_q4_k_f32_staging() {
  constexpr int K = 512, N = 13, R = 4, units = K / 32;
  // Witness that subnormal 128 * 2^-149 reaches 128.f before clamping.
  const float sub = std::ldexp(128.f, -149);
  const float sub_dg = std::fabs(sub) / 127.f;
  if (!(sub_dg > 0.f && std::nearbyintf(sub / sub_dg) == 128.f)) {
    std::fprintf(stderr, "Q4_K f32 staging witness failed (sub_dg=%g ratio=%g)\n", double(sub_dg), double(sub / sub_dg));
    return false;
  }

  Fixture f(FLYX_DT_GGML_Q4_K, K, N, R, 1, 20260418u);
  std::vector<float> xf(size_t(R) * K, 0.f);
  // Row 0: subnormal edge cases (+128*2^-149, -128*2^-149, all +128*2^-149, all -128*2^-149, subnormal ramp, normals).
  xf[0] = sub;
  xf[32] = -sub;
  for (int i = 64; i < 96; ++i) xf[size_t(i)] = sub;
  for (int i = 96; i < 128; ++i) xf[size_t(i)] = -sub;
  for (int i = 128; i < 160; ++i) xf[size_t(i)] = std::ldexp(float((i - 127) * ((i & 1) ? -1 : 1)), -149);
  for (int i = 160; i < K; ++i) xf[size_t(i)] = f.xf[size_t(i)];
  // Row 1: zeros, -0.f, smallest subnormals.
  for (int i = 0; i < K; ++i)
    xf[size_t(K) + i] = (i < 32) ? ((i & 1) ? -0.f : 0.f) : std::ldexp((i & 1) ? -1.f : 1.f, -149);
  // Rows 2-3: wide normal finite values from Fixture.
  for (int i = 2 * K; i < R * K; ++i) xf[size_t(i)] = f.xf[size_t(i)];

  // Stage with the clamped q8_of rule, keeping int-p sums as GPU k_moe_stage_q8<true> produces them.
  std::vector<float> q8_s_gpu(size_t(R) * units * 2, 0.f);
  for (int r = 0; r < R; ++r) {
    for (int u = 0; u < units; ++u) {
      float m = 0.f;
      for (int i = 0; i < 32; ++i) {
        const float v = xf[size_t(r) * K + 32 * u + i];
        if (std::isfinite(v)) m = std::fmax(m, std::fabs(v));
      }
      const float dg = m / 127.f;
      f.dx[size_t(r) * units + u] = dg;
      int s0_int = 0, s1_int = 0, s0_i8 = 0, s1_i8 = 0;
      for (int i = 0; i < 32; ++i) {
        const float v = xf[size_t(r) * K + 32 * u + i];
        int p = 0;
        if (dg > 0.f && dg <= 3.402823466e38f && std::isfinite(v)) {
          const int q = int(std::nearbyintf(v / dg));
          p = q < -127 ? -127 : (q > 127 ? 127 : q);
        }
        const int8_t b = int8_t(p);
        f.x[size_t(r) * K + 32 * u + i] = b;
        if (i < 16) {
          s0_int += p;
          s0_i8 += int(b);
        } else {
          s1_int += p;
          s1_i8 += int(b);
        }
      }
      if (s0_int != s0_i8 || s1_int != s1_i8) {
        std::fprintf(stderr, "Q4_K f32 staging int-p sum (%d,%d) != int8 sum (%d,%d)\n", s0_int, s1_int, s0_i8, s1_i8);
        return false;
      }
      q8_s_gpu[(size_t(r) * units + u) * 2] = dg * float(s0_int);
      q8_s_gpu[(size_t(r) * units + u) * 2 + 1] = dg * float(s1_int);
    }
  }
  if (f.x[0] != int8_t(127) || f.x[32] != int8_t(-127)) {
    std::fprintf(stderr, "Q4_K f32 staging did not clamp +/-128*2^-149 to +/-127 (got %d, %d)\n", int(f.x[0]),
                 int(f.x[32]));
    return false;
  }

  std::vector<float> emu(size_t(R) * N, -123.f), got(size_t(R) * N, -123.f);
  f.job.out = emu.data();
  f.job.ld_out = N;
  gpu_emulate_q4_k(f.job, 0, N, emu.data(), q8_s_gpu.data());
  for (auto isa : {CpuIsa::scalar, CpuIsa::avx2, CpuIsa::avx512}) {
    if (isa > cpu_gate_up_isa()) continue;
    got.assign(size_t(R) * N, -123.f);
    f.job.out = got.data();
    cpu_gate_up(f.job, 0, N, isa);
    if (std::memcmp(emu.data(), got.data(), emu.size() * sizeof(float)) != 0) {
      std::fprintf(stderr, "Q4_K f32 staging isa=%d differs from GPU int-sum emulation\n", int(isa));
      return false;
    }
  }
  return true;
}

int check() {
  if (!check_q4_k_edges()) return 1;
  if (!check_q4_k_f32_staging()) return 1;
  size_t compared = 0;
  for (Type t : types) {
    const bool sub256 = t.dtype == FLYX_DT_GGML_NVFP4 || t.dtype == FLYX_DT_GGML_Q8_0;
    for (int k : {96, 128, 256, 768, 1024, 1152, 1280, 1408, 2304, 4352, 32768}) {
      if (!sub256 && (k % 256)) continue;
      for (int rows : {1, 2, 3, 4, 7, 8, 9, 16}) {
        constexpr int n = 19;
        Fixture f(t.dtype, k, n, rows, 1, uint32_t(t.dtype * 71 + k + rows));
        std::vector<int> src(rows), dst(rows);
        for (int r = 0; r < rows; ++r) {
          src[r] = (rows - r) % rows;
          dst[r] = 2 * r + 1;
        }
        f.job.x_rows = src.data();
        f.job.out_rows = dst.data();
        f.job.ld_out = n + 5;
        const size_t size = 2 * rows * f.job.ld_out;
        std::vector<float> ref(size, -4321.5f), actual;
        f.job.out = ref.data();
        cpu_gate_up(f.job, 2, n, CpuIsa::scalar);
        if ((nvfp4_planes(t.dtype) || t.dtype == FLYX_DT_GGML_Q8_0 || t.dtype == FLYX_DT_GGML_Q4_K) &&
            !near_float64(f, ref, src, dst, 2, n)) {
          std::fprintf(stderr, "%s K=%d rows=%d: the scalar sums are not the float64 ones\n", t.name, k, rows);
          return 1;
        }
        if (t.dtype == FLYX_DT_GGML_Q4_K) {
          std::vector<float> gpu_emu(size, -4321.5f);
          gpu_emulate_q4_k(f.job, 2, n, gpu_emu.data());
          if (std::memcmp(gpu_emu.data(), ref.data(), size * sizeof(float))) {
            std::fprintf(stderr, "%s K=%d rows=%d scalar differs from GPU emulation\n", t.name, k, rows);
            return 1;
          }
        }
        for (auto isa : {CpuIsa::avx2, CpuIsa::avx512}) {
          if (isa > cpu_gate_up_isa()) continue;
          actual.assign(size, -4321.5f);
          f.job.out = actual.data();
          cpu_gate_up(f.job, 2, 9, isa);
          cpu_gate_up(f.job, 9, n, isa);
          if (std::memcmp(ref.data(), actual.data(), size * sizeof(float))) {
            std::fprintf(stderr, "%s K=%d rows=%d isa=%d differs\n", t.name, k, rows, int(isa));
            return 1;
          }
          if (isa == CpuIsa::avx2 && rows <= 4) {
            actual.assign(size, -4321.5f);
            f.job.out = actual.data();
            const CpuIsa cap = cpu_isa_limit(256);
            int c = 2;
            for (int step : {1, 2, 3, 4, 7}) {
              const int next = std::min(c + step, n);
              cpu_gate_up(f.job, c, next, cap);
              c = next;
            }
            if (std::memcmp(ref.data(), actual.data(), size * sizeof(float))) {
              std::fprintf(stderr, "%s K=%d rows=%d avx2 tile splits differ\n", t.name, k, rows);
              return 1;
            }
          }
          compared += rows * (n - 2);
        }
      }
    }
  }
  std::printf("%zu SIMD results matched scalar and all output guards held (host ISA %d)\n", compared, int(cpu_gate_up_isa()));
  return 0;
}

int number(std::string_view s) {
  int n = 0;
  const auto end = s.data() + s.size();
  const auto result = std::from_chars(s.data(), end, n);
  return result.ec == std::errc{} && result.ptr == end ? n : 0;
}

int bench(int threads, CpuIsa isa, int passes, int k = 2304, int n = 2304) {
  constexpr size_t footprint = size_t(256) << 20;
  RowPool pool(threads, true);
  std::puts("dtype,K,N,threads,isa,rows,pass,visits,GB_per_s,us_per_visit,checksum");
  for (Type t : types) {
    if ((k % 256) && t.dtype != FLYX_DT_GGML_NVFP4 && t.dtype != FLYX_DT_GGML_Q8_0) continue;
    const size_t expert = size_t(n) * (row_payload_bytes(t.dtype, k) + row_scale_bytes(t.dtype, k));
    const size_t visits = (footprint + expert - 1) / expert;
    Fixture f(t.dtype, k, n, 8, visits, 817);
    // Activations as a round has them: the bit checks' subnormal inputs cost Intel's FMA units a microcode assist each.
    for (size_t i = 0; i < f.xf.size(); ++i) f.xf[i] = float(int(i * 2654435761u % 2001) - 1000) / 512.f;
    std::vector<float> out(8 * n);
    f.job.out = out.data();
    for (int rows : {1, 3, 4, 8}) {
      f.job.rows = rows;
      auto visit = [&](size_t e) {
        f.select(e);
        pool.run(n, [&](size_t first, size_t last) { cpu_gate_up(f.job, int(first), int(last), isa); });
      };
      // A single expert finishes before an idle core has ramped its clock.
      const auto warm_until = std::chrono::steady_clock::now() + std::chrono::milliseconds(250);
      do {
        for (size_t e = 0; e < visits; ++e) visit(e);
      } while (std::chrono::steady_clock::now() < warm_until);
      for (int pass = 0; pass < passes; ++pass) {
        const auto start = std::chrono::steady_clock::now();
        for (size_t e = 0; e < visits; ++e) visit(e);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::printf("%s,%d,%d,%d,%d,%d,%d,%zu,%.4f,%.3f,%.10g\n", t.name, k, n, threads,
                    isa == CpuIsa::avx512 ? 512 : 256, rows, pass, visits, visits * expert / sec / 1e9,
                    sec * 1e6 / visits, std::accumulate(out.begin(), out.begin() + rows * n, 0.0));
      }
    }
  }
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 1) return check();
  if ((argc == 5 || argc == 6) && std::string_view(argv[1]) == "bench") {
    const int threads = number(argv[2]), bits = number(argv[3]), passes = number(argv[4]);
    const int k = argc == 6 ? number(argv[5]) : 2304;
    const auto isa = flyx::cuda::cpu_isa_limit(bits);
    if (threads > 0 && threads <= 256 && (bits == 256 || bits == 512) && isa <= flyx::cuda::cpu_gate_up_isa() &&
        passes > 0 && passes <= 100 && k > 0 && (k % 32) == 0)
      return bench(threads, isa, passes, k);
  }
  std::fprintf(stderr, "usage: cpu_gate_up_test [bench THREADS 256|512 PASSES [K]] (requested ISA must be available)\n");
  return 2;
}
