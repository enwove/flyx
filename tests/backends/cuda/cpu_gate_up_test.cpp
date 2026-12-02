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
                          {FLYX_DT_GGML_IQ3_XXS, "IQ3_XXS"}, {FLYX_DT_GGML_Q8_0, "Q8_0"},
                          {FLYX_DT_NVFP4, "NVFP4"},          {FLYX_DT_GGML_NVFP4, "NVFP4 q8"}};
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
    // moe_stage_q8's range; Q8_0's kernels take any byte, -128 too.
    const int span = dtype == FLYX_DT_GGML_Q8_0 ? 256 : 255;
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

// The scalar NVFP4 (on float32 or 8-bit inputs) and Q8_0 sums against float64 of the same values (a decoding check:
// the bits are the GPU's, which op_test_hybrid compares): within 1e-5 of the sum of the products' magnitudes.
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

int check() {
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
        if ((nvfp4_planes(t.dtype) || t.dtype == FLYX_DT_GGML_Q8_0) && !near_float64(f, ref, src, dst, 2, n)) {
          std::fprintf(stderr, "%s K=%d rows=%d: the scalar sums are not the float64 ones\n", t.name, k, rows);
          return 1;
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
