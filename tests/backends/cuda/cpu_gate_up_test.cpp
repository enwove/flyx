// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/cpu_gate_up.h"
#include "backends/cuda/runtime/row_pool.h"

#include <charconv>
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
constexpr Type types[] = {{FLYX_DT_GGML_IQ1_S, "IQ1_S"}, {FLYX_DT_GGML_IQ2_XXS, "IQ2_XXS"},
                          {FLYX_DT_GGML_IQ2_XS, "IQ2_XS"}, {FLYX_DT_GGML_IQ2_S, "IQ2_S"},
                          {FLYX_DT_GGML_IQ3_XXS, "IQ3_XXS"}};

struct Fixture {
  std::vector<uint8_t> payload;
  std::vector<uint16_t> scales;
  std::vector<int8_t> x;
  std::vector<float> dx;
  size_t blocks, bytes;
  CpuGateUpJob job;

  Fixture(int dtype, int k, int n, int rows, size_t experts, uint32_t seed)
      : blocks(size_t(k / 256) * n), bytes(blocks * cpu_gate_up_stride(dtype)) {
    std::mt19937 rng(seed);
    payload.resize(experts * bytes);
    scales.resize(experts * blocks);
    x.resize(size_t(rows) * k);
    dx.resize(x.size() / 32);
    for (size_t i = 0; i < bytes; ++i) payload[i] = uint8_t(rng());
    for (size_t i = 0; i < blocks; ++i)
      scales[i] = uint16_t((rng() & 0x8000) | (rng() % 0x7c00));  // signed finite halves, including subnormals
    for (size_t e = 1; e < experts; ++e) {
      std::copy_n(payload.data(), bytes, payload.data() + e * bytes);
      std::copy_n(scales.data(), blocks, scales.data() + e * blocks);
    }
    for (auto& v : x) v = int8_t(int(rng() % 255) - 127);  // moe_stage_q8
    for (auto& d : dx) d = float(rng() % 65536) / 65536.f;
    job.dtype = dtype;
    job.K = k;
    job.gain = -1.3125f;
    job.x = x.data();
    job.dx = dx.data();
    job.rows = rows;
    job.ld_out = n;
    select(0);
  }
  void select(size_t e) {
    job.payload = payload.data() + e * bytes;
    job.scales = scales.data() + e * blocks;
  }
};

int check() {
  size_t compared = 0;
  for (Type t : types)
    for (int k : {256, 768, 1024, 1280, 2304, 4352, 32768})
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
          compared += rows * (n - 2);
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

int bench(int threads, CpuIsa isa, int passes) {
  constexpr int k = 2304, n = 2304;
  constexpr size_t footprint = size_t(256) << 20;
  RowPool pool(threads, true);
  std::puts("dtype,K,N,threads,isa,rows,pass,visits,GB_per_s,us_per_visit,checksum");
  for (Type t : types) {
    const size_t expert = size_t(n) * (k / 256) * (cpu_gate_up_stride(t.dtype) + 2);
    const size_t visits = (footprint + expert - 1) / expert;
    Fixture f(t.dtype, k, n, 8, visits, 817);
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
  if (argc == 5 && std::string_view(argv[1]) == "bench") {
    const int threads = number(argv[2]), bits = number(argv[3]), passes = number(argv[4]);
    const auto isa = flyx::cuda::cpu_isa_limit(bits);
    if (threads > 0 && threads <= 256 && (bits == 256 || bits == 512) && isa <= flyx::cuda::cpu_gate_up_isa() &&
        passes > 0 && passes <= 100)
      return bench(threads, isa, passes);
  }
  std::fprintf(stderr, "usage: cpu_gate_up_test [bench THREADS 256|512 PASSES] (requested ISA must be available)\n");
  return 2;
}
